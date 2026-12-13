"""Small end-to-end fixtures test time boundaries and recommendation rules."""

import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import duckdb

from avito_i2i.baseline import build_baseline
from avito_i2i.check_answer import check_answer
from avito_i2i.common import DAY_US, sql_path
from avito_i2i.metrics import binary_metrics, read_predictions
from avito_i2i.validate import evaluate, prepare_holdout

HOUR_US = DAY_US // 24


class PipelineTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = self.root / "data"
        self.data.mkdir()
        self.work = self.root / "work"
        self.con = duckdb.connect(config={"threads": 1})
        self.addCleanup(self.con.close)
        self.con.execute("CREATE TABLE catalog(item_id INTEGER, microcat_id INTEGER, location_id INTEGER, region_id INTEGER)")
        self.con.executemany("INSERT INTO catalog VALUES (?, ?, ?, ?)",
                             [(i, 1, None, 10) for i in [-7, *range(1, 126)]] + [(500, 2, 1, 10), (600, 1, 1, 20)])
        self.con.execute("CREATE TABLE history(user_id INTEGER, item_id INTEGER, event_type VARCHAR, event_time_offset_us BIGINT)")
        self.con.executemany("INSERT INTO history VALUES (?, ?, ?, ?)", [
            (1, 1, "view", -HOUR_US), (1, 3, "view", -2 * HOUR_US),
            (1, 2, "first_text_message", -3 * DAY_US),
            (2, 3, "first_text_message", -HOUR_US), (2, 4, "view", -HOUR_US),
            (2, 500, "view", -HOUR_US), (2, 600, "view", -HOUR_US),
        ])
        self.con.execute("CREATE TABLE requests(request_id VARCHAR, user_id INTEGER, anchor_item_id INTEGER, anchor_view_offset_us BIGINT)")
        self.con.execute("INSERT INTO requests VALUES ('r_negative_-1', 1, 1, ?)", [-HOUR_US])
        for table in ("catalog", "requests"):
            self.export(table)
        self.export("history")

    def export(self, table):
        self.con.execute(f"COPY {table} TO {sql_path(self.data / (table + '.parquet'))} (FORMAT PARQUET)")

    def predict(self, output="answer.csv", k=10):
        path = self.root / output
        build_baseline(self.data, self.data / "requests.parquet", path, 0, self.work,
                       memory_limit="128MB", threads=1, recent_days=1, k=k)
        return path

    def test_future_changes_do_not_change_predictions_and_old_contacts_are_excluded(self):
        first = self.predict()
        items = dict(read_predictions(first))["r_negative_-1"]
        self.assertEqual(items[:2], [3, 4])
        self.assertEqual(len(items), 10)
        self.assertIn(-7, items)  # Negative item IDs and no-history items are valid.
        self.assertTrue({1, 2, 500, 600}.isdisjoint(items))
        self.con.execute("INSERT INTO history SELECT 1, 4, 'first_text_message', 0 FROM range(100)")
        self.export("history")
        second = self.predict("after.csv")
        self.assertEqual(first.read_bytes(), second.read_bytes())
        check_answer(self.data, self.data / "requests.parquet", first, 0, self.work,
                     memory_limit="128MB", threads=1)

    def test_pool_refills_after_more_than_100_contact_exclusions(self):
        self.con.execute("INSERT INTO history SELECT 1, i, 'first_text_message', ? FROM range(2, 112) t(i)", [-2 * DAY_US])
        self.export("history")
        items = dict(read_predictions(self.predict()))["r_negative_-1"]
        self.assertEqual(len(items), 10)
        self.assertTrue(set(range(1, 112)).isdisjoint(items))

    def test_sparse_group_returns_all_available_items(self):
        self.con.execute("DELETE FROM catalog WHERE item_id NOT IN (1, 3, 4)")
        self.export("catalog")
        self.assertEqual(dict(read_predictions(self.predict()))["r_negative_-1"], [3, 4])

    def test_validator_rejects_wrong_category_region_anchor_and_old_contact(self):
        for item in (1, 2, 500, 600, 99999):
            with self.subTest(item=item):
                path = self.root / "invalid.csv"
                path.write_text(f"request_id,item_ids\nr_negative_-1,{item}\n", encoding="utf-8")
                with self.assertRaises(ValueError):
                    check_answer(self.data, self.data / "requests.parquet", path, 0, self.work,
                                 memory_limit="128MB", threads=1)

    def test_holdout_uses_next_day_and_retains_queries_without_targets(self):
        cutoff = -DAY_US
        self.con.executemany("INSERT INTO history VALUES (?, ?, ?, ?)", [
            (1, 1, "view", cutoff - HOUR_US), (9, 4, "view", cutoff - HOUR_US),
            (1, 3, "first_text_message", cutoff),
            (1, 2, "first_text_message", cutoff + HOUR_US),
            (1, 500, "first_text_message", cutoff + HOUR_US),
            (1, 600, "first_text_message", cutoff + HOUR_US),
        ])
        self.export("history")
        prepare_holdout(self.data, self.work, cutoff, 100, memory_limit="128MB", threads=1)
        targets = self.con.execute("SELECT request_id, item_id FROM read_parquet(?)", [str(self.work / "targets.parquet")]).fetchall()
        requests = self.con.execute("SELECT user_id FROM read_parquet(?)", [str(self.work / "requests.parquet")]).fetchall()
        self.assertEqual(targets, [("v_1_1", 3)])
        self.assertEqual({row[0] for row in requests}, {1, 9})
        predictions = self.work / "predictions.csv"
        predictions.write_text("request_id,item_ids\nv_1_1,3\nv_9_4,\n", encoding="utf-8")
        scores = evaluate(predictions, self.work / "requests.parquet", self.work / "targets.parquet",
                          self.work, memory_limit="128MB", threads=1)
        self.assertEqual(scores["requests_with_targets"], 1)
        self.assertEqual(scores["all_requests_zero_target_score_0"]["ndcg@10"], 0.5)
        self.assertEqual(scores["requests_with_targets_only"]["ndcg@10"], 1)

    def test_submission_size_limit_does_not_apply_to_candidate_evaluation(self):
        path = self.predict()
        original_stat = Path.stat

        def fake_stat(target, *args, **kwargs):
            if target == path:
                return SimpleNamespace(st_size=6_000_000)
            return original_stat(target, *args, **kwargs)

        with patch.object(Path, "stat", fake_stat):
            check_answer(self.data, self.data / "requests.parquet", path, 0, self.work,
                         memory_limit="128MB", threads=1, max_k=100)
            with self.assertRaisesRegex(ValueError, "5 MB"):
                check_answer(self.data, self.data / "requests.parquet", path, 0, self.work,
                             memory_limit="128MB", threads=1)

    def test_csv_rejects_duplicates_and_metrics_discount_positions(self):
        result = binary_metrics([9, 2, 3], {2, 3})
        expected = (1 / math.log2(3) + 1 / math.log2(4)) / (1 + 1 / math.log2(3))
        self.assertAlmostEqual(result["ndcg@10"], expected)
        self.assertEqual(result["recall@100"], 1)
        self.assertEqual(binary_metrics([], {2})["ndcg@10"], 0)
        for contents in ("request_id,item_ids\nr,1 1\n", "request_id,item_ids\nr,1\nr,2\n"):
            path = self.root / "invalid.csv"
            path.write_text(contents, encoding="utf-8")
            with self.assertRaises(ValueError):
                list(read_predictions(path))


if __name__ == "__main__":
    unittest.main()
