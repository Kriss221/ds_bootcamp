"""Behavioral candidates obey time boundaries, graph direction and exclusions."""

from pathlib import Path
import tempfile
import unittest

import duckdb

from avito_i2i.baseline import prepare_baseline_context
from avito_i2i.check_answer import check_answer
from avito_i2i.common import DAY_US, connect, sql_path
from avito_i2i.hybrid import (
    build_hybrid, create_request_sources, fuse_sources, prepare_i2i,
    prepare_source_features, prepare_sources, write_ranked,
)
from avito_i2i.metrics import read_predictions

HOUR_US = DAY_US // 24


class HybridTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.data = self.root / "data"
        self.data.mkdir()
        self.work = self.root / "work"
        self.con = duckdb.connect(config={"threads": 1})
        self.addCleanup(self.con.close)
        self.con.execute("CREATE TABLE catalog(item_id INTEGER, microcat_id INTEGER, location_id INTEGER, region_id INTEGER)")
        self.con.executemany("INSERT INTO catalog VALUES (?, ?, ?, ?)",
                             [(i, 1, 100, 10) for i in (-11, 1, 2, 3, 4, 7, 8, 9)]
                             + [(5, 2, 100, 10), (6, 1, 200, 20)])
        self.con.execute("CREATE TABLE history(user_id INTEGER, item_id INTEGER, event_type VARCHAR, event_time_offset_us BIGINT, microcat_id INTEGER, location_id INTEGER, region_id INTEGER)")
        self.insert([
            (10, 1, "view", -HOUR_US), (10, 2, "favorite", -2 * HOUR_US),
            (10, -11, "view", -3 * HOUR_US), (10, 7, "view", -DAY_US),
            (10, 3, "first_text_message", -10 * DAY_US), (10, 3, "favorite", -HOUR_US),
            (20, 1, "view", -2 * DAY_US - 2 * HOUR_US),
            (20, 8, "first_text_message", -2 * DAY_US - HOUR_US),
            (21, 1, "view", -DAY_US - 2 * HOUR_US), (21, 8, "first_text_message", -DAY_US - HOUR_US),
            (22, 1, "view", -DAY_US - 3 * HOUR_US), (22, 2, "first_text_message", -DAY_US - 2 * HOUR_US),
            (23, 1, "view", -DAY_US - 2 * HOUR_US), (23, 5, "first_text_message", -DAY_US - HOUR_US),
            (24, 1, "view", -DAY_US - 2 * HOUR_US), (24, 6, "first_text_message", -DAY_US - HOUR_US),
            (26, 1, "view", -DAY_US - 2 * HOUR_US), (26, 3, "first_text_message", -DAY_US - HOUR_US),
            (30, 9, "first_text_message", -HOUR_US),
            (40, 1, "view", -HOUR_US), (40, 7, "first_text_message", HOUR_US),
        ])
        self.con.execute("CREATE TABLE requests(request_id VARCHAR, user_id INTEGER, anchor_item_id INTEGER, anchor_view_offset_us BIGINT)")
        self.con.executemany("INSERT INTO requests VALUES (?, ?, ?, ?)",
                             [("r1", 10, 1, -HOUR_US), ("cold", 99, 4, -HOUR_US)])
        for table in ("catalog", "history", "requests"):
            self.export(table)

    def insert(self, events):
        self.con.executemany("""
            INSERT INTO history SELECT ?, c.item_id, ?, ?, c.microcat_id, c.location_id, c.region_id
            FROM catalog c WHERE c.item_id = ?
        """, [(user, kind, timestamp, item) for user, item, kind, timestamp in events])

    def export(self, table):
        self.con.execute(f"COPY {table} TO {sql_path(self.data / (table + '.parquet'))} (FORMAT PARQUET)")

    def test_graph_is_directed_and_has_no_future_contact_edges(self):
        with connect(self.work, "128MB", 1) as con:
            prepare_baseline_context(con, self.data, self.data / "requests.parquet", 0, k=100)
            prepare_sources(con, 0)
            graph = con.execute("SELECT item_id FROM i2i_source WHERE request_id='r1' ORDER BY position").fetchall()
            self.assertEqual(graph, [(8,), (2,)])
            self.assertEqual(con.execute("SELECT count(*) FROM i2i_source WHERE request_id='cold'").fetchone()[0], 0)
            personal = con.execute("SELECT item_id FROM personal_source WHERE request_id='r1' ORDER BY position").fetchall()
            self.assertEqual(personal[0], (2,))
            self.assertTrue({-11, 7}.issubset({row[0] for row in personal}))
            self.assertNotIn((3,), personal)

    def test_hybrid_is_invariant_to_future_and_falls_back_for_cold_requests(self):
        first = self.root / "first.csv"
        build_hybrid(self.data, self.data / "requests.parquet", first, 0, self.work, memory_limit="128MB", threads=1)
        items = dict(read_predictions(first))
        self.assertEqual(items["r1"][0], 2)
        self.assertIn(8, items["r1"])
        self.assertTrue({1, 3, 5, 6}.isdisjoint(items["r1"]))
        self.assertTrue(items["cold"])
        self.insert([(10, 9, "favorite", 0), (50, 1, "view", HOUR_US),
                     (50, 7, "first_text_message", 2 * HOUR_US)])
        self.export("history")
        second = self.root / "second.csv"
        build_hybrid(self.data, self.data / "requests.parquet", second, 0, self.work, memory_limit="128MB", threads=1)
        self.assertEqual(first.read_bytes(), second.read_bytes())
        check_answer(self.data, self.data / "requests.parquet", second, 0, self.work, "128MB", 1)

    def test_activity_cap_applies_before_filtering_requested_anchors(self):
        self.insert([
            (20, 7, "view", -2 * DAY_US - 3 * HOUR_US // 2),
            (21, 7, "view", -DAY_US - 3 * HOUR_US // 2),
            (22, 7, "view", -DAY_US - 5 * HOUR_US // 2),
            (26, 7, "view", -DAY_US - 3 * HOUR_US // 2),
        ])
        self.export("history")
        with connect(self.work, "128MB", 1) as con:
            prepare_baseline_context(con, self.data, self.data / "requests.parquet", 0, k=100)
            prepare_i2i(con, 0, activity_cap=1)
            self.assertEqual(con.execute("SELECT count(*) FROM i2i_source WHERE request_id='r1'").fetchone()[0], 0)

    def test_sources_refill_to_100_after_excluding_anchor_and_contacts(self):
        self.con.execute("INSERT INTO catalog SELECT i, 1, 100, 10 FROM range(100, 225) t(i)")
        self.insert([(10, item, "view", -HOUR_US) for item in range(100, 220)])
        self.export("catalog")
        self.export("history")
        with connect(self.work, "128MB", 1) as con:
            prepare_baseline_context(con, self.data, self.data / "requests.parquet", 0, k=100)
            prepare_sources(con, 0)
            for source in ("popular", "personal"):
                self.assertEqual(con.execute(f"SELECT count(*) FROM {source}_source WHERE request_id='r1'").fetchone()[0], 100)

    def test_batching_matches_unbatched_ranking_and_preserves_subset(self):
        self.con.execute("INSERT INTO requests SELECT 'extra_' || i::VARCHAR, 99, 4, ? FROM range(4) t(i)", [-HOUR_US])
        self.export("requests")
        subset_requests = self.data / "subset.parquet"
        self.con.execute(f"COPY (SELECT * FROM requests WHERE request_id='r1') TO {sql_path(subset_requests)} (FORMAT PARQUET)")
        reference = self.root / "reference.csv"
        with connect(self.work, "128MB", 1) as con:
            prepare_baseline_context(con, self.data, self.data / "requests.parquet", 0, k=100)
            prepare_sources(con, 0)
            fuse_sources(con, {"personal": 1, "i2i": 0.35, "popular": 0.03}, k=10)
            write_ranked(con, reference)
        output = self.root / "batched.csv"
        subset_output = self.root / "subset.csv"
        stats = build_hybrid(self.data, self.data / "requests.parquet", output, 0, self.work,
                             memory_limit="128MB", threads=1, batch_size=1,
                             subset_requests=subset_requests, subset_output=subset_output)
        expected = dict(read_predictions(reference))
        self.assertEqual(dict(read_predictions(output)), expected)
        self.assertEqual(dict(read_predictions(subset_output)), {"r1": expected["r1"]})
        self.assertEqual(stats["requests"], 6)
        self.assertEqual(stats["batches"], 6)

    def add_view_pairs(self):
        minute = HOUR_US // 60
        start = -6 * HOUR_US - 5 * minute
        self.insert([
            (100, 1, "view", start), (100, 8, "view", start + 10 * minute),
            (100, 1, "view", start - DAY_US), (100, 8, "view", start - DAY_US + 10 * minute),
            (101, 1, "view", start), (101, 8, "view", start + 10 * minute),
            (102, 2, "view", start), (102, 9, "view", start + 5 * minute),
            (103, 2, "view", start), (103, 9, "view", start + 5 * minute),
            (104, 1, "view", start), (104, 3, "view", start + 5 * minute),
            (105, 1, "view", start), (105, 5, "view", start + 5 * minute),
            (106, 1, "view", start), (106, 6, "view", start + 5 * minute),
        ])
        self.export("history")

    def test_coview_is_symmetric_transition_directed_and_user_votes_deduplicated(self):
        self.add_view_pairs()
        self.con.execute("INSERT INTO requests VALUES ('reverse', 99, 8, ?)", [-HOUR_US])
        self.export("requests")
        with connect(self.work, "128MB", 1) as con:
            prepare_baseline_context(con, self.data, self.data / "requests.parquet", 0, k=100)
            prepare_source_features(con, 0, include_views=True)
            support = con.execute("SELECT support FROM coview_neighbors WHERE anchor_item_id=1 AND item_id=8").fetchone()[0]
            self.assertEqual(support, 2)
            self.assertTrue(con.execute("SELECT 1 FROM coview_neighbors WHERE anchor_item_id=8 AND item_id=1").fetchall())
            self.assertFalse(con.execute("SELECT 1 FROM transition_neighbors WHERE anchor_item_id=8 AND item_id=1").fetchall())
            create_request_sources(con, include_views=True)
            for source in ("coview", "transition", "expanded"):
                actual = {row[0] for row in con.execute(f"SELECT item_id FROM {source}_source WHERE request_id='r1'").fetchall()}
                self.assertTrue({1, 3, 5, 6}.isdisjoint(actual))
            self.assertFalse(con.execute("SELECT 1 FROM personal_source WHERE request_id='r1' AND item_id=9").fetchall())
            self.assertTrue(con.execute("SELECT 1 FROM expanded_source WHERE request_id='r1' AND item_id=9").fetchall())

    def test_view_model_is_invariant_to_future_events_and_batch_size(self):
        self.add_view_pairs()
        weights = {"personal": 1, "i2i": 0.35, "popular": 0.03,
                   "coview": 0.2, "transition": 0.2, "expanded": 0.2}
        first = self.root / "views_first.csv"
        build_hybrid(self.data, self.data / "requests.parquet", first, 0, self.work,
                     weights=weights, memory_limit="128MB", threads=1)
        self.insert([(100, 4, "view", 0), (100, 7, "view", HOUR_US), (10, 9, "favorite", 0)])
        self.export("history")
        second = self.root / "views_second.csv"
        build_hybrid(self.data, self.data / "requests.parquet", second, 0, self.work,
                     weights=weights, memory_limit="128MB", threads=1, batch_size=1)
        self.assertEqual(dict(read_predictions(first)), dict(read_predictions(second)))
        check_answer(self.data, self.data / "requests.parquet", second, 0, self.work, "128MB", 1)

    def test_ranking_features_use_only_past_and_exclude_ids_from_learning(self):
        from avito_i2i.rank_features import FEATURE_NAMES, create_ranking_features, prepare_ranking_statistics

        def features():
            with connect(self.work, "128MB", 1) as con:
                prepare_baseline_context(con, self.data, self.data / "requests.parquet", 0, k=100)
                prepare_source_features(con, 0, include_views=True)
                prepare_ranking_statistics(con, 0)
                create_request_sources(con, include_views=True)
                fuse_sources(con, {"personal": 1, "i2i": 0.35, "popular": 0.03}, k=100)
                create_ranking_features(con, 0)
                row = con.execute("SELECT user_item_favorites,user_item_favorite_age_hours,same_location FROM rank_features WHERE request_id='r1' AND item_id=2").fetchone()
                self.assertEqual(row, (1.0, 2.0, 1.0))
                return con.execute("SELECT * FROM rank_features ORDER BY request_id,item_id").fetchall()

        self.add_view_pairs()
        before = features()
        self.insert([(10, 2, "view", 0), (10, 2, "favorite", HOUR_US), (99, 2, "view", HOUR_US)])
        self.export("history")
        self.assertEqual(before, features())
        self.assertTrue({"item_id", "user_id", "request_id", "label", "cutoff_us"}.isdisjoint(FEATURE_NAMES))

    def test_wide_cf_finds_new_items_and_keeps_history_exclusions(self):
        from avito_i2i.hybrid import prepare_personal
        from avito_i2i.wide_cf import prepare_wide_cf
        self.add_view_pairs()
        with connect(self.work, "128MB", 1) as con:
            prepare_baseline_context(con, self.data, self.data / "requests.parquet", 0, k=100)
            prepare_personal(con, 0, materialize_source=False)
            prepare_wide_cf(con, 0)
            items={row[0] for row in con.execute("SELECT item_id FROM wide_new WHERE request_id='r1'").fetchall()}
            self.assertTrue({8,9}.issubset(items))
            self.assertTrue({-11,1,2,3,5,6,7}.isdisjoint(items))

    def test_expanded_cf_features_preserve_time_boundary_and_candidates(self):
        from avito_i2i.cf_ranker import build_features, FEATURES
        self.add_view_pairs()
        first=self.root/'cf_first'
        build_features(self.data/'requests.parquet',0,first,data_dir=self.data,memory_limit='128MB')
        rows=self.con.execute('SELECT * FROM read_parquet(?) ORDER BY request_id,item_id',[str(first/'part_*.parquet')]).fetchall()
        ids={row[1] for row in rows if row[0]=='r1'}
        self.assertTrue({8,9}.issubset(ids))
        self.assertTrue({1,3,5,6}.isdisjoint(ids))
        self.assertEqual(len(rows[0]),len(FEATURES)+3)
        self.insert([(10,9,'favorite',0),(98,1,'view',HOUR_US),(98,8,'view',2*HOUR_US)])
        self.export('history')
        second=self.root/'cf_second'
        build_features(self.data/'requests.parquet',0,second,data_dir=self.data,memory_limit='128MB')
        after=self.con.execute('SELECT * FROM read_parquet(?) ORDER BY request_id,item_id',[str(second/'part_*.parquet')]).fetchall()
        self.assertEqual(rows,after)

    def test_contact_cf_uses_only_contacts_available_before_cutoff(self):
        from avito_i2i.hybrid import prepare_personal
        from avito_i2i.wide_cf import prepare_wide_cf
        self.add_view_pairs()
        self.insert([(102,9,'first_text_message',HOUR_US),(103,9,'first_text_message',0)])
        self.export('history')
        with connect(self.work,'128MB',1) as con:
            prepare_baseline_context(con,self.data,self.data/'requests.parquet',0,k=100)
            prepare_personal(con,0,materialize_source=False)
            prepare_wide_cf(con,0,contact_only=True)
            items={i for i, in con.execute("SELECT item_id FROM wide_new WHERE request_id='r1'").fetchall()}
            self.assertEqual(items,{8})


if __name__ == "__main__":
    unittest.main()
