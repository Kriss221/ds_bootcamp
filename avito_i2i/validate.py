"""Build a chronological holdout and evaluate a popularity candidate generator.

The holdout catalog is the provided final snapshot: historical activity is
unknown. Scores are therefore a local proxy, not an exact reproduction of test.
"""

import argparse
from collections import defaultdict
from pathlib import Path

from .baseline import build_baseline
from .common import (
    DAY_US, LOGGER, add_resource_arguments, configure_logging, connect,
    sql_path, timed, write_json,
)
from .check_answer import check_answer
from .metrics import binary_metrics, read_predictions


def prepare_holdout(data_dir: Path, work_dir: Path, cutoff_us: int, max_requests: int,
                    memory_limit="1GB", threads=2):
    if max_requests < 1:
        raise ValueError("max_requests must be positive")
    if cutoff_us + DAY_US > 0:
        raise ValueError("The complete 24-hour target window must end by time 0")
    work_dir.mkdir(parents=True, exist_ok=True)
    with connect(work_dir, memory_limit, threads) as con:
        con.execute(f"CREATE VIEW catalog AS SELECT * FROM read_parquet({sql_path(data_dir / 'catalog.parquet')})")
        con.execute(f"CREATE VIEW raw_history AS SELECT * FROM read_parquet({sql_path(data_dir / 'history.parquet')})")
        min_time = con.execute("SELECT min(event_time_offset_us) FROM raw_history").fetchone()[0]
        if min_time is None or cutoff_us - DAY_US // 4 < min_time:
            raise ValueError("Not enough history for the six-hour anchor window")
        with timed("holdout/sample queries from preceding six hours"):
            con.execute(f"""
                CREATE TEMP TABLE requests AS
                WITH anchors AS (
                    SELECT user_id, item_id AS anchor_item_id,
                           max(event_time_offset_us) AS anchor_view_offset_us
                    FROM raw_history
                    WHERE event_type = 'view'
                        AND event_time_offset_us >= {int(cutoff_us - DAY_US // 4)}
                        AND event_time_offset_us < {int(cutoff_us)}
                    GROUP BY user_id, item_id
                )
                SELECT 'v_' || a.user_id::VARCHAR || '_' || a.anchor_item_id::VARCHAR AS request_id,
                       a.user_id, a.anchor_item_id, a.anchor_view_offset_us,
                       c.microcat_id, c.region_id
                FROM anchors a JOIN catalog c ON a.anchor_item_id = c.item_id
                WHERE c.microcat_id IS NOT NULL AND c.region_id IS NOT NULL
                ORDER BY hash(a.user_id, a.anchor_item_id), a.user_id, a.anchor_item_id
                LIMIT {int(max_requests)}
            """)
            con.execute(f"""
                COPY (SELECT request_id, user_id, anchor_item_id, anchor_view_offset_us FROM requests)
                TO {sql_path(work_dir / 'requests.parquet')} (FORMAT PARQUET)
            """)
        with timed("holdout/eligible first messages in next 24 hours"):
            con.execute(f"""
                CREATE TEMP TABLE future_contacts AS
                SELECT DISTINCT h.user_id, h.item_id
                FROM raw_history h
                SEMI JOIN (SELECT DISTINCT user_id FROM requests) u USING (user_id)
                WHERE h.event_type = 'first_text_message'
                    AND h.event_time_offset_us >= {int(cutoff_us)}
                    AND h.event_time_offset_us < {int(cutoff_us + DAY_US)}
            """)
            con.execute("""
                CREATE TEMP TABLE target_catalog AS
                SELECT c.item_id, c.microcat_id, c.region_id FROM catalog c
                SEMI JOIN (SELECT DISTINCT item_id FROM future_contacts) f USING (item_id)
            """)
            con.execute(f"""
                COPY (
                    SELECT DISTINCT r.request_id, f.item_id
                    FROM requests r JOIN future_contacts f USING (user_id)
                    JOIN target_catalog c ON c.item_id = f.item_id
                        AND c.microcat_id = r.microcat_id AND c.region_id = r.region_id
                    WHERE f.item_id <> r.anchor_item_id AND NOT EXISTS (
                        SELECT 1 FROM raw_history past
                        WHERE past.event_type = 'first_text_message'
                            AND past.event_time_offset_us < {int(cutoff_us)}
                            AND past.user_id = f.user_id AND past.item_id = f.item_id
                    )
                ) TO {sql_path(work_dir / 'targets.parquet')} (FORMAT PARQUET)
            """)
    write_json(work_dir / "split.json", {
        "cutoff_us": cutoff_us, "anchor_window_hours": 6, "target_window_hours": 24,
        "max_requests": max_requests,
        "sampling": "All eligible user-anchor pairs, deterministic hash sample; no selection by future outcome",
        "limitations": ["Final catalog snapshot proxies historical activity",
                       "Exact hidden request sampling and zero-target averaging policy are unknown"],
    })


def evaluate(predictions_path: Path, requests_path: Path, targets_path: Path,
             work_dir: Path, memory_limit="1GB", threads=2):
    truth = defaultdict(set)
    with connect(work_dir, memory_limit, threads) as con:
        for request_id, item in con.execute("SELECT request_id, item_id FROM read_parquet(?)", [str(targets_path)]).fetchall():
            truth[request_id].add(item)
        expected = {row[0] for row in con.execute("SELECT request_id FROM read_parquet(?)", [str(requests_path)]).fetchall()}
    sums = {"ndcg@10": 0.0, "recall@100": 0.0}
    seen = set()
    positive = 0
    for request_id, items in read_predictions(predictions_path):
        if request_id not in expected:
            raise ValueError(f"Unexpected validation request {request_id}")
        seen.add(request_id)
        relevant = truth.get(request_id, set())
        positive += bool(relevant)
        for metric, value in binary_metrics(items, relevant).items():
            sums[metric] += value
    if seen != expected:
        raise ValueError("Missing validation requests")
    if not seen:
        raise ValueError("Empty validation set")
    report = {
        "requests": len(seen), "requests_with_targets": positive,
        "target_query_fraction": positive / len(seen),
        "all_requests_zero_target_score_0": {key: value / len(seen) for key, value in sums.items()},
        "requests_with_targets_only": {key: value / positive if positive else None for key, value in sums.items()},
    }
    write_json(work_dir / "metrics.json", report)
    LOGGER.info("Local metrics: %s", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_resource_arguments(parser)
    parser.add_argument("--cutoff-us", type=int, default=-DAY_US)
    parser.add_argument("--max-requests", type=int, default=10_000)
    parser.add_argument("--recent-days", type=int, default=7)
    args = parser.parse_args()
    configure_logging()
    split_dir = args.work_dir / f"validation_{args.cutoff_us}"
    prepare_holdout(args.data_dir, split_dir, args.cutoff_us, args.max_requests, args.memory_limit, args.threads)
    predictions = split_dir / "candidates.csv"
    build_baseline(args.data_dir, split_dir / "requests.parquet", predictions, args.cutoff_us, split_dir,
                   memory_limit=args.memory_limit, threads=args.threads, recent_days=args.recent_days, k=100)
    check_answer(args.data_dir, split_dir / "requests.parquet", predictions, args.cutoff_us, split_dir,
                 args.memory_limit, args.threads, max_k=100)
    evaluate(predictions, split_dir / "requests.parquet", split_dir / "targets.parquet", split_dir,
             args.memory_limit, args.threads)


if __name__ == "__main__":
    main()
