"""Popularity baseline with bounded candidate pools and history exclusions.

This is the reference model, not the final behavioral i2i model. It uses
the anchor's category and region but does not yet learn item-item similarity.
"""

import argparse
import csv
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter
import resource

from .common import (
    DAY_US, LOGGER, add_resource_arguments, configure_logging, connect,
    sql_path, timed, write_json,
)


def prepare_baseline_context(con, data_dir, requests_path, cutoff_us, recent_days=7, k=10):
    """Prepare cutoff-safe views, exclusions and popularity pools for any model."""
    con.execute(f"CREATE VIEW catalog AS SELECT * FROM read_parquet({sql_path(data_dir / 'catalog.parquet')})")
    # An explicit, exclusive cutoff protects every downstream history query.
    con.execute(f"""
        CREATE VIEW history_before_cutoff AS
        SELECT * FROM read_parquet({sql_path(data_dir / 'history.parquet')})
        WHERE event_time_offset_us < {int(cutoff_us)}
    """)
    con.execute(f"CREATE VIEW raw_requests AS SELECT * FROM read_parquet({sql_path(requests_path)})")
    bad_requests = con.execute(f"""
        SELECT count(*) - count(DISTINCT request_id)
            + count(*) FILTER (WHERE request_id IS NULL OR user_id IS NULL
                OR anchor_item_id IS NULL OR anchor_view_offset_us IS NULL
                OR anchor_view_offset_us >= {int(cutoff_us)})
        FROM raw_requests
    """).fetchone()[0]
    if bad_requests:
        raise ValueError("Requests contain nulls, duplicate request IDs or anchors at/after cutoff")

    with timed("baseline/anchor metadata"):
        con.execute("""
            CREATE TEMP TABLE anchor_catalog AS
            SELECT c.item_id, c.microcat_id, c.region_id FROM catalog c
            SEMI JOIN (SELECT DISTINCT anchor_item_id FROM raw_requests) r
                ON c.item_id = r.anchor_item_id
        """)
        if con.execute("SELECT count(*) - count(DISTINCT item_id) FROM anchor_catalog").fetchone()[0]:
            raise ValueError("Duplicate anchor item IDs in catalog")
        con.execute("""
            CREATE TEMP TABLE requests AS
            SELECT r.*, c.microcat_id, c.region_id FROM raw_requests r
            LEFT JOIN anchor_catalog c ON r.anchor_item_id = c.item_id
        """)
        con.execute("CREATE TEMP TABLE request_users AS SELECT DISTINCT user_id FROM requests")
        con.execute("""
            CREATE TEMP TABLE request_groups AS
            SELECT DISTINCT microcat_id, region_id FROM requests
            WHERE microcat_id IS NOT NULL AND region_id IS NOT NULL
        """)

    with timed("baseline/previously contacted items (all available history)"):
        con.execute("""
            CREATE TEMP TABLE blocked AS
            SELECT DISTINCT h.user_id, h.item_id FROM history_before_cutoff h
            SEMI JOIN request_users u USING (user_id)
            WHERE h.event_type = 'first_text_message'
        """)
        # Increase each group's pool enough to fill k slots after exclusions.
        # A user can remove at most B contacted items and one anchor from it.
        con.execute(f"""
            CREATE TEMP TABLE pool_sizes AS
            WITH user_counts AS (
                SELECT b.user_id, c.microcat_id, c.region_id, count(*) AS blocked_count
                FROM catalog c JOIN blocked b USING (item_id)
                GROUP BY b.user_id, c.microcat_id, c.region_id
            ), maxima AS (
                SELECT microcat_id, region_id, max(blocked_count) AS max_blocked
                FROM user_counts GROUP BY microcat_id, region_id
            )
            SELECT g.*, greatest(100, {int(k)} + 1 + coalesce(m.max_blocked, 0)) AS pool_size
            FROM request_groups g LEFT JOIN maxima m USING (microcat_id, region_id)
        """)

    with timed("baseline/recent item scores"):
        con.execute(f"""
            CREATE TEMP TABLE item_scores AS
            SELECT item_id,
                   sum(CASE event_type WHEN 'view' THEN 1 WHEN 'favorite' THEN 3
                       WHEN 'first_text_message' THEN 5 ELSE 0 END) AS score
            FROM history_before_cutoff
            WHERE event_time_offset_us >= {int(cutoff_us - recent_days * DAY_US)}
            GROUP BY item_id
        """)

    with timed("baseline/top items within category and region"):
        # Rank catalog entries, so even items without events can fill sparse groups.
        # Do not materialize requests x all catalog items.
        con.execute("""
            CREATE TEMP TABLE candidates AS
            SELECT c.item_id, c.microcat_id, c.region_id, coalesce(s.score, 0) AS score,
                   row_number() OVER (
                       PARTITION BY c.microcat_id, c.region_id
                       ORDER BY coalesce(s.score, 0) DESC, c.item_id
                   ) AS position
            FROM catalog c JOIN pool_sizes p USING (microcat_id, region_id)
            LEFT JOIN item_scores s USING (item_id)
            WHERE c.item_id IS NOT NULL
            QUALIFY position <= p.pool_size
        """)
        # Duplicate IDs would invalidate both pooling and final recommendations.
        if con.execute("SELECT count(*) - count(DISTINCT item_id) FROM candidates").fetchone()[0]:
            raise ValueError("Duplicate candidate IDs in catalog")


def build_baseline(
    data_dir: Path,
    requests_path: Path,
    output_path: Path,
    cutoff_us: int,
    work_dir: Path,
    *,
    memory_limit="1GB",
    threads=2,
    recent_days=7,
    k=10,
    subset_requests: Path | None = None,
    subset_output: Path | None = None,
):
    if k < 1 or recent_days < 1:
        raise ValueError("k and recent_days must be positive")
    if (subset_requests is None) != (subset_output is None):
        raise ValueError("Provide both subset_requests and subset_output")
    start = perf_counter()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "model": "weighted_recent_popularity",
        "cutoff_us": cutoff_us,
        "feature_window_start_us": cutoff_us - recent_days * DAY_US,
        "k": k,
        "weights": {"view": 1, "favorite": 3, "first_text_message": 5},
        "activity_assumption": "Membership in supplied catalog; no historical activity snapshots provided",
        "requests": 0,
        "empty_lists": 0,
        "short_lists": 0,
        "missing_anchor_metadata": 0,
    }
    with connect(work_dir, memory_limit, threads) as con:
        prepare_baseline_context(con, data_dir, requests_path, cutoff_us, recent_days, k)

        pools = defaultdict(list)
        cursor = con.execute("SELECT microcat_id, region_id, item_id FROM candidates ORDER BY microcat_id, region_id, position")
        while rows := cursor.fetchmany(10_000):
            for microcat, region, item in rows:
                pools[(microcat, region)].append(item)
        blocked = defaultdict(set)
        cursor = con.execute("SELECT user_id, item_id FROM blocked")
        while rows := cursor.fetchmany(10_000):
            for user, item in rows:
                blocked[user].add(item)
        summary["candidate_pool_items"] = sum(map(len, pools.values()))
        summary["blocked_user_item_pairs"] = sum(map(len, blocked.values()))

        subset_ids = None
        if subset_requests is not None:
            subset_ids = {row[0] for row in con.execute(
                "SELECT request_id FROM read_parquet(?)", [str(subset_requests)]
            ).fetchall()}
            subset_output.parent.mkdir(parents=True, exist_ok=True)
        subset_written = 0
        with timed("baseline/write recommendations"), ExitStack() as stack:
            temporary_output = output_path.with_suffix(output_path.suffix + ".part")
            writer = csv.writer(stack.enter_context(temporary_output.open("w", encoding="utf-8", newline="")))
            writer.writerow(["request_id", "item_ids"])
            subset_writer = None
            if subset_output is not None:
                temporary_subset = subset_output.with_suffix(subset_output.suffix + ".part")
                subset_writer = csv.writer(stack.enter_context(temporary_subset.open("w", encoding="utf-8", newline="")))
                subset_writer.writerow(["request_id", "item_ids"])
            cursor = con.execute("SELECT request_id, user_id, anchor_item_id, microcat_id, region_id FROM requests")
            while rows := cursor.fetchmany(5_000):
                for request_id, user, anchor, microcat, region in rows:
                    excluded = blocked.get(user, ())
                    selected = []
                    for item in pools.get((microcat, region), ()):
                        if item != anchor and item not in excluded:
                            selected.append(item)
                            if len(selected) == k:
                                break
                    row = [request_id, " ".join(map(str, selected))]
                    writer.writerow(row)
                    if subset_ids is not None and request_id in subset_ids:
                        subset_writer.writerow(row)
                        subset_written += 1
                    summary["requests"] += 1
                    summary["empty_lists"] += not selected
                    summary["short_lists"] += len(selected) < k
                    summary["missing_anchor_metadata"] += microcat is None or region is None
        if subset_ids is not None and subset_written != len(subset_ids):
            raise ValueError("Some subset requests are absent from primary requests")
        temporary_output.replace(output_path)
        if subset_output is not None:
            temporary_subset.replace(subset_output)
            summary["subset_requests"] = subset_written
    summary["elapsed_seconds"] = round(perf_counter() - start, 3)
    summary["process_peak_rss_mib"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    write_json(output_path.with_suffix(".summary.json"), summary)
    LOGGER.info("Baseline complete: %s", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_resource_arguments(parser)
    parser.add_argument("--cutoff-us", type=int, required=True, help="Exclusive history cutoff; use 0 for supplied test requests")
    parser.add_argument("--recent-days", type=int, default=7)
    parser.add_argument("--extra", action="store_true", help="Generate both answer_extra.csv and its answer.csv subset in one run")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    configure_logging()
    build_baseline(
        args.data_dir,
        args.data_dir / ("requests_extra.parquet" if args.extra else "requests.parquet"),
        args.output_dir / ("answer_extra.csv" if args.extra else "answer.csv"),
        args.cutoff_us, args.work_dir, memory_limit=args.memory_limit, threads=args.threads,
        recent_days=args.recent_days,
        subset_requests=args.data_dir / "requests.parquet" if args.extra else None,
        subset_output=args.output_dir / "answer.csv" if args.extra else None,
    )


if __name__ == "__main__":
    main()
