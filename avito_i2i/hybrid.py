"""Personal history, directed view-to-contact i2i and reciprocal rank fusion."""

import argparse
import csv
import math
import resource
from collections import Counter
from pathlib import Path
from time import perf_counter

from .baseline import prepare_baseline_context
from .common import (
    DAY_US, LOGGER, add_resource_arguments, configure_logging, connect,
    timed, write_json,
)
from .view_graph import VIEW_SOURCES, create_view_sources, prepare_view_graph

DEFAULT_WEIGHTS = {"personal": 1.0, "i2i": 0.35, "popular": 0.03}


def prepare_personal(con, cutoff_us, history_days=14, limit=100, materialize_source=True):
    """Rank eligible user-item history, then specialize to each anchor's group."""
    with timed("hybrid/personal history"):
        con.execute(f"""
            CREATE TEMP TABLE personal_items AS
            WITH interactions AS (
                SELECT h.user_id, h.item_id,
                       max(h.event_time_offset_us) AS last_time,
                       count(*) FILTER (WHERE h.event_type = 'view') AS views,
                       max(CASE WHEN h.event_type = 'favorite' THEN 1 ELSE 0 END) AS favorite
                FROM history_before_cutoff h SEMI JOIN request_users u USING (user_id)
                WHERE h.event_time_offset_us >= {int(cutoff_us - history_days * DAY_US)}
                    AND h.event_type IN ('view', 'favorite')
                GROUP BY h.user_id, h.item_id
            )
            SELECT h.user_id, h.item_id, c.microcat_id, c.region_id,
                   exp(-({int(cutoff_us)} - h.last_time) / {float(DAY_US)})
                       * (1 + 0.5 * ln(1 + h.views) + 2 * h.favorite) AS score,
                   row_number() OVER (
                       PARTITION BY h.user_id, c.microcat_id, c.region_id
                       ORDER BY score DESC, h.item_id
                   ) AS position
            FROM interactions h JOIN catalog c USING (item_id)
            SEMI JOIN request_groups g USING (microcat_id, region_id)
            ANTI JOIN blocked b ON h.user_id = b.user_id AND h.item_id = b.item_id
            QUALIFY position <= {int(limit + 1)}
        """)
        if materialize_source:
            create_personal_source(con, limit)
            con.execute("DROP TABLE personal_items")


def prepare_i2i(con, cutoff_us, history_days=14, limit=100, activity_cap=30, materialize_source=True):
    """Learn a bounded directed graph from strictly historical view/contact pairs.

One exposure per user/item/six-hour bucket; at most activity_cap items per
user/group/bucket. A contact must follow the retained exposure within 24h.
Each user contributes at most once to an anchor/candidate pair.
"""
    with timed("hybrid/historical contacts"):
        con.execute(f"""
            CREATE TEMP TABLE graph_contacts AS
            SELECT user_id, item_id, microcat_id, region_id,
                   min(event_time_offset_us) AS contact_time
            FROM history_before_cutoff
            WHERE event_type = 'first_text_message'
                AND event_time_offset_us >= {int(cutoff_us - history_days * DAY_US)}
            GROUP BY user_id, item_id, microcat_id, region_id
        """)
        con.execute("""
            CREATE TEMP TABLE contact_popularity AS
            SELECT item_id, count(*) AS users FROM graph_contacts GROUP BY item_id
        """)
    with timed("hybrid/anchor exposures with bounded user activity"):
        con.execute(f"""
            CREATE TEMP TABLE graph_exposures AS
            WITH exposures AS (
                SELECT h.user_id, h.item_id AS anchor_item_id,
                       h.microcat_id, h.region_id,
                       CAST(floor(h.event_time_offset_us / {float(DAY_US // 4)}) AS BIGINT) AS bucket,
                       max(h.event_time_offset_us) AS exposure_time
                FROM history_before_cutoff h
                SEMI JOIN (SELECT DISTINCT user_id FROM graph_contacts) u USING (user_id)
                WHERE h.event_type IN ('view', 'favorite')
                    AND h.event_time_offset_us >= {int(cutoff_us - history_days * DAY_US)}
                GROUP BY h.user_id, h.item_id, h.microcat_id, h.region_id, bucket
            )
            SELECT e.* FROM (
                SELECT *, row_number() OVER (
                    PARTITION BY user_id, microcat_id, region_id, bucket
                    ORDER BY exposure_time DESC, anchor_item_id
                ) AS activity_rank FROM exposures
                QUALIFY activity_rank <= {int(activity_cap)}
            ) e SEMI JOIN (SELECT DISTINCT anchor_item_id FROM requests) a USING (anchor_item_id)
        """)
    with timed("hybrid/directed view-to-contact pairs"):
        con.execute(f"""
            CREATE TEMP TABLE pair_scores AS
            WITH user_pairs AS (
                SELECT a.anchor_item_id, c.item_id, c.user_id,
                       max(c.contact_time) AS last_contact
                FROM graph_exposures a JOIN graph_contacts c
                    ON a.user_id = c.user_id AND a.microcat_id = c.microcat_id
                    AND a.region_id = c.region_id
                WHERE a.anchor_item_id <> c.item_id
                    AND c.contact_time >= a.exposure_time
                    AND c.contact_time < a.exposure_time + {DAY_US}
                GROUP BY a.anchor_item_id, c.item_id, c.user_id
            )
            SELECT anchor_item_id, item_id, count(*) AS support,
                   sum(exp(-({int(cutoff_us)} - last_contact) / {float(7 * DAY_US)})) AS decayed_support
            FROM user_pairs GROUP BY anchor_item_id, item_id
        """)
        con.execute("DROP TABLE graph_exposures")
        con.execute("DROP TABLE graph_contacts")
        # Candidate popularity correction and shrinkage reduce one-off/popular pairs.
        con.execute(f"""
            CREATE TEMP TABLE neighbors AS
            SELECT p.anchor_item_id, p.item_id, p.support,
                   p.decayed_support * p.support / (p.support + 2.0)
                       / sqrt(cp.users + 5.0) AS score,
                   row_number() OVER (
                       PARTITION BY p.anchor_item_id ORDER BY score DESC, p.item_id
                   ) AS position
            FROM pair_scores p JOIN contact_popularity cp USING (item_id)
            JOIN anchor_catalog a ON p.anchor_item_id = a.item_id
            JOIN catalog c ON c.item_id = p.item_id
                AND c.microcat_id = a.microcat_id AND c.region_id = a.region_id
            QUALIFY position <= {int(limit)}
        """)
        for table in ("contact_popularity", "pair_scores"):
            con.execute(f"DROP TABLE {table}")
        if materialize_source:
            create_i2i_source(con)
            con.execute("DROP TABLE neighbors")


def create_personal_source(con, limit=100):
    # Use the full window in QUALIFY: the input already has a 'position' column.
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE personal_source AS
        SELECT r.request_id, p.item_id, p.score,
               row_number() OVER (PARTITION BY r.request_id ORDER BY p.position) AS position
        FROM requests r JOIN personal_items p USING (user_id, microcat_id, region_id)
        WHERE p.item_id <> r.anchor_item_id
        QUALIFY row_number() OVER (PARTITION BY r.request_id ORDER BY p.position) <= {int(limit)}
    """)


def create_i2i_source(con):
    con.execute("""
        CREATE OR REPLACE TEMP TABLE i2i_source AS
        SELECT r.request_id, n.item_id, n.score,
               row_number() OVER (PARTITION BY r.request_id ORDER BY n.position) AS position
        FROM requests r JOIN neighbors n USING (anchor_item_id)
        ANTI JOIN blocked b ON b.user_id = r.user_id AND b.item_id = n.item_id
        WHERE n.item_id <> r.anchor_item_id
    """)


def create_request_sources(con, limit=100, include_views=False):
    with timed("hybrid/eligible popularity source"):
        con.execute(f"""
            CREATE OR REPLACE TEMP TABLE popular_source AS
            SELECT r.request_id, c.item_id, c.score,
                   row_number() OVER (PARTITION BY r.request_id ORDER BY c.position) AS position
            FROM requests r JOIN candidates c USING (microcat_id, region_id)
            ANTI JOIN blocked b ON b.user_id = r.user_id AND b.item_id = c.item_id
            WHERE c.item_id <> r.anchor_item_id
            QUALIFY row_number() OVER (PARTITION BY r.request_id ORDER BY c.position) <= {int(limit)}
        """)
    create_personal_source(con, limit)
    create_i2i_source(con)
    if include_views:
        create_view_sources(con, limit)


def prepare_source_features(con, cutoff_us, history_days=14, limit=100, include_views=False):
    # Keep compact global pools; expand them to requests only within a batch.
    for table in ("item_scores", "pool_sizes"):
        con.execute(f"DROP TABLE {table}")
    prepare_personal(con, cutoff_us, history_days, limit, materialize_source=False)
    prepare_i2i(con, cutoff_us, history_days, limit, materialize_source=False)
    if include_views:
        prepare_view_graph(con, cutoff_us, limit=limit)


def prepare_sources(con, cutoff_us, history_days=14, limit=100, include_views=False):
    prepare_source_features(con, cutoff_us, history_days, limit, include_views)
    create_request_sources(con, limit, include_views)
    tables = ["candidates", "personal_items", "neighbors"]
    if include_views:
        tables.extend(["coview_neighbors", "transition_neighbors"])
    for table in tables:
        con.execute(f"DROP TABLE {table}")


def fuse_sources(con, weights, k=100, rank_constant=10):
    if k < 1 or rank_constant < 0 or any(value < 0 for value in weights.values()):
        raise ValueError("Invalid fusion parameters")
    unknown = set(weights) - {"personal", "i2i", "popular", *VIEW_SOURCES}
    if unknown or not any(weights.values()):
        raise ValueError("Provide positive weights for known candidate sources")
    terms = [
        f"SELECT request_id, item_id, {float(weight)} / ({float(rank_constant)} + position) AS contribution "
        f"FROM {source}_source"
        for source, weight in weights.items() if weight > 0
    ]
    # Separate aggregation and windowing so disk spilling can bound each stage.
    con.execute("CREATE OR REPLACE TEMP TABLE fused_scores AS SELECT request_id, item_id, sum(contribution) AS score FROM ("
                + " UNION ALL ".join(terms) + ") GROUP BY request_id, item_id")
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE ranked AS
        SELECT request_id, item_id, score,
               row_number() OVER (PARTITION BY request_id ORDER BY score DESC, item_id) AS position
        FROM fused_scores QUALIFY position <= {int(k)}
    """)
    con.execute("DROP TABLE fused_scores")


def ranked_rows(con, k=10):
    cursor = con.execute(f"""
        SELECT r.request_id, p.item_id FROM requests r
        LEFT JOIN ranked p ON r.request_id = p.request_id AND p.position <= {int(k)}
        ORDER BY r.request_id, p.position
    """)
    current, items = None, []
    while rows := cursor.fetchmany(20_000):
        for request_id, item in rows:
            if request_id != current:
                if current is not None:
                    yield current, items
                current, items = request_id, []
            if item is not None:
                items.append(item)
    if current is not None:
        yield current, items


def fuse_with_pool(con, weights, retrieval_weights=None, k=100, protected_top_k=10):
    if retrieval_weights is None or k <= protected_top_k:
        fuse_sources(con, weights, k=k)
        return
    fuse_sources(con, weights, k=k)
    con.execute("CREATE TEMP TABLE primary_full AS SELECT * FROM ranked")
    con.execute(f"CREATE TEMP TABLE protected_candidates AS SELECT * FROM primary_full WHERE position <= {int(protected_top_k)}")
    fuse_sources(con, retrieval_weights, k=k)
    con.execute(f"""
        CREATE TEMP TABLE retrieval_full AS
        SELECT * FROM ranked
        UNION ALL
        SELECT p.request_id, p.item_id, p.score, p.position + {int(k)} AS position
        FROM primary_full p ANTI JOIN ranked r USING (request_id, item_id)
    """)
    con.execute(f"""
        CREATE TEMP TABLE pool_tail AS
        WITH sizes AS (
            SELECT request_id, count(*) AS prefix_size FROM protected_candidates GROUP BY request_id
        )
        SELECT r.request_id, r.item_id, r.score,
               row_number() OVER (PARTITION BY r.request_id ORDER BY r.position)
                   + coalesce(s.prefix_size, 0) AS pool_position
        FROM retrieval_full r ANTI JOIN protected_candidates p USING (request_id, item_id)
        LEFT JOIN sizes s USING (request_id)
        QUALIFY pool_position <= {int(k)}
    """)
    con.execute("""
        CREATE OR REPLACE TEMP TABLE ranked AS
        SELECT request_id, item_id, score, position FROM protected_candidates
        UNION ALL SELECT request_id, item_id, score, pool_position AS position FROM pool_tail
    """)
    con.execute("DROP TABLE protected_candidates")
    con.execute("DROP TABLE primary_full")
    con.execute("DROP TABLE retrieval_full")
    con.execute("DROP TABLE pool_tail")


def write_recommendations(rows, path, k=10, subset_ids=None, subset_output=None):
    """Atomically stream one or many batches into a single pair of CSV files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if (subset_ids is None) != (subset_output is None):
        raise ValueError("Provide both subset arguments")
    if subset_output is not None:
        subset_output.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    subset_part = subset_output.with_suffix(subset_output.suffix + ".part") if subset_output else None
    stats = Counter()
    subset_file = subset_part.open("w", encoding="utf-8", newline="") if subset_part else None
    try:
        with part.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["request_id", "item_ids"])
            subset_writer = csv.writer(subset_file) if subset_file else None
            if subset_writer:
                subset_writer.writerow(["request_id", "item_ids"])

            for request_id, items in rows:
                row = [request_id, " ".join(map(str, items))]
                writer.writerow(row)
                stats["requests"] += 1
                stats["empty_lists"] += not items
                stats["short_lists"] += len(items) < k
                if subset_ids is not None and request_id in subset_ids:
                    subset_writer.writerow(row)
                    stats["subset_requests"] += 1

        if subset_ids is not None and stats["subset_requests"] != len(subset_ids):
            raise ValueError("Subset request IDs are missing from primary requests")
    finally:
        if subset_file:
            subset_file.close()
    part.replace(path)
    if subset_part:
        subset_part.replace(subset_output)
    return dict(stats)


def write_ranked(con, path, k=10, subset_requests=None, subset_output=None):
    subset_ids = None
    if subset_requests is not None:
        subset_ids = {row[0] for row in con.execute("SELECT request_id FROM read_parquet(?)", [str(subset_requests)]).fetchall()}
    return write_recommendations(ranked_rows(con, k), path, k, subset_ids, subset_output)


def build_hybrid(data_dir, requests_path, output_path, cutoff_us, work_dir, *,
                 weights=None, memory_limit="1GB", threads=2, k=10,
                 history_days=14, subset_requests=None, subset_output=None, batch_size=10_000,
                 retrieval_weights=None, protected_top_k=10):
    if not 1 <= k <= 100 or batch_size < 1 or protected_top_k < 1:
        raise ValueError("Require 1 <= k <= 100, positive batch_size and protected_top_k")
    start = perf_counter()
    weights = DEFAULT_WEIGHTS if weights is None else weights
    active_weights = [weights]
    if retrieval_weights is not None and k > protected_top_k:
        active_weights.append(retrieval_weights)
    include_views = any(config.get(source, 0) > 0 for config in active_weights for source in VIEW_SOURCES)
    with connect(work_dir, memory_limit, threads) as con:
        prepare_baseline_context(con, data_dir, requests_path, cutoff_us, k=max(100, k))
        prepare_source_features(con, cutoff_us, history_days=history_days, limit=100, include_views=include_views)
        subset_ids = None
        if subset_requests is not None:
            subset_ids = {row[0] for row in con.execute("SELECT request_id FROM read_parquet(?)", [str(subset_requests)]).fetchall()}
        con.execute("ALTER TABLE requests RENAME TO all_requests")
        request_count = con.execute("SELECT count(*) FROM all_requests").fetchone()[0]
        batches = max(1, math.ceil(request_count / batch_size))

        def all_rows():
            for batch in range(batches):
                with timed(f"hybrid/batch {batch + 1}/{batches}"):
                    # Hash partitions are disjoint and stable without a global sort.
                    con.execute(f"CREATE OR REPLACE TEMP VIEW requests AS SELECT * FROM all_requests WHERE hash(request_id) % {batches} = {batch}")
                    create_request_sources(con, include_views=include_views)
                    fuse_with_pool(con, weights, retrieval_weights, k=k, protected_top_k=protected_top_k)
                    yield from ranked_rows(con, k)
                    tables = ["popular_source", "personal_source", "i2i_source", "ranked"]
                    if include_views:
                        tables.extend([f"{source}_source" for source in VIEW_SOURCES])
                    for table in tables:
                        con.execute(f"DROP TABLE {table}")

        stats = write_recommendations(all_rows(), output_path, k, subset_ids, subset_output)
    stats.update(model="personal_contacts_and_views" if include_views else "personal_and_directed_i2i", weights=weights, cutoff_us=cutoff_us,
                 history_days=history_days, rank_constant=10,
                 view_history_days=7 if include_views else None,
                 retrieval_weights=retrieval_weights, protected_top_k=protected_top_k,
                 batches=batches, target_batch_size=batch_size,
                 elapsed_seconds=round(perf_counter() - start, 3),
                 process_peak_rss_mib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1))
    write_json(output_path.with_suffix(".summary.json"), stats)
    LOGGER.info("Hybrid complete: %s", stats)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_resource_arguments(parser)
    parser.add_argument("--cutoff-us", type=int, required=True)
    parser.add_argument("--extra", action="store_true")
    parser.add_argument("--candidates", action="store_true", help="Write up to 100 candidates instead of the submission's 10 items")
    parser.add_argument("--batch-size", type=int, default=10_000)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--weights-file", type=Path, help="JSON with selected weights from an earlier validation cutoff")
    args = parser.parse_args()
    configure_logging()
    weights = None
    retrieval_weights = None
    protected_top_k = 10
    if args.weights_file:
        import json
        configuration = json.loads(args.weights_file.read_text())
        if configuration["tuning_cutoff_us"] >= args.cutoff_us:
            raise ValueError("Weights must be tuned on a strictly earlier cutoff")
        if configuration.get("rank_constant", 10) != 10:
            raise ValueError("This model uses rank_constant=10")
        weights = configuration["weights"]
        retrieval_weights = configuration.get("retrieval_weights")
        protected_top_k = configuration.get("protected_top_k", 10)
    output_stem = "candidates" if args.candidates else "answer"
    build_hybrid(
        args.data_dir, args.data_dir / ("requests_extra.parquet" if args.extra else "requests.parquet"),
        args.output_dir / (f"{output_stem}_extra.csv" if args.extra else f"{output_stem}.csv"),
        args.cutoff_us, args.work_dir, weights=weights, memory_limit=args.memory_limit, threads=args.threads,
        batch_size=args.batch_size,
        retrieval_weights=retrieval_weights, protected_top_k=protected_top_k,
        k=100 if args.candidates else 10,
        subset_requests=args.data_dir / "requests.parquet" if args.extra else None,
        subset_output=args.output_dir / f"{output_stem}.csv" if args.extra else None,
    )


if __name__ == "__main__":
    main()
