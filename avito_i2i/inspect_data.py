"""Inspect Parquet metadata and scan a few columns without loading a DataFrame."""

import argparse
from pathlib import Path

from .common import (
    DAY_US, LOGGER, add_resource_arguments, configure_logging, connect,
    query_records, sql_path, timed, write_json,
)

FILES = ("catalog", "history", "requests", "requests_extra")


def inspect(data_dir: Path, work_dir: Path, memory_limit: str, threads: int, metadata_only=False):
    report = {"files": {}}
    with connect(work_dir, memory_limit, threads) as con:
        for name in FILES:
            path = data_dir / f"{name}.parquet"
            if not path.is_file():
                raise FileNotFoundError(path)
            with timed(f"metadata/{name}"):
                meta = query_records(con, "SELECT num_rows, num_row_groups FROM parquet_file_metadata(?)", [str(path)])[0]
                report["files"][name] = {
                    "size_bytes": path.stat().st_size,
                    **meta,
                    "schema": query_records(con, f"DESCRIBE SELECT * FROM read_parquet({sql_path(path)})"),
                    "sample": query_records(con, f"SELECT * FROM read_parquet({sql_path(path)}) LIMIT 3"),
                }
            con.execute(f"CREATE VIEW {name} AS SELECT * FROM read_parquet({sql_path(path)})")
        if metadata_only:
            write_json(work_dir / "data_metadata.json", report)
            return report

        with timed("history/event types and time range (full column scan)"):
            report["history_events"] = query_records(con, """
                SELECT event_type, count(*) AS events,
                       min(event_time_offset_us) AS min_time_us,
                       max(event_time_offset_us) AS max_time_us,
                       count(*) FILTER (WHERE event_time_offset_us IS NULL) AS null_time,
                       count(*) FILTER (WHERE user_id IS NULL OR item_id IS NULL) AS null_ids
                FROM history GROUP BY event_type ORDER BY event_type
            """)
        for name in ("requests", "requests_extra"):
            with timed(f"requests/{name}"):
                report[name] = query_records(con, f"""
                    SELECT count(*) AS requests, count(DISTINCT request_id) AS unique_request_ids,
                           count(DISTINCT user_id) AS users,
                           count(DISTINCT anchor_item_id) AS anchors,
                           min(anchor_view_offset_us) AS min_anchor_time_us,
                           max(anchor_view_offset_us) AS max_anchor_time_us,
                           count(*) FILTER (WHERE request_id IS NULL OR user_id IS NULL
                               OR anchor_item_id IS NULL OR anchor_view_offset_us IS NULL) AS null_rows
                    FROM {name}
                """)[0]
        with timed("catalog/anchor metadata lookup"):
            # The build side contains only requested item IDs, not the full catalog.
            con.execute("""
                CREATE TEMP TABLE anchor_catalog AS
                SELECT c.* FROM catalog c
                SEMI JOIN (SELECT DISTINCT anchor_item_id FROM requests_extra
                           UNION SELECT DISTINCT anchor_item_id FROM requests) r
                    ON c.item_id = r.anchor_item_id
            """)
            report["anchor_catalog_duplicate_rows"] = con.execute(
                "SELECT count(*) - count(DISTINCT item_id) FROM anchor_catalog"
            ).fetchone()[0]
            for name in ("requests", "requests_extra"):
                report[name]["anchors_missing_in_catalog"] = con.execute(f"""
                    SELECT count(*) FROM {name} r ANTI JOIN anchor_catalog c
                    ON r.anchor_item_id = c.item_id
                """).fetchone()[0]
            report["requests_missing_from_extra"] = con.execute("""
                SELECT count(*) FROM requests r ANTI JOIN requests_extra e USING (request_id)
            """).fetchone()[0]
        with timed("catalog/group sizes"):
            report["catalog_groups"] = query_records(con, """
                WITH sizes AS (
                    SELECT microcat_id, region_id, count(*) AS items
                    FROM catalog GROUP BY microcat_id, region_id
                )
                SELECT count(*) AS groups, min(items) AS min_items,
                       approx_quantile(items, 0.5) AS median_items, max(items) AS max_items,
                       count(*) FILTER (WHERE items < 11) AS groups_with_fewer_than_11
                FROM sizes
            """)[0]
            report["catalog_null_rows"] = con.execute("""
                SELECT count(*) FROM catalog WHERE item_id IS NULL OR microcat_id IS NULL
                    OR region_id IS NULL OR location_id IS NULL
            """).fetchone()[0]
            report["catalog_nulls_by_column"] = query_records(con, """
                SELECT count(*) FILTER (WHERE item_id IS NULL) AS item_id,
                       count(*) FILTER (WHERE microcat_id IS NULL) AS microcat_id,
                       count(*) FILTER (WHERE region_id IS NULL) AS region_id,
                       count(*) FILTER (WHERE location_id IS NULL) AS location_id
                FROM catalog
            """)[0]
        with timed("history/events per relative day"):
            report["history_days"] = query_records(con, f"""
                SELECT CAST(floor(event_time_offset_us / {DAY_US}) AS BIGINT) AS relative_day,
                       event_type, count(*) AS events
                FROM history GROUP BY relative_day, event_type ORDER BY relative_day, event_type
            """)
    write_json(work_dir / "data_profile.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_resource_arguments(parser)
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    configure_logging()
    report = inspect(args.data_dir, args.work_dir, args.memory_limit, args.threads, args.metadata_only)
    for name, info in report["files"].items():
        LOGGER.info("%s: %s rows, %.1f MiB", name, f"{info['num_rows']:,}", info["size_bytes"] / 2**20)
    LOGGER.info("Report saved to %s", args.work_dir)


if __name__ == "__main__":
    main()
