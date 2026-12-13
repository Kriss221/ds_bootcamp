"""Validate file shape, request coverage and catalog/history constraints."""

import argparse
from pathlib import Path

from .common import add_resource_arguments, configure_logging, connect, LOGGER, sql_path, timed, write_json
from .metrics import read_predictions


def check_answer(data_dir: Path, requests_path: Path, answer_path: Path, cutoff_us: int,
                 work_dir: Path, memory_limit="1GB", threads=2, max_k=10):
    count = empty = short = 0
    with timed("check/CSV format"):
        for _, items in read_predictions(answer_path, max_k=max_k):
            count += 1
            empty += not items
            short += len(items) < max_k
    report = {"requests": count, "empty_lists": empty, "short_lists": short}
    with connect(work_dir, memory_limit, threads) as con:
        con.execute(f"CREATE VIEW requests AS SELECT * FROM read_parquet({sql_path(requests_path)})")
        con.execute(f"""
            CREATE TEMP TABLE prediction_rows AS SELECT * FROM read_csv(
                {sql_path(answer_path)}, header=true, delim=',',
                columns={{'request_id': 'VARCHAR', 'item_ids': 'VARCHAR'}})
        """)
        report["missing_requests"] = con.execute("""
            SELECT count(*) FROM requests ANTI JOIN prediction_rows USING (request_id)
        """).fetchone()[0]
        report["unexpected_requests"] = con.execute("""
            SELECT count(*) FROM prediction_rows ANTI JOIN requests USING (request_id)
        """).fetchone()[0]
        with timed("check/catalog eligibility"):
            con.execute("""
                CREATE TEMP TABLE flat AS
                SELECT request_id,
                       CAST(unnest(regexp_split_to_array(trim(item_ids), '\\s+')) AS BIGINT) AS item_id
                FROM prediction_rows WHERE item_ids IS NOT NULL AND trim(item_ids) <> ''
            """)
            con.execute(f"""
                CREATE TEMP TABLE relevant_catalog AS
                SELECT c.item_id, c.microcat_id, c.region_id
                FROM read_parquet({sql_path(data_dir / 'catalog.parquet')}) c
                SEMI JOIN (
                    SELECT DISTINCT item_id FROM flat
                    UNION SELECT DISTINCT anchor_item_id FROM requests
                ) ids ON c.item_id = ids.item_id
            """)
            report["invalid_catalog_or_anchor_items"] = con.execute("""
                SELECT count(*) FROM flat f JOIN requests r USING (request_id)
                LEFT JOIN relevant_catalog c ON c.item_id = f.item_id
                LEFT JOIN relevant_catalog a ON a.item_id = r.anchor_item_id
                WHERE c.item_id IS NULL OR a.item_id IS NULL
                    OR a.microcat_id IS NULL OR a.region_id IS NULL
                    OR c.microcat_id IS DISTINCT FROM a.microcat_id
                    OR c.region_id IS DISTINCT FROM a.region_id
                    OR f.item_id = r.anchor_item_id
            """).fetchone()[0]
        with timed("check/previous messages"):
            report["previously_contacted_items"] = con.execute(f"""
                SELECT count(*) FROM flat f JOIN requests r USING (request_id)
                WHERE EXISTS (
                    SELECT 1 FROM read_parquet({sql_path(data_dir / 'history.parquet')}) h
                    WHERE h.event_type = 'first_text_message'
                        AND h.event_time_offset_us < {int(cutoff_us)}
                        AND h.user_id = r.user_id AND h.item_id = f.item_id
                )
            """).fetchone()[0]
    write_json(answer_path.with_suffix(".checks.json"), report)
    if any(report[key] for key in (
        "missing_requests", "unexpected_requests", "invalid_catalog_or_anchor_items", "previously_contacted_items"
    )):
        raise ValueError(f"Answer failed validation: {report}")
    is_main_submission = max_k == 10 and requests_path.resolve() == (data_dir / "requests.parquet").resolve()
    if is_main_submission and answer_path.stat().st_size > 5_000_000:
        raise ValueError("answer.csv exceeds the 5 MB submission limit")
    LOGGER.info("Answer checks passed: %s", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_resource_arguments(parser)
    parser.add_argument("--requests-file", type=Path)
    parser.add_argument("--answer", type=Path, default=Path("outputs/answer.csv"))
    parser.add_argument("--cutoff-us", type=int, required=True)
    parser.add_argument("--max-k", type=int, choices=(10, 100), default=10,
                        help="10 for submission files, 100 for auxiliary candidate files")
    args = parser.parse_args()
    configure_logging()
    check_answer(args.data_dir, args.requests_file or args.data_dir / "requests.parquet", args.answer, args.cutoff_us,
                 args.work_dir, args.memory_limit, args.threads, max_k=args.max_k)


if __name__ == "__main__":
    main()
