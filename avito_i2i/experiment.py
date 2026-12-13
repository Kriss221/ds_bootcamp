"""Compare sources, tune on an earlier cutoff, then freeze weights for evaluation."""

import argparse
import json
from pathlib import Path
from time import perf_counter
import resource

from .baseline import prepare_baseline_context
from .common import (
    DAY_US, LOGGER, add_resource_arguments, configure_logging, connect,
    query_records, sql_path, timed, write_json,
)
from .hybrid import fuse_sources, prepare_sources, write_ranked
from .validate import evaluate, prepare_holdout
from .check_answer import check_answer

VARIANTS = {
    "popular": {"personal": 0, "i2i": 0, "popular": 1},
    "personal": {"personal": 1, "i2i": 0, "popular": 0},
    "i2i": {"personal": 0, "i2i": 1, "popular": 0},
    "personal_popular": {"personal": 1, "i2i": 0, "popular": 0.03},
    "hybrid": {"personal": 1, "i2i": 0.35, "popular": 0.03},
    "hybrid_balanced": {"personal": 1, "i2i": 0.7, "popular": 0.03},
    "hybrid_equal": {"personal": 1, "i2i": 1, "popular": 0.03},
}
PRODUCTION_VARIANTS = ("personal_popular", "hybrid", "hybrid_balanced", "hybrid_equal")


def source_diagnostics(con, targets_path, source_names=("personal", "i2i", "popular")):
    con.execute(f"CREATE VIEW targets AS SELECT * FROM read_parquet({sql_path(targets_path)})")
    positives = con.execute("SELECT count(DISTINCT request_id) FROM targets").fetchone()[0]
    counts = {}
    for source in source_names:
        counts[source] = query_records(con, f"""
            SELECT count(*) AS candidates, count(DISTINCT request_id) AS requests_covered
            FROM {source}_source
        """)[0]
    union = " UNION ".join(f"SELECT request_id, item_id FROM {name}_source" for name in counts)
    # Oracle coverage of the entire <=300-item union, before limiting to top 100.
    union_recall = con.execute(f"""
        WITH all_candidates AS ({union}), target_sizes AS (
            SELECT request_id, count(*) AS relevant FROM targets GROUP BY request_id
        ), hits AS (
            SELECT t.request_id, count(*) AS hits FROM targets t
            SEMI JOIN all_candidates c USING (request_id, item_id) GROUP BY t.request_id
        )
        SELECT coalesce(sum(coalesce(h.hits, 0) / s.relevant), 0)
        FROM target_sizes s LEFT JOIN hits h USING (request_id)
    """).fetchone()[0]
    return {"sources": counts, f"union_recall_up_to_{100 * len(source_names)}_positive_queries": union_recall / positives if positives else None}


def run_experiment(data_dir, work_dir, cutoff_us, max_requests=10_000,
                   memory_limit="1GB", threads=2, weights_file=None):
    start = perf_counter()
    split_dir = work_dir / f"validation_{cutoff_us}"
    split_config = split_dir / "split.json"
    if split_config.exists():
        existing = json.loads(split_config.read_text())
        if existing["cutoff_us"] != cutoff_us or existing["max_requests"] != max_requests:
            raise ValueError("Existing split has different parameters; choose a different --work-dir")
        if not all((split_dir / name).is_file() for name in ("requests.parquet", "targets.parquet")):
            raise ValueError("Existing split is incomplete")
        LOGGER.info("Reuse existing temporal split: %s", split_dir)
    else:
        prepare_holdout(data_dir, split_dir, cutoff_us, max_requests, memory_limit, threads)
    output_dir = split_dir / "improvements"
    output_dir.mkdir(parents=True, exist_ok=True)
    variants = dict(VARIANTS)
    selected_config = None
    if weights_file is not None:
        selected_config = json.loads(weights_file.read_text())
        if selected_config["tuning_cutoff_us"] >= cutoff_us:
            raise ValueError("Weights must be tuned on a strictly earlier cutoff")
        variants = {name: VARIANTS[name] for name in ("popular", "personal", "i2i", "personal_popular")}
        variants["selected"] = selected_config["weights"]
    with connect(output_dir, memory_limit, threads) as con:
        prepare_baseline_context(con, data_dir, split_dir / "requests.parquet", cutoff_us, k=100)
        prepare_sources(con, cutoff_us, limit=100)
        diagnostics = source_diagnostics(con, split_dir / "targets.parquet")
        for name, weights in variants.items():
            with timed(f"experiment/{name}"):
                fuse_sources(con, weights, k=100)
                folder = output_dir / name
                folder.mkdir(exist_ok=True)
                write_ranked(con, folder / "candidates.csv", k=100)
                write_json(folder / "config.json", {"cutoff_us": cutoff_us, "weights": weights})
    metrics = {}
    for name in variants:
        folder = output_dir / name
        metrics[name] = evaluate(folder / "candidates.csv", split_dir / "requests.parquet",
                                 split_dir / "targets.parquet", folder, memory_limit, threads)
    if selected_config is None:
        selected_name = max(PRODUCTION_VARIANTS, key=lambda name:
                            metrics[name]["requests_with_targets_only"]["ndcg@10"] or 0)
        selected_config = {
            "variant": selected_name, "weights": variants[selected_name],
            "tuning_cutoff_us": cutoff_us,
            "criterion": "NDCG@10 on positive queries; prefer first variant on a tie",
            "rank_constant": 10,
        }
        write_json(output_dir / "selected_weights.json", selected_config)
    else:
        selected_name = "selected"
    check_answer(data_dir, split_dir / "requests.parquet", output_dir / selected_name / "candidates.csv",
                 cutoff_us, output_dir, memory_limit, threads, max_k=100)
    comparison = {
        "cutoff_us": cutoff_us, "max_requests": max_requests,
        "selection": selected_config, "diagnostics": diagnostics, "metrics": metrics,
        "elapsed_seconds": round(perf_counter() - start, 3),
        "process_peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
    }
    write_json(output_dir / "comparison.json", comparison)
    LOGGER.info("Comparison saved: %s", output_dir / "comparison.json")
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_resource_arguments(parser)
    parser.add_argument("--cutoff-us", type=int, default=-2 * DAY_US)
    parser.add_argument("--max-requests", type=int, default=10_000)
    parser.add_argument("--weights-file", type=Path)
    args = parser.parse_args()
    configure_logging()
    run_experiment(args.data_dir, args.work_dir, args.cutoff_us, args.max_requests,
                   args.memory_limit, args.threads, args.weights_file)


if __name__ == "__main__":
    main()
