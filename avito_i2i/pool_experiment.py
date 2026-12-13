"""Tune broad retrieval with a frozen accurate top ten using cached source ranks."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from .check_answer import check_answer
from .common import DAY_US, LOGGER, add_resource_arguments, configure_logging, connect, sql_path, write_json
from .hybrid import fuse_with_pool, write_ranked
from .validate import evaluate
from .view_experiment import PREVIOUS, VARIANTS, PRODUCTION_VARIANTS
from .view_graph import VIEW_SOURCES


def load_cached_sources(con, split_dir):
    """Restore post-filter source ranks, without rereading the event log."""
    paths = {name: split_dir / "improvements" / name / "candidates.csv"
             for name in ("personal", "i2i", "popular")}
    paths.update({name: split_dir / "view_improvements" / f"{name}_only" / "candidates.csv"
                  for name in VIEW_SOURCES})
    for name, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Run experiment and view_experiment for this cutoff first: {path}")
        con.execute(f"""
            CREATE TEMP TABLE {name}_source AS
            SELECT request_id,
                   CAST(unnest(string_split(item_ids, ' ')) AS INTEGER) AS item_id,
                   generate_subscripts(string_split(item_ids, ' '), 1) AS position,
                   0.0 AS score
            FROM read_csv({sql_path(path)}, header=true, delim=',',
                columns={{'request_id': 'VARCHAR', 'item_ids': 'VARCHAR'}})
            WHERE item_ids IS NOT NULL AND trim(item_ids) <> ''
        """)
    con.execute(f"CREATE VIEW requests AS SELECT * FROM read_parquet({sql_path(split_dir / 'requests.parquet')})")


def run_pool_experiment(data_dir, work_dir, cutoff_us, memory_limit="1GB", threads=2, weights_file=None):
    start = perf_counter()
    split_dir = work_dir / f"validation_{cutoff_us}"
    output_dir = split_dir / "candidate_pool"
    output_dir.mkdir(parents=True, exist_ok=True)
    selection = None
    variants = {name: VARIANTS[name] for name in PRODUCTION_VARIANTS}
    if weights_file is not None:
        selection = json.loads(weights_file.read_text())
        if selection["tuning_cutoff_us"] >= cutoff_us:
            raise ValueError("Use retrieval weights selected on an earlier cutoff")
        variants = {"previous": PREVIOUS, "selected": selection["retrieval_weights"]}
    with connect(output_dir, memory_limit, threads) as con:
        load_cached_sources(con, split_dir)
        for name, retrieval_weights in variants.items():
            fuse_with_pool(con, PREVIOUS, retrieval_weights, k=100, protected_top_k=10)
            folder = output_dir / name
            folder.mkdir(exist_ok=True)
            write_ranked(con, folder / "candidates.csv", k=100)
    metrics = {}
    for name in variants:
        folder = output_dir / name
        metrics[name] = evaluate(folder / "candidates.csv", split_dir / "requests.parquet",
                                 split_dir / "targets.parquet", folder, memory_limit, threads)
    if selection is None:
        selected_name = max(variants, key=lambda name:
                            metrics[name]["requests_with_targets_only"]["recall@100"] or 0)
        selection = {
            "variant": selected_name, "weights": PREVIOUS,
            "retrieval_weights": variants[selected_name], "protected_top_k": 10,
            "tuning_cutoff_us": cutoff_us, "rank_constant": 10, "view_history_days": 7,
            "criterion": "Recall@100 on early cutoff, keeping the frozen v1 top ten unchanged",
        }
        write_json(output_dir / "selected_weights.json", selection)
    else:
        selected_name = "selected"
    check_answer(data_dir, split_dir / "requests.parquet", output_dir / selected_name / "candidates.csv",
                 cutoff_us, output_dir, memory_limit, threads, max_k=100)
    comparison = {"cutoff_us": cutoff_us, "selection": selection, "metrics": metrics,
                  "elapsed_seconds": round(perf_counter() - start, 3)}
    write_json(output_dir / "comparison.json", comparison)
    LOGGER.info("Candidate pool comparison saved: %s", output_dir / "comparison.json")
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_resource_arguments(parser)
    parser.add_argument("--cutoff-us", type=int, default=-2 * DAY_US)
    parser.add_argument("--weights-file", type=Path)
    args = parser.parse_args()
    configure_logging()
    run_pool_experiment(args.data_dir, args.work_dir, args.cutoff_us,
                        args.memory_limit, args.threads, args.weights_file)


if __name__ == "__main__":
    main()
