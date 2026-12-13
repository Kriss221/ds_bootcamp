"""Evaluate new temporal view sources against the frozen three-source model."""

import argparse
import json
from pathlib import Path
from time import perf_counter
import resource

from .baseline import prepare_baseline_context
from .check_answer import check_answer
from .common import DAY_US, LOGGER, add_resource_arguments, configure_logging, connect, timed, write_json
from .experiment import source_diagnostics
from .hybrid import fuse_sources, prepare_sources, write_ranked
from .validate import evaluate, prepare_holdout
from .view_graph import VIEW_SOURCES

PREVIOUS = {"personal": 1, "i2i": 0.35, "popular": 0.03}
VARIANTS = {
    "previous": PREVIOUS,
    "coview_only": {"coview": 1},
    "transition_only": {"transition": 1},
    "expanded_only": {"expanded": 1},
    "plus_coview": {**PREVIOUS, "coview": 0.15},
    "plus_transition": {**PREVIOUS, "transition": 0.15},
    "plus_expanded": {**PREVIOUS, "expanded": 0.15},
    "plus_views_light": {**PREVIOUS, "coview": 0.1, "transition": 0.1, "expanded": 0.1},
    "plus_views_medium": {**PREVIOUS, "coview": 0.2, "transition": 0.2, "expanded": 0.2},
    "plus_views_strong": {**PREVIOUS, "coview": 0.4, "transition": 0.2, "expanded": 0.3},
    "plus_expanded_strong": {**PREVIOUS, "expanded": 0.4},
}
PRODUCTION_VARIANTS = [name for name in VARIANTS if not name.endswith("_only")]


def run_view_experiment(data_dir, work_dir, cutoff_us, max_requests=10_000,
                        memory_limit="1GB", threads=2, weights_file=None):
    start = perf_counter()
    split_dir = work_dir / f"validation_{cutoff_us}"
    split_config = split_dir / "split.json"
    if split_config.exists():
        config = json.loads(split_config.read_text())
        if config["cutoff_us"] != cutoff_us or config["max_requests"] != max_requests:
            raise ValueError("Split parameters differ; choose another work directory")
        if not all((split_dir / name).is_file() for name in ("requests.parquet", "targets.parquet")):
            raise ValueError("Incomplete temporal split")
    else:
        prepare_holdout(data_dir, split_dir, cutoff_us, max_requests, memory_limit, threads)
    output_dir = split_dir / "view_improvements"
    output_dir.mkdir(parents=True, exist_ok=True)
    variants = dict(VARIANTS)
    selection = None
    if weights_file is not None:
        selection = json.loads(weights_file.read_text())
        if selection["tuning_cutoff_us"] >= cutoff_us:
            raise ValueError("Use weights selected at an earlier cutoff")
        variants = {name: VARIANTS[name] for name in ("previous", "coview_only", "transition_only", "expanded_only")}
        variants["selected"] = selection["weights"]
    with connect(output_dir, memory_limit, threads) as con:
        prepare_baseline_context(con, data_dir, split_dir / "requests.parquet", cutoff_us, k=100)
        prepare_sources(con, cutoff_us, include_views=True)
        diagnostics = source_diagnostics(con, split_dir / "targets.parquet",
                                         ("personal", "i2i", "popular", *VIEW_SOURCES))
        for name, weights in variants.items():
            with timed(f"view experiment/{name}"):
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
    if selection is None:
        selected_name = max(PRODUCTION_VARIANTS, key=lambda name: (
            metrics[name]["requests_with_targets_only"]["ndcg@10"] or 0,
            metrics[name]["requests_with_targets_only"]["recall@100"] or 0,
        ))
        selection = {
            "variant": selected_name, "weights": variants[selected_name],
            "tuning_cutoff_us": cutoff_us, "rank_constant": 10,
            "criterion": "NDCG@10, then Recall@100, on positive queries of earlier cutoff",
            "view_history_days": 7,
        }
        write_json(output_dir / "selected_weights.json", selection)
    else:
        selected_name = "selected"
    check_answer(data_dir, split_dir / "requests.parquet", output_dir / selected_name / "candidates.csv",
                 cutoff_us, output_dir, memory_limit, threads, max_k=100)
    comparison = {
        "cutoff_us": cutoff_us, "selection": selection, "diagnostics": diagnostics, "metrics": metrics,
        "elapsed_seconds": round(perf_counter() - start, 3),
        "process_peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
    }
    write_json(output_dir / "comparison.json", comparison)
    LOGGER.info("View comparison saved: %s", output_dir / "comparison.json")
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_resource_arguments(parser)
    parser.add_argument("--cutoff-us", type=int, default=-2 * DAY_US)
    parser.add_argument("--max-requests", type=int, default=10_000)
    parser.add_argument("--weights-file", type=Path)
    args = parser.parse_args()
    configure_logging()
    run_view_experiment(args.data_dir, args.work_dir, args.cutoff_us, args.max_requests,
                        args.memory_limit, args.threads, args.weights_file)


if __name__ == "__main__":
    main()
