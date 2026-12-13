"""Prepare temporal ranking folds, tune, evaluate, and refit without submissions."""

import argparse
import json
from pathlib import Path
import tempfile

from .check_answer import check_answer
from .common import DAY_US, LOGGER, add_resource_arguments, configure_logging, connect, sql_path, write_json
from .rank_data import run_rank_data
from .rank_features import FEATURE_NAMES
from .validate import evaluate, prepare_holdout


def prepare_fold(data_dir, output_dir, requests_path, targets_path, cutoff_us,
                  pool_config, training=False, memory_limit="1GB", threads=2):
    output_dir.mkdir(parents=True, exist_ok=True)
    features = output_dir / "features"
    if (features / "manifest.json").exists():
        manifest = json.loads((features / "manifest.json").read_text())
        if manifest["cutoff_us"] != cutoff_us or manifest["features"] != FEATURE_NAMES:
            raise ValueError("Cached features have a different recipe")
        LOGGER.info("Reuse feature fold %s", output_dir)
        return features
    feature_requests = requests_path
    if training:
        # Label-based sampling is restricted to training groups, never validation.
        # Features themselves are calculated only from history before cutoff.
        feature_requests = output_dir / "training_requests.parquet"
        with connect(output_dir / "work", memory_limit, threads) as con:
            con.execute(f"""
                COPY (SELECT r.* FROM read_parquet({sql_path(requests_path)}) r
                    SEMI JOIN (SELECT DISTINCT request_id FROM read_parquet({sql_path(targets_path)})) t
                    USING (request_id)) TO {sql_path(feature_requests)} (FORMAT PARQUET)
            """)
    with tempfile.TemporaryDirectory(prefix="feature_stage_", dir=output_dir) as temporary:
        staging = Path(temporary)
        run_rank_data(data_dir, feature_requests, output_dir / "candidates.csv", cutoff_us,
                      output_dir / "work", pool_config, feature_dir=staging,
                      memory_limit=memory_limit, threads=threads)
        staging.rename(features)
    return features


def run_workflow(data_dir, work_dir, pool_config, memory_limit="1GB", threads=2,
                  training_requests=100_000, iterations=350, prepare_only=False):
    root = work_dir / "ranking"
    root.mkdir(parents=True, exist_ok=True)
    train_dirs, train_targets = [], []
    for day in (5,4,3):
        cutoff = -day * DAY_US
        folder = root / f"train_{day}d"
        if not (folder / "split.json").exists():
            prepare_holdout(data_dir, folder, cutoff, training_requests, memory_limit, threads)
        elif json.loads((folder / "split.json").read_text())["max_requests"] != training_requests:
            raise ValueError("Training request limit changed; choose another work directory")
        target_path = folder / "targets.parquet"
        train_dirs.append(prepare_fold(data_dir, folder, folder / "requests.parquet", target_path, cutoff,
                                       pool_config, training=True, memory_limit=memory_limit, threads=threads))
        train_targets.append(target_path)
    later_dirs, later_targets, later_requests = [], [], []
    for day in (2,1):
        cutoff = -day * DAY_US
        split = work_dir / f"validation_{cutoff}"
        if not (split / "split.json").exists():
            prepare_holdout(data_dir, split, cutoff, 10_000, memory_limit, threads)
        output = root / f"validation_{day}d"
        targets = split / "targets.parquet"
        requests = split / "requests.parquet"
        later_dirs.append(prepare_fold(data_dir, output, requests, targets, cutoff, pool_config,
                                      memory_limit=memory_limit, threads=threads))
        later_targets.append(targets)
        later_requests.append(requests)
    manifest = {"train_features": list(map(str,train_dirs)), "train_targets": list(map(str,train_targets)),
                "tune_features": str(later_dirs[0]), "tune_targets": str(later_targets[0]),
                "validation_features": str(later_dirs[1]), "validation_targets": str(later_targets[1])}
    write_json(root / "folds.json", manifest)
    if prepare_only:
        return manifest
    from .ranker import predict_feature_file, refit_ranker, train_and_select
    selected_dir = root / "selected_model"
    train_and_select(train_dirs, train_targets, later_dirs[0], later_targets[0],
                     selected_dir, threads, iterations)
    # Freeze tree count and blend weight, then add the tuning day to training.
    validation_model = root / "validation_model"
    refit_ranker([*train_dirs,later_dirs[0]], [*train_targets,later_targets[0]],
                 selected_dir, validation_model, threads)
    output = root / "validation_predictions.csv"
    predict_feature_file(later_dirs[1], later_requests[1], validation_model, output, threads)
    metrics = evaluate(output, later_requests[1], later_targets[1], root / "validation_metrics", memory_limit, threads)
    check_answer(data_dir, later_requests[1], output, -DAY_US, root, memory_limit, threads, max_k=100)
    reference = evaluate(root / "validation_1d" / "candidates.csv", later_requests[1], later_targets[1],
                         root / "reference_metrics", memory_limit, threads)
    previous_ndcg = reference["requests_with_targets_only"]["ndcg@10"]
    improved = metrics["requests_with_targets_only"]["ndcg@10"] > previous_ndcg
    report = {"ranker": metrics, "previous_ndcg@10": previous_ndcg, "improved": improved}
    write_json(root / "comparison.json", report)
    LOGGER.info("Ranker validation result: %s", report)
    if improved:
        # Target windows end at 0; all their labels are available for the test batch.
        refit_ranker([*train_dirs,*later_dirs], [*train_targets,*later_targets],
                     selected_dir, root / "final_model", threads)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_resource_arguments(parser)
    parser.add_argument("--pool-config", type=Path, default=Path("configs/candidate_pool.json"))
    parser.add_argument("--training-requests", type=int, default=100_000)
    parser.add_argument("--iterations", type=int, default=350)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    configure_logging()
    run_workflow(args.data_dir, args.work_dir, args.pool_config, args.memory_limit, args.threads,
                 args.training_requests, args.iterations, args.prepare_only)


if __name__ == "__main__":
    main()
