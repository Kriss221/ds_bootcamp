"""Generate bounded ranking feature batches or score them with a saved ranker."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter
import resource

from .baseline import prepare_baseline_context
from .common import LOGGER, add_resource_arguments, configure_logging, connect, sql_path, timed, write_json
from .hybrid import (
    create_request_sources, fuse_with_pool, prepare_source_features,
    ranked_rows, write_recommendations,
)
from .rank_features import FEATURE_NAMES, create_ranking_features, prepare_ranking_statistics


def run_rank_data(data_dir, requests_path, output_path, cutoff_us, work_dir, pool_config,
                  *, feature_dir=None, model_dir=None, subset_requests=None, subset_output=None,
                  memory_limit="1GB", threads=2, batch_size=3000):
    start = perf_counter()
    config = json.loads(pool_config.read_text())
    # Historical training uses a fixed feature recipe; its values are still cutoff-safe.
    model = selection = None
    if model_dir is not None:
        from catboost import CatBoostRanker
        selection = json.loads((model_dir / "selection.json").read_text())
        if cutoff_us < selection["max_training_target_end_us"]:
            raise ValueError("Training label windows must end by the prediction cutoff")
        model = CatBoostRanker()
        model.load_model(str(model_dir / selection.get("model_file", "model.cbm")))
    if feature_dir is not None:
        feature_dir.mkdir(parents=True, exist_ok=True)
        if list(feature_dir.glob("part_*.parquet")):
            raise ValueError(f"Feature directory is not empty: {feature_dir}")
    with connect(work_dir, memory_limit, threads) as con:
        prepare_baseline_context(con, data_dir, requests_path, cutoff_us, k=100)
        prepare_source_features(con, cutoff_us, include_views=True)
        prepare_ranking_statistics(con, cutoff_us)
        subset_ids = None
        if subset_requests is not None:
            subset_ids = {row[0] for row in con.execute("SELECT request_id FROM read_parquet(?)", [str(subset_requests)]).fetchall()}
        con.execute("ALTER TABLE requests RENAME TO all_requests")
        total = con.execute("SELECT count(*) FROM all_requests").fetchone()[0]
        batches = max(1, math.ceil(total / batch_size))

        def all_rows():
            for batch in range(batches):
                with timed(f"rank data/batch {batch + 1}/{batches}"):
                    con.execute(f"CREATE OR REPLACE TEMP VIEW requests AS SELECT * FROM all_requests WHERE hash(request_id) % {batches} = {batch}")
                    create_request_sources(con, include_views=True)
                    fuse_with_pool(con, config["weights"], config["retrieval_weights"], k=100,
                                   protected_top_k=config["protected_top_k"])
                    create_ranking_features(con, cutoff_us)
                    if con.execute("SELECT (SELECT count(*) FROM rank_features) = (SELECT count(*) FROM ranked)").fetchone()[0] is not True:
                        raise ValueError("Feature joins dropped or duplicated candidate rows")
                    if feature_dir is not None:
                        con.execute(f"COPY rank_features TO {sql_path(feature_dir / f'part_{batch:05d}.parquet')} (FORMAT PARQUET, COMPRESSION ZSTD)")
                    if model is not None:
                        from .ranker import rerank_batch
                        rerank_batch(con, model, selection, threads=threads, k=10)
                    yield from ranked_rows(con, k=10 if model is not None else 100)
                    for table in ("popular_source", "personal_source", "i2i_source", "coview_source",
                                  "transition_source", "expanded_source", "ranked", "rank_features"):
                        con.execute(f"DROP TABLE {table}")

        stats = write_recommendations(all_rows(), output_path, k=10 if model is not None else 100,
                                      subset_ids=subset_ids, subset_output=subset_output)
    stats.update(cutoff_us=cutoff_us, model="CatBoostRanker" if model is not None else "ranking_features",
                 feature_count=len(FEATURE_NAMES), batches=batches,
                 elapsed_seconds=round(perf_counter() - start, 3),
                 process_peak_rss_mib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1))
    write_json(output_path.with_suffix(".summary.json"), stats)
    if feature_dir is not None:
        write_json(feature_dir / "manifest.json", {"cutoff_us": cutoff_us, "features": FEATURE_NAMES,
                                                   "requests_path": str(requests_path), "requests": total})
    LOGGER.info("Rank data complete: %s", stats)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_resource_arguments(parser)
    parser.add_argument("--cutoff-us", type=int, required=True)
    parser.add_argument("--requests-file", type=Path)
    parser.add_argument("--extra", action="store_true")
    parser.add_argument("--feature-dir", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--pool-config", type=Path, default=Path("configs/candidate_pool.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/ranker"))
    parser.add_argument("--batch-size", type=int, default=3000)
    args = parser.parse_args()
    configure_logging()
    stem = "answer" if args.model_dir is not None else "candidates"
    run_rank_data(
        args.data_dir, args.requests_file or args.data_dir / ("requests_extra.parquet" if args.extra else "requests.parquet"),
        args.output_dir / (f"{stem}_extra.csv" if args.extra else f"{stem}.csv"), args.cutoff_us,
        args.work_dir, args.pool_config, feature_dir=args.feature_dir, model_dir=args.model_dir,
        memory_limit=args.memory_limit, threads=args.threads, batch_size=args.batch_size,
        subset_requests=args.data_dir / "requests.parquet" if args.extra else None,
        subset_output=args.output_dir / f"{stem}.csv" if args.extra else None,
    )


if __name__ == "__main__":
    main()
