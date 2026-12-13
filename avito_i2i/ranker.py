"""CPU CatBoost ranking, time-separated selection and bounded prediction."""

import csv
import gc
import json
from pathlib import Path

import numpy as np

from .common import DAY_US, LOGGER, connect, sql_path, timed, write_json
from .metrics import binary_metrics
from .rank_features import FEATURE_NAMES


def feature_sql(directories):
    paths = ','.join(sql_path(path / "part_*.parquet") for path in directories)
    return f"read_parquet([{paths}])"


def matrix_from_numpy(raw, feature_names=None):
    return np.column_stack([raw[name] for name in (feature_names or FEATURE_NAMES)]).astype(np.float32, copy=False)


def learning_pool(directories, target_paths, work_dir, threads=2, feature_names=None):
    from catboost import Pool
    feature_names = feature_names or FEATURE_NAMES
    labels = []
    for folder, target in zip(directories, target_paths, strict=True):
        cutoff = json.loads((folder / "manifest.json").read_text())["cutoff_us"]
        labels.append(f"SELECT {int(cutoff)}::BIGINT AS cutoff_us, request_id, item_id FROM read_parquet({sql_path(target)})")
    with connect(work_dir, "512MB", threads) as con:
        con.execute("CREATE TEMP VIEW targets AS " + " UNION ALL ".join(labels))
        con.execute(f"""
            CREATE TEMP VIEW labelled AS
            SELECT f.*, CASE WHEN t.item_id IS NULL THEN 0.0 ELSE 1.0 END AS label
            FROM {feature_sql(directories)} f LEFT JOIN targets t USING (cutoff_us,request_id,item_id)
        """)
        # All-zero query groups provide no preference pairs for ranking.
        raw = con.execute(f"""
            SELECT dense_rank() OVER (ORDER BY cutoff_us,request_id) AS group_id,
                   label, reachable.covered, totals.relevant_total, {', '.join(feature_names)}
            FROM labelled JOIN (
                SELECT cutoff_us,request_id,sum(label) AS covered FROM labelled
                GROUP BY cutoff_us,request_id HAVING max(label)>0 AND min(label)<1 AND count(*)>1
            ) reachable USING (cutoff_us,request_id)
            JOIN (SELECT cutoff_us,request_id,count(*) AS relevant_total FROM targets
                  GROUP BY cutoff_us,request_id) totals USING (cutoff_us,request_id)
            ORDER BY cutoff_us,request_id,pool_position
        """).fetchnumpy()
    if not len(raw["label"]):
        raise ValueError("No training queries with positive candidates")
    stats = {"rows": len(raw["label"]), "groups": len(np.unique(raw["group_id"])),
             "positive_rows": int(np.sum(raw["label"]))}
    matrix = matrix_from_numpy(raw, feature_names)
    # CatBoost normalizes NDCG by candidate labels; restore the full-Rq denominator.
    idcg = np.r_[0.0, np.cumsum(1.0 / np.log2(np.arange(2,12)))]
    covered = np.minimum(raw["covered"].astype(np.int32),10)
    relevant = np.minimum(raw["relevant_total"].astype(np.int32),10)
    group_weight = (idcg[covered] / idcg[relevant]).astype(np.float32)
    pool = Pool(matrix, label=raw["label"], group_id=raw["group_id"],
                group_weight=group_weight,
                feature_names=feature_names, thread_count=threads)
    del raw, matrix
    gc.collect()
    LOGGER.info("Learning pool: %s", stats)
    return pool, stats


def scoring_arrays(feature_dir, work_dir, *, targets_path=None, threads=2, feature_names=None):
    with connect(work_dir, "512MB", threads) as con:
        where = ""
        if targets_path is not None:
            where = f"SEMI JOIN (SELECT DISTINCT request_id FROM read_parquet({sql_path(targets_path)})) t USING (request_id)"
        raw = con.execute(f"""
            SELECT f.* FROM {feature_sql([feature_dir])} f {where}
            ORDER BY request_id,pool_position
        """).fetchnumpy()
    matrix = matrix_from_numpy(raw, feature_names)
    requests, items = raw["request_id"], raw["item_id"]
    del raw
    gc.collect()
    return matrix, requests, items


def load_truth(path, work_dir):
    truth = {}
    with connect(work_dir, "256MB", 1) as con:
        for request, item in con.execute("SELECT request_id,item_id FROM read_parquet(?)", [str(path)]).fetchall():
            truth.setdefault(request, set()).add(item)
    return truth


def ranked_groups(requests, items, scores):
    if not len(requests):
        return
    starts = np.r_[0, np.flatnonzero(requests[1:] != requests[:-1]) + 1]
    ends = np.r_[starts[1:], len(requests)]
    for start, end in zip(starts, ends, strict=True):
        order = np.lexsort((items[start:end], -scores[start:end]))
        yield str(requests[start]), [int(item) for item in items[start:end][order]]


def positive_metrics(requests, items, scores, truth):
    sums = {"ndcg@10": 0.0, "recall@100": 0.0}
    for request, ranked in ranked_groups(requests, items, scores):
        if request in truth:
            for name, value in binary_metrics(ranked, truth[request]).items():
                sums[name] += value
    return {name: value / len(truth) if truth else 0 for name, value in sums.items()}


def fit_ranker(pool, iterations, threads=2):
    from catboost import CatBoostRanker
    model = CatBoostRanker(
        loss_function="YetiRank:mode=NDCG;top=10", iterations=iterations, depth=6,
        learning_rate=0.05, l2_leaf_reg=10, random_seed=2026,
        thread_count=threads, task_type="CPU", border_count=64, allow_writing_files=False,
    )
    with timed(f"ranker/fit {iterations} trees"):
        model.fit(pool, verbose=50)
    return model


def train_and_select(train_dirs, train_targets, tune_dir, tune_targets, output_dir, threads=2, iterations=350):
    output_dir.mkdir(parents=True, exist_ok=True)
    train_pool, train_stats = learning_pool(train_dirs, train_targets, output_dir, threads)
    model = fit_ranker(train_pool, iterations, threads)
    del train_pool
    gc.collect()
    matrix, requests, items = scoring_arrays(tune_dir, output_dir, targets_path=tune_targets, threads=threads)
    truth = load_truth(tune_targets, output_dir)
    search = []
    for trees in sorted(set(min(iterations, value) for value in (50,100,200,350))):
        prediction = model.predict(matrix, ntree_end=trees, thread_count=threads)
        for alpha in (0.0, 0.1, 0.25):
            scores = prediction - alpha * np.log1p(matrix[:, FEATURE_NAMES.index("pool_position")])
            metrics = positive_metrics(requests, items, scores, truth)
            search.append({"trees": trees, "blend_alpha": alpha, **metrics})
    chosen = max(search, key=lambda row: row["ndcg@10"])
    model.shrink(ntree_end=chosen["trees"])
    model.save_model(str(output_dir / "model.cbm"))
    train_cutoffs = [json.loads((path / "manifest.json").read_text())["cutoff_us"] for path in train_dirs]
    selection = {**chosen, "max_training_target_end_us": max(train_cutoffs)+DAY_US,
                 "training_cutoffs_us": train_cutoffs,
                 "tuning_cutoff_us": json.loads((tune_dir / "manifest.json").read_text())["cutoff_us"],
                 "features": FEATURE_NAMES, "train_stats": train_stats, "search": search,
                 "model_file": "model.cbm", "loss": "YetiRank:mode=NDCG;top=10",
                 "parameters": model.get_params()}
    selection["group_weight"] = "IDCG(positive_candidates) / IDCG(all_query_targets)"
    write_json(output_dir / "selection.json", selection)
    write_json(output_dir / "feature_importance.json", dict(zip(FEATURE_NAMES, map(float, model.get_feature_importance(type="PredictionValuesChange")))))
    LOGGER.info("Ranker selection: trees=%s alpha=%s NDCG@10=%s", chosen["trees"], chosen["blend_alpha"], chosen["ndcg@10"])
    return selection


def rerank_batch(con, model, selection, threads=2, k=10):
    import pandas as pd
    if selection["features"] != FEATURE_NAMES:
        raise ValueError("Model and feature recipe differ")
    raw = con.execute(f"SELECT request_id,item_id,{', '.join(FEATURE_NAMES)} FROM rank_features").fetchnumpy()
    if not len(raw["item_id"]):
        con.execute("DELETE FROM ranked")
        return
    matrix = matrix_from_numpy(raw)
    scores = model.predict(matrix, thread_count=threads)
    scores -= selection["blend_alpha"] * np.log1p(raw["pool_position"])
    frame = pd.DataFrame({"request_id": raw["request_id"], "item_id": raw["item_id"], "score": scores})
    con.register("ranker_predictions", frame)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE ranked AS
        SELECT request_id,item_id,score,
               row_number() OVER (PARTITION BY request_id ORDER BY score DESC,item_id) AS position
        FROM ranker_predictions QUALIFY position <= {int(k)}
    """)
    con.unregister("ranker_predictions")


def predict_feature_file(feature_dir, requests_path, model_dir, output_path, threads=2):
    from catboost import CatBoostRanker
    selection = json.loads((model_dir / "selection.json").read_text())
    cutoff = json.loads((feature_dir / "manifest.json").read_text())["cutoff_us"]
    if cutoff < selection["max_training_target_end_us"]:
        raise ValueError("Training label windows extend past prediction cutoff")
    model = CatBoostRanker()
    model.load_model(str(model_dir / selection["model_file"]))
    matrix, requests, items = scoring_arrays(feature_dir, model_dir, threads=threads)
    scores = model.predict(matrix, thread_count=threads)
    scores -= selection["blend_alpha"] * np.log1p(matrix[:,0])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["request_id","item_ids"])
        for request, ranked in ranked_groups(requests, items, scores):
            seen.add(request)
            writer.writerow([request," ".join(map(str,ranked))])
        with connect(model_dir, "256MB", 1) as con:
            for request, in con.execute("SELECT request_id FROM read_parquet(?)",[str(requests_path)]).fetchall():
                if request not in seen:
                    writer.writerow([request,""])
    return output_path


def refit_ranker(directories, target_paths, selected_dir, output_dir, threads=2):
    output_dir.mkdir(parents=True, exist_ok=True)
    selection = json.loads((selected_dir / "selection.json").read_text())
    pool, stats = learning_pool(directories, target_paths, output_dir, threads)
    model = fit_ranker(pool, selection["trees"], threads)
    model.save_model(str(output_dir / "model.cbm"))
    cutoffs = [json.loads((folder / "manifest.json").read_text())["cutoff_us"] for folder in directories]
    selection.update(training_cutoffs_us=cutoffs, max_training_target_end_us=max(cutoffs)+DAY_US,
                     train_stats=stats, refit_from=str(selected_dir))
    write_json(output_dir / "selection.json", selection)
    return selection
