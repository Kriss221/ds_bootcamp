"""CPU ranker roundtrip and distinct chronological query groups."""

import json
from pathlib import Path
import tempfile
import unittest

import duckdb
from catboost import CatBoostRanker

from avito_i2i.common import DAY_US, sql_path
from avito_i2i.metrics import read_predictions
from avito_i2i.rank_features import FEATURE_NAMES
from avito_i2i.ranker import learning_pool, predict_feature_file, rerank_batch, train_and_select


class RankerTest(unittest.TestCase):
    def test_group_dates_model_roundtrip_and_batch_scoring(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            folders, targets = [], []
            with duckdb.connect(config={"threads": 1}) as con:
                for day in (5,4,2):
                    folder = root / str(day)
                    folder.mkdir()
                    expressions = ','.join(f'CAST(i AS REAL) AS {name}' for name in FEATURE_NAMES)
                    con.execute(f"""
                        COPY (SELECT 'same_request' AS request_id, i::INTEGER AS item_id,
                            {-day * DAY_US}::BIGINT AS cutoff_us, {expressions}
                            FROM range(1,3) t(i))
                        TO {sql_path(folder / 'part_00000.parquet')} (FORMAT PARQUET)
                    """)
                    (folder / "manifest.json").write_text(json.dumps({"cutoff_us":-day * DAY_US,"features":FEATURE_NAMES}))
                    target = folder / "targets.parquet"
                    extra_target = " UNION ALL SELECT 'same_request',99::INTEGER" if day == 5 else ""
                    con.execute(f"COPY (SELECT 'same_request' AS request_id, 1::INTEGER AS item_id {extra_target}) TO {sql_path(target)} (FORMAT PARQUET)")
                    folders.append(folder)
                    targets.append(target)
                pool, stats = learning_pool(folders[:2], targets[:2], root / "work", threads=1)
                self.assertEqual(stats, {"rows":4,"groups":2,"positive_rows":2})
                self.assertEqual(pool.get_feature_names(), FEATURE_NAMES)
                model_dir = root / "model"
                selection = train_and_select(folders[:2], targets[:2], folders[2], targets[2],
                                             model_dir, threads=1, iterations=2)
                request_path = root / "requests.parquet"
                con.execute(f"COPY (SELECT 'same_request' AS request_id) TO {sql_path(request_path)} (FORMAT PARQUET)")
                output = root / "predictions.csv"
                predict_feature_file(folders[2], request_path, model_dir, output, threads=1)
                predicted = dict(read_predictions(output))["same_request"]
                self.assertEqual(set(predicted), {1,2})
                model = CatBoostRanker()
                model.load_model(str(model_dir / "model.cbm"))
                con.execute(f"CREATE TABLE rank_features AS SELECT * FROM read_parquet({sql_path(folders[2] / 'part_00000.parquet')})")
                rerank_batch(con, model, selection, threads=1)
                self.assertEqual([row[0] for row in con.execute("SELECT item_id FROM ranked ORDER BY position").fetchall()], predicted)
                # Expanded features can use the existing expert without changing
                # its schema; the frozen ensemble weight must select either expert.
                from avito_i2i.cf_ranker import FEATURES, CF_FEATURES, predict_blended
                import numpy as np
                expanded=root/'expanded';expanded.mkdir()
                extra=','.join(f'i::REAL AS {name}' for name in CF_FEATURES)
                con.execute(f"COPY (SELECT f.*,{extra} FROM read_parquet({sql_path(folders[2]/'part_00000.parquet')}) f JOIN range(1,3) t(i) ON f.item_id=i) TO {sql_path(expanded/'part_00000.parquet')} (FORMAT PARQUET)")
                (expanded/'manifest.json').write_text(json.dumps({'cutoff_us':-2*DAY_US,'features':FEATURES,'requests_path':str(request_path)}))
                new_dir=root/'new_model';new_dir.mkdir()
                new_model=CatBoostRanker(iterations=2,depth=1,learning_rate=1,thread_count=1,allow_writing_files=False)
                toy=np.array([[1]*len(FEATURES),[2]*len(FEATURES)],dtype=np.float32)
                new_model.fit(toy,[0,1],group_id=[0,0],verbose=False)
                new_model.save_model(str(new_dir/'model.cbm'))
                (new_dir/'selection.json').write_text(json.dumps({'features':FEATURES,'max_training_target_end_us':-2*DAY_US}))
                for fusion,weight in (("rrf",0),("rrf",1),("zscore",0),("zscore",.75),("zscore",1)):
                    config=root/'blend.json';config.write_text(json.dumps({'selected':{'new_weight':weight,'trees':2,'fusion':fusion}}))
                    result=root/f'blend_{fusion}_{weight}.csv'
                    predict_blended(expanded,new_dir,model_dir,result,config)
                    expected=predicted if weight==0 else [int(i+1) for i in np.argsort(-new_model.predict(toy))]
                    self.assertEqual(dict(read_predictions(result))['same_request'],expected)
                invalid = dict(selection, max_training_target_end_us=0)
                (model_dir / "selection.json").write_text(json.dumps(invalid))
                with self.assertRaisesRegex(ValueError, "past prediction cutoff"):
                    predict_feature_file(folders[2], request_path, model_dir, root / "invalid.csv", threads=1)


if __name__ == "__main__":
    unittest.main()
