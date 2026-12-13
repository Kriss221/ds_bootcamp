"""Pointwise classification as a CPU ranking alternative; choose trees on day -2."""
from pathlib import Path
import gc,json,argparse
from catboost import CatBoostClassifier
from avito_i2i.cf_ranker import FEATURES
from avito_i2i.ranker import learning_pool
from avito_i2i.common import DAY_US,configure_logging,write_json
configure_logging()
root=Path('artifacts/cf_ranking')
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--features',type=Path,nargs='+',default=[root/'train_3d'])
parser.add_argument('--targets',type=Path,nargs='+',default=[Path('artifacts/ranking/train_3d/targets.parquet')])
parser.add_argument('--model-dir',type=Path,default=root/'classifier_model')
parser.add_argument('--trees',type=int,default=500)
args=parser.parse_args();out=args.model_dir;out.mkdir(parents=True,exist_ok=True)
pool,stats=learning_pool(args.features,args.targets,out,feature_names=FEATURES)
model=CatBoostClassifier(iterations=args.trees,depth=6,learning_rate=.05,l2_leaf_reg=10,border_count=64,thread_count=2,random_seed=2026,allow_writing_files=False,loss_function='Logloss',auto_class_weights='Balanced')
model.fit(pool,verbose=50)
del pool;gc.collect()
model.save_model(str(out/'model.cbm'))
cuts=[json.loads((d/'manifest.json').read_text())['cutoff_us'] for d in args.features]
write_json(out/'selection.json',{'features':FEATURES,'trees':model.tree_count_,'training_cutoffs_us':cuts,'max_training_target_end_us':max(cuts)+DAY_US,'train_stats':stats,'parameters':model.get_params(),'model_file':'model.cbm','score_type':'uncalibrated_logit_used_only_for_ranking'})
write_json(out/'feature_importance.json',dict(zip(FEATURES,map(float,model.get_feature_importance(type='PredictionValuesChange')))))
