import json,csv,math,gc,sys,argparse
from pathlib import Path
import numpy as np
from catboost import CatBoostRanker
from avito_i2i.cf_ranker import FEATURES
from avito_i2i.rank_features import FEATURE_NAMES
from avito_i2i.ranker import scoring_arrays,load_truth,ranked_groups,positive_metrics
from avito_i2i.common import write_json
parser=argparse.ArgumentParser()
parser.add_argument('stage',choices=['tune','validate'])
parser.add_argument('--new-model-dir',type=Path)
parser.add_argument('--report-dir',type=Path,default=Path('artifacts/cf_ranking'))
parser.add_argument('--tree-grid',type=int,nargs='+',default=[100,250])
args=parser.parse_args();stage=args.stage
root=Path('artifacts/cf_ranking'); day=2 if stage=='tune' else 1
f=root/f'validation_{day}d'
split=Path(f'artifacts/validation_{-day*86400000000}')
truth=load_truth(split/'targets.parquet',root)
x,q,items=scoring_arrays(f,root,targets_path=split/'targets.parquet',feature_names=FEATURES)
new_dir=args.new_model_dir or root/('selected_model' if stage=='tune' else 'validation_model')
new_selection=json.loads((new_dir/'selection.json').read_text())
assert new_selection['max_training_target_end_us']<=-day*86400000000
assert new_selection['features']==FEATURES
new=CatBoostRanker();new.load_model(str(new_dir/'model.cbm'))
old=CatBoostRanker();old_dir=Path('artifacts/ranking')/('selected_model' if stage=='tune' else 'validation_model');old.load_model(str(old_dir/'model.cbm'))
cut=-day*86400000000
assert json.loads((old_dir/'selection.json').read_text())['max_training_target_end_us']<=cut
old_scores=old.predict(x[:,:len(FEATURE_NAMES)],thread_count=2)
records=[]
new_trees=args.tree_grid if stage=='tune' else [json.loads((args.report_dir/'tuning.json').read_text())['selected']['trees']]
for trees in new_trees:
    new_scores=new.predict(x,ntree_end=trees,thread_count=2)
    oldr=dict(ranked_groups(q,items,old_scores));newr=dict(ranked_groups(q,items,new_scores))
    weights=[0,.25,.5,.75,1] if stage=='tune' else [json.loads((args.report_dir/'tuning.json').read_text())['selected']['new_weight']]
    for weight in weights:
        frozen=None if stage=='tune' else json.loads((args.report_dir/'tuning.json').read_text())['selected']
        modes=[('rrf',0),('rrf',10),('zscore',10)] if stage=='tune' else [(frozen.get('fusion','rrf'),frozen.get('rank_constant',10))]
        for mode,constant in modes:
            total=0
            from avito_i2i.metrics import binary_metrics
            if mode=='rrf':
                for req,gt in truth.items():
                    scores={i:(1-weight)/(constant+r) for r,i in enumerate(oldr.get(req,()),1)}
                    for r,i in enumerate(newr.get(req,()),1): scores[i]=scores.get(i,0)+weight/(constant+r)
                    pred=sorted(scores,key=lambda i:(-scores[i],i))
                    total+=binary_metrics(pred,gt)['ndcg@10']
            else:
                starts=np.r_[0,np.flatnonzero(q[1:]!=q[:-1])+1];ends=np.r_[starts[1:],len(q)]
                blended=np.empty(len(q),dtype=np.float64)
                for start,end in zip(starts,ends,strict=True):
                    a=old_scores[start:end];b=new_scores[start:end]
                    blended[start:end]=(1-weight)*(a-a.mean())/max(a.std(),1e-8)+weight*(b-b.mean())/max(b.std(),1e-8)
                total=positive_metrics(q,items,blended,truth)['ndcg@10']*len(truth)
            records.append({'trees':trees,'new_weight':weight,'fusion':mode,'rank_constant':constant,'ndcg@10':total/len(truth)})
best=max(records,key=lambda r:r['ndcg@10'])
pool_recall=sum(len(set(oldr.get(req,())) & gt)/len(gt) for req,gt in truth.items())/len(truth)
report={'stage':stage,'positive_queries':len(truth),'candidate_recall_at_most_200':pool_recall,'old_model_expanded_pool':positive_metrics(q,items,old_scores,truth),'search':records,'selected':best}
write_json(args.report_dir/('tuning.json' if stage=='tune' else 'validation.json'),report)
print(json.dumps(report,indent=2))
