"""Tune contact-CF fusion on day -2; evaluate only its frozen setting on day -1."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import duckdb
from avito_i2i.metrics import read_predictions,binary_metrics
from avito_i2i.common import write_json

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('stage',choices=['tune','validate'])
args=parser.parse_args()
cut=-172800000000 if args.stage=='tune' else -86400000000
split=Path(f'artifacts/validation_{cut}');root=Path('artifacts/contact_fusion')
con=duckdb.connect(config={'threads':1,'memory_limit':'256MB'})
truth=defaultdict(set)
for q,i in con.execute('SELECT request_id,item_id FROM read_parquet(?)',[str(split/'targets.parquet')]).fetchall():truth[q].add(i)
old_path=Path('artifacts/ranking')/('tuning_predictions.csv' if args.stage=='tune' else 'validation_predictions.csv')
old={q:items for q,items in read_predictions(old_path) if q in truth}
baseline=sum(binary_metrics(old.get(q,()),gt)['ndcg@10'] for q,gt in truth.items())/len(truth)
if args.stage=='tune':
    configs=[{'source':src,'weight':w,'minimum_support':support,'minimum_score':score,'rank_constant':10}
             for src in ('wide_all','wide_new')
             for support,score in ((0,0),(3,.03),(5,.1))
             for w in (.05,.1,.2,.4,.6,.8,1,1.3)]
else:configs=[json.loads((root/'tuning.json').read_text())['selected']]
data={}
for src in {r['source'] for r in configs}:
    rows=defaultdict(list)
    for q,i,s,support,position in con.execute('SELECT request_id,item_id,score,support,position FROM read_parquet(?) WHERE position<=100 ORDER BY request_id,position',[str(split/'contact_cf'/f'{src}.parquet')]).fetchall():
        if q in truth:rows[q].append((i,s,support,position))
    data[src]=rows
report=[]
for config in configs:
    total=0;changed=0
    for q,gt in truth.items():
        rows=data[config['source']][q]
        active=bool(rows) and rows[0][1]>=config['minimum_score'] and rows[0][2]>=config['minimum_support']
        scores={i:1/(config['rank_constant']+r) for r,i in enumerate(old.get(q,()),1)}
        if active:
            for i,s,support,r in rows:scores[i]=scores.get(i,0)+config['weight']/(config['rank_constant']+r)
        ranked=sorted(scores,key=lambda i:(-scores[i],i))[:10]
        changed+=ranked!=old.get(q,[])[:10]
        total+=binary_metrics(ranked,gt)['ndcg@10']
    report.append({**config,'ndcg@10':total/len(truth),'changed_positive_queries':changed})
report.sort(key=lambda r:r['ndcg@10'],reverse=True)
result={'stage':args.stage,'positive_queries':len(truth),'baseline_ndcg@10':baseline,'selected':report[0],'search':report}
write_json(root/('tuning.json' if args.stage=='tune' else 'validation.json'),result)
print(json.dumps({k:v for k,v in result.items() if k!='search'},indent=2))
