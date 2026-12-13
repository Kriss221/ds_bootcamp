"""Expanded CF retrieval and point-in-time ranking, with bounded CPU batches."""

import argparse
import csv
import gc
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from .baseline import prepare_baseline_context
from .common import DAY_US, LOGGER, configure_logging, connect, sql_path, write_json
from .hybrid import create_request_sources, fuse_with_pool, prepare_source_features
from .rank_features import FEATURE_NAMES, create_ranking_features, prepare_ranking_statistics
from .wide_cf import prepare_wide_cf

CF_FEATURES = ['wide_rank','wide_score','wide_matched_seeds','wide_support','wide_new_rank']
FEATURES = FEATURE_NAMES + CF_FEATURES


def build_features(requests_path, cutoff_us, output_dir, data_dir=Path('data'), memory_limit='1200MB', cf_cache=None):
    output_dir.mkdir(parents=True,exist_ok=True)
    if (output_dir/'manifest.json').exists():
        manifest=json.loads((output_dir/'manifest.json').read_text())
        if manifest['cutoff_us']!=cutoff_us or manifest['features']!=FEATURES:
            raise ValueError('Feature cache recipe mismatch')
        if Path(manifest['requests_path']).resolve()!=requests_path.resolve():
            raise ValueError('Feature cache belongs to another request file')
        return output_dir
    if list(output_dir.glob('part_*.parquet')):
        raise ValueError('Incomplete feature cache: choose a fresh directory')
    start=perf_counter()
    config=json.loads(Path('configs/candidate_pool.json').read_text())
    with connect(output_dir/'work',memory_limit,2) as con:
        prepare_baseline_context(con,data_dir,requests_path,cutoff_us,k=100)
        prepare_source_features(con,cutoff_us,include_views=True)
        if cf_cache is None:
            prepare_wide_cf(con,cutoff_us)
        else:
            if json.loads((cf_cache/'metrics.json').read_text())['cutoff_us']!=cutoff_us:
                raise ValueError('CF cache belongs to another time cutoff')
            for name in ('wide_all','wide_new'):
                con.execute(f'CREATE TEMP TABLE {name} AS SELECT w.* FROM read_parquet(?) w SEMI JOIN requests r USING(request_id)',[str(cf_cache/f'{name}.parquet')])
            con.execute('CREATE TEMP TABLE wide_neighbors AS SELECT DISTINCT item_id FROM wide_all UNION SELECT DISTINCT item_id FROM wide_new')
        prepare_ranking_statistics(con,cutoff_us,extra_item_table='wide_neighbors')
        # Query-level lookups already contain all the needed CF statistics.
        for table in ('wide_neighbors','wide_seen','wide_seeds','wide_seed_catalog','wide_query_scores'):
            con.execute(f'DROP TABLE IF EXISTS {table}')
        con.execute('ALTER TABLE requests RENAME TO all_requests')
        total=con.execute('SELECT count(*) FROM all_requests').fetchone()[0]
        batches=max(1,math.ceil(total/2000))
        for batch in range(batches):
            LOGGER.info('Expanded CF feature batch %s/%s',batch+1,batches)
            con.execute(f'CREATE OR REPLACE TEMP VIEW requests AS SELECT * FROM all_requests WHERE hash(request_id)%{batches}={batch}')
            create_request_sources(con,include_views=True)
            fuse_with_pool(con,config['weights'],config['retrieval_weights'],k=100,protected_top_k=config['protected_top_k'])
            con.execute('ALTER TABLE ranked RENAME TO old_ranked')
            con.execute('''
                CREATE TEMP TABLE ranked AS
                SELECT request_id,item_id,0.0 AS score,min(position) AS position FROM (
                    SELECT request_id,item_id,position FROM old_ranked
                    UNION ALL
                    SELECT w.request_id,w.item_id,100+w.position AS position
                    FROM wide_all w SEMI JOIN requests r USING(request_id) WHERE w.position<=100
                ) GROUP BY request_id,item_id
            ''')
            create_ranking_features(con,cutoff_us)
            con.execute(f'''
                COPY (SELECT f.*,coalesce(w.position,1001)::REAL AS wide_rank,
                       coalesce(w.score,0)::REAL AS wide_score,
                       coalesce(w.matched_seeds,0)::REAL AS wide_matched_seeds,
                       coalesce(w.support,0)::REAL AS wide_support,
                       coalesce(n.position,1001)::REAL AS wide_new_rank
                    FROM rank_features f
                    LEFT JOIN wide_all w USING(request_id,item_id)
                    LEFT JOIN wide_new n USING(request_id,item_id)
                ) TO {sql_path(output_dir/f'part_{batch:05d}.parquet')}
                (FORMAT PARQUET,COMPRESSION ZSTD)
            ''')
            expected=con.execute('SELECT count(*) FROM ranked').fetchone()[0]
            actual=con.execute('SELECT count(*) FROM read_parquet(?)',[str(output_dir/f'part_{batch:05d}.parquet')]).fetchone()[0]
            if expected!=actual:raise ValueError('Feature joins dropped/duplicated rows')
            for table in ('old_ranked','ranked','rank_features','popular_source','personal_source','i2i_source','coview_source','transition_source','expanded_source'):
                con.execute(f'DROP TABLE {table}')
    write_json(output_dir/'manifest.json',{'cutoff_us':cutoff_us,'features':FEATURES,'requests_path':str(requests_path),'requests':total,'elapsed_seconds':perf_counter()-start,'candidate_recipe':'previous100 union wide_cf100'})
    return output_dir


def train(directories,targets,output_dir,trees=250,continue_from=None):
    from .ranker import learning_pool,fit_ranker
    output_dir.mkdir(parents=True,exist_ok=True)
    pool,stats=learning_pool(directories,targets,output_dir,threads=2,feature_names=FEATURES)
    prior=None
    if continue_from is None:
        model=fit_ranker(pool,trees,threads=2)
    else:
        from catboost import CatBoostRanker
        prior=json.loads((continue_from/'selection.json').read_text())
        if prior['features']!=FEATURES:raise ValueError('Continuation feature schema mismatch')
        parameters=dict(prior['parameters'],iterations=trees,thread_count=2)
        model=CatBoostRanker(**parameters)
        model.fit(pool,init_model=str(continue_from/'model.cbm'),verbose=50)
    del pool;gc.collect()
    model.save_model(str(output_dir/'model.cbm'))
    cuts=[json.loads((d/'manifest.json').read_text())['cutoff_us'] for d in directories]
    end=max(max(cuts)+DAY_US,prior['max_training_target_end_us'] if prior else max(cuts)+DAY_US)
    write_json(output_dir/'selection.json',{'features':FEATURES,'trees':model.tree_count_,'training_cutoffs_us':cuts,'max_training_target_end_us':end,'train_stats':stats,'parameters':model.get_params(),'model_file':'model.cbm','continued_from':str(continue_from) if continue_from else None})
    write_json(output_dir/'feature_importance.json',dict(zip(FEATURES,map(float,model.get_feature_importance(type='PredictionValuesChange')))))
    return model


def predict(features_dir,model_dir,output_path,trees=None):
    from catboost import CatBoostRanker
    from .ranker import ranked_groups,matrix_from_numpy
    selection=json.loads((model_dir/'selection.json').read_text())
    manifest=json.loads((features_dir/'manifest.json').read_text())
    if selection['features']!=FEATURES or manifest['cutoff_us']<selection['max_training_target_end_us']:
        raise ValueError('Model schema mismatch or future labels in training')
    model=CatBoostRanker();model.load_model(str(model_dir/'model.cbm'))
    output_path.parent.mkdir(parents=True,exist_ok=True)
    seen=set()
    with output_path.open('w',encoding='utf-8',newline='') as file,connect(output_path.parent/'scoring_work','256MB',1) as con:
        writer=csv.writer(file);writer.writerow(['request_id','item_ids'])
        for part in sorted(features_dir.glob('part_*.parquet')):
            raw=con.execute('SELECT * FROM read_parquet(?) ORDER BY request_id,pool_position',[str(part)]).fetchnumpy()
            if not len(raw['item_id']):continue
            matrix=matrix_from_numpy(raw,FEATURES)
            scores=model.predict(matrix,ntree_end=trees or 0,thread_count=2)
            for q,items in ranked_groups(raw['request_id'],raw['item_id'],scores):
                if q in seen:raise ValueError('A request was split across feature batches')
                seen.add(q);writer.writerow([q,' '.join(map(str,items[:10]))])
            del raw,matrix,scores;gc.collect()
        for q, in con.execute('SELECT request_id FROM read_parquet(?)',[manifest['requests_path']]).fetchall():
            if q not in seen:writer.writerow([q,''])
    return output_path


def predict_blended(features_dir,model_dir,old_model_dir,output_path,blend_config,k=10):
    """Apply the weight selected on the earlier fold to all requests uniformly."""
    from catboost import CatBoostRanker
    from .ranker import matrix_from_numpy
    manifest=json.loads((features_dir/'manifest.json').read_text())
    chosen=json.loads(blend_config.read_text())['selected']
    if k not in (10,100):raise ValueError('Only top-10 answers or top-100 diagnostics are supported')
    weight=chosen['new_weight']
    fusion=chosen.get('fusion','rrf');constant=chosen.get('rank_constant',10)
    if fusion not in ('rrf','zscore') or constant<0:raise ValueError('Invalid fusion recipe')
    models=[]
    for folder,names in ((old_model_dir,FEATURE_NAMES),(model_dir,FEATURES)):
        selection=json.loads((folder/'selection.json').read_text())
        if selection['features']!=names or selection['max_training_target_end_us']>manifest['cutoff_us']:
            raise ValueError('Model has incompatible features or uses future labels')
        model=CatBoostRanker();model.load_model(str(folder/'model.cbm'));models.append(model)
    output_path.parent.mkdir(parents=True,exist_ok=True)
    seen=set()
    with output_path.open('w',encoding='utf-8',newline='') as file,connect(output_path.parent/'scoring_work','256MB',1) as con:
        writer=csv.writer(file);writer.writerow(['request_id','item_ids'])
        for part in sorted(features_dir.glob('part_*.parquet')):
            raw=con.execute('SELECT * FROM read_parquet(?) ORDER BY request_id,pool_position',[str(part)]).fetchnumpy()
            if not len(raw['item_id']):continue
            matrix=matrix_from_numpy(raw,FEATURES)
            scores_old=models[0].predict(matrix[:,:len(FEATURE_NAMES)],thread_count=2)
            scores_new=models[1].predict(matrix,ntree_end=chosen['trees'],thread_count=2)
            req=raw['request_id'];items=raw['item_id']
            starts=np.r_[0,np.flatnonzero(req[1:]!=req[:-1])+1] if len(req) else []
            ends=np.r_[starts[1:],len(req)] if len(req) else []
            for start,end in zip(starts,ends,strict=True):
                ids=items[start:end];score=np.zeros(end-start,dtype=np.float64)
                for values,coefficient in ((scores_old,1-weight),(scores_new,weight)):
                    if fusion=='rrf':
                        order=np.lexsort((ids,-values[start:end]))
                        score[order]+=coefficient/(constant+np.arange(1,end-start+1))
                    else:
                        part_scores=values[start:end]
                        score+=coefficient*(part_scores-part_scores.mean())/max(part_scores.std(),1e-8)
                order=np.lexsort((ids,-score))[:k]
                q=str(req[start])
                if q in seen:raise ValueError('Duplicate request across batches')
                seen.add(q);writer.writerow([q,' '.join(map(str,ids[order]))])
            del raw,matrix,scores_old,scores_new;gc.collect()
        for q, in con.execute('SELECT request_id FROM read_parquet(?)',[manifest['requests_path']]).fetchall():
            if q not in seen:writer.writerow([q,''])
    write_json(output_path.with_suffix('.model.json'),{'features':str(features_dir),'old_model':str(old_model_dir),'cf_model':str(model_dir),'blend_config':str(blend_config),'selected':chosen,'cutoff_us':manifest['cutoff_us']})
    return output_path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['features','train','predict','blend'])
    parser.add_argument('--requests',type=Path)
    parser.add_argument('--cutoff-us',type=int)
    parser.add_argument('--features',type=Path,nargs='+',required=True)
    parser.add_argument('--targets',type=Path,nargs='+')
    parser.add_argument('--model-dir',type=Path)
    parser.add_argument('--old-model-dir',type=Path)
    parser.add_argument('--blend-config',type=Path)
    parser.add_argument('--continue-from',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--trees',type=int,default=250)
    parser.add_argument('--k',type=int,choices=[10,100],default=10)
    parser.add_argument('--memory-limit',default='1200MB')
    parser.add_argument('--cf-cache',type=Path)
    args=parser.parse_args();configure_logging()
    if args.action=='features':build_features(args.requests,args.cutoff_us,args.features[0],memory_limit=args.memory_limit,cf_cache=args.cf_cache)
    elif args.action=='train':train(args.features,args.targets,args.model_dir,args.trees,args.continue_from)
    elif args.action=='predict':predict(args.features[0],args.model_dir,args.output,args.trees)
    else:predict_blended(args.features[0],args.model_dir,args.old_model_dir,args.output,args.blend_config,args.k)


if __name__=='__main__':main()
