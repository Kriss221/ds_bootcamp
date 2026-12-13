"""Prototype: wider weighted item-item CF and a dedicated unseen-item source."""

import argparse
from collections import defaultdict
import math
from pathlib import Path
from time import perf_counter

from .baseline import prepare_baseline_context
from .common import DAY_US, LOGGER, add_resource_arguments, configure_logging, connect, sql_path, timed, write_json
from .hybrid import prepare_personal
from .metrics import binary_metrics, read_predictions


def prepare_wide_cf(con, cutoff_us, history_days=14, activity_cap=40, neighbors=500, contact_only=False):
    with timed("wide CF/global user-item profiles"):
        con.execute(f"""
            CREATE TEMP TABLE wide_profiles AS
            WITH interactions AS (
                SELECT user_id,item_id,microcat_id,region_id,
                       max(event_time_offset_us) AS last_time,
                       count(*) FILTER(WHERE event_type='view') AS views,
                       max(CASE WHEN event_type='favorite' THEN 1 ELSE 0 END) AS favorite,
                       max(CASE WHEN event_type='first_text_message' THEN 1 ELSE 0 END) AS message
                FROM history_before_cutoff
                WHERE event_time_offset_us >= {cutoff_us-history_days*DAY_US}
                GROUP BY user_id,item_id,microcat_id,region_id
            ), capped AS (
                SELECT * FROM interactions QUALIFY row_number() OVER (
                    PARTITION BY user_id,microcat_id,region_id ORDER BY last_time DESC,item_id
                ) <= {int(activity_cap)}
            )
            SELECT user_id,item_id,microcat_id,region_id,last_time,message,
                   (1 + ln(1+views) + 2*favorite + 3*message)
                       * exp(-({cutoff_us}-last_time)/{float(history_days*DAY_US)})
                       / sqrt(ln(2+count(*) OVER (PARTITION BY user_id,microcat_id,region_id))) AS weight
            FROM capped
        """)
        con.execute("""
            CREATE TEMP TABLE wide_norms AS SELECT item_id,sum(weight*weight) AS norm_sq,
                sum(weight*weight) FILTER(WHERE message>0) AS contact_norm_sq
            FROM wide_profiles GROUP BY item_id
        """)
    with timed("wide CF/query seeds and all historical seen items"):
        con.execute("""
            CREATE TEMP TABLE wide_seeds AS
            SELECT request_id,anchor_item_id AS seed_item_id,0::BIGINT AS seed_position,
                   microcat_id,region_id FROM requests
            UNION ALL
            SELECT r.request_id,p.item_id,p.position,r.microcat_id,r.region_id
            FROM requests r JOIN personal_items p USING(user_id,microcat_id,region_id)
            WHERE p.position<=5 AND p.item_id<>r.anchor_item_id
        """)
        con.execute("""
            CREATE TEMP TABLE wide_seed_catalog AS
            SELECT DISTINCT seed_item_id,microcat_id,region_id FROM wide_seeds
        """)
        con.execute("""
            CREATE TEMP TABLE wide_seen AS SELECT DISTINCT h.user_id,h.item_id
            FROM history_before_cutoff h SEMI JOIN request_users u USING(user_id)
            WHERE event_type IN ('view','favorite')
        """)
    with timed("wide CF/bounded pair votes"):
        con.execute(f"""
            CREATE TEMP TABLE wide_user_pairs AS
            SELECT a.item_id AS seed_item_id,b.item_id,a.user_id,
                   max(a.weight*b.weight / (1+abs(a.last_time-b.last_time)/259200000000.0)) AS vote
            FROM (SELECT p.* FROM wide_profiles p SEMI JOIN wide_seed_catalog s
                  ON p.item_id=s.seed_item_id AND p.microcat_id=s.microcat_id AND p.region_id=s.region_id) a
            JOIN wide_profiles b USING(user_id,microcat_id,region_id)
            WHERE a.item_id<>b.item_id {'AND b.message>0' if contact_only else ''}
            GROUP BY a.item_id,b.item_id,a.user_id
        """)
        con.execute("DROP TABLE wide_profiles")
        con.execute("""
            CREATE TEMP TABLE wide_pairs AS SELECT seed_item_id,item_id,
                   count(*) AS support,sum(vote) AS dot FROM wide_user_pairs
            GROUP BY seed_item_id,item_id
        """)
        con.execute("DROP TABLE wide_user_pairs")
    with timed("wide CF/cosine neighbors with confidence shrinkage"):
        con.execute(f"""
            CREATE TEMP TABLE wide_neighbors AS
            SELECT p.seed_item_id,p.item_id,p.support,
                   p.dot/sqrt(a.norm_sq*b.{'contact_norm_sq' if contact_only else 'norm_sq'})*p.support/(p.support+2.0) AS score,
                   row_number() OVER(PARTITION BY p.seed_item_id ORDER BY score DESC,p.item_id) AS position
            FROM wide_pairs p JOIN wide_norms a ON p.seed_item_id=a.item_id
            JOIN wide_norms b ON p.item_id=b.item_id
            JOIN wide_seed_catalog s USING(seed_item_id)
            JOIN catalog c ON c.item_id=p.item_id
                AND c.microcat_id=s.microcat_id AND c.region_id=s.region_id
            QUALIFY position <= {int(neighbors)}
        """)
        for table in ("wide_pairs","wide_norms"):
            con.execute(f"DROP TABLE {table}")
    with timed("wide CF/aggregate seeds and separate novel candidates"):
        con.execute("""
            CREATE TEMP TABLE wide_query_scores AS
            SELECT r.request_id,n.item_id,sum(n.score/(1+s.seed_position)) AS score,
                   count(*) AS matched_seeds,max(n.support) AS support
            FROM requests r JOIN wide_seeds s USING(request_id)
            JOIN wide_neighbors n USING(seed_item_id)
            ANTI JOIN blocked b ON b.user_id=r.user_id AND b.item_id=n.item_id
            WHERE n.item_id<>r.anchor_item_id
            GROUP BY r.request_id,n.item_id
        """)
        con.execute("""
            CREATE TEMP TABLE wide_all AS
            SELECT *,row_number() OVER(PARTITION BY request_id ORDER BY score DESC,item_id) AS position
            FROM wide_query_scores QUALIFY position<=1000
        """)
        con.execute("""
            CREATE TEMP TABLE wide_new AS
            SELECT w.*,row_number() OVER(PARTITION BY w.request_id ORDER BY w.score DESC,w.item_id) AS position
            FROM wide_query_scores w JOIN requests r USING(request_id)
            ANTI JOIN wide_seen seen ON seen.user_id=r.user_id AND seen.item_id=w.item_id
            QUALIFY position<=1000
        """)


def diagnostics(con, table, truth, reference):
    qitems=defaultdict(list)
    cursor=con.execute(f"SELECT w.request_id,w.item_id FROM {table} w SEMI JOIN target_queries q USING(request_id) ORDER BY w.request_id,w.position")
    while rows:=cursor.fetchmany(10000):
        for request,item in rows: qitems[request].append(item)
    gains=lambda n:sum(1/math.log2(i+2) for i in range(min(10,n)))
    result={}
    for k in (100,300,1000):
        recall=ndcg=oracle=union_recall=union_oracle=0.
        hit_queries=0
        for request,gt in truth.items():
            items=qitems[request][:k]
            metrics=binary_metrics(items,gt,recall_k=k)
            recall+=metrics[f'recall@{k}'];ndcg+=metrics['ndcg@10']
            hits=len(set(items)&gt);oracle+=gains(hits)/gains(len(gt));hit_queries+=hits>0
            union=set(items)|set(reference.get(request,()))
            hits_union=len(union & gt)
            union_recall+=hits_union/len(gt)
            union_oracle+=gains(hits_union)/gains(len(gt))
        result[k]={'recall':recall/len(truth),'ndcg@10':ndcg/len(truth),
                   'oracle_ndcg@10':oracle/len(truth),'queries_with_hits':hit_queries,
                   'union_with_previous_recall':union_recall/len(truth),
                   'union_with_previous_oracle_ndcg@10':union_oracle/len(truth)}
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    add_resource_arguments(parser)
    parser.add_argument('--cutoff-us',type=int,default=-2*DAY_US)
    parser.add_argument('--contact-only',action='store_true')
    parser.add_argument('--requests-file',type=Path)
    parser.add_argument('--output-dir',type=Path)
    args=parser.parse_args()
    configure_logging()
    start=perf_counter()
    split=args.work_dir/f'validation_{args.cutoff_us}'
    output=args.output_dir or split/('contact_cf' if args.contact_only else 'wide_cf')
    with connect(output,args.memory_limit,args.threads) as con:
        prepare_baseline_context(con,args.data_dir,args.requests_file or split/'requests.parquet',args.cutoff_us,k=100)
        for table in ('item_scores','pool_sizes','candidates'):
            con.execute(f'DROP TABLE {table}')
        prepare_personal(con,args.cutoff_us,materialize_source=False)
        prepare_wide_cf(con,args.cutoff_us,contact_only=args.contact_only)
        if args.requests_file is not None:
            for table in ('wide_all','wide_new'):
                con.execute(f'COPY {table} TO {sql_path(output/(table+".parquet"))} (FORMAT PARQUET,COMPRESSION ZSTD)')
            write_json(output/'metrics.json',{'cutoff_us':args.cutoff_us,'contact_only':args.contact_only,'elapsed_seconds':perf_counter()-start})
            return
        truth=defaultdict(set)
        for request,item in con.execute('SELECT request_id,item_id FROM read_parquet(?)',[str(split/'targets.parquet')]).fetchall():
            truth[request].add(item)
        con.execute('CREATE TEMP TABLE target_queries AS SELECT DISTINCT request_id FROM read_parquet(?)',[str(split/'targets.parquet')])
        reference={request:items for request,items in read_predictions(split/'candidate_pool/selected/candidates.csv') if request in truth} if (split/'candidate_pool/selected/candidates.csv').exists() else {request:items for request,items in read_predictions(split/'candidate_pool/plus_views_medium/candidates.csv') if request in truth}
        report={'cutoff_us':args.cutoff_us,'contact_only':args.contact_only,'positive_queries':len(truth)}
        for table in ('wide_all','wide_new'):
            report[table]=diagnostics(con,table,truth,reference)
            con.execute(f'COPY {table} TO {sql_path(output/(table+".parquet"))} (FORMAT PARQUET,COMPRESSION ZSTD)')
        report['elapsed_seconds']=round(perf_counter()-start,3)
        write_json(output/'metrics.json',report)
        LOGGER.info('Wide CF diagnostics: %s',report)


if __name__=='__main__':
    main()
