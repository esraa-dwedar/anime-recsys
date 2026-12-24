# Cell 2
import os, sys, subprocess, importlib.util, shutil, json, time, math, hashlib, random, platform, traceback, csv, gc, statistics, socket
from pathlib import Path
from datetime import datetime, timezone
PROFILE = "full"  # smoke | development | full
RUN_TUNING = True
RUN_SCALABILITY = True
RUN_ADVANCED = True
RUN_LEARNING_CURVES = True  # additional measured refits on bounded subsets
RUN_DASHBOARD_TEST = False  # optional Streamlit AppTest; enable for submission verification
TUNING_TRAIN_LIMIT = 1000000  # full profile tuning on a nested subset; None = full training pool
SEED = 42
DATASET = Path('/kaggle/input/datasets/CooperUnion/anime-recommendations-database')
WORK = Path('/kaggle/working') if Path('/kaggle').exists() else Path.cwd()
OUT = WORK / 'animespark_v3' / PROFILE
PROFILES = {
 'smoke': dict(limit=30000, users=60, negatives=50, cf_cap=18, cf_neighbors=20, rank=8, iterations=3, parts=8, bench_sizes=[5000,15000,30000], repeats=1, tune_users=40),
 'development': dict(limit=1000000, users=500, negatives=250, cf_cap=35, cf_neighbors=40, rank=20, iterations=8, parts=32, bench_sizes=[100000,500000,1000000], repeats=1, tune_users=250),
 'full': dict(limit=None, users=2000, negatives=500, cf_cap=100, cf_neighbors=100, rank=50, iterations=20, parts=64, bench_sizes=[100000,500000,1000000,2000000,5000000], repeats=2, tune_users=500),
}
CFG = PROFILES[PROFILE]
assert PROFILE in PROFILES
random.seed(SEED)
for sub in ['tables','figures','data','models','recommendations','checkpoints','dashboard','report','logs','splits']:
 (OUT/sub).mkdir(parents=True,exist_ok=True)
if importlib.util.find_spec('pyspark') is None:
 subprocess.check_call([sys.executable,'-m','pip','install','-q','pyspark==3.5.4'])
assert shutil.which('java'), 'Java 17 or a Spark-compatible Java runtime is required.'
print(subprocess.run(['java','-version'],capture_output=True,text=True).stderr)
# local[*] may over-subscribe Kaggle CPU; explicit bound is safer.
CORES = min(4, os.cpu_count() or 2)
try:
 import psutil
 RAM_GB=psutil.virtual_memory().total/2**30
except ImportError:
 RAM_GB=12
DRIVER_GB=max(2,min(8,int(RAM_GB*0.50)))
os.environ.setdefault('SPARK_LOCAL_IP','127.0.0.1')
os.environ.setdefault('PYSPARK_SUBMIT_ARGS',f'--driver-memory {DRIVER_GB}g pyspark-shell')
from pyspark.sql import SparkSession, functions as F, types as T, Window
from pyspark import StorageLevel
from pyspark.ml.recommendation import ALS, ALSModel
from pyspark.ml.feature import CountVectorizer, CountVectorizerModel, IDF, Normalizer, IDFModel
from pyspark.ml.linalg import SparseVector
import pyspark, numpy as np, matplotlib.pyplot as plt
spark=(SparkSession.builder.master(f'local[{CORES}]').appName('AnimeSpark')
 .config('spark.sql.shuffle.partitions',CFG['parts'])
 .config('spark.sql.adaptive.enabled','true')
 .config('spark.sql.parquet.compression.codec','snappy')
 .config('spark.driver.maxResultSize','1g')
 .config('spark.sql.crossJoin.enabled','true').getOrCreate())
spark.sparkContext.setLogLevel('WARN')
spark.sparkContext.setCheckpointDir(str(OUT/'checkpoints'))
assert spark.range(10).count()==10
START=time.perf_counter(); EVENTS=[]; TABLES={}; METRICS=[]; TIMINGS=[]; PHASE_STATUS={}

def event(phase,status,**kw):
 row={'phase':phase,'status':status,**kw}; EVENTS.append(row); PHASE_STATUS[phase]=status
 (OUT/'logs'/'events.json').write_text(json.dumps(EVENTS,indent=2,default=str)); print(row)

def jsonsave(name,obj):
 (OUT/name).write_text(json.dumps(obj,indent=2,default=str))

def stable(df):
 # Disk-backed checkpoint truncates iterative Spark plans; not a model artifact.
 return df.checkpoint(eager=True)

def persist(df):
 d=df.persist(StorageLevel.MEMORY_AND_DISK); d.count(); return d

def write_pq(df, path):
 df.write.mode('overwrite').parquet(str(OUT/path))

def export(df,name,limit=None):
 # Only bounded summary tables are collected for rendering. Large results remain Parquet.
 if limit is not None: df=df.limit(limit)
 tmp=OUT/'tables'/('_spark_'+name)
 df.coalesce(1).write.mode('overwrite').option('header',True).csv(str(tmp))
 shutil.copyfile(next(tmp.glob('part-*.csv')),OUT/'tables'/f'{name}.csv'); shutil.rmtree(tmp)
 TABLES[name]=str(OUT/'tables'/f'{name}.csv')
 return df

def records_table(rows,name):
 # Rows are small driver-side measured statistics, not raw dataset records.
 if not rows: return
 keys=list(dict.fromkeys(k for r in rows for k in r))
 with (OUT/'tables'/f'{name}.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
 TABLES[name]=str(OUT/'tables'/f'{name}.csv')

def timed(fn):
 t=time.perf_counter(); result=fn(); return result,time.perf_counter()-t

def readrows(name):
 p=OUT/'tables'/f'{name}.csv'
 return list(csv.DictReader(p.open())) if p.exists() else []

def bar(name,labels,values,ylabel,title):
 plt.figure(figsize=(9,4.6)); plt.bar([str(x) for x in labels],values);plt.ylabel(ylabel);plt.title(title);plt.xticks(rotation=40,ha='right');plt.tight_layout();plt.savefig(OUT/'figures'/f'{name}.png',dpi=160);plt.close()

def line(name,series,xlabel,ylabel,title,logx=False):
 plt.figure(figsize=(9,4.8))
 for label,x,y in series: plt.plot(x,y,marker='o',label=label)
 if logx: plt.xscale('log')
 plt.xlabel(xlabel);plt.ylabel(ylabel);plt.title(title);plt.legend();plt.grid(alpha=.2);plt.tight_layout();plt.savefig(OUT/'figures'/f'{name}.png',dpi=160);plt.close()

def plot_table(df,name,x,y,title,limit=25):
 rows=df.limit(limit).collect();bar(name,[r[x] for r in rows],[float(r[y] or 0) for r in rows],y,title)
manifest={'profile':PROFILE,'seed':SEED,'config':CFG,'python':sys.version,'spark':pyspark.__version__,'platform':platform.platform(),'cores':CORES,'ram_gb':RAM_GB,'driver_gb':DRIVER_GB,'start_utc':datetime.now(timezone.utc).isoformat(),'dataset_source':'https://www.kaggle.com/datasets/CooperUnion/anime-recommendations-database','switches':{'tuning':RUN_TUNING,'scalability':RUN_SCALABILITY,'advanced':RUN_ADVANCED,'learning_curves':RUN_LEARNING_CURVES},'tuning_train_limit':TUNING_TRAIN_LIMIT}
jsonsave('logs/manifest.json',manifest)
(OUT/'requirements.txt').write_text('pyspark=='+pyspark.__version__+'\nmatplotlib\nnumpy\nstreamlit\npython-pptx\n')
(OUT/'.gitignore').write_text('data/\nmodels/\ncheckpoints/\n*.zip\n.env\n__pycache__/\n')
event('P00','executed',cores=CORES,ram_gb=RAM_GB)
V1_REFERENCE = [{'model': 'Popularity', 'rmse': 1.6194205439750609, 'mae': 1.2334845111246184, 'rating_n': 1245336, 'native_rating_coverage': 0.8952387146922598, 'precision': 0.24670000000000114, 'recall': 0.32528044633920605, 'ndcg': 0.37387704900407953, 'users': 2000, 'native_topk_coverage': 1.0, 'common_n': 821051, 'common_rmse': 1.5022911719516598, 'common_mae': 1.1513217768774076, 'ndcg_delta': 0.0, 'ndcg_relative_pct': 0.0, 'fit_seconds': 0.9706771230000868, 'ranking_score_seconds': 3.2690027040000587}, {'model': 'Item CF', 'rmse': 1.5704094900847398, 'mae': 1.157415395765844, 'rating_n': 1245336, 'native_rating_coverage': 0.6593064040548093, 'precision': 0.0532999999999996, 'recall': 0.110995167513026, 'ndcg': 0.09358385517892738, 'users': 2000, 'native_topk_coverage': 0.9624999999999999, 'common_n': 821051, 'common_rmse': 1.4211842301079132, 'common_mae': 1.0359522602381903, 'ndcg_delta': -0.28029319382515216, 'ndcg_relative_pct': -74.96935010367372, 'fit_seconds': 33.625153585000135, 'ranking_score_seconds': 10.94325369299986}, {'model': 'ALS', 'rmse': 2.2127735725677913, 'mae': 1.556885015321246, 'rating_n': 1245336, 'native_rating_coverage': 0.8952387146922598, 'precision': 0.17690000000000078, 'recall': 0.23597430539596156, 'ndcg': 0.26675750873834325, 'users': 2000, 'native_topk_coverage': 1.0, 'common_n': 821051, 'common_rmse': 1.6042307963953029, 'common_mae': 1.2023630234900453, 'ndcg_delta': -0.10711954026573628, 'ndcg_relative_pct': -28.651007209743824, 'fit_seconds': 1234.131984533, 'ranking_score_seconds': 11.19172896300006}, {'model': 'Content', 'rmse': 1.3135011517083488, 'mae': 1.0013665058037455, 'rating_n': 1245336, 'native_rating_coverage': 0.9999205033822197, 'precision': 0.17065000000000002, 'recall': 0.23081530085691995, 'ndcg': 0.2527295852112234, 'users': 2000, 'native_topk_coverage': 0.996, 'common_n': 821051, 'common_rmse': 1.3018828314156872, 'common_mae': 0.9974830936111783, 'ndcg_delta': -0.12114746379285612, 'ndcg_relative_pct': -32.40302236137909, 'fit_seconds': 12.595067485000072, 'ranking_score_seconds': 11.471122922000177}]
records_table(V1_REFERENCE,'v1_reference_measured_results')


# Cell 4
def locate(name):
 if (DATASET/name).is_file(): return DATASET/name
 candidates=[]
 for root in [DATASET.parent,Path('/kaggle/input')]:
  if root.exists(): candidates.extend(p for p in root.rglob(name) if 'anime-recommendations-database' in str(p).lower())
 if candidates: return sorted(set(candidates),key=lambda p:(len(str(p)),str(p)))[0]
 raise FileNotFoundError(f'{name} not found; attach the Anime Recommendations Database: {DATASET}')
RFILE,AFILE=locate('rating.csv'),locate('anime.csv')
rs=T.StructType([T.StructField('user_id',T.IntegerType()),T.StructField('anime_id',T.IntegerType()),T.StructField('rating',T.DoubleType())])
aschema=T.StructType([T.StructField('anime_id',T.IntegerType()),T.StructField('name',T.StringType()),T.StructField('genre',T.StringType()),T.StructField('type',T.StringType()),T.StructField('episodes',T.StringType()),T.StructField('published_rating',T.DoubleType()),T.StructField('members',T.LongType())])
def load_csv(path,schema): return spark.read.option('header',True).option('mode','PERMISSIVE').schema(schema).csv(str(path))
raw_r=load_csv(RFILE,rs);raw_a=load_csv(AFILE,aschema)
raw_n=raw_r.count(); raw_a_n=raw_a.count()
assert raw_n>=1000000,'The attached source does not meet course size requirement.'
source_summary=raw_r.agg(F.count('*').alias('records'),F.countDistinct('user_id').alias('users'),F.countDistinct('anime_id').alias('rated_items')).first().asDict()
source_summary.update(metadata_rows=raw_a_n,ratings_path=str(RFILE),metadata_path=str(AFILE),rating_csv_bytes=RFILE.stat().st_size,anime_csv_bytes=AFILE.stat().st_size)
records_table([source_summary],'dataset_source')
def filehash(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(2**20),b''): h.update(chunk)
 return h.hexdigest()
manifest['inputs']={str(p):{'sha256':filehash(p),'bytes':p.stat().st_size} for p in [RFILE,AFILE]}
manifest['dataset_version']='fingerprinted files; Kaggle version number not exposed by CSV';manifest['usage_conditions']='Verify Kaggle dataset license/terms on source page before redistribution; raw dataset not packaged.'
jsonsave('logs/manifest.json',manifest)
raw_r.printSchema();raw_a.printSchema();print(source_summary)
event('P01','executed',raw_records=raw_n)

# Cell 6
def missing(df,label):
 r=df.agg(*[F.sum(F.when(F.col(c).isNull() | (F.trim(F.col(c).cast('string'))==''),1).otherwise(0)).alias(c) for c in df.columns]).first().asDict()
 return [{'table':label,'column':k,'missing':v} for k,v in r.items()]
records_table(missing(raw_r,'ratings')+missing(raw_a,'anime'),'missing_values')
valid_ids=raw_r.filter((F.col('user_id')>0)&(F.col('anime_id')>0))
valid=valid_ids.filter((F.col('rating')==-1)|F.col('rating').between(1,10))
# Metadata duplicates: deterministic preference for more complete rows, then lexical tie-break.
meta_w=Window.partitionBy('anime_id').orderBy(F.col('name').isNotNull().desc(),F.col('genre').isNotNull().desc(),F.coalesce('name',F.lit('')).asc(),F.coalesce('genre',F.lit('')).asc(),F.coalesce('type',F.lit('')).asc(),F.coalesce('episodes',F.lit('')).asc(),F.coalesce('published_rating',F.lit(-1.)).asc(),F.coalesce('members',F.lit(-1)).asc())
meta=raw_a.filter(F.col('anime_id')>0).withColumn('_row',F.row_number().over(meta_w)).filter('_row=1').drop('_row')
meta=meta.select('anime_id',F.coalesce(F.col('name'),F.concat(F.lit('Anime '),F.col('anime_id'))).alias('name'),F.lower(F.coalesce(F.col('genre'),F.lit('unknown'))).alias('genre'),F.lower(F.coalesce(F.col('type'),F.lit('unknown'))).alias('type'),F.when(F.trim('episodes').rlike(r'^[0-9]+$'),F.col('episodes').cast('int')).alias('episodes'))
meta=meta.withColumn('genres',F.array_distinct(F.transform(F.split('genre',','),lambda x:F.trim(x)))).withColumn('genres',F.filter('genres',lambda x:x!='')).withColumn('genres',F.when(F.size('genres')==0,F.array(F.lit('unknown'))).otherwise(F.col('genres')))
meta=persist(meta)
explicit=valid.filter(F.col('rating').between(1,10)); implicit=valid.filter('rating = -1').select('user_id','anime_id').distinct()
dedup=explicit.groupBy('user_id','anime_id').agg(F.avg('rating').alias('rating'))
implicit=implicit.join(dedup.select('user_id','anime_id'),['user_id','anime_id'],'left_anti').join(meta.select('anime_id'),'anime_id','left_semi')
clean=persist(dedup.join(meta.select('anime_id'),'anime_id','left_semi').select('user_id','anime_id','rating'))
clean_n=clean.count(); assert clean_n>=1000000, 'Fewer than one million usable explicit interactions.'
audit=[('raw',raw_n),('valid_ids',valid_ids.count()),('valid_ratings_including_minus1',valid.count()),('explicit_only',explicit.count()),('deduplicated_explicit',dedup.count()),('metadata_matched_explicit',clean_n)]
records_table([{'step':k,'records':v,'removed_from_previous':audit[i-1][1]-v if i else 0} for i,(k,v) in enumerate(audit)],'cleaning_audit')
records_table([{'implicit_only_unique_matched':implicit.count(),'metadata_unique':meta.count(),'metadata_removed':raw_a_n-meta.count()}],'cleaning_other')
write_pq(implicit,'data/implicit_only');write_pq(meta,'data/anime_clean')
# Deterministic nested samples by hash fraction; approximate targets, exact actual counts recorded.
def sample_target(df,target,total):
 if target is None or target>=total: return df
 threshold=int(target/total*100000000)
 return df.filter(F.pmod(F.xxhash64('user_id','anime_id',F.lit(SEED)),F.lit(100000000))<threshold)
active=persist(sample_target(clean,CFG['limit'],clean_n));active_n=active.count()
assert active_n>0
print('Clean full:',clean_n,'profile records:',active_n)
event('P02','executed',clean_records=clean_n,profile_records=active_n)

# Cell 8
storage=[];WRITE_STATS=[]
def diskbytes(p): return sum(x.stat().st_size for x in p.rglob('*') if x.is_file())
for name,df in [('ratings_raw',raw_r),('anime_raw',raw_a),('ratings_clean',clean)]:
 _,seconds=timed(lambda:write_pq(df,'data/'+name));WRITE_STATS.append(dict(table=name,format='Parquet',write_seconds=seconds,bytes=diskbytes(OUT/'data'/name)));print(name,seconds)
records_table(WRITE_STATS,'parquet_write_times')
for fmt,p,schema in [('CSV',RFILE,rs),('Parquet',OUT/'data/ratings_raw',None)]:
 for rep in range(CFG['repeats']):
  reader=lambda:load_csv(p,schema) if fmt=='CSV' else spark.read.parquet(str(p))
  # Sum forces rating column read rather than metadata-only count optimization.
  _,read_s=timed(lambda:reader().agg(F.count('*'),F.sum('rating'),F.sum('user_id'),F.sum('anime_id')).collect())
  _,query_s=timed(lambda:reader().filter('rating >= 8').agg(F.avg('rating')).collect())
  storage.append(dict(format=fmt,repeat=rep+1,bytes=p.stat().st_size if p.is_file() else diskbytes(p),read_seconds=read_s,query_seconds=query_s))
records_table(storage,'storage_comparison')
# Roundtrip integrity on full cleaned data via symmetric multiset difference.
reloaded=spark.read.parquet(str(OUT/'data/ratings_clean')).select(*clean.columns)
assert reloaded.count()==clean_n
assert clean.exceptAll(reloaded).limit(1).count()==0 and reloaded.exceptAll(clean).limit(1).count()==0
# Compare write layouts on active data; partition by low-cardinality rating bucket only for investigation.
layout=[]
for n_parts in sorted(set([max(2,CFG['parts']//2),CFG['parts']])):
 p=OUT/'data'/f'layout_{n_parts}'
 _,s=timed(lambda:active.repartition(n_parts).write.mode('overwrite').parquet(str(p)))
 layout.append(dict(partitions=n_parts,seconds=s,bytes=diskbytes(p),files=len(list(p.glob('part-*')))))
 shutil.rmtree(p)
records_table(layout,'parquet_layout')
for key,metric in [('F21','bytes'),('F22','read_seconds')]:
 bar(key,['CSV','Parquet'],[statistics.mean(r[metric] for r in storage if r['format']==f) for f in ['CSV','Parquet']],metric,'CSV vs Parquet')
event('P03','executed')

# Cell 10
user_counts=active.groupBy('user_id').count();item_counts=active.groupBy('anime_id').count()
nu=user_counts.count();ni=item_counts.count();sparsity=1-active_n/(nu*ni)
records_table([dict(records=active_n,users=nu,items=ni,sparsity=sparsity,full_clean_records=clean_n)],'dataset_profile')
ratings_dist=active.groupBy(F.round('rating',1).alias('rating')).count().orderBy('rating');export(ratings_dist,'rating_distribution');plot_table(ratings_dist,'F01','rating','count','Rating distribution',100)
def logbins(df): return df.groupBy(F.floor(F.log2('count')).cast('int').alias('log2_count')).count().orderBy('log2_count')
for d,name,fig in [(user_counts,'user_activity','F02'),(item_counts,'item_popularity','F03')]:
 b=logbins(d);export(b,name);plot_table(b,fig,'log2_count','count',name)
 export(d.orderBy(F.desc('count')).limit(20),name+'_top20');export(d.orderBy('count').limit(20),name+'_bottom20')
pop20=item_counts.join(meta.select('anime_id','name'),'anime_id').orderBy(F.desc('count'), 'anime_id').limit(20);export(pop20,'top_anime');plot_table(pop20,'F04','name','count','Top anime by interactions',20)
genres=meta.select(F.explode('genres').alias('genre')).groupBy('genre').count().orderBy(F.desc('count'));export(genres,'genres');plot_table(genres,'F05','genre','count','Genre frequency')
types=meta.groupBy('type').count().orderBy(F.desc('count'));export(types,'types');plot_table(types,'F06','type','count','Anime type')
episodes=meta.withColumn('bucket',F.when(F.col('episodes').isNull(),'unknown').when(F.col('episodes')==1,'1').when(F.col('episodes')<=13,'2-13').when(F.col('episodes')<=26,'14-26').when(F.col('episodes')<=52,'27-52').otherwise('53+')).groupBy('bucket').count().orderBy('bucket');export(episodes,'episodes');plot_table(episodes,'F07','bucket','count','Episode counts')
joined=active.join(meta.select('anime_id','genres','type'),'anime_id')
by_genre=joined.select('rating',F.explode('genres').alias('genre')).groupBy('genre').agg(F.avg('rating').alias('mean_rating'),F.count('*').alias('n')).orderBy(F.desc('n'));export(by_genre,'rating_by_genre');plot_table(by_genre,'F08','genre','mean_rating','Mean rating by genre')
export(joined.groupBy('type').agg(F.avg('rating').alias('mean_rating'),F.count('*').alias('n')),'rating_by_type')
bar('F09',['observed','missing'],[1-sparsity,sparsity],'Fraction','User-item matrix sparsity')
topn=max(1,int(ni*.1));topshare=item_counts.orderBy(F.desc('count')).limit(topn).agg(F.sum('count')).first()[0]/active_n
records_table([dict(top_10pct_item_interaction_share=topshare,users=nu,items=ni)],'popularity_concentration')
event('P04','executed')

# Cell 12
KEY=['user_id','anime_id']; KS=[5,10,20]; REL=8.0; PRIMARY_K=10
MODELS=['Popularity','Item CF','ALS','Content']
def split_data(df):
 w=Window.partitionBy('user_id').orderBy(F.xxhash64('anime_id',F.lit(SEED)),'anime_id')
 counts=Window.partitionBy('user_id')
 d=df.withColumn('_rn',F.row_number().over(w)).withColumn('_n',F.count('*').over(counts))
 # Preserve at least one train rating; for users with >=3, keep validation and test when possible.
 nt=F.when(F.col('_n')>=2,F.greatest(F.lit(1),F.floor(F.col('_n')*.2))).otherwise(0)
 nv=F.when(F.col('_n')>=3,F.greatest(F.lit(1),F.floor((F.col('_n')-nt)*.2))).otherwise(0)
 return d.withColumn('split',F.when(F.col('_rn')<=nt,'test').when(F.col('_rn')<=nt+nv,'validation').otherwise('train')).drop('_rn','_n')
assign=stable(split_data(active));write_pq(assign,'splits/assignments')
tr=persist(assign.filter("split='train'").drop('split'));va=persist(assign.filter("split='validation'").drop('split'));te=persist(assign.filter("split='test'").drop('split'))
assert tr.count()+va.count()+te.count()==active_n
assert assign.groupBy(*KEY).count().filter('count > 1').limit(1).count()==0
for a,b in [(tr,va),(tr,te),(va,te)]: assert a.join(b,KEY,'inner').limit(1).count()==0
export(assign.groupBy('split').count(),'split_counts')

def cohort(target,max_users,require_relevant=True):
 u=target.filter(F.col('rating')>=REL) if require_relevant else target
 return u.select('user_id').distinct().orderBy(F.xxhash64('user_id',F.lit(SEED)),'user_id').limit(max_users)
# Candidate catalog is all metadata, including items absent from training; deterministic indexing.
# Sampling uses a pseudo-random hash of (user, draw), oversampling to reduce collisions.
cat=stable(meta.select('anime_id').withColumn('idx',(F.row_number().over(Window.orderBy(F.xxhash64('anime_id',F.lit(SEED)),'anime_id'))-1).cast('long')))
CAT_N=cat.count()
def candidates(train,target,users,negatives=CFG['negatives'],exclude=None):
 users=users.select('user_id').distinct()
 truth=target.join(users,'user_id','left_semi').select(*KEY,'rating')
 seen=train.join(users,'user_id','left_semi').select(*KEY)
 draws=users.withColumn('draw',F.explode(F.sequence(F.lit(0),F.lit(max(2,negatives*4)-1))))
 draws=draws.withColumn('idx',F.pmod(F.xxhash64('user_id','draw',F.lit(SEED)),F.lit(CAT_N)))
 neg=draws.join(F.broadcast(cat),'idx').select(*KEY).distinct().join(seen,KEY,'left_anti').join(truth.select(*KEY),KEY,'left_anti')
 if exclude is not None:neg=neg.join(exclude.select(*KEY),KEY,'left_anti')
 nw=Window.partitionBy('user_id').orderBy(F.xxhash64('user_id','anime_id',F.lit(SEED+1)),'anime_id')
 neg=neg.withColumn('_r',F.row_number().over(nw)).filter(F.col('_r')<=negatives).drop('_r').withColumn('rating',F.lit(None).cast('double'))
 out=stable(truth.unionByName(neg).join(seen,KEY,'left_anti').withColumn('relevant',F.when(F.col('rating')>=REL,1).otherwise(0)))
 return out
val_users=cohort(va,CFG['tune_users']);val_cand=candidates(tr,va,val_users)
assert val_cand.count()>0,'Profile too small for validation cohort.'
# Test candidate generation occurs only after configurations are locked (P12).
export(val_cand.groupBy('user_id').agg(F.count('*').alias('candidates'),F.sum('relevant').alias('relevant')).agg(F.count('*').alias('users'),F.avg('candidates').alias('avg_candidates'),F.min('candidates').alias('min_candidates')),'validation_candidates')
event('P05','executed')

# Cell 14
# Publication-ready preprocessing plots — measured from Spark aggregates only.
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.16,'figure.dpi':120})
COLORS={'Popularity':'#465b73','Item CF':'#3678b5','ALS':'#d38737','Content':'#23877b'}
def finish_fig(name):
 plt.tight_layout();plt.savefig(OUT/'figures'/f'{name}.png',dpi=200,bbox_inches='tight');plt.savefig(OUT/'figures'/f'{name}.svg',bbox_inches='tight');plt.close()
def nice_bar(name,labels,vals,y,title,colors=None,log=False):
 plt.figure(figsize=(9,4.7));plt.bar(list(map(str,labels)),vals,color=colors or '#3678b5');plt.ylabel(y);plt.title(title);plt.xticks(rotation=30,ha='right');
 if log:plt.yscale('symlog',linthresh=1)
 finish_fig(name)
steps=[x[0] for x in audit];counts=[x[1] for x in audit]
nice_bar('PRE01_cleaning_funnel',steps,counts,'Records','Data cleaning: retained interactions')
nice_bar('PRE02_removed_by_stage',steps[1:],[a-b for a,b in zip(counts,counts[1:])],'Removed records','Records removed at each cleaning step',log=True)
miss=missing(raw_r,'ratings')+missing(raw_a,'anime');miss_clean=missing(clean,'ratings_clean')+missing(meta,'anime_clean')
records_table(miss+miss_clean,'preprocessing_missing_before_after')
nice_bar('PRE03_missing_raw',[r['table']+'.'+r['column'] for r in miss],[r['missing'] or 0 for r in miss],'Missing values','Missing values before cleaning',log=True)
nice_bar('PRE04_missing_clean',[r['table']+'.'+r['column'] for r in miss_clean],[r['missing'] or 0 for r in miss_clean],'Missing values','Missing values after cleaning',log=True)
# Explicit vs implicit vs invalid, mutually exclusive on raw rows.
explicit_n=explicit.count();implicit_raw_n=valid.filter('rating=-1').count();invalid_n=raw_n-explicit_n-implicit_raw_n
records_table([{'category':k,'records':v} for k,v in [('explicit valid',explicit_n),('unrated -1',implicit_raw_n),('invalid',invalid_n)]],'preprocessing_rating_classes')
nice_bar('PRE05_rating_classes',['Explicit valid','Unrated (-1)','Invalid'],[explicit_n,implicit_raw_n,invalid_n],'Records','Raw interaction status')
sp=assign.groupBy('split').agg(F.count('*').alias('records'),F.countDistinct('user_id').alias('users'),F.countDistinct('anime_id').alias('items')).collect();records_table([r.asDict() for r in sp],'split_detailed')
nice_bar('PRE06_split',[r['split'] for r in sp],[r['records'] for r in sp],'Records','Actual shared train/validation/test sizes')
bef=raw_r.filter(F.col('rating').between(1,10)).groupBy(F.round('rating').cast('int').alias('rating')).count();aft=clean.groupBy(F.round('rating').cast('int').alias('rating')).count();bd={r.rating:r['count'] for r in bef.collect()};ad={r.rating:r['count'] for r in aft.collect()};levels=list(range(1,11));records_table([{'rating':i,'before':bd.get(i,0),'after':ad.get(i,0)} for i in levels],'preprocessing_rating_before_after')
plt.figure(figsize=(8,4.5));plt.plot(levels,[bd.get(i,0)/sum(bd.values()) for i in levels],marker='o',label='Raw explicit');plt.plot(levels,[ad.get(i,0)/sum(ad.values()) for i in levels],marker='s',label='Cleaned');plt.xlabel('Rounded rating');plt.ylabel('Fraction');plt.title('Rating distribution before and after cleaning');plt.legend();finish_fig('PRE07_rating_shift')
store=readrows('storage_comparison');print('Storage table fields:',list(store[0]) if store else [])
# EDA extras: all original nine EDA figures remain; additionally report long-tail concentration.
poprows=[r['count'] for r in item_counts.select('count').collect()];p=np.sort(np.array(poprows,dtype=float));lorenz=np.r_[0,np.cumsum(p)/p.sum()];x=np.linspace(0,1,len(lorenz));gini=float(1-2*np.trapz(lorenz,x)) if hasattr(np,'trapz') else float(1-2*np.trapezoid(lorenz,x))
plt.figure(figsize=(6,5));plt.plot(x,lorenz,label=f'Item popularity (Gini={gini:.3f})');plt.plot([0,1],[0,1],'--',label='Equality');plt.xlabel('Cumulative fraction of items');plt.ylabel('Cumulative fraction of ratings');plt.legend();plt.title('Long-tail concentration');finish_fig('EDA10_lorenz')
records_table([{'gini':gini,'top_10pct_share':topshare}],'eda_concentration')
rt=readrows('rating_by_type');nice_bar('EDA11_mean_rating_by_type',[r['type'] for r in rt],[float(r['mean_rating']) for r in rt],'Mean rating','Mean rating by anime type')
# Genre co-occurrence matrix, catalog-level (bounded number of genres).
major=[r.genre for r in genres.limit(12).collect()];gidx={g:i for i,g in enumerate(major)};mat=np.zeros((len(major),len(major)))
gp=meta.select('anime_id',F.explode('genres').alias('g')).filter(F.col('g').isin(major));g1=gp.alias('a');g2=gp.alias('b')
for r in g1.join(g2,F.col('a.anime_id')==F.col('b.anime_id')).groupBy(F.col('a.g').alias('g1'),F.col('b.g').alias('g2')).count().collect():mat[gidx[r.g1],gidx[r.g2]]=r['count']
records_table([{'genre1':a,'genre2':b,'count':int(mat[i,j])} for i,a in enumerate(major) for j,b in enumerate(major)],'eda_genre_cooccurrence')
plt.figure(figsize=(8,6));plt.imshow(mat,cmap='Blues');plt.colorbar(label='Catalog items');plt.xticks(range(len(major)),major,rotation=45,ha='right');plt.yticks(range(len(major)),major);plt.title('Genre co-occurrence');finish_fig('EDA12_genre_cooccurrence')


# Cell 16
# Training-only statistics and regularized alternating user/item bias estimates.
BIAS_REG=10.0
NEG_REL=5.0
CONTENT_NEG_WEIGHT=0.5

def train_stats(train):
 g=float(train.agg(F.avg('rating')).first()[0] or 5.5)
 stats=stable(train.groupBy('anime_id').agg(F.count('*').alias('pop_count'),F.avg('rating').alias('item_mean'),F.sum((F.col('rating')>=REL).cast('long')).alias('positive_count')))
 return g,stats

def bias_stats(train,g):
 ub=train.groupBy('user_id').agg((F.sum(F.col('rating')-g)/(F.count('*')+BIAS_REG)).alias('user_bias'))
 ib=train.join(ub,'user_id').groupBy('anime_id').agg((F.sum(F.col('rating')-g-F.col('user_bias'))/(F.count('*')+BIAS_REG)).alias('item_bias'))
 ub=stable(train.join(ib,'anime_id').groupBy('user_id').agg((F.sum(F.col('rating')-g-F.col('item_bias'))/(F.count('*')+BIAS_REG)).alias('user_bias')))
 return ub,stable(ib)

def add_bias(p,ub,ib,g):
 return p.join(ub,'user_id','left').join(ib,'anime_id','left').fillna(0.,subset=['user_bias','item_bias']).withColumn('baseline',F.lit(g)+F.col('user_bias')+F.col('item_bias'))

def prepared(train):
 g,stats=train_stats(train); ub,ib=bias_stats(train,g)
 return g,stats,ub,ib,stable(add_bias(train,ub,ib,g).withColumn('residual',F.col('rating')-F.col('baseline')))

# Cache only the current tuning training set, not final or scalability data.
TUNE_PREP=None;TUNE_TRAIN=None;TUNE_CF=None

def prep_for(train):
 return TUNE_PREP if train is TUNE_TRAIN and TUNE_PREP is not None else prepared(train)

def model_pop(train,cfg):
 g,stats=train_stats(train) if train is not TUNE_TRAIN or TUNE_PREP is None else TUNE_PREP[:2]
 return {'name':'Popularity','global':g,'stats':stats,'config':cfg}

def popscore(m,pairs):
 p=pairs.join(m['stats'],'anime_id','left');g=m['global'];c=m['config'];prior=c['prior']
 bayes=(F.col('pop_count')*F.col('item_mean')+prior*g)/(F.col('pop_count')+prior)
 count=F.col('positive_count') if c['strategy']=='positive_count' else F.col('pop_count')
 rank=F.col('positive_count').cast('double') if c['strategy']=='positive_count' else bayes
 return p.select(*KEY,F.when(count>=c['support'],rank).alias('native_rank'),F.when(F.col('pop_count')>0,bayes).alias('native_rating'))
BASE_CONFIG={'Popularity':{'strategy':'bayesian','prior':20,'support':1},'Item CF':{'similarity':'adjusted_cosine','neighbors':100,'active_neighbors':20,'support':3,'shrinkage':10.0,'cap':100},'ALS':{'rank':50,'reg':.1,'iterations':20,'feedback':'explicit','alpha':10.0},'Content':{'features':'combined','dim':256,'weight':'rating','negative_weight':CONTENT_NEG_WEIGHT,'genre_weight':2.,'type_weight':1.,'episode_weight':.5}}


# Cell 18
def cf_statistics(train):
 # Use full user means before deterministic history truncation.
 means=train.groupBy('user_id').agg(F.avg('rating').alias('user_mean'))
 w=Window.partitionBy('user_id').orderBy(F.xxhash64('anime_id',F.lit(SEED+2)),'anime_id')
 h=stable(train.join(means,'user_id').withColumn('_r',F.row_number().over(w)).filter(F.col('_r')<=100).drop('_r').withColumn('centered',F.col('rating')-F.col('user_mean')))
 counts=h.groupBy('anime_id').count()
 a=h.alias('a');bb=h.alias('b')
 co=a.join(bb,(F.col('a.user_id')==F.col('b.user_id'))&(F.col('a.anime_id')<F.col('b.anime_id'))).select(F.col('a.anime_id').alias('i'),F.col('b.anime_id').alias('j'),F.col('a.rating').alias('x'),F.col('b.rating').alias('y'),F.col('a.centered').alias('cx'),F.col('b.centered').alias('cy'))
 s=co.groupBy('i','j').agg(F.count('*').alias('n'),F.sum(F.col('x')*F.col('y')).alias('xy'),F.sum(F.col('x')**2).alias('xx'),F.sum(F.col('y')**2).alias('yy'),F.sum('x').alias('sx'),F.sum('y').alias('sy'),F.sum(F.col('cx')*F.col('cy')).alias('cxy'),F.sum(F.col('cx')**2).alias('cxx'),F.sum(F.col('cy')**2).alias('cyy')).filter('n>=3')
 return stable(s.join(counts.select(F.col('anime_id').alias('i'),F.col('count').alias('ni')),'i').join(counts.select(F.col('anime_id').alias('j'),F.col('count').alias('nj')),'j'))

def model_cf(train,cfg):
 g,stats,ub,ib,res=prep_for(train)
 s=TUNE_CF if train is TUNE_TRAIN and TUNE_CF is not None else cf_statistics(train)
 s=s.filter(F.col('n')>=cfg['support'])
 if cfg['similarity']=='pearson':
  den=F.sqrt(F.greatest(F.lit(0.),F.col('xx')-F.col('sx')**2/F.col('n'))*F.greatest(F.lit(0.),F.col('yy')-F.col('sy')**2/F.col('n')));num=F.col('xy')-F.col('sx')*F.col('sy')/F.col('n')
 elif cfg['similarity']=='adjusted_cosine':den=F.sqrt(F.col('cxx')*F.col('cyy'));num=F.col('cxy')
 else:den=F.sqrt(F.col('ni')*F.col('nj'));num=F.col('n')
 sim=s.withColumn('sim',F.when(den>1e-12,num/den)*F.col('n')/(F.col('n')+cfg['shrinkage'])).filter(F.col('sim')>0).select('i','j','sim','n')
 edges=sim.select(F.col('i').alias('anime_id'),F.col('j').alias('neighbor'),'sim','n').unionByName(sim.select(F.col('j').alias('anime_id'),F.col('i').alias('neighbor'),'sim','n'))
 ew=Window.partitionBy('anime_id').orderBy(F.desc('sim'),F.desc('n'),'neighbor')
 edges=stable(edges.withColumn('_r',F.row_number().over(ew)).filter(F.col('_r')<=cfg['neighbors']).drop('_r'))
 return {'name':'Item CF','global':g,'stats':stats,'edges':edges,'train':train,'residuals':res.select(*KEY,'residual'),'ub':ub,'ib':ib,'config':cfg}

def cfscore(m,pairs):
 hist=m['residuals'].select('user_id',F.col('anime_id').alias('neighbor'),'residual')
 joined=pairs.join(m['edges'],'anime_id').join(hist,['user_id','neighbor'])
 w=Window.partitionBy(*KEY).orderBy(F.desc('sim'),F.desc('n'),'neighbor')
 joined=joined.withColumn('_r',F.row_number().over(w)).filter(F.col('_r')<=m['config']['active_neighbors'])
 p=joined.groupBy(*KEY).agg((F.sum(F.col('sim')*F.col('residual'))/F.sum(F.abs('sim'))).alias('adjustment'))
 p=add_bias(p,m['ub'],m['ib'],m['global']).withColumn('native_rating',F.col('baseline')+F.col('adjustment'))
 return p.select(*KEY,F.col('native_rating').alias('native_rank'),'native_rating')


# Cell 20
def model_als(train,cfg):
 g,stats,ub,ib,res=prep_for(train)
 blocks=max(2,min(8,CFG['parts']//2))
 def fit_feedback(feedback,iterations):
  implicit=feedback=='implicit'
  # Positive feedback confidence only; absent/nonpositive events are unobserved.
  source=train.filter(F.col('rating')>=REL).withColumn('target',F.col('rating')-REL+1.) if implicit else res.withColumn('target',F.col('residual'))
  estimator=ALS(userCol='user_id',itemCol='anime_id',ratingCol='target',rank=50,regParam=cfg['reg'],maxIter=iterations,implicitPrefs=implicit,alpha=cfg['alpha'],coldStartStrategy='nan',seed=SEED,numUserBlocks=blocks,numItemBlocks=blocks,checkpointInterval=3).setPredictionCol('prediction')
  return estimator.fit(source.select(*KEY,'target'))
 feedback=cfg.get('feedback','explicit')
 als=fit_feedback(feedback,cfg['iterations'])
 m={'name':'ALS','global':g,'stats':stats,'als':als,'ub':ub,'ib':ib,'config':cfg}
 if cfg.get('rank_feedback')=='implicit':m['rank_als']=fit_feedback('implicit',cfg['rank_iterations'])
 return m

def alsscore(m,pairs):
 p=m['als'].transform(pairs).withColumn('latent',F.when(~F.isnan('prediction'),F.col('prediction').cast('double'))).select(*KEY,'latent')
 if m['config'].get('feedback')=='implicit':return p.select(*KEY,F.col('latent').alias('native_rank'),F.lit(None).cast('double').alias('native_rating'))
 p=add_bias(p,m['ub'],m['ib'],m['global']).withColumn('native_rating',F.col('baseline')+F.col('latent'))
 if 'rank_als' in m:
  q=m['rank_als'].transform(pairs).select(*KEY,F.when(~F.isnan('prediction'),F.col('prediction').cast('double')).alias('native_rank'))
  return p.select(*KEY,'native_rating').join(q,KEY,'left')
 return p.select(*KEY,F.col('native_rating').alias('native_rank'),'native_rating')


# Cell 22
coord_type=T.ArrayType(T.StructType([T.StructField('idx',T.IntegerType()),T.StructField('value',T.DoubleType())]))
@F.udf(coord_type)
def nonzero(v):
 if v is None:return []
 if hasattr(v,'indices'): return [(int(i),float(x)) for i,x in zip(v.indices,v.values) if x!=0]
 return [(i,float(x)) for i,x in enumerate(v) if x!=0]

def content_tokens(cfg):
 x=meta.withColumn('genre_tokens',F.transform('genres',lambda v:F.concat(F.lit('genre:'),v)))
 x=x.withColumn('episode_bucket',F.when(F.col('episodes').isNull(),'unknown').when(F.col('episodes')<=1,'single').when(F.col('episodes')<=13,'short').when(F.col('episodes')<=26,'medium').otherwise('long'))
 tok=F.col('genre_tokens')
 if cfg['features'] in ('genre_type','combined'):tok=F.concat(tok,F.array(F.concat(F.lit('type:'),F.col('type'))))
 if cfg['features']=='combined':tok=F.concat(tok,F.array(F.concat(F.lit('episodes:'),F.col('episode_bucket'))))
 return x.select('anime_id',tok.alias('tokens'))

def model_content(train,cfg):
 g,stats,ub,ib,res=prep_for(train)
 tokens=content_tokens(cfg)
 training_tokens=tokens.join(stats.select('anime_id'),'anime_id','left_semi')
 vectorizer=CountVectorizer(inputCol='tokens',outputCol='tf',vocabSize=cfg['dim'],binary=True).fit(training_tokens)
 tf=vectorizer.transform(tokens)
 idf=IDF(inputCol='tf',outputCol='tfidf').fit(tf.join(stats.select('anime_id'),'anime_id','left_semi'))
 from pyspark.ml.linalg import Vectors, VectorUDT
 weights=[cfg['genre_weight'] if t.startswith('genre:') else cfg['type_weight'] if t.startswith('type:') else cfg['episode_weight'] for t in vectorizer.vocabulary]
 @F.udf(VectorUDT())
 def weight_features(v):
  return Vectors.sparse(len(weights),[(int(i),float(x)*weights[int(i)]) for i,x in zip(v.indices,v.values) if x!=0]) if hasattr(v,'indices') else Vectors.dense([float(x)*w for x,w in zip(v,weights)])
 normalizer=Normalizer(inputCol='weighted',outputCol='features',p=2.0)
 vec=stable(normalizer.transform(idf.transform(tf).withColumn('weighted',weight_features('tfidf'))).select('anime_id','features'))
 coords=stable(vec.select('anime_id',F.explode(nonzero('features')).alias('z')).select('anime_id',F.col('z.idx').alias('idx'),F.col('z.value').alias('v')))
 j=res.join(F.broadcast(coords),'anime_id')
 profiles=stable(j.groupBy('user_id','idx').agg(F.sum('v').alias('den'),F.sum(F.col('v')*F.col('residual')).alias('num'),F.sum(F.when(F.col('rating')>=REL,F.col('v')*F.col('rating')/10.).otherwise(0.)).alias('liked'),F.sum(F.when(F.col('rating')<=NEG_REL,F.col('v')*(10.-F.col('rating'))/10.).otherwise(0.)).alias('disliked')))
 norms=stable(profiles.groupBy('user_id').agg(F.sqrt(F.sum(F.col('liked')**2)).alias('norm'),F.sqrt(F.sum(F.col('disliked')**2)).alias('neg_norm')))
 return {'name':'Content','global':g,'stats':stats,'vectors':vec,'coords':coords,'profiles':profiles,'norms':norms,'idf':idf,'vectorizer':vectorizer,'normalizer':normalizer,'ub':ub,'ib':ib,'config':cfg}

def contentscore(m,pairs):
 j=pairs.join(F.broadcast(m['coords']),'anime_id').join(m['profiles'],['user_id','idx'])
 p=j.groupBy(*KEY).agg(F.sum(F.col('v')*F.col('num')).alias('num'),F.sum(F.col('v')*F.col('den')).alias('den'),F.sum(F.col('v')*F.col('liked')).alias('dot'),F.sum(F.col('v')*F.col('disliked')).alias('neg_dot')).join(m['norms'],'user_id')
 p=add_bias(p,m['ub'],m['ib'],m['global'])
 rank=F.when((F.col('norm')>0)|(F.col('neg_norm')>0),F.coalesce(F.when(F.col('norm')>0,F.col('dot')/F.col('norm')),F.lit(0.))-m['config']['negative_weight']*F.coalesce(F.when(F.col('neg_norm')>0,F.col('neg_dot')/F.col('neg_norm')),F.lit(0.)))
 return p.select(*KEY,rank.alias('native_rank'),F.when(F.col('den')>0,F.col('baseline')+F.col('num')/F.col('den')).alias('native_rating'))

BUILD={'Popularity':model_pop,'Item CF':model_cf,'ALS':model_als,'Content':model_content}
SCORE={'Popularity':popscore,'Item CF':cfscore,'ALS':alsscore,'Content':contentscore}

def fit(name,train,cfg):
 model,seconds=timed(lambda:BUILD[name](train,cfg));return model,seconds

def score(m,requests):
 pairs=requests.select(*KEY).distinct()
 native=SCORE[m['name']](m,pairs)
 p=requests.join(native,KEY,'left').join(m['stats'],'anime_id','left')
 p=p.withColumn('pop_count',F.coalesce('pop_count',F.lit(0)))
 if 'ub' in m:p=add_bias(p,m['ub'],m['ib'],m['global']).withColumn('fallback_rating',F.col('baseline'))
 else:p=p.withColumn('fallback_rating',F.lit(m['global']))
 return p.withColumn('native_rank_ok',F.col('native_rank').isNotNull() & ~F.isnan('native_rank')).withColumn('native_rating_ok',F.col('native_rating').isNotNull() & ~F.isnan('native_rating')).withColumn('rank_score',F.when(F.col('native_rank_ok'),F.col('native_rank')).otherwise(F.col('pop_count').cast('double'))).withColumn('prediction',F.greatest(F.lit(1.),F.least(F.lit(10.),F.when(F.col('native_rating_ok'),F.col('native_rating')).otherwise(F.col('fallback_rating')))))

def topk(scored,k=max(KS)):
 w=Window.partitionBy('user_id').orderBy(F.desc('native_rank_ok'),F.desc('rank_score'),F.desc('pop_count'),'anime_id')
 return scored.withColumn('position',F.row_number().over(w)).filter(F.col('position')<=k)

# Cell 24
def ranking_eval(scored):
 truth=scored.groupBy('user_id').agg(F.sum('relevant').alias('nrel'),F.count('*').alias('ncand'),F.avg(F.col('native_rank_ok').cast('double')).alias('native_candidate_coverage')).filter('nrel > 0')
 top=topk(scored)
 metrics=[]
 for k in KS:
  p=top.filter(F.col('position')<=k).withColumn('running_hits',F.sum('relevant').over(Window.partitionBy('user_id').orderBy('position').rowsBetween(Window.unboundedPreceding,Window.currentRow)))
  a=p.groupBy('user_id').agg(F.sum('relevant').alias('hits'),F.sum(F.col('relevant')/F.log2(F.col('position')+1)).alias('dcg'),F.sum(F.col('relevant')*F.col('running_hits')/F.col('position')).alias('ap_num'),F.count('*').alias('list_size'),F.avg(F.col('native_rank_ok').cast('double')).alias('native_topk_coverage'))
  # IDCG evaluated in Spark using a bounded sequence of ideal relevant positions.
  d=truth.join(a,'user_id','left').fillna(0,subset=['hits','dcg','ap_num','list_size','native_topk_coverage'])
  d=d.withColumn('idcg',F.aggregate(F.sequence(F.lit(1),F.least(F.col('nrel').cast('int'),F.lit(k))),F.lit(0.),lambda acc,x:acc+1./F.log2(x+1)))
  d=d.select('user_id',F.lit(k).alias('k'),'nrel','ncand','list_size','native_candidate_coverage','native_topk_coverage',(F.col('hits')/k).alias('precision'),(F.col('hits')/F.col('nrel')).alias('recall'),(F.col('dcg')/F.col('idcg')).alias('ndcg'),(F.col('hits')>0).cast('double').alias('hit_rate'),(F.col('ap_num')/F.least(F.col('nrel'),F.lit(k))).alias('map'),(F.col('list_size')/k).alias('list_fill'))
  metrics.append(d)
 return stable(metrics[0].unionByName(metrics[1]).unionByName(metrics[2])),top

def ranking_summary(per):
 cols=['precision','recall','ndcg','hit_rate','map','list_fill','native_candidate_coverage','native_topk_coverage']
 return [r.asDict() for r in per.groupBy('k').agg(F.count('*').alias('users'),*[F.avg(c).alias(c) for c in cols]).orderBy('k').collect()]

def rating_eval(p):
 err=F.col('prediction')-F.col('rating'); native=F.when(F.col('native_rating_ok'),F.greatest(F.lit(1.),F.least(F.lit(10.),F.col('native_rating')))-F.col('rating'))
 return p.agg(F.count('*').alias('rating_n'),F.sqrt(F.avg(err**2)).alias('rmse'),F.avg(F.abs(err)).alias('mae'),F.avg(F.col('native_rating_ok').cast('double')).alias('native_rating_coverage'),F.sqrt(F.avg(native**2)).alias('native_rmse'),F.avg(F.abs(native)).alias('native_mae')).first().asDict()

# Hand-checked test: relevant at ranks 1 and 3 out of three total; K=5.
toy=spark.createDataFrame([(1,i,float(10-i),True,1 if i in [1,3,7] else 0,0) for i in range(1,8)],'user_id int, anime_id int, rank_score double, native_rank_ok boolean, relevant int, pop_count int')
toy_m,_=ranking_eval(toy);r=toy_m.filter('k=5').first()
assert abs(r.precision-.4)<1e-9 and abs(r.recall-2/3)<1e-9
assert abs(r.ndcg-(1+1/math.log2(4))/(1+1/math.log2(3)+1/math.log2(4)))<1e-9
assert abs(r['map']-(1+2/3)/3)<1e-9
print('Metric unit checks passed.')
event('P10','executed')

# Cell 26
# Deterministic validation-only selection. For a single configuration, rank-sum of
# NDCG descending and RMSE ascending; ties prefer NDCG then RMSE then trial ID.
from itertools import product

def tuning_grid(name):
 b=BASE_CONFIG[name]
 if name=='Popularity':return [dict(b,strategy=s,prior=p,support=n) for s,p,n in product(['bayesian','positive_count'],[20,50],[1,5,10])]
 if name=='Item CF':return [dict(b,similarity=s,active_neighbors=k,support=n) for s,k,n in product(['adjusted_cosine','pearson','interaction_cosine'],[10,20,40],[3,5,10])]
 if name=='ALS':return [dict(b,feedback=f,iterations=i) for f,i in product(['explicit','implicit'],[5,10,15,20])]
 return [b]

def dual_select(rows):
 rank=sorted(rows,key=lambda r:(-r['ndcg'],r['rmse'],r['trial']))
 rate=sorted(rows,key=lambda r:(r['rmse'],-r['ndcg'],r['trial']))
 a={r['trial']:i for i,r in enumerate(rank)};d={r['trial']:i for i,r in enumerate(rate)}
 return min(rows,key=lambda r:(a[r['trial']]+d[r['trial']],a[r['trial']],d[r['trial']],r['trial']))

TUNE=[];SELECTED={};SELECTION=[]
tune_train=persist(sample_target(tr,TUNING_TRAIN_LIMIT if PROFILE=='full' else None,tr.count()))
tune_n=tune_train.count();print('Tuning training records:',tune_n)
# Compute shared bias tables and co-rating statistics once, outside trial checkpoint scopes.
TUNE_TRAIN=tune_train;TUNE_PREP=prepared(tune_train);TUNE_CF=None
if RUN_TUNING:
 TUNE_CF,shared_cf_seconds=timed(lambda:cf_statistics(tune_train));records_table([dict(stage='shared_CF_co_rating_statistics',seconds=shared_cf_seconds)],'tuning_shared_cost')
for name in MODELS:
 trials=tuning_grid(name) if RUN_TUNING else [BASE_CONFIG[name]]
 for i,cfg in enumerate(trials):
  trialdir=OUT/'checkpoints'/f'tune_{name.replace(chr(32),chr(95))}_{i}';trialdir.mkdir(parents=True,exist_ok=True)
  spark.sparkContext.setCheckpointDir(str(trialdir))
  try:
   m,fit_s=fit(name,tune_train,cfg)
   sc,score_s=timed(lambda:stable(score(m,val_cand)))
   per,_=ranking_eval(sc); row=next(r for r in ranking_summary(per) if r['k']==10)
   # Use true held-out ratings only (not sampled negatives); same validation cohort.
   implicit=name=='ALS' and cfg['feedback']=='implicit'
   rr={} if implicit else rating_eval(sc.filter(F.col('rating').isNotNull()))
   row.update(model=name,trial=i,training_records=tune_n,config=json.dumps(cfg,sort_keys=True),fit_seconds=fit_s,score_seconds=score_s,status='ok',rmse=rr.get('rmse'),mae=rr.get('mae'),rating_n=rr.get('rating_n'),native_rating_coverage=rr.get('native_rating_coverage'))
   TUNE.append(row);print(name,i,'NDCG',row['ndcg'],'RMSE',row['rmse'],cfg)
   del m,sc,per;gc.collect()
  except Exception as exc:
   error_file=OUT/'logs'/f'tuning_error_{name.replace(chr(32),chr(95))}_{i}.txt';error_file.write_text(traceback.format_exc())
   TUNE.append(dict(model=name,trial=i,training_records=tune_n,config=json.dumps(cfg),status='failed',error=str(exc)[:2000],error_log=str(error_file)));print('Trial failed:',name,i,str(exc)[:800])
  finally:
   spark.sparkContext.setCheckpointDir(str(OUT/'checkpoints'));shutil.rmtree(trialdir,ignore_errors=True)
  records_table(TUNE,'tuning_results')
 ok=[r for r in TUNE if r['model']==name and r['status']=='ok' and r.get('ndcg') is not None and math.isfinite(r['ndcg'])]
 explicit=[r for r in ok if r.get('rmse') is not None and math.isfinite(r['rmse'])]
 if not explicit:raise RuntimeError(f'No valid rating configuration for {name}; see tuning_results.csv and logs.')
 chosen=dual_select(explicit);cfg=json.loads(chosen['config']);ranking=chosen
 if name=='ALS':
  # Compare explicit selected budget against independent implicit ranking trials.
  imp=[r for r in ok if json.loads(r['config']).get('feedback')=='implicit']
  if imp:
   winner=max(imp,key=lambda r:(r['ndcg'],-r['trial']))
   if winner['ndcg']>chosen['ndcg']:
    ranking=winner;cfg.update(rank_feedback='implicit',rank_iterations=json.loads(winner['config'])['iterations'])
  cfg.setdefault('rank_feedback','explicit');cfg.setdefault('rank_iterations',cfg['iterations'])
 SELECTED[name]=cfg
 best_rank=max(ok,key=lambda r:(r['ndcg'],-r['trial']));best_rmse=min(explicit,key=lambda r:(r['rmse'],r['trial']))
 SELECTION.append(dict(model=name,selected_rating_trial=chosen['trial'],selected_ranking_trial=ranking['trial'],selected_rmse=chosen['rmse'],selected_ndcg=ranking['ndcg'],best_individual_ndcg=best_rank['ndcg'],best_individual_ndcg_trial=best_rank['trial'],best_individual_rmse=best_rmse['rmse'],best_individual_rmse_trial=best_rmse['trial'],config=json.dumps(cfg,sort_keys=True)))
TUNE_PREP=None;TUNE_TRAIN=None;TUNE_CF=None
if tune_train is not tr:tune_train.unpersist()
records_table(SELECTION,'validation_selection');jsonsave('models/selected_configs.json',SELECTED)
for name,fig in [('ALS','F15'),('Item CF','F16'),('Content','F17'),('Popularity','popularity_v3_tuning')]:
 rows=[r for r in TUNE if r['model']==name and r['status']=='ok'];bar(fig,[str(r['trial']) for r in rows],[r['ndcg'] for r in rows],'Validation NDCG@10',name+' tuning (trial IDs in CSV)')
 rated=[r for r in rows if r.get('rmse') is not None]
 if rated:bar(fig+'_rmse',[str(r['trial']) for r in rated],[r['rmse'] for r in rated],'Validation RMSE',name+' tuning — explicit rating predictions')
event('P11','executed' if RUN_TUNING else 'baseline_only',trials=len(TUNE),failed=sum(r['status']=='failed' for r in TUNE))


# Cell 28
train_final=persist(tr.unionByName(va));test_users=cohort(te,CFG['users']);test_cand=candidates(train_final,te,test_users)
assert test_cand.join(train_final,KEY,'inner').limit(1).count()==0
write_pq(test_cand,'splits/test_candidates');write_pq(val_cand,'splits/validation_candidates')
export(test_cand.groupBy('user_id').agg(F.count('*').alias('candidates'),F.sum('relevant').alias('relevant')).agg(F.count('*').alias('users'),F.avg('candidates').alias('avg_candidates'),F.min('candidates').alias('min_candidates'),F.max('candidates').alias('max_candidates')),'test_candidate_summary')

def save_model(m):
 name=m['name'];base='models/'+{'Popularity':'popularity','Item CF':'cf','ALS':'als','Content':'content'}[name]
 write_pq(m['stats'],base+'/stats');jsonsave(base+'/config.json',{'global':m['global'],'config':m['config']})
 if 'ub' in m:write_pq(m['ub'],base+'/user_bias');write_pq(m['ib'],base+'/item_bias')
 if name=='Item CF':write_pq(m['edges'],base+'/neighbors');write_pq(m['residuals'],base+'/residuals')
 if name=='ALS':
  m['als'].write().overwrite().save(str(OUT/base/'spark_model'));write_pq(m['als'].userFactors,base+'/user_factors');write_pq(m['als'].itemFactors,base+'/item_factors')
 if 'rank_als' in m:m['rank_als'].write().overwrite().save(str(OUT/base/'rank_spark_model'));write_pq(m['rank_als'].itemFactors,base+'/rank_item_factors')
 if name=='Content':
  write_pq(m['vectors'],base+'/vectors');write_pq(m['coords'],base+'/coords');write_pq(m['profiles'],base+'/profiles');write_pq(m['norms'],base+'/norms')
  m['idf'].write().overwrite().save(str(OUT/base/'idf'));m['vectorizer'].write().overwrite().save(str(OUT/base/'vectorizer'));m['normalizer'].write().overwrite().save(str(OUT/base/'normalizer'))

FINAL_MODELS={};FINAL_RANK={};FINAL_PER={};FINAL_RATING={};SUMMARY=[];REG=[];PERF=[]
for name in MODELS:
 print('Final fit:',name,SELECTED[name]);m,fit_s=fit(name,train_final,SELECTED[name]);FINAL_MODELS[name]=m
 sc,rank_s=timed(lambda:stable(score(m,test_cand)))
 per,top=ranking_eval(sc);top=stable(top);FINAL_RANK[name]=top;FINAL_PER[name]=per
 for row in ranking_summary(per):SUMMARY.append(dict(model=name,**row))
 rp,reg_s=timed(lambda:stable(score(m,te)));FINAL_RATING[name]=rp.select(*KEY,'rating','prediction','native_rating','native_rating_ok')
 REG.append(dict(model=name,**rating_eval(rp)))
 PERF.append(dict(model=name,fit_seconds=fit_s,ranking_score_seconds=rank_s,rating_score_seconds=reg_s,ranking_candidates=sc.count()))
 tag={'Popularity':'popularity','Item CF':'cf','ALS':'als','Content':'content'}[name]
 write_pq(top,'recommendations/'+tag);write_pq(per,'recommendations/'+tag+'_per_user');write_pq(FINAL_RATING[name],'recommendations/'+tag+'_rating_predictions')
 save_model(m);records_table(SUMMARY,'ranking_metrics');records_table(REG,'rating_metrics');records_table(PERF,'model_runtime')
 event({'Popularity':'P06','Item CF':'P07','ALS':'P08','Content':'P09'}[name],'executed',model=name)
 del sc,rp;gc.collect()
# Common-native subset prevents comparing different prediction populations.
common=te.select(*KEY)
for p in FINAL_RATING.values():common=common.join(p.filter('native_rating_ok').select(*KEY),KEY,'left_semi')
common=stable(common);cn=common.count();COMMON=[]
for name,p in FINAL_RATING.items():
 q=p.join(common,KEY,'left_semi');r=rating_eval(q);COMMON.append(dict(model=name,common_n=cn,common_rmse=r['rmse'],common_mae=r['mae']))
records_table(COMMON,'common_native_rating_metrics')
MAIN=[];base=next(r for r in SUMMARY if r['model']=='Popularity' and r['k']==10)
for name in MODELS:
 rank=next(r for r in SUMMARY if r['model']==name and r['k']==10);reg=next(r for r in REG if r['model']==name);com=next(r for r in COMMON if r['model']==name);perf=next(r for r in PERF if r['model']==name)
 MAIN.append(dict(model=name,**{k:reg[k] for k in ['rmse','mae','rating_n','native_rating_coverage']},**{k:rank[k] for k in ['precision','recall','ndcg','users','native_topk_coverage']},**{k:com[k] for k in ['common_n','common_rmse','common_mae']},ndcg_delta=rank['ndcg']-base['ndcg'],ndcg_relative_pct=(100*(rank['ndcg']-base['ndcg'])/base['ndcg'] if base['ndcg'] else None),fit_seconds=perf['fit_seconds'],ranking_score_seconds=perf['ranking_score_seconds']))
records_table(MAIN,'main_comparison')
for fig,key in [('F10','rmse'),('F11','mae'),('F12','precision'),('F13','recall'),('F14','ndcg'),('F18','fit_seconds'),('F19','ranking_score_seconds')]:bar(fig,MODELS,[r[key] for r in MAIN],key,key+' comparison')
for key in ['precision','recall','ndcg']:
 line('ranking_'+key,[(n,KS,[next(r[key] for r in SUMMARY if r['model']==n and r['k']==k) for k in KS]) for n in MODELS],'K',key,'Ranking quality at different K')
# Data-driven winners, not a fabricated interpretation of model superiority.
winners={k:(min if k in ['rmse','mae'] else max)(MAIN,key=lambda r:r[k])['model'] for k in ['rmse','mae','precision','recall','ndcg']}
jsonsave('report/winners.json',winners);print('Metric winners:',winners)
for r in MAIN:print(r)
event('P12','executed',common_native_n=cn)

# Cell 30
import threading, contextlib
@contextlib.contextmanager
def checkpoint_scope(label):
 # Temporary checkpoint directories avoid retaining every tuning/benchmark intermediate.
 p=OUT/'checkpoints'/label;p.mkdir(parents=True,exist_ok=True)
 spark.sparkContext.setCheckpointDir(str(p))
 try:yield
 finally:
  spark.sparkContext.setCheckpointDir(str(OUT/'checkpoints'))
  shutil.rmtree(p,ignore_errors=True)

@contextlib.contextmanager
def rss_monitor():
 out={'peak_rss_mb':None};stop=threading.Event()
 def watch():
  try:
   import psutil
   root=psutil.Process(os.getpid()); peak=0
   while not stop.is_set():
    total=0
    for p in [root]+root.children(recursive=True):
     try: total+=p.memory_info().rss
     except (psutil.NoSuchProcess,psutil.AccessDenied): pass
    peak=max(peak,total);out['peak_rss_mb']=peak/2**20;stop.wait(.25)
  except ImportError: pass
 thread=threading.Thread(target=watch,daemon=True);thread.start()
 try:yield out
 finally:stop.set();thread.join(timeout=2)

BENCH=[];SPARK_OPT=[]
if RUN_SCALABILITY:
 # Read a common clean Parquet source; measure I/O, split/preparation, fit and ranking scoring separately.
 sizes=sorted(set([min(x,active_n) for x in CFG['bench_sizes']]+[active_n]))
 for target in sizes:
  for rep in range(CFG['repeats']):
   with checkpoint_scope(f'bench_{target}_{rep}'):
    sample,io_s=timed(lambda:persist(sample_target(spark.read.parquet(str(OUT/'data/ratings_clean')),target,clean_n)))
    actual=sample.count(); sample_assign,prep_s=timed(lambda:stable(split_data(sample)))
    btr=persist(sample_assign.filter("split!='test'").drop('split'));bte=sample_assign.filter("split='test'").drop('split')
    bu=cohort(bte,min(CFG['tune_users'],250));bcand,cand_s=timed(lambda:candidates(btr,bte,bu,min(CFG['negatives'],200)))
    for name in MODELS:
     row=dict(target=target,records=actual,repeat=rep+1,model=name,load_seconds=io_s,preprocessing_seconds=prep_s,candidate_seconds=cand_s)
     try:
      with rss_monitor() as mem:
       bm,fs=fit(name,btr,SELECTED[name]);br,recommend_s=timed(lambda:stable(topk(score(bm,bcand),10)));nr=br.count()
      row.update(status='ok',fit_seconds=fs,recommend_seconds=recommend_s,recommendations=nr,peak_rss_mb=mem['peak_rss_mb'],total_seconds=io_s+prep_s+cand_s+fs+recommend_s,records_per_second=actual/max(.001,io_s+prep_s+cand_s+fs+recommend_s));del bm,br
     except Exception as e:row.update(status='failed',error=str(e)[:600])
     BENCH.append(row);records_table(BENCH,'scalability');print(row)
    btr.unpersist();sample.unpersist();gc.collect()
 # Spark optimization: same grouped aggregation with controlled cache/partition configuration.
 baseparts=CFG['parts']; basefile=OUT/'data/ratings_clean'
 for fmt,cache,parts in [('CSV',False,baseparts),('Parquet',False,baseparts),('Parquet',True,baseparts),('Parquet',True,max(2,baseparts//2)),('Parquet',True,baseparts*2)]:
  for rep in range(CFG['repeats']):
   spark.conf.set('spark.sql.shuffle.partitions',parts)
   d=load_csv(RFILE,rs).filter('rating >= 1 AND rating <= 10') if fmt=='CSV' else spark.read.parquet(str(OUT/'data/ratings_raw')).filter('rating >= 1 AND rating <= 10')
   # Equivalent raw explicit-rating queries; exclude cache materialization from query time but report separately.
   cache_s=0.
   if cache:d,cache_s=timed(lambda:persist(d))
   query=d.groupBy('anime_id').agg(F.count('*').alias('n'),F.avg('rating').alias('mean'))
   _,qs=timed(lambda:query.collect())
   tag=f'{fmt}_{cache}_{parts}_{rep}'
   (OUT/'logs'/f'plan_{tag}.txt').write_text(query._jdf.queryExecution().executedPlan().toString())
   SPARK_OPT.append(dict(format=fmt,cache=cache,partitions=parts,repeat=rep+1,cache_seconds=cache_s,query_seconds=qs,total_seconds=cache_s+qs))
   if cache:d.unpersist()
 spark.conf.set('spark.sql.shuffle.partitions',baseparts)
 records_table(SPARK_OPT,'spark_optimization')
 def series_bench(field):
  out=[]
  for name in MODELS:
   rows=[r for r in BENCH if r['model']==name and r['status']=='ok'];xs=sorted(set(r['target'] for r in rows));ys=[statistics.mean(r[field] for r in rows if r['target']==x) for x in xs];out.append((name,xs,ys))
  return out
 line('F20',series_bench('total_seconds'),'Target records (actual in CSV)','Seconds','Scalability: four models',True)
 line('scalability_throughput',series_bench('records_per_second'),'Target records','Records/sec','Pipeline throughput',True)
 opt=[r for r in SPARK_OPT if r['format']=='Parquet' and r['cache']];xs=sorted(set(r['partitions'] for r in opt));line('F23',[('Cached Parquet',xs,[statistics.mean(r['query_seconds'] for r in opt if r['partitions']==x) for x in xs])],'Shuffle partitions','Seconds','Spark partition investigation')
 event('P13','executed',failed=sum(r['status']=='failed' for r in BENCH))
else:event('P13','skipped')

# Cell 32
COLD=[];SEGMENTS=[]
if RUN_ADVANCED:
 scenarios=['cold_user','cold_item','sparse_user']
 for scenario in scenarios:
  with checkpoint_scope('scenario_'+scenario):
   if scenario=='cold_user':
    cold_ids=train_final.select('user_id').distinct().orderBy(F.xxhash64('user_id',F.lit(SEED+5)),'user_id').limit(min(300,CFG['tune_users']))
    st=train_final.join(cold_ids,'user_id','left_anti');target=te.join(cold_ids,'user_id','left_semi')
   elif scenario=='cold_item':
    # Choose a deterministic cohort of items which have both train and relevant test interactions.
    # Do NOT select on test relevance: selection is solely from train; test determines evaluability.
    cold_ids=train_final.select('anime_id').distinct().orderBy(F.xxhash64('anime_id',F.lit(SEED+5)),'anime_id').limit(max(10,min(400,int(ni*.1))))
    st=train_final.join(cold_ids,'anime_id','left_anti');target=te.join(cold_ids,'anime_id','left_semi')
   else:
    # Use original test cohort and retain at most five interactions for each training user.
    sw=Window.partitionBy('user_id').orderBy(F.xxhash64('anime_id',F.lit(SEED+7)),'anime_id')
    st=train_final.withColumn('_rn',F.row_number().over(sw)).filter('_rn<=5').drop('_rn');target=te
   st=persist(st);su=cohort(target,min(CFG['tune_users'],300))
   if su.count()==0:
    COLD.append(dict(scenario=scenario,status='not_evaluable',reason='No relevant held-out users in deterministic scenario'));st.unpersist();continue
   # Removed historical ratings and other held-out explicit ratings must not become sampled negatives.
   sc=candidates(st,target,su,min(CFG['negatives'],200),exclude=train_final.select(*KEY).unionByName(te.select(*KEY)))
   # For cold-item test, candidate pool includes all held-out cold items for each selected user.
   for name in MODELS:
    m,_=fit(name,st,SELECTED[name]);pred=stable(score(m,sc));p,_=ranking_eval(pred);r=next(x for x in ranking_summary(p) if x['k']==10)
    # Native coverage on the held-out relevant items, not just candidates.
    native_rel=pred.filter('relevant=1').agg(F.avg(F.col('native_rank_ok').cast('double')).alias('v')).first()['v']
    COLD.append(dict(scenario=scenario,model=name,status='ok',training_records=st.count(),native_relevant_coverage=native_rel,fallback_list_coverage=r['list_fill'],**r));records_table(COLD,'cold_start');del m,p,pred;gc.collect()
   st.unpersist()
 # Main-test user activity segments (same ranking protocol, no refitting).
 hist=train_final.groupBy('user_id').count().withColumn('activity',F.when(F.col('count')<=5,'1-5').when(F.col('count')<=20,'6-20').when(F.col('count')<=100,'21-100').otherwise('101+'))
 for name,p in FINAL_PER.items():
  seg=p.filter('k=10').join(hist,'user_id','left').groupBy('activity').agg(F.count('*').alias('users'),F.avg('ndcg').alias('ndcg'),F.avg('recall').alias('recall'))
  SEGMENTS.extend(dict(model=name,**x.asDict()) for x in seg.collect())
 records_table(SEGMENTS,'user_activity_segments')
 # Long-tail relevant-item recall, defined by train-popularity bottom 80% including unseen items.
 ip=FINAL_MODELS['Popularity']['stats'];quant=ip.approxQuantile('pop_count',[.8],.01)[0]
 relevant=test_cand.filter('relevant=1').join(ip.select('anime_id','pop_count'),'anime_id','left').fillna(0,subset=['pop_count']).withColumn('segment',F.when(F.col('pop_count')<=quant,'long_tail_or_unseen').otherwise('head'))
 tail=[]
 for name,t in FINAL_RANK.items():
  h=t.filter('position<=10').select(*KEY).withColumn('retrieved',F.lit(1))
  q=relevant.join(h,KEY,'left').fillna(0,subset=['retrieved']).groupBy('segment').agg(F.count('*').alias('relevant_items'),F.avg('retrieved').alias('micro_recall'))
  tail.extend(dict(model=name,**r.asDict()) for r in q.collect())
 records_table(tail,'item_popularity_segments')
 # Strict warm-start comparison: restrict common main candidate pool to known train users/items.
 warm=test_cand.join(train_final.select('user_id').distinct(),'user_id','left_semi').join(ip.select('anime_id'),'anime_id','left_semi')
 for name in MODELS:
  r=next(r for r in MAIN if r['model']==name);COLD.append(dict(scenario='main_warm_user_mixed_item',model=name,status='ok',ndcg=r['ndcg'],recall=r['recall'],native_topk_coverage=r['native_topk_coverage']))
  wp,_=ranking_eval(stable(score(FINAL_MODELS[name],warm)));wr=next((z for z in ranking_summary(wp) if z['k']==10),None)
  if wr:COLD.append(dict(scenario='strict_warm_start',model=name,status='ok',**wr))
 records_table(COLD,'cold_start')
 labels=[];vals=[]
 for r in COLD:
  if r.get('status')=='ok':labels.append(r['scenario']+' / '+r['model']);vals.append(r['ndcg'])
 bar('F24',labels,vals,'NDCG@10','Cold-start and sparsity stress tests (different cohorts)')
 event('P14','executed')
else:event('P14','skipped')

# Cell 34
EXTRA=[];PAIRED=[]
if RUN_ADVANCED:
 pop=FINAL_MODELS['Popularity']['stats'].select('anime_id','pop_count');train_n=train_final.count()
 for name,t in FINAL_RANK.items():
  k=t.filter('position<=10').select(*KEY,'position').join(meta.select('anime_id','genres'),'anime_id').join(pop,'anime_id','left').fillna(0,subset=['pop_count'])
  p=k.withColumn('novelty',-F.log2((F.col('pop_count')+1)/(train_n+CAT_N)))
  users=p.select('user_id').distinct().count();unique=p.select('anime_id').distinct().count()
  agg=p.agg(F.avg('novelty').alias('novelty'),F.avg('pop_count').alias('mean_recommended_popularity')).first().asDict()
  x=k.alias('a');y=k.alias('b')
  pair=x.join(y,(F.col('a.user_id')==F.col('b.user_id'))&(F.col('a.position')<F.col('b.position'))).select(F.col('a.user_id').alias('user_id'),(1-F.size(F.array_intersect(F.col('a.genres'),F.col('b.genres')))/F.greatest(F.lit(1),F.size(F.array_union(F.col('a.genres'),F.col('b.genres'))))).alias('distance'))
  div=pair.groupBy('user_id').agg(F.avg('distance').alias('diversity')).agg(F.avg('diversity')).first()[0]
  gd=k.select('user_id',F.explode('genres').alias('genre')).groupBy('user_id').agg(F.countDistinct('genre').alias('n')).agg(F.avg('n')).first()[0]
  primary=next(r for r in SUMMARY if r['model']==name and r['k']==10)
  EXTRA.append(dict(model=name,users=users,catalog_coverage=unique/CAT_N,unique_items=unique,intra_list_diversity=div,mean_distinct_genres=gd,ndcg=primary['ndcg'],hit_rate=primary['hit_rate'],map=primary['map'],**agg))
  export(k.select(F.explode('genres').alias('genre')).groupBy('genre').count().orderBy(F.desc('count')),'recommended_genres_'+name.replace(' ','_'))
 baseline=FINAL_PER['Popularity'].filter('k=10').select('user_id',F.col('ndcg').alias('baseline'))
 for name in MODELS[1:]:
  dif=FINAL_PER[name].filter('k=10').join(baseline,'user_id').select((F.col('ndcg')-F.col('baseline')).alias('delta')).collect()
  a=np.array([r.delta for r in dif]);rng=np.random.default_rng(SEED);boot=np.array([rng.choice(a,size=len(a),replace=True).mean() for _ in range(1000)]) if len(a) else np.array([np.nan])
  PAIRED.append(dict(model=name,baseline='Popularity',n=len(a),mean_delta=float(a.mean()) if len(a) else None,ci95_low=float(np.quantile(boot,.025)),ci95_high=float(np.quantile(boot,.975)),bootstrap_replicates=1000))
 records_table(EXTRA,'additional_quality');records_table(PAIRED,'paired_bootstrap')
 plt.figure(figsize=(7,5))
 for r in EXTRA:
  if r['intra_list_diversity'] is not None:plt.scatter(r['intra_list_diversity'],r['ndcg'],label=r['model'])
 plt.xlabel('Mean intra-list diversity');plt.ylabel('NDCG@10');plt.legend();plt.tight_layout();plt.savefig(OUT/'figures'/'F25.png',dpi=160);plt.close()
 event('P15','executed')
else:event('P15','skipped')

# Cell 36
# Extended learning curves: fresh refits, no invented epoch history. Validation only.
CURVE_ROWS=[]; ALS_CURVE=[]
if RUN_LEARNING_CURVES:
 # Fixed validation cohort and candidate pool; nested subsets of original training data.
 base_count=tr.count();curve_max=min(base_count,250000 if PROFILE=='full' else 100000 if PROFILE=='development' else 10000)
 curve_targets=sorted(set(max(1000,int(curve_max*f)) for f in [.2,.5,1.]))
 curve_users=cohort(va,min(CFG['tune_users'],100));curve_val=candidates(tr,va,curve_users,negatives=min(CFG['negatives'],150))
 # Train rating probe sampled deterministically; for CF/content it is in-sample fit, not holdout.
 train_probe_base=tr.join(curve_users,'user_id','left_semi');valid_probe=va.join(curve_users,'user_id','left_semi')
 def curve_eval(name,cfg,training,records,stage,coordinate):
  m,fit_s=fit(name,training,cfg)
  r=rating_eval(score(m,valid_probe));train_probe=train_probe_base.join(training.select(*KEY),KEY,'left_semi');r_train=rating_eval(score(m,train_probe))
  pp,_=ranking_eval(score(m,curve_val));rr=next(x for x in ranking_summary(pp) if x['k']==10)
  return dict(model=name,stage=stage,coordinate=coordinate,training_records=records,fit_seconds=fit_s,train_probe_n=r_train['rating_n'],train_rmse=r_train['rmse'],train_mae=r_train['mae'],validation_rmse=r['rmse'],validation_mae=r['mae'],validation_precision=rr['precision'],validation_recall=rr['recall'],validation_ndcg=rr['ndcg'],validation_coverage=r['native_rating_coverage'],status='ok')
 for target in curve_targets:
  subset=persist(sample_target(tr,target,base_count));n=subset.count()
  try:
   for name in MODELS:
    try:
     with checkpoint_scope(f'learning_{target}_{name.replace(" ","_")}'):
      CURVE_ROWS.append(curve_eval(name,SELECTED[name],subset,n,'data_size',target))
    except Exception as e:CURVE_ROWS.append(dict(model=name,coordinate=target,training_records=n,status='failed',error=str(e)[:600]))
    records_table(CURVE_ROWS,'learning_curves');gc.collect()
  finally:subset.unpersist()
 # Independently refit at each iteration limit on one fixed small subset; not online epoch logs.
 subset=persist(sample_target(tr,min(curve_max,100000),base_count));n=subset.count();cfg=dict(SELECTED['ALS'],rank_feedback='explicit');iters=sorted(set([1,5,10,15,20,cfg['iterations']]))
 try:
  for it in iters:
   try:
    with checkpoint_scope(f'als_iter_{it}'):
     ALS_CURVE.append(curve_eval('ALS',dict(cfg,iterations=it),subset,n,'iteration_budget',it))
   except Exception as e:ALS_CURVE.append(dict(model='ALS',coordinate=it,training_records=n,status='failed',error=str(e)[:600]))
   records_table(ALS_CURVE,'als_iteration_curves');gc.collect()
 finally:subset.unpersist()


# Cell 38
# Comprehensive model-by-metric tables and research-style evaluation figures.
from IPython.display import display, Markdown
# Add MRR, F1, long-tail share, and per-rating residual diagnostics on the existing test outputs.
RANK_FULL=[];ERR_BINS=[];RESIDUAL=[];LONGTAIL=[]
for name in MODELS:
 per=FINAL_PER[name];top=FINAL_RANK[name];pred=FINAL_RATING[name]
 for k in KS:
  first=top.filter((F.col('position')<=k)&(F.col('relevant')==1)).groupBy('user_id').agg((1./F.min('position')).alias('rr'))
  p=per.filter(F.col('k')==k).join(first,'user_id','left').fillna(0,subset=['rr']).withColumn('f1',F.when(F.col('precision')+F.col('recall')>0,2*F.col('precision')*F.col('recall')/(F.col('precision')+F.col('recall'))).otherwise(0.))
  a=p.agg(F.avg('rr').alias('mrr'),F.avg('f1').alias('f1'),F.stddev('ndcg').alias('ndcg_std'),F.expr('percentile_approx(ndcg,0.5)').alias('ndcg_median')).first().asDict()
  RANK_FULL.append(dict(next(r for r in SUMMARY if r['model']==name and r['k']==k),**a))
 err=pred.withColumn('error',F.col('prediction')-F.col('rating'));bins=err.groupBy(F.round('rating').cast('int').alias('rating')).agg(F.count('*').alias('n'),F.avg('prediction').alias('mean_prediction'),F.avg('error').alias('bias'),F.avg(F.abs('error')).alias('mae'),F.sqrt(F.avg(F.col('error')**2)).alias('rmse'))
 ERR_BINS.extend(dict(model=name,**r.asDict()) for r in bins.collect());res=err.groupBy((F.floor(F.col('error')*2)/2).alias('bin')).count();RESIDUAL.extend(dict(model=name,**r.asDict()) for r in res.collect())
 stats=FINAL_MODELS['Popularity']['stats'];cut=stats.approxQuantile('pop_count',[.8],.01)[0];lt=top.filter('position<=10').select(*KEY,'position').join(stats.select('anime_id','pop_count'),'anime_id','left').fillna(0,subset=['pop_count']);a=lt.agg(F.avg((F.col('pop_count')<=cut).cast('double')).alias('tail_share'),F.avg('pop_count').alias('mean_popularity')).first().asDict();LONGTAIL.append(dict(model=name,tail_threshold=cut,**a))
records_table(RANK_FULL,'ranking_metrics_all_k');records_table(ERR_BINS,'rating_error_by_level');records_table(RESIDUAL,'residual_distribution');records_table(LONGTAIL,'long_tail_recommendations')
# Wide comparison includes every aggregate metric, preserving its scope in the column name.
ALL=[]
for name in MODELS:
 row={'model':name};reg=next(r for r in REG if r['model']==name);row.update({k:v for k,v in reg.items() if k!='model'});row.update({k:v for k,v in next(r for r in COMMON if r['model']==name).items() if k!='model'});row.update({k:v for k,v in next(r for r in PERF if r['model']==name).items() if k!='model'})
 for k in KS:
  r=next(r for r in RANK_FULL if r['model']==name and r['k']==k);row.update({f'{x}@{k}':v for x,v in r.items() if x not in ['model','k']})
 for group in [EXTRA,LONGTAIL]:
  for r in group:
   if r['model']==name:row.update({x:v for x,v in r.items() if x not in ['model','users','ndcg','hit_rate','map']})
 ALL.append(row)
records_table(ALL,'all_metrics_wide')
# Relative comparisons and winner per metric. Counts and dispersion are descriptive, not scored as "better".
LOWER={'rmse','mae','native_rmse','native_mae','common_rmse','common_mae','fit_seconds','ranking_score_seconds','rating_score_seconds'};HIGHER={'native_rating_coverage','catalog_coverage','intra_list_diversity','novelty','tail_share','mean_distinct_genres','unique_items'}|{f'{x}@{k}' for k in KS for x in ['precision','recall','ndcg','hit_rate','map','mrr','f1','list_fill','native_candidate_coverage','native_topk_coverage']}
COMPARISONS=[];WIN=[]
for metric in sorted(LOWER|HIGHER):
 vals=[(r['model'],r.get(metric)) for r in ALL if isinstance(r.get(metric),(float,int)) and math.isfinite(r[metric])]
 if not vals:continue
 ascending=metric in LOWER;base=next((v for m,v in vals if m=='Popularity'),None);ordered=sorted(vals,key=lambda x:x[1],reverse=not ascending);best=ordered[0][1]
 WIN.append(dict(metric=metric,direction='lower' if ascending else 'higher',winners=' | '.join(m for m,v in ordered if abs(v-best)<1e-12),value=best))
 for model,v in vals:
  delta=(base-v if ascending else v-base) if base is not None else None
  COMPARISONS.append(dict(metric=metric,model=model,value=v,baseline=base,improvement=delta,relative_improvement_pct=100*delta/abs(base) if base and delta is not None else None,rank=1+sum((a<v if ascending else a>v) for _,a in vals)))
records_table(COMPARISONS,'metric_by_metric_comparison');records_table(WIN,'metric_winners_all')
# Compare validation/test as separate stages (different training size and cohorts, not a generalization gap).
records_table([dict(model=m,validation_ndcg=next(r['selected_ndcg'] for r in SELECTION if r['model']==m),test_ndcg=next(r['ndcg'] for r in MAIN if r['model']==m)) for m in MODELS],'validation_test_stage_comparison')
# Grouped metric figures, all based on measured values.
def model_bars(name,keys,labels,title):
 x=np.arange(len(keys));plt.figure(figsize=(max(7,len(keys)*1.3),4.7));w=.18
 for j,m in enumerate(MODELS):
  r=next(r for r in ALL if r['model']==m);plt.bar(x+(j-1.5)*w,[r.get(key,float('nan')) if r.get(key) is not None else float('nan') for key in keys],w,label=m,color=COLORS[m])
 plt.xticks(x,labels,rotation=20,ha='right');plt.title(title);plt.legend(ncol=2);finish_fig(name)
model_bars('TR01_rating_errors',['rmse','mae','common_rmse','common_mae'],['RMSE','MAE','Common RMSE','Common MAE'],'Rating prediction comparison')
model_bars('TR02_ranking_at10',['precision@10','recall@10','ndcg@10','map@10','mrr@10','hit_rate@10','f1@10'],['P','R','NDCG','MAP','MRR','HR','F1'],'Ranking quality at K=10')
for key,i in [('precision',3),('recall',4),('ndcg',5),('map',6),('mrr',7),('hit_rate',8)]:
 plt.figure(figsize=(7,4.5))
 for m in MODELS:plt.plot(KS,[next(r[key] for r in RANK_FULL if r['model']==m and r['k']==k) for k in KS],marker='o',label=m,color=COLORS[m])
 plt.xlabel('K');plt.ylabel(key.upper());plt.xticks(KS);plt.title(f'{key.upper()} vs recommendation list length');plt.legend();finish_fig(f'TR{i:02}_{key}_vs_k')
model_bars('TR09_coverage',['native_rating_coverage','native_topk_coverage@10','catalog_coverage','tail_share'],['Native ratings','Native Top-10','Catalog','Long tail'],'Coverage and long-tail exposure')
plt.figure(figsize=(8,4.6))
for m in MODELS:
 rows=sorted([r for r in RESIDUAL if r['model']==m],key=lambda r:r['bin']);n=sum(r['count'] for r in rows);plt.plot([r['bin'] for r in rows],[r['count']/n for r in rows],label=m,color=COLORS[m])
plt.axvline(0,color='black',ls='--');plt.xlabel('Prediction minus rating (0.5-wide bins)');plt.ylabel('Fraction');plt.legend();plt.title('Held-out rating residual distributions');finish_fig('TR10_residual_distribution')
plt.figure(figsize=(8,4.6))
for m in MODELS:
 rows=sorted([r for r in ERR_BINS if r['model']==m],key=lambda r:r['rating']);plt.plot([r['rating'] for r in rows],[r['mean_prediction'] for r in rows],marker='o',label=m,color=COLORS[m])
plt.plot([1,10],[1,10],'--',color='black',label='Ideal');plt.xlabel('True rating (rounded)');plt.ylabel('Average predicted rating');plt.legend();plt.title('Rating calibration');finish_fig('TR11_rating_calibration')
plt.figure(figsize=(8,4.6))
for m in MODELS:
 rows=[r for r in TUNE if r['model']==m and r['status']=='ok'];plt.scatter([r['fit_seconds'] for r in rows],[r['ndcg'] for r in rows],label=m,color=COLORS[m])
plt.xscale('symlog',linthresh=1);plt.xlabel('Fit seconds');plt.ylabel('Validation NDCG@10');plt.legend();plt.title('Tuning quality–cost tradeoff');finish_fig('TR12_tuning_tradeoff')
# Plot measured data-size learning curves and ALS iteration-budget refits if available.
for key,number in [('validation_ndcg',13),('validation_rmse',14),('validation_mae',15),('fit_seconds',16)]:
 if any(r['status']=='ok' for r in CURVE_ROWS):
  plt.figure(figsize=(8,4.6))
  for m in MODELS:
   rows=sorted([r for r in CURVE_ROWS if r['status']=='ok' and r['model']==m],key=lambda r:r['training_records']);plt.plot([r['training_records'] for r in rows],[r[key] for r in rows],marker='o',label=m,color=COLORS[m])
  plt.xlabel('Training interactions');plt.ylabel(key.replace('_',' '));plt.legend();plt.title('Learning curve — nested training subsets');finish_fig(f'TR{number:02}_{key}_learning')
for metric,number in [('rmse',17),('mae',18)]:
 rows=sorted([r for r in ALS_CURVE if r['status']=='ok'],key=lambda r:r['coordinate'])
 if rows:
  plt.figure(figsize=(7,4.5));plt.plot([r['coordinate'] for r in rows],[r['train_'+metric] for r in rows],marker='o',label='In-sample train probe');plt.plot([r['coordinate'] for r in rows],[r['validation_'+metric] for r in rows],marker='s',label='Validation probe');plt.xlabel('ALS maxIter (independent refits)');plt.ylabel(metric.upper());plt.legend();plt.title('ALS iteration-budget learning curve');finish_fig(f'TR{number:02}_als_{metric}_iterations')
# Model runtime and confidence interval plots.
plt.figure(figsize=(8,4.6));x=np.arange(len(MODELS));w=.25
for j,(key,label) in enumerate([('fit_seconds','Fit'),('ranking_score_seconds','Ranking'),('rating_score_seconds','Rating scoring')]):plt.bar(x+(j-1)*w,[next(r[key] for r in PERF if r['model']==m) for m in MODELS],w,label=label)
plt.yscale('symlog',linthresh=1);plt.xticks(x,MODELS);plt.ylabel('Seconds (symlog)');plt.title('Measured computational cost');plt.legend();finish_fig('TR19_runtime')
if PAIRED:
 plt.figure(figsize=(7,4.5));ys=np.arange(len(PAIRED));d=[r['mean_delta'] for r in PAIRED];lo=[max(0,r['mean_delta']-r['ci95_low']) for r in PAIRED];hi=[max(0,r['ci95_high']-r['mean_delta']) for r in PAIRED];plt.errorbar(d,ys,xerr=[lo,hi],fmt='o',capsize=5);plt.axvline(0,ls='--',color='black');plt.yticks(ys,[r['model'] for r in PAIRED]);plt.xlabel('Paired NDCG@10 difference vs popularity');plt.title('95% user-bootstrap confidence intervals');finish_fig('TR20_paired_uncertainty')
# Print all primary/extended metrics in notebook without pandas, with full CSV available.
def display_csv_table(name):
 rows=readrows(name)
 if not rows:return
 keys=list(rows[0]);fmt=lambda x:str(x).replace('|','/').replace('\n',' ')
 display(Markdown('### '+name.replace('_',' ').title()+'\n\n| '+' | '.join(keys)+' |\n| '+' | '.join(['---']*len(keys))+' |\n'+'\n'.join('| '+' | '.join(fmt(r.get(k,'')) for k in keys)+' |' for r in rows)))
for name in ['main_comparison','ranking_metrics_all_k','rating_metrics','common_native_rating_metrics','additional_quality','long_tail_recommendations','model_runtime','metric_winners_all','paired_bootstrap','learning_curves','als_iteration_curves']:display_csv_table(name)
print('Research exports:',len(list((OUT/'figures').glob('*.png'))),'PNG figures;',len(list((OUT/'tables').glob('*.csv'))),'CSV tables')


# Cell 40
from pyspark.ml.feature import CountVectorizerModel, Normalizer as NORM

def load_saved(name):
 base='models/'+{'Popularity':'popularity','Item CF':'cf','ALS':'als','Content':'content'}[name]
 conf=json.loads((OUT/base/'config.json').read_text());m={'name':name,'global':conf['global'],'config':conf['config'],'stats':spark.read.parquet(str(OUT/base/'stats'))}
 if name!='Popularity':
  m['ub']=spark.read.parquet(str(OUT/base/'user_bias'));m['ib']=spark.read.parquet(str(OUT/base/'item_bias'))
 if name=='Item CF':m.update(edges=spark.read.parquet(str(OUT/base/'neighbors')),residuals=spark.read.parquet(str(OUT/base/'residuals')))
 if name=='ALS':
  m['als']=ALSModel.load(str(OUT/base/'spark_model'))
  if m['config'].get('rank_feedback')=='implicit':m['rank_als']=ALSModel.load(str(OUT/base/'rank_spark_model'))
 if name=='Content':
  for key in ['vectors','coords','profiles','norms']:m[key]=spark.read.parquet(str(OUT/base/key))
  m['idf']=IDFModel.load(str(OUT/base/'idf'));m['vectorizer']=CountVectorizerModel.load(str(OUT/base/'vectorizer'));m['normalizer']=NORM.load(str(OUT/base/'normalizer'))
 return m
TESTS=[]
def test(name,fn):
 try: assert fn();TESTS.append(dict(test=name,status='pass'))
 except Exception as e:TESTS.append(dict(test=name,status='fail',error=str(e)))
 records_table(TESTS,'pipeline_tests')
test('input schema',lambda:dict(raw_r.dtypes)=={'user_id':'int','anime_id':'int','rating':'double'})
test('split total',lambda:tr.count()+va.count()+te.count()==active_n)
test('split disjoint',lambda:assign.groupBy(*KEY).count().filter('count>1').limit(1).count()==0)
test('metric fixture',lambda:abs(toy_m.filter('k=5').first().precision-.4)<1e-9)
first_item=meta.select('anime_id').first()[0];unseen=spark.createDataFrame([(-999,first_item),(-999,-999)],'user_id int,anime_id int')
for name in MODELS:
 t=FINAL_RANK[name];p=FINAL_RATING[name]
 test(name+' schema',lambda:set(KEY+['position','rank_score','native_rank_ok']).issubset(t.columns))
 test(name+' no seen items',lambda:t.join(train_final,KEY,'inner').limit(1).count()==0)
 test(name+' unique recommendations',lambda:t.groupBy(*KEY).count().filter('count>1').limit(1).count()==0)
 test(name+' bounded rating',lambda:p.filter(F.col('prediction').isNull()|F.isnan('prediction')|~F.col('prediction').between(1,10)).limit(1).count()==0)
 test(name+' full held-out rating coverage',lambda:p.count()==te.count())
 def reload_check():
  m=load_saved(name);req=te.select(*KEY).limit(20);a=score(m,req).select(*KEY,'prediction');b=score(FINAL_MODELS[name],req).select(*KEY,F.col('prediction').alias('original'))
  q=a.join(b,KEY);return q.count()==req.count() and q.filter(F.abs(F.col('prediction')-F.col('original'))>1e-5).count()==0
 test(name+' model reload',reload_check)
 test(name+' unknown IDs fallback',lambda:score(load_saved(name),unseen).filter(F.col('prediction').between(1,10)).count()==2)
failed=[r for r in TESTS if r['status']=='fail'];event('P16','executed' if not failed else 'tests_failed',passed=len(TESTS)-len(failed),failed=len(failed))
if failed:print('Review failed tests before submitting:',failed)

# Cell 42
demo_users=train_final.groupBy('user_id').count().filter('count>=5').orderBy(F.xxhash64('user_id',F.lit(SEED+11)),'user_id').limit(12).select('user_id')
demo_pairs=stable(demo_users.crossJoin(meta.select('anime_id')).join(train_final.select(*KEY),KEY,'left_anti'))
demo_all=[]
for name in MODELS:
 d=topk(score(FINAL_MODELS[name],demo_pairs),20).join(meta.select('anime_id','name','genre','type'),'anime_id').select('user_id','anime_id','name','genre','type','position','rank_score','native_rank_ok').withColumn('model',F.lit(name));demo_all.append(stable(d))
demo=demo_all[0]
for d in demo_all[1:]:demo=demo.unionByName(d)
export(demo.orderBy('user_id','model','position'),'dashboard_recommendations')
DASH_CODE = """import csv, pathlib, os, math
import streamlit as st
root=pathlib.Path(os.getenv('ANIMESPARK_OUTPUT',str(pathlib.Path(__file__).resolve().parent.parent)))
st.set_page_config(page_title='AnimeSpark Analytics',layout='wide')
def rows(name):
 p=root/'tables'/f'{name}.csv'
 if not p.exists(): return []
 with p.open(newline='') as f: return list(csv.DictReader(f))
def table(name):
 data=rows(name)
 if data:st.dataframe(data,use_container_width=True,hide_index=True)
 else:st.info('No output for this experiment profile.')
def figures(*names):
 cols=st.columns(2)
 for i,n in enumerate(names):
  p=root/'figures'/f'{n}.png'
  if p.exists():cols[i%2].image(str(p),use_container_width=True)
st.title('AnimeSpark | Recommendation Laboratory')
st.caption('PySpark • shared sampled-candidate evaluation • four models')
page=st.sidebar.radio('Explore',['Overview','Data analytics','Model comparison','Personal recommendations','Scalability','Cold start & diversity'])
if page=='Overview':
 src=rows('dataset_source');clean=rows('dataset_profile')
 if src and clean:
  a,b,c,d=st.columns(4);a.metric('Raw interactions',src[0]['records']);b.metric('Profile interactions',clean[0]['records']);c.metric('Profile users',clean[0]['users']);d.metric('Profile items',clean[0]['items'])
 st.write('Raw CSV → Spark cleaning → Parquet → shared split → four models → evaluation → dashboard')
 st.subheader('Data cleaning');table('cleaning_audit');st.subheader('Split counts');table('split_counts')
elif page=='Data analytics':
 figures('PRE01_cleaning_funnel','PRE02_removed_by_stage','PRE03_missing_raw','PRE04_missing_clean','PRE05_rating_classes','PRE06_split','PRE07_rating_shift');figures('F01','F02','F03','F04','F05','F06','F07','F08','F09','EDA10_lorenz','EDA11_mean_rating_by_type','EDA12_genre_cooccurrence');table('top_anime');table('rating_by_genre')
elif page=='Model comparison':
 table('main_comparison');figures('F10','F11','F12','F13','F14','F15','F16','F17');table('ranking_metrics_all_k');table('all_metrics_wide');table('metric_by_metric_comparison');table('metric_winners_all');table('common_native_rating_metrics');table('paired_bootstrap');figures('TR01_rating_errors','TR02_ranking_at10','TR03_precision_vs_k','TR04_recall_vs_k','TR05_ndcg_vs_k','TR13_validation_ndcg_learning','TR14_validation_rmse_learning','TR17_als_rmse_iterations','TR18_als_mae_iterations')
 st.caption('Ranking metrics are measured on the common sampled candidate pools; RMSE/MAE include fallback. Common-native scores are separately reported.')
elif page=='Personal recommendations':
 d=rows('dashboard_recommendations')
 if not d:st.info('Run the demo recommendation export first.')
 else:
  user=st.selectbox('Precomputed demo user',sorted(set(x['user_id'] for x in d),key=int));model=st.selectbox('Model',['Popularity','Item CF','ALS','Content']);k=st.slider('Top K',5,20,10,5)
  r=sorted([x for x in d if x['user_id']==user and x['model']==model and int(x['position'])<=k],key=lambda x:int(x['position']))
  st.dataframe(r,use_container_width=True,hide_index=True);st.caption('Unseen catalog items only. These are full-catalog demo lists, not injected test candidates. Score scales differ by model; false native flag means fallback.')
elif page=='Scalability':
 table('scalability');table('storage_comparison');table('spark_optimization');figures('F18','F19','F20','F21','F22','F23','scalability_throughput')
else:
 table('cold_start');table('user_activity_segments');table('item_popularity_segments');table('additional_quality');figures('F24','F25')
"""
(OUT/'dashboard'/'app.py').write_text(DASH_CODE);compile(DASH_CODE,'dashboard/app.py','exec')
DASH_STATUS='source_compiled'
if RUN_DASHBOARD_TEST:
 try:
  if importlib.util.find_spec('streamlit') is None:subprocess.check_call([sys.executable,'-m','pip','install','-q','streamlit'])
  from streamlit.testing.v1 import AppTest
  os.environ['ANIMESPARK_OUTPUT']=str(OUT)
  app=AppTest.from_file(str(OUT/'dashboard'/'app.py'),default_timeout=60).run();assert not app.exception
  for page in ['Data analytics','Model comparison','Personal recommendations','Scalability','Cold start & diversity']:
   app.sidebar.radio[0].set_value(page).run();assert not app.exception
  DASH_STATUS='streamlit_apptest_passed'
 except Exception as e:DASH_STATUS='streamlit_test_failed';print(e)
(OUT/'dashboard'/'SCREENSHOTS.md').write_text('Run streamlit run dashboard/app.py locally. Capture Overview, Model comparison, Personalized recommendations and Scalability screenshots; add them to report before printing. No screenshots are fabricated.')
event('P17','executed',dashboard_test=DASH_STATUS)

# Cell 44
WEB_TEMPLATE = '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'
# P17B — export trained Spark model representations and a real Next.js server/client.
# Only bounded item-level data leaves Spark; no raw user histories or user latent factors.
import zipfile,base64,io
WEB_ROOT=OUT/'nextjs';WEB_ROOT.mkdir(exist_ok=True)
with zipfile.ZipFile(io.BytesIO(base64.b64decode(WEB_TEMPLATE))) as z:z.extractall(WEB_ROOT)
statmap={r.anime_id:(int(r.pop_count),float(r.item_mean),int(r.positive_count)) for r in FINAL_MODELS['Popularity']['stats'].toLocalIterator()}
edge_map={}
for r in FINAL_MODELS['Item CF']['edges'].select('anime_id','neighbor','sim','n').toLocalIterator():edge_map.setdefault(r.anime_id,[]).append([int(r.neighbor),float(r.sim),int(r.n)])
coord_map={}
for r in FINAL_MODELS['Content']['coords'].select('anime_id','idx','v').toLocalIterator():coord_map.setdefault(r.anime_id,[]).append([int(r.idx),float(r.v)])
factors={r.id:[float(x) for x in r.features] for r in FINAL_MODELS['ALS']['als'].itemFactors.toLocalIterator()}
rank_factors={r.id:[float(x) for x in r.features] for r in FINAL_MODELS['ALS']['rank_als'].itemFactors.toLocalIterator()} if 'rank_als' in FINAL_MODELS['ALS'] else {}
biases={r.anime_id:float(r.item_bias) for r in FINAL_MODELS['ALS']['ib'].toLocalIterator()}
items=[]
for r in meta.select('anime_id','name','genres','type','episodes').orderBy('anime_id').toLocalIterator():
 n,mean,pos=statmap.get(r.anime_id,(0,None,0));items.append(dict(id=int(r.anime_id),name=r.name,genres=r.genres,type=r.type,episodes=r.episodes,count=n,mean=mean,positiveCount=pos,bias=biases.get(r.anime_id,0.),rankFactor=rank_factors.get(r.anime_id),vector=sorted(coord_map.get(r.anime_id,[])),neighbors=sorted(edge_map.get(r.anime_id,[])),factor=factors.get(r.anime_id)))
# Check all four required model payloads are present and finite before packaging.
assert len(items)==CAT_N and len({x['id'] for x in items})==CAT_N
assert statmap and edge_map and coord_map and factors, 'Incomplete model export; inspect saved models.'
assert all(len(v)==SELECTED['ALS']['rank'] and all(math.isfinite(x) for x in v) for v in factors.values())
assert all(math.isfinite(v) for row in coord_map.values() for _,v in row)
assert all(math.isfinite(v) and v>0 for row in edge_map.values() for _,v,_ in row)
bundle=dict(schema_version=1,model_version='V3',profile=PROFILE,created=datetime.now(timezone.utc).isoformat(),global_rating_source='training only',configs=SELECTED,items=items,metrics=MAIN)
bundle['global']=FINAL_MODELS['Popularity']['global']
model_path=WEB_ROOT/'data'/'model_bundle.json';model_path.parent.mkdir(exist_ok=True)
model_path.write_text(json.dumps(bundle,ensure_ascii=False,allow_nan=False,separators=(',',':')),encoding='utf-8')
# Node smoke test checks actual exported artifact inference; no full cross-engine numerical parity claim.
web_tests=[]
if shutil.which('node'):
 p=subprocess.run(['node','--test','tests/recommend.test.mjs'],cwd=WEB_ROOT,capture_output=True,text=True);(OUT/'logs'/'nextjs_unit_tests.txt').write_text(p.stdout+p.stderr);web_tests.append(dict(test='synthetic_engine_tests',status='pass' if p.returncode==0 else 'fail'))
 # Verify the exported bundle can be loaded and actual trained-model recommendations generated.
 script="""import {readFileSync} from 'node:fs';import {validateBundle,recommendations} from './lib/recommend.mjs';const b=validateBundle(JSON.parse(readFileSync('./data/model_bundle.json','utf8')));const h=b.items.find(x=>x.factor&&x.vector.length&&x.count>0);if(!h)throw Error('No usable history item');for(const model of ['Popularity','Item CF','ALS','Content']){const out=recommendations(b,{model,history:[{id:h.id,rating:9}],k:10});if(out.items.length!==10||out.items.some(x=>x.id===h.id||!Number.isFinite(x.score)))throw Error(model);console.log(model,JSON.stringify(out.items.slice(0,3)));}"""
 p=subprocess.run(['node','--input-type=module','-e',script],cwd=WEB_ROOT,capture_output=True,text=True);(OUT/'logs'/'nextjs_trained_bundle_test.txt').write_text(p.stdout+p.stderr);web_tests.append(dict(test='real_export_inference_smoke',status='pass' if p.returncode==0 else 'fail'))
else:web_tests.append(dict(test='node_runtime',status='not_run',reason='Node.js not installed; run npm test locally.'))
records_table(web_tests,'nextjs_integration_tests')
# Bundle the complete site including the actual model artifacts, not user data.
webzip=WORK/f'AnimeSpark_V3_{PROFILE}_nextjs.zip'
with zipfile.ZipFile(webzip,'w',zipfile.ZIP_DEFLATED) as z:
 for p in WEB_ROOT.rglob('*'):
  if p.is_file():z.write(p,p.relative_to(WEB_ROOT))
records_table([dict(catalog_items=len(items),trained_popularity_items=len(statmap),cf_items=len(edge_map),content_items=len(coord_map),als_items=len(factors),bundle_bytes=model_path.stat().st_size,zip_bytes=webzip.stat().st_size)],'nextjs_model_export')
print('Next.js model bundle:',model_path,'| Download:',webzip,'| Tests:',web_tests)

# Cell 46
README=f"""# AnimeSpark — AID 411 Big Data
Four models: popularity, item CF, Spark ALS, content TF-IDF. Apache Spark DataFrames and Parquet; no pandas transformations.

## Run
Attach Kaggle dataset https://www.kaggle.com/datasets/CooperUnion/anime-recommendations-database.
Open the provided notebook, choose PROFILE (smoke/development/full), then run all cells. Default full. For standalone Python use run_pipeline.py after adjusting DATASET and PROFILE at its top; Java/PySpark required. The generated bundle holds output summaries and dashboard assets, not the raw dataset or large checkpoints.

## Dashboard
Install dependencies: `pip install -r requirements.txt`. Run `streamlit run dashboard/app.py` from the extracted bundle. Demo lists contain recommendations for selected real users without injecting test labels. The dashboard reads CSVs produced by Spark.

## Evaluation
Per-user deterministic train/validation/test split, ranking candidate sampling and relevance ≥8. Models are tuned only on validation (full-profile tuning uses a common bounded training subset by default; see manifest) and refit on all train+validation. RMSE and MAE are computed on all held-out explicit ratings with train-only bias fallback (Bayesian global fallback for popularity); common-native subset and native coverage are reported. Ranking metrics are sampled-candidate estimates. CF similarity history cap={BASE_CONFIG['Item CF']['cap']}; report this approximation. No timestamp is available.

## Layout
`tables/` measured metrics and EDA; `figures/` charts; `dashboard/` Streamlit; `report/` report draft and slides; `models/` and `recommendations/` saved locally on Kaggle; `logs/` manifest and stage statuses.

## GitHub (manual)
Create your own repository, copy notebook and source, add README and small outputs, commit with each member's own Git account. Do not upload credentials, raw data, or large model/checkpoint files. Include dataset attribution and confirm usage conditions.

## Run metadata
Profile: {PROFILE}. Source records: {raw_n:,}. Clean full records: {clean_n:,}. Active records: {active_n:,}. See logs/manifest.json for fingerprints/configuration.
"""
(OUT/'README.md').write_text(README)
(OUT/'TEAM_CONTRIBUTIONS.md').write_text('# Team contributions (complete manually)\n\n| Member | ID | Work | Git commit link |\n|---|---|---|---|\n'+('| | | | |\n'*6))
(OUT/'dashboard'/'requirements.txt').write_text('streamlit\n')
event('P18','generated_local_files',github_publication='manual',individual_commits='manual')
with (OUT/"README.md").open("a") as f: f.write("\n## Next.js serving\nThe notebook exports a separate complete Next.js ZIP with server-side model_bundle.json. Unzip, npm install, npm test, npm run dev. The web application filters by genre/type/episodes/training mean and supports new-user ratings. ALS uses fixed item factors plus ridge fold-in. Streamlit remains the course dashboard.\n")


# Cell 48
import html

def markdown_table(rows,keys=None):
 if not rows:return '_Not run / no data._'
 keys=keys or list(rows[0]);fmt=lambda x: f'{x:.4f}' if isinstance(x,float) else ('N/A' if x is None else str(x).replace('|','/').replace(chr(10),' '))
 return '| '+' | '.join(keys)+' |\n| '+' | '.join(['---']*len(keys))+' |\n'+'\n'.join('| '+' | '.join(fmt(r.get(k)) for k in keys)+' |' for r in rows)
report_sections=[
 ('1. Introduction and problem statement','AnimeSpark compares four recommender families using Apache Spark. The objective is scalable ingestion, fair evaluation and practical recommendations rather than a single classification accuracy.'),
 ('2. Dataset description',f'Source: CooperUnion Anime Recommendations Database, Kaggle. Raw ratings: {raw_n:,}; cleaned explicit interactions: {clean_n:,}; active run: {active_n:,}. Source schema and fingerprints are in dataset_source.csv and logs/manifest.json. -1 is unrated, not a negative numerical rating.'),
 ('3. Architecture','Raw CSV → validated Spark DataFrames → Parquet → shared deterministic split → four models → unified metrics → dashboard. No pandas data processing.'),
 ('4. Preprocessing and EDA',markdown_table([{'stage':a,'records':b} for a,b in audit])+f'\n\nActive matrix sparsity: {sparsity:.6f}. See PRE01–PRE07, F01–F09 and EDA10–EDA12.'),
 ('5. Models','Popularity: independent Bayesian mean and positive count, regularized rating prediction. CF: adjusted cosine, Pearson or interaction cosine, shrinkage n/(n+λ), weighted residual prediction. ALS: explicit bias-corrected residual factorization and independent implicit ranking candidate. Content: CountVectorizer–IDF normalized vectors; weighted cosine liked/disliked profiles and bias-corrected residual prediction. Selected configurations: '+json.dumps(SELECTED)),
 ('6. Evaluation and comparison',markdown_table(MAIN,['model','rmse','mae','precision','recall','ndcg','native_rating_coverage','native_topk_coverage'])+'\n\nMetric winners: '+json.dumps(winners)+'. Ranking metrics use the same sampled candidate pools and relevant rating ≥8. The highest NDCG model is not necessarily the lowest RMSE model. See all_metrics_wide.csv, metric_by_metric_comparison.csv, ranking_metrics_all_k.csv, learning_curves.csv and als_iteration_curves.csv. Compare coverage, tuning and popularity tables before explaining the observed differences; the instructor expects a team-written interpretation.'),
 ('7. Performance analysis',markdown_table(PERF)+ '\n\nScalability: '+str(len(BENCH))+' measured benchmark rows. See scalability.csv, storage_comparison.csv, spark_optimization.csv and F18–F23. Failed trials are retained in CSV; no extrapolated measurements are invented.'),
 ('8. Dashboard screenshots','Streamlit app generated in dashboard/app.py. Next.js full-stack source and actual trained item representations are exported separately; see nextjs_model_export.csv and nextjs_integration_tests.csv. Screenshot capture is manual unless the user runs a browser capture separately. Add genuine screenshots before printing.'),
 ('9. Challenges, limitations and future work','No interaction timestamps; deterministic random split is not chronological. Sampled-candidate metrics and bounded cohorts are not full-catalog estimates. CF histories are capped for similarity estimation. Metadata genre/type/episodes are limited and popularity is skewed. Fallback makes total rating coverage high; native coverage and common-native metrics must also be shown. See cold-start and diversity tables if run.'),
 ('10. Team contributions','Complete TEAM_CONTRIBUTIONS.md with real names, IDs, work and individual commit links. Rehearse the end-to-end demo and ensure each member understands every model.')]
report='# AnimeSpark — AID 411 Big Data Project\n\nRun profile: '+PROFILE+'\n\n'+'\n\n'.join('## '+t+'\n\n'+b for t,b in report_sections)
(OUT/'report'/'final_report_draft.md').write_text(report)
# Printable HTML includes actual generated charts, no simulated dashboard screenshots.
html_parts=['<!doctype html><html><meta charset="utf-8"><title>AnimeSpark report</title><style>body{font:15px Arial;max-width:900px;margin:35px auto;color:#222} h1,h2{color:#17354b} pre{white-space:pre-wrap;overflow-wrap:anywhere} img{max-width:95%;page-break-inside:avoid} table{border-collapse:collapse;width:100%} td,th{border:1px solid #ccc;padding:5px;font-size:12px} @media print{body{margin:0}h2{page-break-after:avoid}}</style><h1>AnimeSpark — AID 411</h1><p>Run profile: '+html.escape(PROFILE)+'</p>']
for i,(title,body) in enumerate(report_sections,1):
 html_parts.append('<h2>'+html.escape(title)+'</h2><pre>'+html.escape(body)+'</pre>')
 for fig in ({4:['PRE01_cleaning_funnel','PRE05_rating_classes','F01','F04','F05','F09','EDA10_lorenz'],6:['F10','F12','F14','TR02_ranking_at10','TR10_residual_distribution','TR13_validation_ndcg_learning','TR17_als_rmse_iterations'],7:['F18','F20','F21','F23'],9:['F24','F25']}.get(i,[])):
  if (OUT/'figures'/f'{fig}.png').exists():html_parts.append(f'<img src="../figures/{fig}.png" alt="{fig}">')
html_parts.append('</html>');(OUT/'report'/'printable_report.html').write_text(''.join(html_parts))
slides=[('AnimeSpark | AID 411',['Four-model recommendation system','Apache Spark • Parquet • Streamlit',f'Profile: {PROFILE}']),('Problem & requirements',['Large-scale personalized recommendation','Fair comparison on one shared split','Scalability and live dashboard']),('Dataset',[f'{raw_n:,} raw interactions',f'{clean_n:,} usable explicit ratings',f'{active_n:,} active profile records','Genre, type, episode metadata']),('Architecture',['CSV → Spark cleaning → Parquet','Shared train/validation/test split','Four models → metrics → Streamlit']),('Four models',['Popularity baseline','Item-based CF','Spark MLlib ALS','TF-IDF content-based filtering']),('Evaluation',['Relevance ≥8; K=5,10,20','Validation-only tuning; held-out test','Sampled shared candidate pools','RMSE/MAE with fallback and native coverage']),('Main results',[f"{r['model']}: NDCG@10={r['ndcg']:.4f}; RMSE={r['rmse']:.4f}" for r in MAIN]),('Performance',[f"{r['model']}: fit {r['fit_seconds']:.2f}s; ranking {r['ranking_score_seconds']:.2f}s" for r in PERF]),('Dashboard & live demo',['Dataset analytics','Model comparison','Full-catalog demo recommendations','Scalability and robustness']),('Limitations & discussion',['No timestamps; sampled ranking evaluation','Bounded CF co-rating histories','Native versus fallback coverage','Add team names and actual screenshots'])]
(OUT/'report'/'slides_outline.md').write_text('\n\n'.join('## '+t+'\n'+'\n'.join('- '+x for x in lines) for t,lines in slides))
# Generate a real .pptx when python-pptx is available; markdown fallback always exists.
PPT_STATUS='outline_only'
try:
 from pptx import Presentation
 from pptx.util import Inches,Pt
 prs=Presentation();prs.slide_width=Inches(13.333);prs.slide_height=Inches(7.5)
 for title,items in slides:
  sl=prs.slides.add_slide(prs.slide_layouts[1]);sl.shapes.title.text=title;tf=sl.placeholders[1].text_frame;tf.clear()
  for i,item in enumerate(items):
   p=tf.paragraphs[0] if i==0 else tf.add_paragraph();p.text=item;p.font.size=Pt(24)
 prs.save(str(OUT/'report'/'presentation.pptx'));PPT_STATUS='pptx_generated'
except ImportError:print('python-pptx unavailable: slides_outline.md created. Install python-pptx to generate a PPTX.')
(OUT/'report'/'MANUAL_FINALIZATION.md').write_text("""- [ ] Confirm dataset license/terms and course execution platform approval.
- [ ] Review failed tuning/benchmark rows and pipeline tests.
- [ ] Add team interpretation of results; verify all claims.
- [ ] Capture actual Streamlit screenshots and add to report/slides.
- [ ] Add team members and contribution records; push authentic individual commits.
- [ ] Print final report and submit presentation file.
- [ ] Rehearse live pipeline and ensure everyone understands all parts.
""")
event('P19','generated_drafts',presentation=PPT_STATUS,manual_finalization=True)
manifest.update(end_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.perf_counter()-START,phase_status=PHASE_STATUS,raw_records=raw_n,clean_records=clean_n,active_records=active_n)
jsonsave('logs/manifest.json',manifest)
print('Output root:',OUT,'elapsed hours:',manifest['elapsed_seconds']/3600)
