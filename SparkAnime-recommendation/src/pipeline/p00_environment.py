import os, sys, subprocess, importlib.util, shutil, json, time, math, hashlib, random, platform, traceback, csv, gc, statistics, socket
from pathlib import Path
from datetime import datetime, timezone
PROFILE = os.getenv("ANIMESPARK_PROFILE", "full")  # smoke | development | full
RUN_TUNING = os.getenv("ANIMESPARK_RUN_TUNING", "1") == "1"
RUN_SCALABILITY = os.getenv("ANIMESPARK_RUN_SCALABILITY", "1") == "1"
RUN_ADVANCED = os.getenv("ANIMESPARK_RUN_ADVANCED", "1") == "1"
RUN_LEARNING_CURVES = os.getenv("ANIMESPARK_RUN_LEARNING_CURVES", "1") == "1"  # additional measured refits on bounded subsets
RUN_DASHBOARD_TEST = os.getenv("ANIMESPARK_RUN_DASHBOARD_TEST", "0") == "1"  # optional Streamlit AppTest; enable for submission verification
TUNING_TRAIN_LIMIT = 1000000  # full profile tuning on a nested subset; None = full training pool
SEED = 42
DATASET = Path(os.getenv('ANIMESPARK_DATASET', '/kaggle/input/datasets/CooperUnion/anime-recommendations-database'))
WORK = Path(os.getenv('ANIMESPARK_WORK', str(Path('/kaggle/working') if Path('/kaggle').exists() else Path.cwd() / 'runs'))).resolve()
OUT = WORK / 'animespark_v2' / PROFILE
PROFILES = {
 'smoke': dict(limit=30000, users=60, negatives=50, cf_cap=18, cf_neighbors=20, rank=8, iterations=3, parts=8, bench_sizes=[5000,15000,30000], repeats=1, tune_users=40),
 'development': dict(limit=1000000, users=500, negatives=250, cf_cap=35, cf_neighbors=40, rank=20, iterations=8, parts=32, bench_sizes=[100000,500000,1000000], repeats=1, tune_users=250),
 'full': dict(limit=None, users=2000, negatives=500, cf_cap=50, cf_neighbors=50, rank=30, iterations=10, parts=64, bench_sizes=[100000,500000,1000000,2000000,5000000], repeats=2, tune_users=500),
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
from pyspark.ml.feature import HashingTF, IDF, Normalizer, IDFModel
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
