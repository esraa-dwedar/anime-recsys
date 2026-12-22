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
