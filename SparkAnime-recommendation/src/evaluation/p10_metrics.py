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
