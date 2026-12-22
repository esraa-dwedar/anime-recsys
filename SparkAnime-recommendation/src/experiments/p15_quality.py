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
