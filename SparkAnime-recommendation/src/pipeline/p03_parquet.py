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
