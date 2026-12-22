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
