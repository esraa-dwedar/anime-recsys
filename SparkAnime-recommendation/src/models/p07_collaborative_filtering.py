def model_cf(train,cfg):
 g,stats=train_stats(train)
 w=Window.partitionBy('user_id').orderBy(F.xxhash64('anime_id',F.lit(SEED+2)),'anime_id')
 h=train.withColumn('_r',F.row_number().over(w)).filter(F.col('_r')<=cfg['cap']).drop('_r')
 a=h.alias('a');b=h.alias('b')
 co=a.join(b,(F.col('a.user_id')==F.col('b.user_id'))&(F.col('a.anime_id')<F.col('b.anime_id'))).select(F.col('a.anime_id').alias('i'),F.col('b.anime_id').alias('j'),F.col('a.rating').alias('x'),F.col('b.rating').alias('y'))
 s=co.groupBy('i','j').agg(F.count('*').alias('n'),F.sum(F.col('x')*F.col('y')).alias('xy'),F.sum(F.col('x')**2).alias('xx'),F.sum(F.col('y')**2).alias('yy'),F.sum('x').alias('sx'),F.sum('y').alias('sy')).filter(F.col('n')>=cfg['support'])
 if cfg['similarity']=='pearson':
  den=F.sqrt(F.greatest(F.lit(0.),(F.col('xx')-F.col('sx')**2/F.col('n'))*(F.col('yy')-F.col('sy')**2/F.col('n'))));num=F.col('xy')-F.col('sx')*F.col('sy')/F.col('n')
 else:
  # Co-rated cosine, not zero-filled full-column cosine.
  den=F.sqrt(F.col('xx')*F.col('yy'));num=F.col('xy')
 sim=s.withColumn('sim',F.when(den>0,num/den)*F.col('n')/(F.col('n')+cfg['shrinkage'])).filter(F.col('sim')>0).select('i','j','sim','n')
 edges=sim.select(F.col('i').alias('anime_id'),F.col('j').alias('neighbor'),'sim','n').unionByName(sim.select(F.col('j').alias('anime_id'),F.col('i').alias('neighbor'),'sim','n'))
 ew=Window.partitionBy('anime_id').orderBy(F.desc('sim'),F.desc('n'),'neighbor')
 edges=stable(edges.withColumn('_r',F.row_number().over(ew)).filter(F.col('_r')<=cfg['neighbors']).drop('_r'))
 return {'name':'Item CF','global':g,'stats':stats,'edges':edges,'train':train,'config':cfg}

def cfscore(m,pairs):
 hist=m['train'].select('user_id',F.col('anime_id').alias('neighbor'),F.col('rating').alias('history_rating'))
 joined=pairs.join(m['edges'],'anime_id').join(hist,['user_id','neighbor'])
 p=joined.groupBy(*KEY).agg((F.sum(F.col('sim')*F.col('history_rating'))/F.sum('sim')).alias('native_rating'))
 return p.withColumn('native_rank',F.col('native_rating')).select(*KEY,'native_rank','native_rating')
