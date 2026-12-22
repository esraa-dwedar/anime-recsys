def model_als(train,cfg):
 g,stats=train_stats(train)
 blocks=max(2,min(8,CFG['parts']//2))
 estimator=ALS(userCol='user_id',itemCol='anime_id',ratingCol='rating',rank=cfg['rank'],regParam=cfg['reg'],maxIter=cfg['iterations'],implicitPrefs=False,coldStartStrategy='nan',seed=SEED,numUserBlocks=blocks,numItemBlocks=blocks,checkpointInterval=3)
 estimator=estimator.setPredictionCol('prediction')
 als=estimator.fit(train)
 return {'name':'ALS','global':g,'stats':stats,'als':als,'config':cfg}

def alsscore(m,pairs):
 p=m['als'].transform(pairs).withColumn('native_rating',F.when(~F.isnan('prediction'),F.col('prediction').cast('double')))
 return p.select(*KEY,F.col('native_rating').alias('native_rank'),'native_rating')
