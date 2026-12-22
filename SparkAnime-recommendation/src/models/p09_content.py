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
 g,stats=train_stats(train)
 tokens=content_tokens(cfg)
 hashing=HashingTF(inputCol='tokens',outputCol='tf',numFeatures=cfg['dim'],binary=True)
 tf=hashing.transform(tokens)
 # IDF is fitted on training-catalog items only; transform all metadata including unseen items.
 idf=IDF(inputCol='tf',outputCol='tfidf').fit(tf.join(stats.select('anime_id'),'anime_id','left_semi'))
 normalizer=Normalizer(inputCol='tfidf',outputCol='features',p=2.0)
 vec=stable(normalizer.transform(idf.transform(tf)).select('anime_id','features'))
 coords=stable(vec.select('anime_id',F.explode(nonzero('features')).alias('z')).select('anime_id',F.col('z.idx').alias('idx'),F.col('z.value').alias('v')))
 j=train.join(F.broadcast(coords),'anime_id')
 weight=F.lit(1.) if cfg['weight']=='uniform' else F.col('rating')/10.
 profiles=j.groupBy('user_id','idx').agg(F.sum('v').alias('den'),F.sum(F.col('v')*F.col('rating')).alias('num'),F.sum(F.when(F.col('rating')>=REL,F.col('v')*weight).otherwise(0.)).alias('liked'))
 profiles=stable(profiles)
 norms=stable(profiles.groupBy('user_id').agg(F.sqrt(F.sum(F.col('liked')**2)).alias('norm')))
 return {'name':'Content','global':g,'stats':stats,'vectors':vec,'coords':coords,'profiles':profiles,'norms':norms,'idf':idf,'hashing':hashing,'normalizer':normalizer,'config':cfg}

def contentscore(m,pairs):
 j=pairs.join(F.broadcast(m['coords']),'anime_id').join(m['profiles'],['user_id','idx'])
 p=j.groupBy(*KEY).agg(F.sum(F.col('v')*F.col('num')).alias('num'),F.sum(F.col('v')*F.col('den')).alias('den'),F.sum(F.col('v')*F.col('liked')).alias('dot')).join(m['norms'],'user_id')
 return p.select(*KEY,F.when(F.col('norm')>0,F.col('dot')/F.col('norm')).alias('native_rank'),F.when(F.col('den')>0,F.col('num')/F.col('den')).alias('native_rating'))

BUILD={'Popularity':model_pop,'Item CF':model_cf,'ALS':model_als,'Content':model_content}
SCORE={'Popularity':popscore,'Item CF':cfscore,'ALS':alsscore,'Content':contentscore}

def fit(name,train,cfg):
 model,seconds=timed(lambda:BUILD[name](train,cfg));return model,seconds

def score(m,requests):
 pairs=requests.select(*KEY).distinct()
 native=SCORE[m['name']](m,pairs)
 p=requests.join(native,KEY,'left').join(m['stats'],'anime_id','left')
 p=p.withColumn('pop_count',F.coalesce('pop_count',F.lit(0))).withColumn('fallback_rating',F.coalesce('item_mean',F.lit(m['global'])))
 return p.withColumn('native_rank_ok',F.col('native_rank').isNotNull() & ~F.isnan('native_rank')).withColumn('native_rating_ok',F.col('native_rating').isNotNull() & ~F.isnan('native_rating')).withColumn('rank_score',F.when(F.col('native_rank_ok'),F.col('native_rank')).otherwise(F.col('pop_count').cast('double'))).withColumn('prediction',F.greatest(F.lit(1.),F.least(F.lit(10.),F.when(F.col('native_rating_ok'),F.col('native_rating')).otherwise(F.col('fallback_rating')))))

def topk(scored,k=max(KS)):
 w=Window.partitionBy('user_id').orderBy(F.desc('native_rank_ok'),F.desc('rank_score'),F.desc('pop_count'),'anime_id')
 return scored.withColumn('position',F.row_number().over(w)).filter(F.col('position')<=k)
