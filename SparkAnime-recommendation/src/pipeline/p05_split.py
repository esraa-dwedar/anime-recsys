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
