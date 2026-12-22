def train_stats(train):
 g=float(train.agg(F.avg('rating')).first()[0] or 5.5)
 stats=stable(train.groupBy('anime_id').agg(F.count('*').alias('pop_count'),F.avg('rating').alias('item_mean')))
 return g,stats

def model_pop(train,cfg):
 g,stats=train_stats(train)
 return {'name':'Popularity','global':g,'stats':stats,'config':cfg}

def popscore(m,pairs):
 p=pairs.join(m['stats'],'anime_id','left');g=m['global'];strategy=m['config'].get('strategy','count')
 rank=F.col('pop_count').cast('double') if strategy=='count' else F.col('item_mean') if strategy=='mean' else (F.col('pop_count')*F.col('item_mean')+20*g)/(F.col('pop_count')+20)
 return p.select(*KEY,rank.alias('native_rank'),F.col('item_mean').alias('native_rating'))
BASE_CONFIG={'Popularity':{'strategy':'count'},'Item CF':{'similarity':'cosine','neighbors':CFG['cf_neighbors'],'support':3,'shrinkage':10.0,'cap':CFG['cf_cap']},'ALS':{'rank':CFG['rank'],'reg':.1,'iterations':CFG['iterations']},'Content':{'features':'combined','dim':128,'weight':'rating'}}
