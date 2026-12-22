from pyspark.ml.feature import HashingTF as HT, Normalizer as NORM

def load_saved(name):
 base='models/'+{'Popularity':'popularity','Item CF':'cf','ALS':'als','Content':'content'}[name]
 conf=json.loads((OUT/base/'config.json').read_text());m={'name':name,'global':conf['global'],'config':conf['config'],'stats':spark.read.parquet(str(OUT/base/'stats'))}
 if name=='Item CF':m.update(edges=spark.read.parquet(str(OUT/base/'neighbors')),train=spark.read.parquet(str(OUT/'splits/assignments')).filter("split!='test'").drop('split'))
 if name=='ALS':m['als']=ALSModel.load(str(OUT/base/'spark_model'))
 if name=='Content':
  for key in ['vectors','coords','profiles','norms']:m[key]=spark.read.parquet(str(OUT/base/key))
  m['idf']=IDFModel.load(str(OUT/base/'idf'));m['hashing']=HT.load(str(OUT/base/'hashing'));m['normalizer']=NORM.load(str(OUT/base/'normalizer'))
 return m
TESTS=[]
def test(name,fn):
 try: assert fn();TESTS.append(dict(test=name,status='pass'))
 except Exception as e:TESTS.append(dict(test=name,status='fail',error=str(e)))
 records_table(TESTS,'pipeline_tests')
test('input schema',lambda:dict(raw_r.dtypes)=={'user_id':'int','anime_id':'int','rating':'double'})
test('split total',lambda:tr.count()+va.count()+te.count()==active_n)
test('split disjoint',lambda:assign.groupBy(*KEY).count().filter('count>1').limit(1).count()==0)
test('metric fixture',lambda:abs(toy_m.filter('k=5').first().precision-.4)<1e-9)
first_item=meta.select('anime_id').first()[0];unseen=spark.createDataFrame([(-999,first_item),(-999,-999)],'user_id int,anime_id int')
for name in MODELS:
 t=FINAL_RANK[name];p=FINAL_RATING[name]
 test(name+' schema',lambda:set(KEY+['position','rank_score','native_rank_ok']).issubset(t.columns))
 test(name+' no seen items',lambda:t.join(train_final,KEY,'inner').limit(1).count()==0)
 test(name+' unique recommendations',lambda:t.groupBy(*KEY).count().filter('count>1').limit(1).count()==0)
 test(name+' bounded rating',lambda:p.filter(F.col('prediction').isNull()|F.isnan('prediction')|~F.col('prediction').between(1,10)).limit(1).count()==0)
 test(name+' full held-out rating coverage',lambda:p.count()==te.count())
 def reload_check():
  m=load_saved(name);req=te.select(*KEY).limit(20);a=score(m,req).select(*KEY,'prediction');b=score(FINAL_MODELS[name],req).select(*KEY,F.col('prediction').alias('original'))
  q=a.join(b,KEY);return q.count()==req.count() and q.filter(F.abs(F.col('prediction')-F.col('original'))>1e-5).count()==0
 test(name+' model reload',reload_check)
 test(name+' unknown IDs fallback',lambda:score(load_saved(name),unseen).filter(F.col('prediction').between(1,10)).count()==2)
failed=[r for r in TESTS if r['status']=='fail'];event('P16','executed' if not failed else 'tests_failed',passed=len(TESTS)-len(failed),failed=len(failed))
if failed:print('Review failed tests before submitting:',failed)
