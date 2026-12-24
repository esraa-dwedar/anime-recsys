import io,json,math,unittest,zipfile,copy
from recommender import Engine,read_bundle,validate_bundle,MODELS

def fixture(implicit=False):
    items=[dict(id=i,name=f'Synthetic item {i}',genres=[g],type=t,episodes=ep,count=n,mean=m,positiveCount=n//2,bias=0.,vector=[[v,1.]],neighbors=edges,factor=f,rankFactor=f if implicit else None) for i,g,t,ep,n,m,v,edges,f in [(1,'action','tv',12,10,8,0,[],[1.,0.]),(2,'action','tv',12,12,9,0,[[1,.5,5]],[1.,0.]),(3,'comedy','movie',1,20,7,1,[],[0.,1.]),(4,'drama','tv',24,8,8,2,[],[0.,1.])]]
    return dict(schema_version=1,model_version='V3',profile='full',global_rating_source='training only',**{'global':7.},configs={'Popularity':dict(strategy='bayesian',prior=20,support=5),'Item CF':dict(active_neighbors=10),'ALS':dict(rank=2,reg=.1,alpha=10,rank_feedback='implicit' if implicit else 'explicit'),'Content':dict(dim=3,weight='rating',negative_weight=.5)},items=items)

class Tests(unittest.TestCase):
    def setUp(self): self.b=fixture();self.e=Engine(self.b)
    def test_version_rejection(self):
        b=copy.deepcopy(self.b);b['model_version']='V2'
        with self.assertRaises(ValueError):validate_bundle(b)
    def test_zip_import(self):
        buf=io.BytesIO()
        with zipfile.ZipFile(buf,'w') as z:z.writestr('data/model_bundle.json',json.dumps(self.b))
        self.assertEqual(read_bundle(buf.getvalue()),self.b)
    def test_wrong_zip(self):
        buf=io.BytesIO()
        with zipfile.ZipFile(buf,'w') as z:z.writestr('tables/main_comparison.csv','model,rmse')
        with self.assertRaises(ValueError):read_bundle(buf.getvalue())
    def test_run_identity(self):
        with self.assertRaises(ValueError):validate_bundle(self.b,dict(profile='wrong',configs=self.b['configs']))
    def test_bayes(self):
        r,_=self.e.recommend('Popularity',genres=['action']);self.assertAlmostEqual(r[0]['score'],(12*9+20*7)/32)
    def test_positive_count(self):
        b=fixture();b['configs']['Popularity']['strategy']='positive_count';r,_=Engine(b).recommend('Popularity');self.assertEqual(r[0]['id'],3)
    def test_all_models_filters(self):
        for model in MODELS:
            r,total=self.e.recommend(model,[dict(id=1,rating=9)],genres=['action'],max_episodes=12,k=10);self.assertEqual(total,1);self.assertEqual(r[0]['id'],2);self.assertTrue(r[0]['native']);self.assertTrue(1<=r[0]['predicted_rating']<=10)
    def test_residual_cf(self):
        r,_=self.e.recommend('Item CF',[dict(id=1,rating=9)],genres=['action']);self.assertAlmostEqual(r[0]['score'],9)
    def test_als_ridge(self):
        r,_=self.e.recommend('ALS',[dict(id=1,rating=9)],genres=['action']);ub=2/11;self.assertAlmostEqual(r[0]['score'],7+ub+(2-ub)/1.1)
    def test_implicit(self):
        r,_=Engine(fixture(True)).recommend('ALS',[dict(id=1,rating=9)],genres=['action']);self.assertTrue(r[0]['native']);self.assertAlmostEqual(r[0]['score'],21/22.1)
    def test_content_positive(self):
        r,_=self.e.recommend('Content',[dict(id=1,rating=9)],genres=['action']);self.assertAlmostEqual(r[0]['score'],1)
    def test_content_negative(self):
        r,_=self.e.recommend('Content',[dict(id=1,rating=2)],genres=['action']);self.assertAlmostEqual(r[0]['score'],-.5)
    def test_content_unseen_feature(self):
        r,_=self.e.recommend('Content',[dict(id=1,rating=9)]);self.assertFalse(next(x for x in r if x['id']==3)['native']);self.assertFalse(next(x for x in r if x['id']==4)['native'])
    def test_coldstart(self):
        for m in ('Item CF','ALS','Content'):
            r,_=self.e.recommend(m);self.assertEqual(r[0]['source'],'Popularity fallback');self.assertEqual(r[0]['id'],3)
    def test_bad_rating(self):
        with self.assertRaises(ValueError):self.e.recommend('Content',[dict(id=1,rating=11)])
    def test_missing_factor(self):
        b=fixture();b['items'][0]['factor']=[1];
        with self.assertRaises(ValueError):validate_bundle(b)

if __name__=='__main__':unittest.main()
