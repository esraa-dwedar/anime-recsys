"""Run integration checks against the bundled, measured V3 item artifacts."""
import json, math, unittest
from pathlib import Path
from recommender import Engine, read_bundle, MODELS
ROOT=Path(__file__).resolve().parents[1]

class RealBundleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine=Engine(read_bundle(ROOT/'models/model_bundle.json'),json.loads((ROOT/'models/expected_run.json').read_text()))
        eligible=[x for x in cls.engine.items if x['factor'] and x['vector'] and x['neighbors'] and x['count']>0 and 'hentai' not in x['genres']]
        eligible.sort(key=lambda x:(-x['count'], x['id']))
        cls.history=[{'id':x['id'],'rating':r} for x,r in zip(eligible[:3],[9,8,3])]

    def check_output(self, rows, k, history):
        self.assertEqual(len(rows),k)
        self.assertEqual(len({x['id'] for x in rows}),k)
        self.assertTrue(all(x['id'] not in {h['id'] for h in history} for x in rows))
        self.assertTrue(all(math.isfinite(x['score']) and 1<=x['predicted_rating']<=10 for x in rows))

    def test_personalized(self):
        for model in MODELS:
            with self.subTest(model=model):
                rows,total=self.engine.recommend(model,self.history,k=10)
                self.check_output(rows,10,self.history)
                self.assertTrue(all(x['native'] for x in rows))
                self.assertGreaterEqual(total,10)
                self.assertEqual(rows,self.engine.recommend(model,self.history,k=10)[0])
                print(f'{model}: personalized, 10 native; first: {rows[0]["name"]}')

    def test_cold_start(self):
        for model in MODELS:
            with self.subTest(model=model):
                rows,_=self.engine.recommend(model,[],k=10)
                self.check_output(rows,10,[])
                if model!='Popularity': self.assertTrue(all(not x['native'] for x in rows))
                print(f'{model}: cold-start passed')

    def test_filters(self):
        for model in MODELS:
            with self.subTest(model=model):
                rows,_=self.engine.recommend(model,self.history,genres=['action'],anime_type='tv',max_episodes=26,min_rating=7,k=5,exclude_adult=True)
                self.check_output(rows,5,self.history)
                for x in rows:
                    item=self.engine.by_id[x['id']]
                    self.assertIn('action',item['genres']);self.assertNotIn('hentai',item['genres'])
                    self.assertEqual(item['type'],'tv');self.assertLessEqual(item['episodes'],26);self.assertGreaterEqual(item['mean'],7)
                print(f'{model}: genre, format, episode and rating filters passed')
