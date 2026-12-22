"""Test the actual V2 export and compare with the existing Node inference engine."""
from pathlib import Path
import json
import math
import subprocess
import unittest
from recommender import Recommender, MODELS

ROOT=Path(__file__).resolve().parents[1]
BUNDLE=ROOT/'web/data/model_bundle.json'

class ActualExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine=Recommender.load(BUNDLE)
        cls.item=next(x for x in cls.engine.items if x['factor'] and x['vector'] and x['count']>0)
        cls.history=[{'id':cls.item['id'],'rating':9}]

    def test_all_models_and_node_parity(self):
        reqs=[{'model':m,'history':self.history,'k':10} for m in MODELS]
        reqs += [{'model':m,'history':[],'genres':['action'],'type':'tv','maxEpisodes':26,'minRating':7,'k':5} for m in MODELS]
        code="""import {readFileSync} from 'node:fs';import {recommendations,validateBundle} from './lib/recommend.mjs';const b=validateBundle(JSON.parse(readFileSync('./data/model_bundle.json','utf8')));const requests=JSON.parse(process.argv[1]);console.log(JSON.stringify(requests.map(r=>recommendations(b,r))));"""
        expected=json.loads(subprocess.check_output(['node','--input-type=module','-e',code,json.dumps(reqs)],cwd=ROOT/'web',text=True))
        for req,other in zip(reqs,expected):
            with self.subTest(model=req['model'],history=bool(req['history'])):
                out=self.engine.recommend(req['model'],req['history'],req.get('genres',[]),req.get('type',''),req.get('maxEpisodes'),req.get('minRating'),req['k'])
                self.assertEqual(out['total'],other['total'])
                self.assertEqual(len(out['items']),req['k'])
                self.assertEqual([i['id'] for i in out['items']],[i['id'] for i in other['items']])
                for a,b in zip(out['items'],other['items']):
                    self.assertNotIn(a['id'],[h['id'] for h in req['history']])
                    self.assertEqual(a['source'],b['source'])
                    self.assertTrue(math.isclose(a['score'],b['score'],rel_tol=1e-8,abs_tol=1e-8))
                print(req['model'], 'personalized' if req['history'] else 'filtered cold-start', 'PASS', flush=True)

    def test_native_scores(self):
        for model in MODELS:
            result=self.engine.recommend(model,self.history)
            self.assertTrue(any(x['native'] for x in result['items']),model)

    def test_bad_rating(self):
        with self.assertRaises(ValueError): self.engine.recommend('ALS',[{'id':self.item['id'],'rating':11}])

if __name__=='__main__': unittest.main(verbosity=2)
