"""Copy a verified V3 model export to the application's model directory."""
import argparse,json,sys
from pathlib import Path
from recommender import read_bundle,validate_bundle,Engine
ROOT=Path(__file__).resolve().parent
p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',help='V3 Next.js ZIP or model_bundle.json');a=p.parse_args()
try:
    expected=json.loads((ROOT/'models/expected_run.json').read_text());b=validate_bundle(read_bundle(a.source),expected)
    engine=Engine(b);h=next(x for x in b['items'] if x.get('factor') and x['vector'] and x['count']>0)
    for m in engine.cfg:
        r,_=engine.recommend(m,[{'id':h['id'],'rating':9}],k=10)
        assert len(r)==10 and all(x['id']!=h['id'] for x in r)
        print(f'{m}: smoke test passed ({len(r)} results, {sum(x["native"] for x in r)} native)')
    target=ROOT/'models/model_bundle.json';tmp=target.with_suffix('.tmp');tmp.write_text(json.dumps(b,ensure_ascii=False,allow_nan=False,separators=(',',':')),encoding='utf-8');tmp.replace(target)
    print(f'Imported {len(b["items"]):,} items into {target}')
except Exception as e:
    print(f'Import failed: {e}',file=sys.stderr);sys.exit(1)
