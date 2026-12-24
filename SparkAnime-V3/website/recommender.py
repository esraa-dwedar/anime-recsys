"""CPU inference from the V3 P17B export. No Spark or training needed at serving time."""
from __future__ import annotations
from collections import defaultdict
import json, math, zipfile, io
from pathlib import Path
import numpy as np

MODELS = ('Popularity', 'Item CF', 'ALS', 'Content')
MAX_BYTES = 80_000_000

def read_bundle(source):
    """Accept the actual JSON or Next.js ZIP; never extract arbitrary ZIP paths."""
    if isinstance(source, (str, Path)):
        p = Path(source)
        if p.stat().st_size > MAX_BYTES: raise ValueError('Model file exceeds 80 MB.')
        raw = p.read_bytes()
    else:
        raw = bytes(source)
    if len(raw) > MAX_BYTES: raise ValueError('Model file exceeds 80 MB.')
    if raw[:4] == b'PK\x03\x04':
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            matches = [x for x in z.infolist() if x.filename.replace('\\','/').endswith('/model_bundle.json') or x.filename == 'model_bundle.json']
            if len(matches) != 1: raise ValueError('Expected exactly one model_bundle.json. Use the V3 Next.js ZIP, not the submission ZIP.')
            if matches[0].file_size > MAX_BYTES: raise ValueError('Uncompressed model exceeds 80 MB.')
            raw = z.read(matches[0])
    return json.loads(raw)

def finite(x):
    return isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x)

def validate_bundle(b, expected=None):
    if not isinstance(b,dict) or b.get('schema_version')!=1 or b.get('model_version')!='V3':
        raise ValueError('The V3 schema-1 trained bundle is required. V2 or other dataset bundles are not accepted.')
    if not finite(b.get('global')) or not 1<=b['global']<=10: raise ValueError('Invalid training global mean.')
    cfg=b.get('configs',{}); items=b.get('items',[])
    if not all(m in cfg for m in MODELS) or not items: raise ValueError('Incomplete model configuration or catalog.')
    d=cfg['ALS']['rank']; dim=cfg['Content']['dim']
    if not isinstance(d,int) or not 1<=d<=256 or not isinstance(dim,int) or not 1<=dim<=65536: raise ValueError('Invalid feature dimensions.')
    ids=set();counts=dict(catalog_items=len(items),trained_popularity_items=0,cf_items=0,content_items=0,als_items=0)
    for x in items:
        i=x.get('id')
        if not isinstance(i,int) or i in ids or not isinstance(x.get('name'),str) or not isinstance(x.get('genres'),list) or not all(isinstance(g,str) for g in x['genres']): raise ValueError('Invalid or duplicate catalog item.')
        ids.add(i)
        if not finite(x.get('count')) or x['count']<0 or not finite(x.get('bias',0)) or not finite(x.get('positiveCount',0)) or not 0<=x.get('positiveCount',0)<=x['count']: raise ValueError('Invalid popularity statistics or bias.')
        if x.get('mean') is not None and (not finite(x['mean']) or not 1<=x['mean']<=10): raise ValueError('Invalid item mean.')
        if x['count']>0:
            if x.get('mean') is None: raise ValueError('Missing trained item mean.')
            counts['trained_popularity_items']+=1
        for key in ['factor','rankFactor']:
            v=x.get(key)
            if v is not None and (not isinstance(v,list) or len(v)!=d or not all(finite(a) for a in v)): raise ValueError('Invalid ALS factor.')
        if x.get('factor') is not None: counts['als_items']+=1
        coords=x.get('vector'); edges=x.get('neighbors')
        if not isinstance(coords,list) or not isinstance(edges,list): raise ValueError('Missing sparse item vectors or CF edges.')
        for row in coords:
            if len(row)!=2 or not isinstance(row[0],int) or not 0<=row[0]<dim or not finite(row[1]) or row[1]<0: raise ValueError('Invalid TF-IDF coordinate.')
        for row in edges:
            if len(row)!=3 or not isinstance(row[0],int) or not finite(row[1]) or row[1]<=0 or not isinstance(row[2],int) or row[2]<1: raise ValueError('Invalid CF edge.')
        counts['content_items']+=bool(coords); counts['cf_items']+=bool(edges)
    if any(row[0] not in ids for x in items for row in x['neighbors']): raise ValueError('CF neighbor outside catalog.')
    if not all(counts[k]>0 for k in ('trained_popularity_items','cf_items','content_items','als_items')): raise ValueError('One or more learned model payloads are absent.')
    if cfg['ALS'].get('rank_feedback')=='implicit' and not any(x.get('rankFactor') is not None for x in items): raise ValueError('Implicit ranking factors missing.')
    if expected:
        if b.get('profile')!=expected['profile'] or cfg!=expected['configs']: raise ValueError('Bundle configuration does not match the uploaded V3 execution.')
        if counts!=expected['counts']: raise ValueError(f'Export catalog counts do not match the uploaded run: {counts}')
        actual={x['model']:x for x in b.get('metrics',[])}
        for row in expected['metrics']:
            a=actual.get(row['model'],{})
            for k in ('rmse','mae','precision','recall','ndcg'):
                if not finite(a.get(k)) or not math.isclose(a[k],row[k],rel_tol=1e-8,abs_tol=1e-10): raise ValueError('Bundle metrics do not match the supplied run; do not mix model versions.')
    return b

class Engine:
    def __init__(self,bundle,expected=None):
        self.b=validate_bundle(bundle,expected);self.cfg=bundle['configs'];self.mu=float(bundle['global']);self.items=bundle['items'];self.by_id={x['id']:x for x in self.items}
        self.genres=sorted({g for x in self.items for g in x['genres']}); self.types=sorted({x['type'] for x in self.items if x.get('type')})
        self.d=self.cfg['ALS']['rank']
        self.implicit=self.cfg['ALS'].get('rank_feedback')=='implicit'
        self.gram=None
        if self.implicit:
            q=np.asarray([x['rankFactor'] for x in self.items if x.get('rankFactor') is not None],dtype=float)
            self.gram=q.T@q
    def recommend(self,model,history=(),genres=(),anime_type=None,max_episodes=None,min_rating=None,k=10,exclude_adult=False):
        if model not in MODELS: raise ValueError('Unknown model.')
        if len(history)>30 or not 1<=k<=50: raise ValueError('Use 0–30 history ratings and 1–50 recommendations.')
        hist={}
        for h in history:
            i,r=h['id'],h['rating']
            if i not in self.by_id or not finite(r) or not 1<=r<=10: raise ValueError('Invalid history rating.')
            hist[i]=float(r)
        bias=lambda i: float(self.by_id[i].get('bias',0))
        ub=sum(r-self.mu-bias(i) for i,r in hist.items())/(len(hist)+10)
        residual={i:r-self.mu-ub-bias(i) for i,r in hist.items()}
        likes=defaultdict(float); dislikes=defaultdict(float);den=defaultdict(float);num=defaultdict(float)
        for i,r in hist.items():
            for j,v in self.by_id[i]['vector']:
                den[j]+=v;num[j]+=v*residual[i]
                likes[j]+=v*(r/10 if self.cfg['Content']['weight']!='uniform' else 1) if r>=8 else 0
                if r<=5: dislikes[j]+=v*(10-r)/10
        lp=math.sqrt(sum(v*v for v in likes.values()));ln=math.sqrt(sum(v*v for v in dislikes.values()))
        als_cfg=self.cfg['ALS'];reg=float(als_cfg['reg']);explicit=None;ranking=None
        if model=='ALS':
            pairs=[(self.by_id[i]['factor'],residual[i]) for i in hist if self.by_id[i].get('factor') is not None]
            if pairs:
                q=np.asarray([v for v,_ in pairs]);r=np.asarray([r for _,r in pairs]);explicit=np.linalg.solve(q.T@q+max(reg,1e-8)*len(pairs)*np.eye(self.d),q.T@r)
            ranking=explicit
            if self.implicit:
                positives=[(self.by_id[i]['rankFactor'],als_cfg.get('alpha',10)*(r-8+1)) for i,r in hist.items() if r>=8 and self.by_id[i].get('rankFactor') is not None]
                ranking=None
                if positives:
                    q=np.asarray([v for v,_ in positives]);c=np.asarray([v for _,v in positives]);ranking=np.linalg.solve(self.gram+q.T@(c[:,None]*q)+max(reg,1e-8)*len(positives)*np.eye(self.d),q.T@(1+c))
        result=[]; wanted=set(genres)
        for x in self.items:
            i=x['id'];n=x['count'];mean=x.get('mean');ep=x.get('episodes')
            if i in hist or (wanted and not wanted.issubset(x['genres'])) or (anime_type and x['type']!=anime_type) or (max_episodes is not None and (ep is None or ep>max_episodes)) or (min_rating is not None and (mean is None or mean<min_rating)) or (exclude_adult and 'hentai' in x['genres']):continue
            base=self.mu+ub+bias(i); rank=None; rating=None;reason=''
            if model=='Popularity':
                c=self.cfg[model];m=c['prior'];rating=(n*mean+m*self.mu)/(n+m) if n and mean is not None else None
                support=x.get('positiveCount',0) if c['strategy']=='positive_count' else n
                if support>=c['support'] and rating is not None:rank=support if c['strategy']=='positive_count' else rating
                reason='Selected training-only popularity strategy'
            elif model=='Item CF':
                matched=sorted((e for e in x['neighbors'] if e[0] in hist),key=lambda e:(-e[1],-e[2],e[0]))[:self.cfg[model]['active_neighbors']]
                if matched:
                    rating=base+sum(s*residual[j] for j,s,_ in matched)/sum(abs(s) for _,s,_ in matched);rank=rating
                reason=f'{len(matched)} learned neighbors; weighted residuals'
            elif model=='ALS':
                if explicit is not None and x.get('factor') is not None:rating=base+float(explicit@x['factor'])
                factor=x.get('rankFactor') if self.implicit else x.get('factor')
                if ranking is not None and factor is not None:rank=float(ranking@factor)+(0 if self.implicit else base)
                reason='Trained item factors + regularized new-user fold-in'
            else:
                vec=x['vector'];overlap=any(j in den for j,v in vec)
                if overlap:
                    d=sum(v*den.get(j,0) for j,v in vec)
                    if d>0:rating=base+sum(v*num.get(j,0) for j,v in vec)/d
                    if lp>0 or ln>0:
                        rank=(sum(v*likes.get(j,0) for j,v in vec)/lp if lp else 0)-self.cfg[model]['negative_weight']*(sum(v*dislikes.get(j,0) for j,v in vec)/ln if ln else 0)
                reason='Weighted cosine of liked and disliked anime'
            native=rank is not None and math.isfinite(rank)
            native_rating=rating is not None and math.isfinite(rating)
            fallback=self.mu if model=='Popularity' else base
            result.append(dict(id=i,name=x['name'],genres=', '.join(x['genres']),type=x['type'],episodes=ep,training_mean=mean,count=n,score=float(rank if native else n),predicted_rating=max(1.,min(10.,float(rating if native_rating else fallback))),native=native,native_rating=native_rating,source=model if native else 'Popularity fallback',reason=reason if native else 'No native ranking score; training interaction count'))
        result.sort(key=lambda x:(not x['native'],-x['score'],-x['count'],x['id']))
        return result[:k],len(result)
