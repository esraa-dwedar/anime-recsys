"""Live V2 inference from the exact training export (no retraining).

Mirrors web/lib/recommend.mjs. New-user ALS uses regularized least-squares
fold-in, not a saved offline user factor. Native-first ordering and fallback
scores are retained for compatibility with the original V2 serving engine.
"""
import json
import math
from pathlib import Path
import numpy as np

MODELS = ('Popularity', 'Item CF', 'ALS', 'Content')


class Recommender:
    def __init__(self, bundle):
        if bundle.get('schema_version') != 1 or not bundle.get('items'):
            raise ValueError('Invalid V2 trained model bundle.')
        if not all(m in bundle.get('configs', {}) for m in MODELS):
            raise ValueError('One or more trained model configurations are missing.')
        self.bundle = bundle
        self.items = bundle['items']
        self.configs = bundle['configs']
        self.by_id = {i['id']: i for i in self.items}
        if len(self.by_id) != len(self.items):
            raise ValueError('Duplicate catalog item IDs.')
        self.global_mean = float(bundle['global'])
        self.genres = sorted({g for i in self.items for g in i['genres']})
        self.types = sorted({i['type'] for i in self.items if i['type']})

    @classmethod
    def load(cls, path):
        with Path(path).open(encoding='utf-8') as f:
            return cls(json.load(f))

    def _fold_in(self, history):
        cfg = self.configs['ALS']
        pairs = [(self.by_id[i]['factor'], r) for i, r in history.items()
                 if self.by_id[i]['factor'] is not None]
        if not pairs:
            return None
        factors = np.asarray([v for v, _ in pairs], dtype=float)
        ratings = np.asarray([r for _, r in pairs], dtype=float)
        reg = max(1e-8, float(cfg['reg'])) * len(pairs)
        try:
            return np.linalg.solve(factors.T @ factors + reg * np.eye(cfg['rank']),
                                   factors.T @ ratings)
        except np.linalg.LinAlgError:
            return None

    def _popularity(self, item):
        n, mean = item['count'], item['mean']
        if not n or mean is None:
            return None
        strategy = self.configs['Popularity']['strategy']
        if strategy == 'count':
            return n
        if strategy == 'mean':
            return mean
        return (n * mean + 20 * self.global_mean) / (n + 20)

    def recommend(self, model='Content', history=(), genres=(), anime_type='',
                  max_episodes=None, min_rating=None, k=10):
        if model not in MODELS:
            raise ValueError('Unknown model.')
        if len(history) > 30:
            raise ValueError('Rate at most 30 anime.')
        hist = {}
        for h in history:
            i, r = h['id'], float(h['rating'])
            if i not in self.by_id or not math.isfinite(r) or not 1 <= r <= 10:
                raise ValueError('Invalid anime ID or rating (1–10).')
            hist[i] = r
        if not isinstance(k, int) or not 1 <= k <= 50:
            raise ValueError('Top K must be between 1 and 50.')
        if max_episodes is not None and (not isinstance(max_episodes, int) or max_episodes < 1):
            raise ValueError('Invalid episode limit.')
        if min_rating is not None and (not math.isfinite(min_rating) or not 1 <= min_rating <= 10):
            raise ValueError('Minimum rating must be between 1 and 10.')
        genres = {g.lower().strip() for g in genres}
        anime_type = anime_type.lower().strip()
        profile = {}
        for i, r in hist.items():
            for index, value in self.by_id[i]['vector']:
                weight = (1.0 if self.configs['Content']['weight'] == 'uniform' else r / 10) if r >= 8 else 0.0
                profile[index] = profile.get(index, 0.0) + value * weight
        norm = math.hypot(*profile.values())
        uf = self._fold_in(hist) if model == 'ALS' else None
        scored = []
        for item in self.items:
            if (item['id'] in hist or (anime_type and item['type'] != anime_type)
                or not genres.issubset(item['genres'])
                or (max_episodes is not None and (item['episodes'] is None or item['episodes'] > max_episodes))
                or (min_rating is not None and (item['mean'] is None or item['mean'] < min_rating))):
                continue
            native, reason = None, ''
            if model == 'Popularity':
                native = self._popularity(item)
                reason = 'Training-set popularity / rating'
            elif model == 'Item CF':
                num = den = 0.0
                for j, sim in item['neighbors']:
                    if j in hist:
                        num += sim * hist[j]
                        den += sim
                if den > 0:
                    native = num / den
                    reason = 'Weighted ratings from learned item neighbors'
            elif model == 'ALS' and uf is not None and item['factor'] is not None:
                native = float(np.dot(uf, item['factor']))
                reason = 'ALS item factors with regularized new-user fold-in'
            elif model == 'Content' and norm > 0:
                overlap = [(j, v) for j, v in item['vector'] if j in profile]
                if overlap:
                    native = sum(profile[j] * v for j, v in overlap) / norm
                    reason = 'Cosine similarity to your liked anime (rating ≥ 8)'
            ok = native is not None and math.isfinite(native)
            scored.append({**{key: item[key] for key in ('id','name','genres','type','episodes','mean','count')},
                           'score': native if ok else item['count'], 'native': ok,
                           'source': model if ok else 'Popularity fallback',
                           'reason': reason if ok else 'Popularity fallback: no native model score'})
        scored.sort(key=lambda x: (-int(x['native']), -x['score'], -x['count'], x['id']))
        notice = None
        if not hist and model != 'Popularity':
            notice = 'No rating history: filtered popularity fallback. Add rated anime for personalization.'
        elif model == 'Content' and norm == 0:
            notice = 'Content model needs at least one liked anime rated 8 or above.'
        elif model == 'ALS':
            notice = 'New-user fold-in uses trained item factors, not the offline known-user evaluation.'
        return {'model': model, 'total': len(scored), 'items': scored[:k], 'notice': notice}
