# Live Streamlit recommendations

Install `pip install -r dashboard/requirements.txt` and start from the repository root:

```bash
streamlit run dashboard/app.py
```

The default live page loads `web/data/model_bundle.json`, the actual V2 trained export. Four inference methods: Bayesian popularity, learned item-item neighborhoods, regularized ALS new-user fold-in, and TF-IDF content profiles. No retraining or Next.js server is required. The old precomputed-user demo and analytics pages remain intact. The All experiment outputs page can browse every available CSV and PNG.

Use `ANIMESPARK_MODEL_BUNDLE=/path/to/model_bundle.json` to override the model file; use `ANIMESPARK_OUTPUT=/path/to/full` for a new run's results and its `nextjs/data/model_bundle.json`. If that run's model is missing, the app stops instead of silently substituting old weights. The archived snapshot and export match the pre-V3 notebook. Live scores are not the offline test metrics; a new visitor's ALS factors are computed by fold-in. No model-family or hyperparameter changes are applied.

Run `python dashboard/test_recommender.py` for real-artifact parity checks against the existing Node.js V2 engine. Node.js is required only for the parity test, not normal Streamlit serving.

If the model file is excluded from a public repository because redistribution rights are unverified, download the original Kaggle export and restore it to `web/data/model_bundle.json` (or use the environment variable). Do not commit private data or credentials.
