# AnimeSpark — AID 411 Big Data
Four models: popularity, item CF, Spark ALS, content TF-IDF. Apache Spark DataFrames and Parquet; no pandas transformations.

## Run
Attach Kaggle dataset https://www.kaggle.com/datasets/CooperUnion/anime-recommendations-database.
Open the provided notebook, choose PROFILE (smoke/development/full), then run all cells. Default full. For standalone Python use run_pipeline.py after adjusting DATASET and PROFILE at its top; Java/PySpark required. The generated bundle holds output summaries and dashboard assets, not the raw dataset or large checkpoints.

## Dashboard
Install dependencies: `pip install -r requirements.txt`. Run `streamlit run dashboard/app.py` from the extracted bundle. Demo lists contain recommendations for selected real users without injecting test labels. The dashboard reads CSVs produced by Spark.

## Evaluation
Per-user deterministic train/validation/test split, ranking candidate sampling and relevance ≥8. Models are tuned only on validation (full-profile tuning uses a common bounded training subset by default; see manifest) and refit on all train+validation. RMSE and MAE are computed on all held-out explicit ratings with train-only bias fallback (Bayesian global fallback for popularity); common-native subset and native coverage are reported. Ranking metrics are sampled-candidate estimates. CF similarity history cap=100; report this approximation. No timestamp is available.

## Layout
`tables/` measured metrics and EDA; `figures/` charts; `dashboard/` Streamlit; `report/` report draft and slides; `models/` and `recommendations/` saved locally on Kaggle; `logs/` manifest and stage statuses.

## GitHub (manual)
Create your own repository, copy notebook and source, add README and small outputs, commit with each member's own Git account. Do not upload credentials, raw data, or large model/checkpoint files. Include dataset attribution and confirm usage conditions.

## Run metadata
Profile: full. Source records: 7,813,737. Clean full records: 6,337,232. Active records: 6,337,232. See logs/manifest.json for fingerprints/configuration.

## Next.js serving
The notebook exports a separate complete Next.js ZIP with server-side model_bundle.json. Unzip, npm install, npm test, npm run dev. The web application filters by genre/type/episodes/training mean and supports new-user ratings. ALS uses fixed item factors plus ridge fold-in. Streamlit remains the course dashboard.
