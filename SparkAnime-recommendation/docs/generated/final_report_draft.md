# AnimeSpark — AID 411 Big Data Project

Run profile: full

## 1. Introduction and problem statement

AnimeSpark compares four recommender families using Apache Spark. The objective is scalable ingestion, fair evaluation and practical recommendations rather than a single classification accuracy.

## 2. Dataset description

Source: CooperUnion Anime Recommendations Database, Kaggle. Raw ratings: 7,813,737; cleaned explicit interactions: 6,337,232; active run: 6,337,232. Source schema and fingerprints are in dataset_source.csv and logs/manifest.json. -1 is unrated, not a negative numerical rating.

## 3. Architecture

Raw CSV → validated Spark DataFrames → Parquet → shared deterministic split → four models → unified metrics → dashboard. No pandas data processing.

## 4. Preprocessing and EDA

| stage | records |
| --- | --- |
| raw | 7813737 |
| valid_ids | 7813737 |
| valid_ratings_including_minus1 | 7813737 |
| explicit_only | 6337241 |
| deduplicated_explicit | 6337234 |
| metadata_matched_explicit | 6337232 |

Active matrix sparsity: 0.990827. See PRE01–PRE07, F01–F09 and EDA10–EDA12.

## 5. Models

Popularity: training count / mean / Bayesian mean. CF: co-rated cosine or Pearson, shrinkage n/(n+λ), weighted neighbor rating. ALS: regularized matrix factorization r̂(u,i)=pᵤ·qᵢ. Content: HashingTF–IDF normalized vectors; cosine liked-item profile and weighted rating mean. Selected configurations: {"Popularity": {"strategy": "bayesian"}, "Item CF": {"similarity": "cosine", "neighbors": 10, "support": 3, "shrinkage": 10.0, "cap": 50}, "ALS": {"rank": 100, "reg": 0.1, "iterations": 10}, "Content": {"features": "combined", "dim": 256, "weight": "rating"}}

## 6. Evaluation and comparison

| model | rmse | mae | precision | recall | ndcg | native_rating_coverage | native_topk_coverage |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Popularity | 1.6194 | 1.2335 | 0.2467 | 0.3253 | 0.3739 | 0.8952 | 1.0000 |
| Item CF | 1.5704 | 1.1574 | 0.0533 | 0.1110 | 0.0936 | 0.6593 | 0.9625 |
| ALS | 2.2128 | 1.5569 | 0.1769 | 0.2360 | 0.2668 | 0.8952 | 1.0000 |
| Content | 1.3135 | 1.0014 | 0.1707 | 0.2308 | 0.2527 | 0.9999 | 0.9960 |

Metric winners: {"rmse": "Content", "mae": "Content", "precision": "Popularity", "recall": "Popularity", "ndcg": "Popularity"}. Ranking metrics use the same sampled candidate pools and relevant rating ≥8. The highest NDCG model is not necessarily the lowest RMSE model. See all_metrics_wide.csv, metric_by_metric_comparison.csv, ranking_metrics_all_k.csv, learning_curves.csv and als_iteration_curves.csv. Compare coverage, tuning and popularity tables before explaining the observed differences; the instructor expects a team-written interpretation.

## 7. Performance analysis

| model | fit_seconds | ranking_score_seconds | rating_score_seconds | ranking_candidates |
| --- | --- | --- | --- | --- |
| Popularity | 0.9161 | 3.2518 | 2.8068 | 1039627 |
| Item CF | 33.3281 | 9.9342 | 13.3516 | 1039627 |
| ALS | 1127.8788 | 10.9846 | 12.4423 | 1039627 |
| Content | 11.8329 | 10.4532 | 14.2342 | 1039627 |

Scalability: 48 measured benchmark rows. See scalability.csv, storage_comparison.csv, spark_optimization.csv and F18–F23. Failed trials are retained in CSV; no extrapolated measurements are invented.

## 8. Dashboard screenshots

Streamlit app generated in dashboard/app.py. Next.js full-stack source and actual trained item representations are exported separately; see nextjs_model_export.csv and nextjs_integration_tests.csv. Screenshot capture is manual unless the user runs a browser capture separately. Add genuine screenshots before printing.

## 9. Challenges, limitations and future work

No interaction timestamps; deterministic random split is not chronological. Sampled-candidate metrics and bounded cohorts are not full-catalog estimates. CF histories are capped for similarity estimation. Metadata genre/type/episodes are limited and popularity is skewed. Fallback makes total rating coverage high; native coverage and common-native metrics must also be shown. See cold-start and diversity tables if run.

## 10. Team contributions

Complete TEAM_CONTRIBUTIONS.md with real names, IDs, work and individual commit links. Rehearse the end-to-end demo and ensure each member understands every model.