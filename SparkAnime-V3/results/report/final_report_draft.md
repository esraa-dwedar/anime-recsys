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

Popularity: independent Bayesian mean and positive count, regularized rating prediction. CF: adjusted cosine, Pearson or interaction cosine, shrinkage n/(n+λ), weighted residual prediction. ALS: explicit bias-corrected residual factorization and independent implicit ranking candidate. Content: CountVectorizer–IDF normalized vectors; weighted cosine liked/disliked profiles and bias-corrected residual prediction. Selected configurations: {"Popularity": {"prior": 20, "strategy": "bayesian", "support": 5}, "Item CF": {"active_neighbors": 10, "cap": 100, "neighbors": 100, "shrinkage": 10.0, "similarity": "interaction_cosine", "support": 10}, "ALS": {"alpha": 10.0, "feedback": "explicit", "iterations": 20, "rank": 50, "reg": 0.1, "rank_feedback": "explicit", "rank_iterations": 20}, "Content": {"dim": 256, "episode_weight": 0.5, "features": "combined", "genre_weight": 2.0, "negative_weight": 0.5, "type_weight": 1.0, "weight": "rating"}}

## 6. Evaluation and comparison

| model | rmse | mae | precision | recall | ndcg | native_rating_coverage | native_topk_coverage |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Popularity | 1.5188 | 1.1627 | 0.2467 | 0.3253 | 0.3739 | 0.8952 | 1.0000 |
| Item CF | 1.2588 | 0.9396 | 0.1503 | 0.1877 | 0.2006 | 0.4745 | 0.9935 |
| ALS | 1.2572 | 0.9468 | 0.1784 | 0.2390 | 0.2478 | 0.8952 | 1.0000 |
| Content | 1.2508 | 0.9417 | 0.1472 | 0.1977 | 0.2228 | 0.9999 | 0.9965 |

Metric winners: {"rmse": "Content", "mae": "Item CF", "precision": "Popularity", "recall": "Popularity", "ndcg": "Popularity"}. Ranking metrics use the same sampled candidate pools and relevant rating ≥8. The highest NDCG model is not necessarily the lowest RMSE model. See all_metrics_wide.csv, metric_by_metric_comparison.csv, ranking_metrics_all_k.csv, learning_curves.csv and als_iteration_curves.csv. Compare coverage, tuning and popularity tables before explaining the observed differences; the instructor expects a team-written interpretation.

## 7. Performance analysis

| model | fit_seconds | ranking_score_seconds | rating_score_seconds | ranking_candidates |
| --- | --- | --- | --- | --- |
| Popularity | 1.1550 | 3.3163 | 3.1929 | 1039627 |
| Item CF | 48.7816 | 44.2157 | 66.4961 | 1039627 |
| ALS | 167.3350 | 6.5883 | 7.0748 | 1039627 |
| Content | 24.4789 | 11.3941 | 14.6372 | 1039627 |

Scalability: 48 measured benchmark rows. See scalability.csv, storage_comparison.csv, spark_optimization.csv and F18–F23. Failed trials are retained in CSV; no extrapolated measurements are invented.

## 8. Dashboard screenshots

Streamlit app generated in dashboard/app.py. Next.js full-stack source and actual trained item representations are exported separately; see nextjs_model_export.csv and nextjs_integration_tests.csv. Screenshot capture is manual unless the user runs a browser capture separately. Add genuine screenshots before printing.

## 9. Challenges, limitations and future work

No interaction timestamps; deterministic random split is not chronological. Sampled-candidate metrics and bounded cohorts are not full-catalog estimates. CF histories are capped for similarity estimation. Metadata genre/type/episodes are limited and popularity is skewed. Fallback makes total rating coverage high; native coverage and common-native metrics must also be shown. See cold-start and diversity tables if run.

## 10. Team contributions

Complete TEAM_CONTRIBUTIONS.md with real names, IDs, work and individual commit links. Rehearse the end-to-end demo and ensure each member understands every model.