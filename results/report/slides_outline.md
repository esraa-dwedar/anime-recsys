## AnimeSpark | AID 411
- Four-model recommendation system
- Apache Spark • Parquet • Streamlit
- Profile: full

## Problem & requirements
- Large-scale personalized recommendation
- Fair comparison on one shared split
- Scalability and live dashboard

## Dataset
- 7,813,737 raw interactions
- 6,337,232 usable explicit ratings
- 6,337,232 active profile records
- Genre, type, episode metadata

## Architecture
- CSV → Spark cleaning → Parquet
- Shared train/validation/test split
- Four models → metrics → Streamlit

## Four models
- Popularity baseline
- Item-based CF
- Spark MLlib ALS
- TF-IDF content-based filtering

## Evaluation
- Relevance ≥8; K=5,10,20
- Validation-only tuning; held-out test
- Sampled shared candidate pools
- RMSE/MAE with fallback and native coverage

## Main results
- Popularity: NDCG@10=0.3739; RMSE=1.5188
- Item CF: NDCG@10=0.2006; RMSE=1.2588
- ALS: NDCG@10=0.2478; RMSE=1.2572
- Content: NDCG@10=0.2228; RMSE=1.2508

## Performance
- Popularity: fit 1.15s; ranking 3.32s
- Item CF: fit 48.78s; ranking 44.22s
- ALS: fit 167.34s; ranking 6.59s
- Content: fit 24.48s; ranking 11.39s

## Dashboard & live demo
- Dataset analytics
- Model comparison
- Full-catalog demo recommendations
- Scalability and robustness

## Limitations & discussion
- No timestamps; sampled ranking evaluation
- Bounded CF co-rating histories
- Native versus fallback coverage
- Add team names and actual screenshots