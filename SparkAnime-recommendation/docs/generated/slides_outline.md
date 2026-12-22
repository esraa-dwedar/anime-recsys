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
- Popularity: NDCG@10=0.3739; RMSE=1.6194
- Item CF: NDCG@10=0.0936; RMSE=1.5704
- ALS: NDCG@10=0.2668; RMSE=2.2128
- Content: NDCG@10=0.2527; RMSE=1.3135

## Performance
- Popularity: fit 0.92s; ranking 3.25s
- Item CF: fit 33.33s; ranking 9.93s
- ALS: fit 1127.88s; ranking 10.98s
- Content: fit 11.83s; ranking 10.45s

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