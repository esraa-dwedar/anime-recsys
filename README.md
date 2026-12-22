# Anime recommender (PySpark)

Data: Kaggle "Anime Recommendation Database 2020" (hernan4444). Put
`rating_complete.csv`, `anime.csv`, `anime_with_synopsis.csv` in `data/raw/`.
Needs Java 11 or 17.

    pip install -r requirements.txt
    python run.py                     # 1M,2M,4M,16M,30M sampled ratings
    streamlit run app.py

Performance analysis:

    python run.py --target 1000000 --out data/run_1m
    python run.py --target 2000000 --out data/run_2m
    python run.py --target 4000000 --out data/run_4m
    python run.py --target 16000000 --out data/run_16m
    python run.py --target 30000000 --out data/run_30m

## Design choices 
- Whole users are sampled (min. 20 ratings), so histories stay complete.
- One per-user 80/20 split and the same evaluation users for all four models.
- Relevant item for ranking metrics: test rating >= 7.
- Popularity: ranks by rating count; predicts a damped item mean.
- Item CF: mean-centred cosine, co-rating shrinkage, 50 neighbours, history capped at 100.
- ALS: explicit model for RMSE/MAE, implicit model for top-K.
- Content: TF-IDF of synopsis and genres, cosine similarity. Hentai is excluded.
- Settings are untuned. To tune, split a validation set from train, not test.
