# Anime recommender (PySpark)

Data: Kaggle "Anime Recommendation Database 2020" (hernan4444). Put
`rating_complete.csv`, `anime.csv`, `anime_with_synopsis.csv` in `data/raw/`.
Needs Java 11 or 17.

    pip install -r requirements.txt
    python run.py                     # about 2M sampled ratings
    streamlit run app.py

Performance analysis:

    python run.py --target 1000000 --out data/run_1m
    python run.py --target 4000000 --out data/run_4m

## Design choices (explain these in the report)
- Whole users are sampled (min. 20 ratings), so histories stay complete.
- One per-user 80/20 split and the same evaluation users for all four models.
- Relevant item for ranking metrics: test rating >= 7.
- Popularity: ranks by rating count; predicts a damped item mean.
- Item CF: mean-centred cosine, co-rating shrinkage, 50 neighbours, history capped at 100.
- ALS: explicit model for RMSE/MAE, implicit model for top-K.
- Content: TF-IDF of synopsis and genres, cosine similarity. Hentai is excluded.
- Settings are untuned. To tune, split a validation set from train, not test.
