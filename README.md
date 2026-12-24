# Anime recommender (PySpark)

Four recommenders (popularity, item-based CF, ALS, content-based) compared on the
Kaggle "Anime Recommendation Database 2020" (hernan4444).

## Setup

1. Install Python and Java 17 (newer Java versions fail with Spark 3.5).
2. Install the packages: `pip install -r requirements.txt`
3. Put `rating_complete.csv`, `anime.csv` and `anime_with_synopsis.csv` in `data/`.

### Windows only

- Put `winutils.exe` and `hadoop.dll` (Hadoop 3.3) in `C:\hadoop\bin`. We used the
  unofficial https://github.com/cdarlint/winutils repository.
- In PowerShell, before running:

      $env:HADOOP_HOME = "C:\hadoop"
      $env:Path = "C:\hadoop\bin;$env:Path"
      $env:PYSPARK_PYTHON = python -c "import sys; print(sys.executable)"
      $env:PYSPARK_DRIVER_PYTHON = $env:PYSPARK_PYTHON

- Spark needs a lot of temporary space. If drive C: is nearly full, set
  `$env:TEMP` and `$env:TMP` to a folder on another drive.

## Run

Main run (about 2M sampled ratings):

    python run.py --raw data --target 2000000 --out data/run_2m
    streamlit run app.py

## Performance analysis

Each size is a separate run:

    python run.py --raw data --target 1050000 --out data/run_1m
    python run.py --raw data --target 4000000 --out data/run_4m
    python run.py --raw data --target 16000000 --out data/run_16m
    python run.py --raw data --target 30000000 --out data/run_30m

Export all finished runs to CSV files in `results/`:

    python export.py

## Design choices 
- Whole users are sampled (min. 20 ratings), so histories stay complete.
- One per-user 80/20 split and the same evaluation users for all four models.
- Relevant item for ranking metrics: test rating >= 7.
- Popularity: ranks by rating count; predicts a damped item mean.
- Item CF: mean-centred cosine, co-rating shrinkage, 50 neighbours, history capped at 100.
- ALS: explicit model for RMSE/MAE, implicit model for top-K.
- Content: TF-IDF of synopsis and genres, cosine similarity. Hentai is excluded.
- Settings are untuned. To tune, split a validation set from train, not test.


## SparkAnime V3 — CooperUnion 2016

The [SparkAnime V3 project](SparkAnime-V3/README.md) includes the executed Kaggle notebook, measured results, model configurations and the single-page Streamlit Discover Anime website. The original 2020 pipeline above is preserved separately.

```bash
cd SparkAnime-V3/website
python3 -m pip install --user -r requirements.txt
python3 -m streamlit run app.py
```

If the trained bundle is not distributed in this public checkout, import the matching Kaggle V3 model ZIP using `python3 import_model.py /path/to/AnimeSpark_V3_full_nextjs.zip` before launching. See the project README for data, metrics and reproducibility.
