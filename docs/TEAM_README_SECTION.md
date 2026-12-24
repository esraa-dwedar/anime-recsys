## SparkAnime V3 — CooperUnion 2016

The [SparkAnime V3 project](SparkAnime-V3/README.md) includes the executed Kaggle notebook, measured results, model configurations and the single-page Streamlit Discover Anime website. The original 2020 pipeline above is preserved separately.

```bash
cd SparkAnime-V3/website
python3 -m pip install --user -r requirements.txt
python3 -m streamlit run app.py
```

If the trained bundle is not distributed in this public checkout, import the matching Kaggle V3 model ZIP using `python3 import_model.py /path/to/AnimeSpark_V3_full_nextjs.zip` before launching. See the project README for data, metrics and reproducibility.
