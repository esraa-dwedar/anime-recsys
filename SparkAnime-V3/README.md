# SparkAnime V3 — Big Data Anime Recommendation

## Overview

AID 411 project using Apache Spark to preprocess and evaluate four recommender families on the CooperUnion Anime Recommendations Database (2016). This package is the actual completed V3 run, not the separate unified 5M-per-dataset experiment.

- Source: [CooperUnion dataset](https://www.kaggle.com/datasets/CooperUnion/anime-recommendations-database).
- 7,813,737 raw interactions; 6,337,232 clean explicit ratings; 69,600 active users; 9,926 rated anime; 12,294 catalog items.
- Seed 42; deterministic per-user train/validation/test split (4,095,994 / 995,902 / 1,245,336); final refit on 5,091,896 ratings.
- 48 validation configurations; 32 pipeline checks passed; actual runtime 4,650.91 s (1 h 17 m 31 s).

## Results (actual test metrics)

| Model | RMSE ↓ | MAE ↓ | Precision@10 ↑ | Recall@10 ↑ | NDCG@10 ↑ |
|---|---:|---:|---:|---:|---:|
| Popularity | 1.5188 | 1.1627 | 0.2467 | 0.3253 | 0.3739 |
| Item CF | 1.2588 | 0.9396 | 0.1503 | 0.1877 | 0.2006 |
| ALS | 1.2572 | 0.9468 | 0.1784 | 0.2390 | 0.2478 |
| Content | 1.2508 | 0.9417 | 0.1472 | 0.1977 | 0.2228 |

## Selected configurations

- Popularity: Bayesian mean, prior 20, support 5.
- CF: interaction cosine, history cap 100, 100 stored neighbors, 10 active neighbors, support 10, shrinkage 10, user and item biases with weighted residuals.
- ALS: explicit residual factorization, rank 50, 20 iterations, regularization 0.1; explicit selected for ranking too.
- Content: CountVectorizer + IDF, L2 normalization, genre/type/episode weights 2/1/0.5, liked and disliked profiles with penalty 0.5.

## Structure

```
SparkAnime-V3/
  notebooks/AnimeSpark_V3_Executed.ipynb   # original executed notebook
  results/                              # original complete submission output
    tables/                             # 66 CSV tables
    figures/                            # 64 PNG and 30 SVG figures
    logs/                               # run manifest and tests
    report/                             # original generated report drafts
    run_pipeline.py                     # original standalone pipeline
    dashboard/                          # archived original dashboard source
  website/                              # updated single-page Discover Anime app
    app.py
    recommender.py
    import_model.py
    models/model_bundle.json            # included in local ZIP; ignored by Git
    tests/
  docs/NOTEBOOK_GUIDE.md
```

## Run the website

From this directory:

```bash
cd website
python3 -m pip install --user -r requirements.txt
python3 -m streamlit run app.py
```

Open http://localhost:8501. No retraining is required with the local model included in the ZIP. If missing in a GitHub checkout, restore it with `python3 import_model.py /path/to/AnimeSpark_V3_full_nextjs.zip`. If dependencies are already installed, skip pip. See `website/README.md` for details.

## Reproduce training

Upload the executed notebook to Kaggle, attach the CooperUnion dataset at `/kaggle/input/datasets/CooperUnion/anime-recommendations-database`, select CPU and Run All. Original notebook outputs are preserved, not recomputed for this package. The archived `results/run_pipeline.py` is the original exported training runner. Training requires Spark/Java, unlike serving.

## Results and methodology

See [main comparison](results/tables/main_comparison.csv), [manifest](results/logs/manifest.json), [all figures](results/figures), [all tables](results/tables), and [technical guide](docs/NOTEBOOK_GUIDE.md). The archived dashboard is not the new website entry point. The 2020 dataset experiment is a separate team implementation; these V3 scores do not represent that dataset.

## Publication

This project is intended as a self-contained subfolder of the team's `main` branch. Preserve existing team files. The full download includes the real model and all original outputs. Git ignores model weights and user-level result CSVs by default until redistribution permissions are verified. Review notebook outputs, dataset-derived artifacts and team attribution before publishing to a public repository. Never force-push or commit credentials.
