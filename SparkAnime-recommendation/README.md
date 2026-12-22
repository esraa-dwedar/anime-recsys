# SparkAnime recommendation

**AID 411 — Big Data | Fall 2026** · AnimeSpark V2 (completed, before V3 changes)

A scalable anime recommendation system built with Apache Spark DataFrames, Parquet and four recommendation models. This repository-ready distribution converts the executed notebook into ordered Python phase scripts, includes the actual measured outputs, the course report, presentation, live Streamlit recommendation/analytics dashboard and Next.js inference application. No `.ipynb` is included. No model enhancement has been applied to the measured V2 algorithms.

## Results from the completed run

| Model | RMSE ↓ | MAE ↓ | Precision@10 ↑ | Recall@10 ↑ | NDCG@10 ↑ | Fit seconds |
|---|---:|---:|---:|---:|---:|---:|
| Popularity | 1.6194 | 1.2335 | 0.2467 | 0.3253 | 0.3739 | 0.92 |
| Item CF | 1.5704 | 1.1574 | 0.0533 | 0.1110 | 0.0936 | 33.33 |
| ALS | 2.2128 | 1.5569 | 0.1769 | 0.2360 | 0.2668 | 1127.88 |
| Content | 1.3135 | 1.0014 | 0.1707 | 0.2308 | 0.2527 | 11.83 |

**7,813,737** raw interactions; **6,337,232** cleaned explicit ratings; **1,245,336** held-out test ratings; 2,000 ranking evaluation users. Full run: 12,554.95 seconds (3 h 29 min 15 s). Seed 42; Spark 4.0.4; 4 CPU cores, approximately 31 GB RAM. Popularity achieved the highest NDCG@10 and content-based filtering achieved the lowest RMSE and MAE. These are sampled-candidate ranking metrics, not full-catalog benchmark scores. See [full comparison](results/tables/main_comparison.csv) and [run manifest](results/logs/manifest.json).

## Project layout

```text
SparkAnime-recommendation/
├── run_pipeline.py           # Ordered, shared-session Python runner
├── requirements.txt
├── src/
│   ├── pipeline/             # P00–P05B: setup, ingestion, cleaning, EDA, split
│   ├── models/               # P06–P09: four recommendation implementations
│   ├── evaluation/           # Metrics, final comparison, checks
│   ├── experiments/          # Tuning, scalability, cold start, learning curves
│   ├── serving/              # Dashboard and Next.js export
│   └── reporting/            # Documentation, report and archives
├── results/
│   ├── tables/               # Original CSV outputs
│   ├── figures/              # Original PNG/SVG outputs
│   └── logs/                 # Manifest, Spark plans and test logs
├── dashboard/                # Live Streamlit model inference and analytics
├── web/                      # Next.js frontend, backend and model export
│   ├── app/api/              # Catalog, recommendation and health endpoints
│   ├── lib/                  # Server-side inference
│   ├── tests/                # Inference tests
│   └── data/                 # Actual model_bundle.json (local distribution)
└── docs/
    ├── report/               # PDF and editable Word report
    ├── presentation/         # PowerPoint slides
    ├── generated/            # Original run-generated documentation
    ├── source_mapping.json   # Mapping of every executable cell to source
    └── TEAM_CONTRIBUTIONS.md
```

## 1. Dataset and training

Download the [CooperUnion Anime Recommendations Database](https://www.kaggle.com/datasets/CooperUnion/anime-recommendations-database). Place `anime.csv` and `rating.csv` in a local data directory, or attach the Kaggle input at `/kaggle/input/datasets/CooperUnion/anime-recommendations-database`. Raw CSVs are not redistributed. Check dataset licensing/usage conditions before publishing derived data or learned artifacts.

Install Python, a Java runtime compatible with Spark 4.0.4 (Java 17 or newer supported version), and dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_pipeline.py --check
python run_pipeline.py --profile smoke --dataset ./data
python run_pipeline.py --profile full --dataset ./data
```

Use `--work /path/to/output-base` to redirect outputs. Local runs default to `runs/animespark_v2/<profile>/`; Kaggle runs default to `/kaggle/working/animespark_v2/<profile>/`. Optional switches `--no-tuning`, `--no-scalability`, `--no-advanced`, `--no-learning-curves` are available for shorter development runs; these are not equivalent to the complete measured experiment. Full defaults preserve the executed V2 configuration. All scripts share state through the runner; do not execute a model phase independently.

## 2. Streamlit dashboard

From the repository root, run:

```bash
python -m pip install -r dashboard/requirements.txt
streamlit run dashboard/app.py
```

The Live recommendations page uses the actual V2 model bundle at `web/data/model_bundle.json` for all four trained inference methods. Users select watched titles, enter personal ratings, choose genre/type/episode/rating filters, and generate unseen Top-K recommendations. It also reads the original measured CSV/PNG snapshot in `results/`; the All experiment outputs page allows browsing every available table and figure. The precomputed user demos are retained separately.

For newly generated results, set `ANIMESPARK_OUTPUT` to the run's output folder and optionally set `ANIMESPARK_MODEL_BUNDLE` to the corresponding model JSON. The live dashboard must be launched from this repository, not the historical dashboard source produced by the original notebook's export phase. This public checkout excludes the trained model bundle and user-level CSVs pending dataset usage verification. Restore the actual bundle locally from the authorized V2 archive or Kaggle export as described below. Run `python dashboard/test_recommender.py` (requires Node.js) to reproduce the eight real-bundle parity cases and validation checks. The engine was verified against the Next.js implementation; an actual Streamlit browser run remains pending. Capture genuine screenshots and add them to the report. See [dashboard instructions](dashboard/README.md).

## 3. Next.js web application

The local ZIP includes the actual trained bundle. Keep `web/data/model_bundle.json` on the server, never under `public/`.

```bash
cd web
npm install
npm test
npm run dev
# Visit http://localhost:3000
# Production: npm run build && npm start
```

For a source-only Git clone, obtain the model bundle from the original Kaggle export (or regenerate it using the pipeline) and copy it to `web/data/model_bundle.json`. The four model inference methods are trained popularity statistics, item neighbors, ALS factor fold-in and TF-IDF content profiles. Endpoint summary: `GET /api/health`, `GET /api/catalog?q=naruto`, `POST /api/recommend`. The original run's synthetic and real-export inference checks both passed. A production build and online deployment are not claimed here.

## 4. Course report and presentation

- [Printable report (PDF)](docs/report/SparkAnime_Report.pdf) — instructor's ten required sections, actual results and all 59 PNG charts in the appendices.
- [Editable report (Word)](docs/report/SparkAnime_Report.docx).
- [Presentation (PowerPoint)](docs/presentation/SparkAnime_Presentation.pptx).
- [Team contributions template](docs/TEAM_CONTRIBUTIONS.md) — enter actual names, IDs, responsibilities and commit links.

The report documents introduction, dataset, architecture, preprocessing/EDA, four models, evaluation, scalability, dashboard, challenges and team contributions. Dashboard screenshots and team details are pending real input. This is a course report, not a research publication.

## 5. Reproducibility and publication

The source was extracted from the last executed pre-edit notebook. The [source map](docs/source_mapping.json) records all 26 code cells and their hashes. The original notebook's results and model artifacts are unchanged. Only the environment phase was adapted to support local paths and command-line profiles; the standalone runner was added. Python syntax checks do not constitute a new Spark run. The archived V2 results are the measured evidence. Individual contributions must be committed by actual team members. Before public distribution, verify dataset terms, review the report for student details, and retain the `.gitignore` exclusions for user-level outputs and learned data until permission is confirmed.

Publication handoff: personal repository `alihamdy135/SparkAnime-recommendation` (public, `main`); team repository `esraa-dwedar/anime-recsys` (separate branch `spark-anime-v2`, never `main`). See [publication prompt](docs/PUBLICATION_PROMPT.md). The existing report is retained for revision according to the handoff prompt: embed all measured tables and preserve every figure; remove the appendix results-file index table, not the results themselves.
