# AnimeSpark — Discover Anime

Single-page Streamlit recommendation interface for the measured CooperUnion 2016 V3 experiment. Four trained model families: Bayesian popularity, interaction-cosine CF, explicit residual ALS, and weighted TF-IDF content filtering. No research dashboard, sidebar, uploader, offline examples or explanatory UI paragraphs. Results display anime titles; the popularity fallback has a separate heading when needed.

## Run (Linux, existing Python installation)

```bash
python3 -m pip install --user -r requirements.txt
python3 -m streamlit run app.py
```

Open http://localhost:8501. If dependencies are already installed, run only the second command. If system Python rejects user installs under PEP 668, use a separately installed Python interpreter or an isolated environment; do not overwrite system packages.

## Model

The downloadable ZIP includes `models/model_bundle.json` (the actual V3 item-level export). It loads automatically and is validated against `models/expected_run.json`. No PySpark, Java, GPU or Node.js is needed for serving. To restore the model in a source checkout where it is not distributed, use:

```bash
python3 import_model.py /path/to/AnimeSpark_V3_full_nextjs.zip
```

## Tests

```bash
python3 -m unittest discover -s tests -v
```

Backend tests exercise the real export. Browser testing requires Streamlit installed locally. Model weights are excluded by default from Git staging pending confirmation of redistribution rights.
