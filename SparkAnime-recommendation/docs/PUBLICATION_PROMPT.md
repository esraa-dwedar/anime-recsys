# SparkAnime Recommendation — complete, validate and publish the V2 course project

I attached `SparkAnime-recommendation_Streamlit_Complete.zip`. Extract it and use the actual files inside as the source of truth. This is the AID 411 Big Data course project, not a research paper. It is the completed V2 version **before** any requested V3 model enhancements. Do not apply the V3 changes, retrain unnecessarily, fabricate results, change the evaluation protocol or discard existing files. Complete the task using the available tools, and report any genuine blockers.

## 1. Code and trained-model integration

- Preserve the complete extracted Python phase scripts, runner, requirements, configuration and source mapping; do not publish any `.ipynb` files. Keep the original four trained models: Bayesian popularity, item-based collaborative filtering, ALS and TF-IDF content filtering.
- Verify the real model bundle at `web/data/model_bundle.json` matches the archived V2 run and is used by both the live Streamlit application (`dashboard/app.py`, `dashboard/recommender.py`) and the existing Next.js frontend/backend (`web/`). Do not substitute dummy data or random weights. Keep the original offline measurements distinct from live new-user inference.
- Preserve the dashboard analytics, measured results, precomputed demo recommendations, and live personalized recommendations (watched titles and ratings, genre, anime type, episode limit, rating filter, model selector and Top-K). Run `python run_pipeline.py --check`, `python dashboard/test_recommender.py`, and the Next.js tests (`cd web && npm install && npm test`). Install the Streamlit dependencies and actually start the dashboard; exercise all four recommendation modes and filters. Capture genuine dashboard screenshots (overview, EDA, model comparison, live recommendations, scalability, cold-start). Do not claim an untested UI or deployment works. If feasible, also verify `npm run build` and the backend routes. Do not overwrite or modify the recorded V2 metrics based on serving checks.

## 2. Complete the final report (PDF and editable DOCX)

Revise the existing report in `docs/report/` using the original measured results under `results/tables/`, `results/figures/`, and `results/logs/`. The report must remain printable and follow the instructor's exact ten-section structure:

1. Introduction and problem statement.
2. Dataset description (source, size, features).
3. System architecture and pipeline diagram.
4. Data preprocessing and exploratory analysis.
5. Description of the four models and how each was implemented (actual configuration and training iterations, algorithms and equations).
6. Evaluation results and model comparison (RMSE, MAE, Precision@K, Recall@K, NDCG@K), and all additional executed metrics.
7. Performance analysis (processing time on different data sizes, scalability and storage optimization).
8. Dashboard screenshots (actual Streamlit screenshots from the running trained-model application; Next.js screenshots can be additional).
9. Challenges, limitations, and future work.
10. Team contributions (use only verified team members and actual contributions/commits; leave clearly labeled placeholders for unknown information).

**Critical report requirements:**
- Preserve all existing substantive report material; add missing measured results. Include every executed result table in the actual report, not just the main comparison table or an index. There are 64 original CSV tables and 59 distinct PNG figures (30 also have SVG versions). Use every table's actual rows and columns, including tuning, all cutoffs, rating errors, quality, cold-start, sparsity, confidence intervals, learning curves, scalability, storage, verification and recommendation outputs. Use the CSVs as source data, not the previous report's truncated previews. Long tables may span pages in a labeled detailed-results supplement/appendix within the same report; split very wide tables into readable column groups and repeat row keys and headers. Retain the original data files in the project. Do not omit or silently truncate data. Where public redistribution of row-level or identifying information is not authorized, keep it in a local/private full report and use an explicitly labeled safe public version; document the reason rather than inventing results.
- Preserve all 59 original executed figures; place the appropriate charts near the discussion or in clearly labeled figure appendices, keep full resolution and captions, and include genuine new dashboard screenshots. Do not remove any executed figure. Avoid redundant copies of equivalent PNG/SVG visuals in the printed report; preserve both formats in the files.
- **Remove the existing appendix titled `Appendix D. Results file index` and its filename-only index table.** Replace it with actual detailed result tables, not another filename index. Do not remove the other appendices or their actual content. Keep the report readable with consistent numbering, page breaks, repeated table headers and no clipping. Render and inspect PDF pages. Update the report and presentation with verified information; do not invent missing screenshots, team details or numerical results.
- Preserve the actual V2 source results; e.g. the main comparison table should agree with `results/tables/main_comparison.csv`, with no changes to the evaluation split or sampled-candidate ranking protocol. Distinguish measured results from potential future improvements.

## 3. Documentation and deliverables

- Maintain a clear root `README.md` with problem, dataset, architecture, four models, selected configurations, actual model comparison, folder tree, prerequisites, step-by-step setup and run commands for the Spark pipeline, Streamlit live recommender and Next.js application, tests and reproducibility instructions. Link report, presentation and results. Describe how to obtain the original dataset and model bundle if not legally redistributable.
- Keep the full structured project, all source code, tests, dependencies, actual figures/tables/logs, final PDF and DOCX report, and updated PPTX presentation. Keep both dashboards and their inference code. No notebooks in the repositories.
- Review for secrets, credentials, private data, student IDs and third-party dataset redistribution rights before public upload. Preserve the full local ZIP regardless. Publish only authorized artifacts; if model redistribution cannot be confirmed, keep the actual model locally, retain a documented retrieval path, and state the limitation. Do not expose secrets or private identifiers. Do not create false team commits.

## 4. Publish to both GitHub repositories

Authenticated account: `alihamdy135`.

**Destination A — personal public repository**
- Owner: https://github.com/alihamdy135
- Repository name: `SparkAnime-recommendation`
- Visibility: public.
- Create the repository if it does not already exist using an authorized GitHub action or UI. Upload the complete permitted project structure to the `main` branch, with the README visible at the root. If a repository already exists, inspect its state and preserve unrelated existing work. Verify public visibility, commit SHA, branch and files after publishing.

**Destination B — existing team repository**
- Repository: https://github.com/esraa-dwedar/anime-recsys
- Create a separate branch named `spark-anime-v2` from the current default branch (if that name already exists, use a new non-conflicting name and report it).
- Upload the full permitted project to that new branch only. Preserve any existing unrelated team files; use a clearly named project subfolder if necessary to avoid path conflicts. Never overwrite, delete, force-push, merge into or commit directly to the team's `main` branch. Do not change repository visibility or settings. Verify the branch contents and commit SHA and confirm that the default branch head has not changed due to your work.

Do not claim successful GitHub actions unless the remote repository and commits actually exist. If creation or publishing is blocked by account permissions, explain the exact blocker and provide the necessary next action. The GitHub connector may require the owner to create/authorize a new repo before upload.

## 5. Final response

Return the actual personal repository URL, team branch URL, commit hashes, publication status and any excluded artifacts or remaining blockers. Provide the updated full project ZIP, final PDF and DOCX report, presentation, genuine screenshots, and test summary. Verify the four models use the real trained export and that the report contains all actual result tables and figures without the obsolete results-file index appendix. Do not claim V3 training or new experimental improvements.
