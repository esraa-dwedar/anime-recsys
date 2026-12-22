# AnimeSpark V2 | AID 411 Big Data course project
**Four recommender systems · PySpark · reproducible evaluation · Parquet · scalability · Streamlit**

Dataset: `/kaggle/input/datasets/CooperUnion/anime-recommendations-database` (case-insensitive discovery fallback). No network needed if PySpark is installed. All analytical transformations use Spark DataFrames / MLlib, not pandas. Python is used for configuration, plotting small aggregated outputs, packaging and presentation.

## How to run
1. Enable CPU accelerator setting (no GPU needed), Internet only if dependency installation is required, and attach the Kaggle dataset.
2. Change `PROFILE` to `smoke` for a quick first pass, then `development`, then `full` for the final submission. Default is `full`. Full-profile tuning uses a common deterministic training subset of approximately 1M records by default; set `TUNING_TRAIN_LIMIT=None` for more expensive full-pool tuning. Final models always use the entire final training pool. Start each profile in a fresh kernel. `RUN_TUNING`, `RUN_SCALABILITY`, `RUN_ADVANCED` may be switched off for debugging, but keep them on for the complete study.
3. Run cells in order. The full profile uses all cleaned explicit ratings; ranking uses a deterministic shared sampled-candidate protocol on a bounded evaluation-user cohort (not full-catalog metrics). Rating metrics use all held-out explicit ratings in the main experiment. No results are prefilled.
4. Outputs are stored under `/kaggle/working/animespark/<profile>/`; download the generated submission ZIP. Run Streamlit locally using the exported bundle. GitHub publication, printing, individual commits and live discussion are manual.

**Design decisions:** split by deterministic per-user hashing, 64/16/20 approximately; no temporal claim because timestamps are absent. Relevance ≥8. Refit on train+validation after tuning. CF caps similarity-estimation histories to control pair explosion; all training interactions remain available for prediction. Content features use genre/type/episode bucket, not published rating/membership. No test tuning. Missing native scores receive train-only fallback, and native coverage is reported separately. All timing estimates are provisional until Kaggle runs.

**Compatibility repair:** ALS uses the supported `setPredictionCol` setter. P13 preserves the ratings CSV schema when timing recommendations. The embedded pipeline is regenerated from the corrected cells. All 20 phases and existing run switches are retained. The development profile is unchanged.


## V2 additions
Seven preprocessing plots, twelve EDA plots, twenty research-style training/evaluation plots (conditional learning/advanced plots require enabled flags), all-metric tables, real learning curves, and Next.js full-stack model export. Original Streamlit dashboard retained for the AID 411 rubric. Default: full, one seed. Prior execution: 3.598 hours, 27 successful tuning trials, zero reported pipeline test failures. The prior main table is preserved separately from V2 measurements. No new results are fabricated.

## P00 — Environment and configuration (Required)

Configure the run and initialize output helpers. Full is a substantial CPU workload; smoke is for validation only.

<details><summary>Original checklist (expand)</summary>

- [ ] Install and configure PySpark and compatible Java runtime
- [ ] Initialize SparkSession and verify Spark operations
- [ ] Configure CPU cores, memory and shuffle partitions
- [ ] Set reproducible random seeds
- [ ] Create smoke, development and full experiment profiles
- [ ] Create output and checkpoint directories
- [ ] Record hardware and software versions
- [ ] Initialize GitHub repository and dependency file

</details>

## P01 — Dataset acquisition and validation (Required)

Read CSVs with explicit schemas. Validate the actual dataset rather than assuming published counts.

<details><summary>Original checklist (expand)</summary>

- [ ] Download Anime Recommendations Database from Kaggle
- [ ] Locate rating.csv and anime.csv
- [ ] Load both files using Spark DataFrames
- [ ] Define explicit schemas
- [ ] Count records, unique users and unique items
- [ ] Verify the one-million-record requirement
- [ ] Validate user and anime identifiers
- [ ] Check item metadata availability
- [ ] Record dataset version, source and usage conditions
- [ ] Export dataset summary table

</details>

## P02 — Data cleaning and preprocessing (Required)

Deduplicate explicit ratings by mean, preserve implicit-only events separately, and retain only valid metadata matches.

<details><summary>Original checklist (expand)</summary>

- [ ] Identify missing values in every column
- [ ] Identify and resolve duplicated user-item pairs
- [ ] Detect invalid ratings
- [ ] Separate −1 unrated interactions from explicit ratings
- [ ] Keep ratings from 1 to 10 for primary experiments
- [ ] Convert column types
- [ ] Handle unknown episode counts
- [ ] Clean genre and type values
- [ ] Resolve missing or unmatched anime identifiers
- [ ] Join ratings and item metadata without multiplying rows
- [ ] Exclude published average rating and membership from primary model features
- [ ] Report records removed at every step
- [ ] Verify at least one million usable records remain

</details>

## P03 — Parquet storage and optimization (Required)

Benchmark materialized CSV / Parquet reads and queries; Spark is lazy, so all timings force an action.

<details><summary>Original checklist (expand)</summary>

- [ ] Convert raw CSV datasets to Parquet
- [ ] Save cleaned interaction and metadata tables
- [ ] Use Snappy compression
- [ ] Investigate appropriate partition strategies
- [ ] Avoid excessive small Parquet files
- [ ] Compare CSV and Parquet storage size
- [ ] Compare CSV and Parquet loading time
- [ ] Measure column-selection and filter-query performance
- [ ] Verify reloaded Parquet data matches cleaned data

</details>

## P04 — Exploratory Data Analysis (Required)

Compute aggregate tables and plots using Spark; no raw data is collected for plotting.

<details><summary>Original checklist (expand)</summary>

- [ ] Analyze rating distribution
- [ ] Analyze number of ratings per user
- [ ] Analyze number of ratings per anime
- [ ] Calculate interaction matrix sparsity
- [ ] Analyze most popular and least popular anime
- [ ] Analyze genre frequency
- [ ] Analyze anime type distribution
- [ ] Analyze episode-count distribution
- [ ] Analyze rating distribution by genre and type
- [ ] Investigate highly active users and long-tail items
- [ ] Investigate popularity concentration
- [ ] Generate EDA figures and summary tables using Spark aggregations

</details>

## P05 — Train, validation and test design (Required)

Deterministic per-user split, shared candidate generation and explicit leakage checks. Candidate negatives are unobserved, not known dislikes. Ranking cohort is sampled deterministically from held-out users with relevant items.

<details><summary>Original checklist (expand)</summary>

- [ ] Define deterministic user-stratified 80/20 train-test protocol
- [ ] Reserve 20% of the training pool for validation
- [ ] Save split assignments as Parquet
- [ ] Guarantee the same splits for all four models
- [ ] Check duplicate interactions across splits
- [ ] Identify warm-start and cold-start users and items
- [ ] Define rating ≥ 8 as primary relevance threshold
- [ ] Create shared evaluation users and candidate sets
- [ ] Exclude known training interactions from recommendations
- [ ] Keep all test data isolated from training and tuning
- [ ] Document lack of timestamps and avoid claiming temporal evaluation

</details>

### P05B — V2 preprocessing and EDA visualizations
Seven preprocessing figures and three additional EDA figures (12 EDA total). Spark aggregates are plotted as PNG and SVG. Missing episodes are intentionally preserved as unknown, not imputed.

## P06 — Model 01: Popularity baseline (Required)

Popularity and common train-only fallback. All models use the same candidate pool; native scores rank ahead of fallback scores. Regression fallback is item mean, then global mean.

<details><summary>Original checklist (expand)</summary>

- [ ] Calculate item popularity using training ratings only
- [ ] Calculate training-based item mean ratings
- [ ] Implement most-popular ranking
- [ ] Investigate Bayesian-adjusted mean rating as a baseline variant
- [ ] Generate non-personalized Top-K recommendations
- [ ] Exclude previously rated items for each user
- [ ] Implement item-mean numerical rating prediction
- [ ] Evaluate ranking and rating prediction metrics
- [ ] Measure model building and recommendation time
- [ ] Save popularity statistics and recommendations

</details>

## P07 — Model 02: Item-based collaborative filtering (Required)

CF estimates item similarities from a deterministic bounded history per user. The full training history is still used to score requested pairs. Positive neighbors only; shrinkage reduces noisy correlations.

<details><summary>Original checklist (expand)</summary>

- [ ] Build sparse user-item interactions
- [ ] Calculate co-rating statistics using Spark joins
- [ ] Implement item-item cosine similarity
- [ ] Investigate Pearson similarity as an additional variant
- [ ] Apply minimum co-rating support and similarity shrinkage
- [ ] Retain only Top-N neighbors per item
- [ ] Calculate weighted personalized rating predictions
- [ ] Generate personalized candidate recommendations
- [ ] Handle zero-neighbor and sparse-user cases
- [ ] Tune neighborhood size using validation data
- [ ] Evaluate all applicable metrics
- [ ] Measure runtime and save similarity tables

</details>

## P08 — Model 03: ALS matrix factorization (Required)

Spark MLlib ALS explicit feedback. No dropping missing predictions: preserve NaN/null, report native coverage, then use the common fallback.

<details><summary>Original checklist (expand)</summary>

- [ ] Implement ALS using pyspark.ml.recommendation.ALS
- [ ] Configure explicit-feedback mode
- [ ] Define integer user and item identifiers
- [ ] Investigate latent rank
- [ ] Investigate regularization parameter
- [ ] Investigate maximum iterations
- [ ] Configure ALS user and item blocks
- [ ] Tune hyperparameters on validation data
- [ ] Generate numerical rating predictions
- [ ] Generate Top-K personalized recommendations
- [ ] Exclude previously rated items and replenish candidate lists
- [ ] Measure cold-start prediction coverage
- [ ] Evaluate ranking and regression metrics
- [ ] Save trained ALS model and factor tables

</details>

## P09 — Model 04: Content-based filtering (Required)

Spark HashingTF → IDF → L2 normalization. Sparse coordinates are obtained via a vector UDF; all aggregation/join/scoring remains distributed. Content rank is cosine to a liked-item profile; rating extension is similarity-weighted mean over all rated training items.

<details><summary>Original checklist (expand)</summary>

- [ ] Prepare anime genre and type metadata
- [ ] Normalize categorical tokens
- [ ] Create sparse item feature vectors
- [ ] Implement TF-IDF using Spark ML
- [ ] Normalize feature vectors
- [ ] Build user preference profiles from liked training items
- [ ] Calculate cosine similarity
- [ ] Generate content-based candidate recommendations
- [ ] Implement similarity-weighted rating prediction as a model extension
- [ ] Compare genre-only versus combined content features
- [ ] Tune content settings using validation data
- [ ] Evaluate all applicable metrics
- [ ] Save feature pipeline and recommendations

</details>

## P10 — Unified evaluation framework (Required)

Shared evaluator. Missing list slots count as misses, only users with ≥1 relevant held-out item enter the primary ranking metrics, and native/common/fallback rating metrics are separate.

<details><summary>Original checklist (expand)</summary>

- [ ] Implement RMSE
- [ ] Implement MAE
- [ ] Implement Precision@K
- [ ] Implement Recall@K
- [ ] Implement NDCG@K
- [ ] Evaluate at K=5, 10 and 20
- [ ] Use K=10 as the primary ranking setting
- [ ] Use identical candidate pools and evaluation users
- [ ] Use a common deterministic tie-breaking rule
- [ ] Validate metrics with manually calculated examples
- [ ] Report prediction and recommendation coverage
- [ ] Use a common rating test subset for comparable RMSE and MAE
- [ ] Account for users receiving fewer than K recommendations
- [ ] Export per-user metrics and final aggregated metrics

</details>

## P11 — Hyperparameter investigation (Additional)

Staged one-factor tuning (not an exhaustive Cartesian grid). Full-profile tuning uses a common nested training subset for feasibility; final refits use every training-pool record. Every candidate is evaluated on the same validation cohort; test split remains untouched. The full profile explores all listed parameter families.

<details><summary>Original checklist (expand)</summary>

- [ ] Compare popularity ranking variants
- [ ] Compare CF neighborhood sizes
- [ ] Compare CF similarity and shrinkage settings
- [ ] Compare ALS latent dimensions
- [ ] Compare ALS regularization and iteration counts
- [ ] Compare content feature combinations
- [ ] Compare validation quality versus execution time
- [ ] Select configurations without using test results
- [ ] Export tuning tables and curves

</details>

## P12 — Model comparison and result analysis (Required)

Refit all four selected models using the common 80% train+validation pool; evaluate untouched test exactly once. Persist models, recommendations and metrics.

<details><summary>Original checklist (expand)</summary>

- [ ] Evaluate selected configurations on the untouched test split
- [ ] Build one unified four-model comparison table
- [ ] Compare rating prediction quality
- [ ] Compare ranking quality at multiple K values
- [ ] Compare training and recommendation runtime
- [ ] Compare prediction coverage
- [ ] Calculate improvement relative to popularity baseline
- [ ] Identify the strongest model for each metric
- [ ] Explain why models perform differently
- [ ] Generate comparison charts
- [ ] Export all final results

</details>

## P13 — Scalability and Big Data performance (Required)

Nested hash samples preserve a common deterministic ordering in expectation. Each row reports actual counts; full profile repeats measurements twice, using fixed chosen hyperparameters. Timings include materialized Spark actions; memory is sampled process-tree RSS, not executor peak on a cluster.

<details><summary>Original checklist (expand)</summary>

- [ ] Construct nested datasets of 100K, 500K, 1M, 2M, 5M and full available records
- [ ] Measure CSV and Parquet ingestion time
- [ ] Measure preprocessing time
- [ ] Measure training time for every model
- [ ] Measure recommendation generation time
- [ ] Measure total pipeline runtime
- [ ] Calculate records processed per second
- [ ] Measure peak memory where available
- [ ] Investigate Spark partition counts
- [ ] Investigate caching and persistence
- [ ] Investigate shuffle overhead and execution plans
- [ ] Repeat timed experiments under controlled settings
- [ ] Report scalability curves and resource limitations

</details>

## P14 — Cold-start and sparsity investigation (Additional)

Cold scenarios use a dedicated split derived from the main final-training pool, never fit on test. Entire users/items are removed from training, so the corresponding held-out entities truly have no training history. Sparse-history models are refit on capped histories for a dedicated stress test.

<details><summary>Original checklist (expand)</summary>

- [ ] Create separate unseen-user evaluation protocol
- [ ] Create separate unseen-item evaluation protocol
- [ ] Compare four models under sparse interaction conditions
- [ ] Evaluate users with different history lengths
- [ ] Evaluate popular versus long-tail items
- [ ] Investigate content-based recommendation for new items
- [ ] Investigate popularity fallback for unseen users
- [ ] Report native model coverage separately from fallback coverage
- [ ] Analyze performance degradation

</details>

## P15 — Additional recommendation quality (Additional)

Novelty is self-information based on smoothed training popularity. Intra-list diversity uses genre Jaccard distance; catalog coverage uses the metadata catalog. Paired bootstrap uses small per-user metric arrays only, not raw interactions.

<details><summary>Original checklist (expand)</summary>

- [ ] Calculate Hit Rate@K
- [ ] Calculate MAP@K
- [ ] Calculate catalog coverage
- [ ] Measure intra-list diversity
- [ ] Measure recommendation novelty
- [ ] Analyze popularity bias
- [ ] Analyze performance by user activity
- [ ] Analyze recommendation genre diversity
- [ ] Compare quality versus recommendation diversity
- [ ] Test statistical uncertainty using paired user-level comparisons

</details>

### P15B — Measured learning curves
Train-only nested subsets and fixed validation cohort. ALS maxIter curves are independent refits, not per-epoch logs. Train probe is in-sample and descriptive. Test data is not used for tuning. Models without iterative optimizers use data-size curves.

### P15C — Complete metric comparisons and publication figures
All primary, ranking, coverage, beyond-accuracy and runtime comparisons; residual/calibration diagnostics, relative improvements, per-metric winners and uncertainty. No fabricated learning history. The evaluation protocol remains the same as V1.

## P16 — Pipeline testing and reproducibility (Required + Additional)

Validate output schemas, rating ranges, leakage, unique top lists, model reload and fallback for unseen IDs. End-to-end status is derived from executed stages, not assumed.

<details><summary>Original checklist (expand)</summary>

- [ ] Test schema validation
- [ ] Test split integrity
- [ ] Test model output schemas
- [ ] Test metric calculations
- [ ] Test absence of training items in recommendation lists
- [ ] Test invalid and unknown user identifiers
- [ ] Test cold-start fallback behavior
- [ ] Test saved model loading
- [ ] Test full pipeline execution from raw files
- [ ] Save run configuration and data fingerprints
- [ ] Record experiment seeds and outputs

</details>

## P17 — Streamlit dashboard (Required)

Generate a runnable Streamlit app. Demo recommendations are generated separately against the full catalog for a bounded set of users without injecting held-out positives. Evaluation lists remain separate.

<details><summary>Original checklist (expand)</summary>

- [ ] Create project overview page
- [ ] Create dataset analytics page
- [ ] Create interactive model comparison page
- [ ] Create personalized recommendation page
- [ ] Allow model selection
- [ ] Allow Top-K selection
- [ ] Display recommended anime and genre
- [ ] Display model-specific recommendation scores
- [ ] Create scalability analysis page
- [ ] Display cold-start and coverage results
- [ ] Connect dashboard to exported Spark results
- [ ] Test complete dashboard locally
- [ ] Capture screenshots for the final report

</details>

### P17B — Next.js full-stack recommendation system
Export actual trained item-level popularity, CF neighborhoods, ALS factors and TF-IDF coordinates. Web inference is executed in the Node server; new-user ALS uses regularized fold-in. The JSON contains no raw user rating histories or user factors. User filters: genres, anime type, episode count, mean training rating and rated favorites. If no usable history, personalized models use explicitly labeled popularity fallback. The complete web ZIP is created in `/kaggle/working/AnimeSpark_full_nextjs.zip`.

## P18 — GitHub repository and documentation (Required)

Generate README, environment file, repository structure and manual Git instructions. A notebook cannot create authentic commits from all team members or publish to GitHub without access and authorization.

<details><summary>Original checklist (expand)</summary>

- [ ] Organize notebooks, source scripts and configuration files
- [ ] Include environment requirements
- [ ] Write README with project description
- [ ] Document dataset download instructions
- [ ] Document full training instructions
- [ ] Document evaluation and dashboard commands
- [ ] Include architecture diagram
- [ ] Include key results and screenshots
- [ ] Exclude secrets and unnecessarily large files
- [ ] Ensure every team member has visible commits

</details>

## P19 — Final report, presentation and demonstration (Required)

Produce a measured report draft, printable HTML and presentation. Instructor-required discussion, screenshots, team names, printing and interpretation remain manual. All metrics are obtained from the actual run; report placeholders are explicitly labeled.

<details><summary>Original checklist (expand)</summary>

- [ ] Write introduction and problem statement
- [ ] Write dataset description
- [ ] Include system architecture and pipeline diagram
- [ ] Document preprocessing and EDA
- [ ] Explain all four models and their equations
- [ ] Present unified evaluation results
- [ ] Present scalability and performance analysis
- [ ] Include dashboard screenshots
- [ ] Document challenges, limitations and future work
- [ ] Document team contributions
- [ ] Prepare presentation slides
- [ ] Prepare printed hard copy report
- [ ] Rehearse live end-to-end pipeline demonstration
- [ ] Ensure every team member can explain the entire project

</details>

## Final export — submission bundle
The small submission ZIP includes the complete standalone experiment runner, dashboard, reports, figures, CSVs, logs, and checklist status. Large Parquet datasets, checkpoints and model binaries stay in the Kaggle working directory; download them separately if required. GitHub and team submission remain manual.
