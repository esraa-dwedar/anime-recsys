# Executed notebook guide — AnimeSpark V3

**Source of truth:** the supplied `AnimeSpark_V3_full_submission.zip` (`logs/manifest.json`, `tables/`, original notebook implementation). This is the full-profile **CooperUnion 2016** run, not the newer unified two-dataset notebook. No 2020 or exact-5M results are present. The matching V3 item-level export is installed in the complete website package; no retraining is required.

## 1. Dataset and runtime

Source: [CooperUnion Anime Recommendations Database](https://www.kaggle.com/datasets/CooperUnion/anime-recommendations-database). Kaggle input `/kaggle/input/datasets/CooperUnion/anime-recommendations-database`. `rating.csv` contains `user_id`, `anime_id`, and `rating` (1–10 explicit or −1 unrated). `anime.csv` contains ID, name, genre, type, episodes, published rating and members. Published aggregate rating and members are excluded from model features. No timestamps are available.

| Property | Measured value |
|---|---:|
| Raw rating rows | 7,813,737 |
| Raw distinct users | 73,515 |
| Raw distinct rated/watched anime | 11,200 |
| Catalog rows | 12,294 |
| Clean explicit ratings | 6,337,232 |
| Active distinct users | 69,600 |
| Active distinct rated anime | 9,926 |
| User-item sparsity | 99.0827% |
| Spark | 4.0.4 |
| CPU / RAM | 4 cores / 31.35 GB |
| Spark driver memory | 8 GB |
| Seed | 42 |
| Shuffle partitions | 64 |
| Execution time | 4,650.91 s (1h 17m 31s) |

## 2. Preprocessing and EDA

Spark DataFrames load explicit typed CSVs. Validate positive IDs and ratings (1–10 or −1). Keep unrated interactions in a separate implicit-only table, not in the explicit training pool. Average repeated explicit user-item ratings; deterministically deduplicate metadata; match ratings against valid catalog IDs. Normalize genre strings to lower-case token arrays, normalize type, parse numeric episode counts, treat unknown counts as null. Derive episode buckets single, short (≤13), medium (≤26), long, unknown. Store cleaned ratings and metadata as compressed Parquet; use Spark summaries for EDA (not pandas data processing). Browser dataframes display already-aggregated exported CSVs only.

| Step | Remaining records | Removed |
|---|---:|---:|
| Raw | 7,813,737 | — |
| Valid IDs and rating domain | 7,813,737 | 0 |
| Explicit only | 6,337,241 | 1,476,496 unrated |
| Deduplicate explicit | 6,337,234 | 7 |
| Metadata match | 6,337,232 | 2 |

1,476,488 unique metadata-matched unrated-only pairs are stored separately. The V3 implicit ALS trial uses **positive explicit ratings**, not these −1 rows. Raw CSV 111.405 MB vs clean Parquet 17.801 MB (decimal MB; formats also represent different processing stages, so do not attribute all reduction to compression alone). Preprocessing and EDA plots are included in `results/figures/`.

## 3. Splitting and evaluation

Sort each user's unique rated items by deterministic xxhash64 with seed 42; assign about 20% to test, then about 20% of the remaining pool to validation. Ensure at least one training interaction; for users with enough history retain held-out records. No overlap in `(user_id, anime_id)` pairs. Fit configurations only on a deterministic nested training sample of 998,849 ratings. Choose parameters with validation metrics; refit on train + validation, then score the isolated test set.

| Split | Rows | Percentage |
|---|---:|---:|
| Initial train | 4,095,994 | 64.63% |
| Validation | 995,902 | 15.72% |
| Test | 1,245,336 | 19.65% |
| Final train + validation | 5,091,896 | 80.35% |

Ranking: relevance ≥8, K = 5, 10, 20; 500 validation users and 2,000 test users selected among users with at least one relevant held-out item. For each user include held-out rated items and up to 500 deterministically sampled unobserved catalog items. Same candidate set for all four models; remove seen training items. Test candidates total 1,039,627. Ranking metrics are sampled-candidate estimates; unobserved items are not verified dislikes. RMSE/MAE on all 1,245,336 test ratings; also native-only and common-native (590,924) results. Native ranking candidates precede fallback candidates, and ties use training counts and anime ID. Rating predictions clipped to [1,10].

## 4. Training design and actual selected configurations

### Shared bias correction

Let μ be the training global mean. Estimate regularized user and item offsets with λ=10: first user offset = sum(r−μ)/(n_user+10), item offset = sum(r−μ−b_user)/(n_item+10), then re-estimate user offset with item offsets. Baseline b_ui = μ+b_u+b_i. Residual e_ui = r_ui−b_ui. Missing offsets become zero. All statistics are fitted on the relevant training subset only.

### Popularity (12 validation trials)

Independent Bayesian ranking vs positive-rating count (rating ≥8); priors 20/50, support 1/5/10. Bayesian rating estimate B_i = (n_i × mean_i + m × μ)/(n_i+m). Positive-count and Bayesian ranking were not merged. Rating predictions use regularized means, unknown items use μ. **Selected Bayesian, prior 20, minimum rating support 5.** Validation RMSE 1.542856, NDCG@10 0.339721. No epochs.

### Item CF (27 trials)

Adjusted cosine, Pearson, interaction cosine; support 3/5/10; active neighbors 10/20/40. Build full user means, cap deterministic co-rating histories at 100, compute shared unordered co-rating pair statistics, shrink similarities by n_ij/(n_ij+10), keep positive similarities and store up to 100 neighbors per item. For interaction cosine, similarity before shrinkage = n_ij/sqrt(n_i n_j), where the counts use capped histories. Predict baseline + sum(s_ij × e_uj)/sum(abs(s_ij)) using best available active neighbors from the full history. **Selected interaction cosine, support 10, stored 100, active 10, cap 100, shrinkage 10.** Validation RMSE 1.316144, NDCG@10 0.181172. No epochs.

### ALS (8 trials)

Spark MLlib ALS at rank 50, regParam 0.1, seed 42, 8 user and 8 item blocks, checkpoint interval 3. Independent fits at 5/10/15/20 iterations for explicit residual ratings and implicit positive confidence (positive ratings only; target = rating−8+1, alpha=10). Explicit prediction μ+b_u+b_i+p_u·q_i. Implicit scores used only for ranking, not RMSE. Validation chooses iteration budget; no continuous early stopping. **Selected explicit feedback for both rating prediction and ranking, 20 iterations, rank 50, reg 0.1**. No implicit ranking head is required for this run. Validation RMSE 1.298396, NDCG@10 0.247583. Missing factors use train-only bias fallback for rating prediction.

### Content-based (1 trial)

Fit Spark CountVectorizer (binary, vocabulary cap 256) and IDF on training-catalog items only. Genre tokens weight 2, type 1, episode bucket 0.5. L2-normalize item vectors. Form weighted liked profile from ratings ≥8 (r/10), disliked profile from ratings ≤5 ((10−r)/10). Rank = cosine(liked, item) − 0.5 × cosine(disliked, item), with absent profile contribution zero. Numeric prediction = baseline plus similarity-weighted residual average using the user's rated content. **Selected combined weighted features, cap 256, penalty 0.5.** Validation RMSE 1.280918, NDCG@10 0.184766. No epochs; no synopsis features in this dataset.

### Selection

All 48 validation configurations passed. Ranking and numerical error objectives are RMSE and NDCG@10; rank-sum selection for configurations with both metrics, with NDCG tie-breaking. ALS ranking may select implicit only if its validation NDCG beats the selected explicit configuration. Exact selected config is in `results/tables/validation_selection.csv`. The final configuration is not necessarily the single-metric optimum. Original final-fit timings: popularity 1.15s, CF 48.78s, ALS 167.34s, content 24.48s; these do not include all tuning or extra experiments.

## 5. Final results (actual execution)

| Model | RMSE | MAE | P@10 | R@10 | NDCG@10 |
|---|---:|---:|---:|---:|---:|
| Popularity | 1.5188 | 1.1627 | 0.2467 | 0.3253 | 0.3739 |
| Item CF | 1.2588 | 0.9396 | 0.1503 | 0.1877 | 0.2006 |
| ALS | 1.2572 | 0.9468 | 0.1784 | 0.2390 | 0.2478 |
| Content | 1.2508 | 0.9417 | 0.1472 | 0.1977 | 0.2228 |

Popularity wins ranking, Content wins overall RMSE, Item CF wins overall MAE. Full metrics, all-K results, native coverage, tuning, learning curves, cold start, scalability and additional quality are available in the website. The historical V3 archive reports 32 passed pipeline tests and both Next.js integration tests passed. The new Streamlit inference engine requires the separate model file before real-model testing.

## 6. Model-to-website connection

P17B exports a schema-1 V3 JSON bundle containing training global mean, chosen configs, aggregate metrics, 12,294 item records, learned popularity counts/means/positive counts, item biases, CF neighbor edges with similarity and support, weighted sparse content vectors and ALS item factors. The archive reports 8,768 trained popularity and ALS items, 4,467 CF items, 12,294 content items. It deliberately does not export raw user histories or user latent factors.

The actual JSON (23,651,735 bytes in the measured run) was supplied separately and is now installed in `models/model_bundle.json`. To restore it if needed, download `/kaggle/working/AnimeSpark_V3_full_nextjs.zip` or `/kaggle/working/animespark_v3/full/nextjs/data/model_bundle.json` from the same Kaggle run. Install using `python import_model.py /path/to/AnimeSpark_V3_full_nextjs.zip` or upload the file in the Streamlit sidebar. The importer checks version, selected configs, item counts and final metrics. It does not cryptographically prove provenance; obtain the file from the same Kaggle run.

At serving time, new user preferences are entered by title and rating. Estimate new-user bias and ALS factor by regularized least-squares fold-in with fixed trained item factors. CF and content calculate from the same learned item representation. Scores are for new users, not replay of known-user offline evaluation. Native rating estimates are clipped; unsupported ranking uses training counts and rating uses appropriate bias/mean fallback. User-entered ratings stay in session state. Genre/type/episode/mean filters and optional hide-hentai setting are serving-only, not part of evaluation. The offline demo uses actual precomputed recommendations and is clearly labeled. No Java or Spark needed for serving.
