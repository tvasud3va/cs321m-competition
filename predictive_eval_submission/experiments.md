# Predictive Evaluation Experiment Log

Use this as the lab notebook for Codabench iterations and the eventual report.

| ID | Date | Submission ZIP | Method | Hypothesis | Local validation | Codabench score | What changed | Notes / next step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v0 | 2026-06-05 | `submission_baseline.zip` | Mostly global-prior baseline with item-length nudges and optional active-label calibration | A stable prior around public/hypothesized average correctness can beat random guessing and establish a robust baseline | Starter-kit smoke test: 2 predictions, log_loss=0.726516 | -0.62 | Initial valid submission using `model.py` and `labeling.py`; no fitted artifact included | First upload was surprisingly solid; compare every later version against this |
| v3 | 2026-06-05 | `submission_v3.zip` | Hashed item-text logistic model plus lookup priors, trained on 250,000 public response rows; artifact size 2.3 MB | Item wording should contain difficulty signal beyond the mostly constant v0 prior | Starter-kit smoke test: 2 predictions, log_loss=0.811151; official ZIP check passed | -0.63 | Added `v3_artifacts.json` with 126,224 sparse text weights and updated `model.py` to blend text score with lookup prior | Text signal was close to v0 but slightly worse; likely useful only with stronger shrinkage or calibration |
| v4 | 2026-06-05 | `submission_v4.zip` | Measurement-style ability difficulty model with subject ability, benchmark offset, condition offset, and item text easiness trained on 300,000 public rows; artifact size 2.3 MB | Separating subject ability from item difficulty should improve cold-start calibration and gives a stronger measurement-theory story | Unit tests: 5 passed; starter-kit smoke test: 2 predictions, log_loss=1.168089; official ZIP check passed | -0.72 | Added `v4_artifacts.json`, `train_v4_measurement.py`, and pytest tests for contract, v4 artifact behavior, adaptive labels, and header style | Measurement structure was overconfident or mismatched hidden data; next version should keep the story but shrink it much harder toward v0 |
| v4 fast | 2026-06-05 | `submission_v4_fast.zip` | Same v4 measurement model with capped token processing and capped acquisition text for faster hosted runtime | v3 and v4 may be timing out under hosted call volume, so capping per-call text work should improve completion reliability | Unit tests: 5 passed; starter-kit smoke test: 2 predictions, log_loss=1.168089; official ZIP check passed; 1000 long-prompt local predictions dropped from about 3.9s to about 0.7s | TBD | Added max token caps in runtime and limited acquisition text to first 4000 characters | Submit this as the retry if v3 and v4 fail to run |
| v5 | 2026-06-05 | `submission_v5.zip` | Interpretable evidence model using subject priors, benchmark priors, condition priors, length buckets, math/code/multiple-choice/table/visual/domain features, and subject by type interactions; artifact size 57 KB | Robust item categories should transfer better than raw hashed words while conservative blending protects log-loss calibration | Unit tests: 5 passed; starter-kit smoke test: 2 predictions, log_loss=0.747002; official ZIP check passed | -0.64 | Added `train_v5_evidence.py` and `v5_artifacts.json` with 692 feature weights | Interpretable features did not beat v0 but were close enough to discuss as weak evidence |
| v6 | 2026-06-05 | `submission_v6.zip` | Multidimensional measurement model with general, math, code, science, medicine, law, visual, long, and multiple-choice subject ability profiles; artifact size 41 KB | Subject skill profiles and differential item functioning should transfer better than a single ability estimate | Unit tests: 5 passed; starter-kit smoke test: 2 predictions, log_loss=0.779121; official ZIP check passed | -0.63 | Added `train_v6_multidim.py` and `v6_artifacts.json` with 95 subject profiles | Multidimensional ability was one of the strongest learned submissions but still underperformed the calibrated prior |
| v7 | 2026-06-05 | `submission_v7.zip` | Corroboration ensemble anchored on v0 that only nudges when v3 hashed text, v5 interpretable evidence, and v6 multidimensional ability agree in direction | Multiple weak evidence sources should only affect log-loss when they corroborate each other | Unit tests: 5 passed; starter-kit smoke test: 2 predictions, log_loss=0.740123; official ZIP check passed; 1000 long-prompt predictions about 1.35s | -0.64 | Added v7 runtime using v3, v5, and v6 artifacts without retraining | Corroboration was safer than v4 but did not beat v0 or v6 |
| v8 | 2026-06-06 | `submission_v8.zip` | Recommender style token neighborhood model using same subject, same family, and global historical accuracy on similar token-defined item neighborhoods; artifact size 14 MB | Models that succeeded on similar old items should be more likely to succeed on the new item | Unit tests: 5 passed; starter-kit smoke test: 2 predictions, log_loss=0.749446; official ZIP check passed; import about 0.46s and 1000 long-prompt predictions about 0.85s | TBD | Added `train_v8_recommender.py` and `v8_artifacts.json` with 6000 global tokens plus subject and family token histories | Submit to test the recommender system lens directly |
| v8 lite | 2026-06-06 | `submission_v8_lite.zip` | Trimmed recommender artifact keeping higher-support token histories; artifact size 2.1 MB uncompressed | Smaller artifact should avoid Codabench upload or import fragility while preserving strongest recommender evidence | Starter-kit smoke test: 2 predictions, log_loss=0.756291; official ZIP check passed | TBD | Reduced subject-token histories from about 204k entries to 25k and global tokens from 6000 to 3000 | Upload retry after `submission_v8.zip` returned server 500 |
| v9 | 2026-06-06 | `submission_v9.zip` | Kaggle style tabular logistic model trained on subject priors, benchmark priors, condition priors, subject benchmark interactions, nearest neighbor token evidence, item type features, length, parameter count, and release year; artifact size 6.6 MB uncompressed | Direct log loss training on messy tabular signals may learn how to blend weak evidence better than hand chosen ensembles | Unit tests: 5 passed; starter-kit smoke test: 2 predictions, log_loss=0.784182; official ZIP check passed; import about 0.09s and 1000 long-prompt predictions about 0.89s | TBD | Added `train_v9_tabular.py` and `v9_artifacts.json` with 23 trained feature weights | Submit as the practical tabular baseline |
| v9 strong | 2026-06-06 | `submission_v9_strong.zip` | Same v9 tabular artifact but stronger runtime blend toward the logistic model based on local item validation | Local item split preferred tabular blend 0.60 over 0.35, so stronger model trust may improve hidden log loss | Starter-kit smoke test: 2 predictions, log_loss=0.786508; official ZIP check passed | TBD | Changed final blend from 0.35 model weight to 0.60 model weight | Try if v9 uploads and runs cleanly |
| v10 fm | 2026-06-06 | `submission_v10_fm.zip` | Factorization machine with linear terms and learned pairwise feature interactions among subject, family, benchmark, condition, item type, length, and top tokens; artifact size 230 KB | Feature crosses such as subject by item type and family by token may capture cold-start recommender behavior better than additive tabular features | Unit tests: 5 passed; starter-kit smoke test: 2 predictions, log_loss=0.777946; official ZIP check passed; import about 0.02s and 1000 long-prompt predictions about 0.45s | TBD | Added `train_v10_fm.py` and `v10_fm_artifacts.json` with 1631 features | Submit as the first factorization machine recommender candidate |
| v11 demand | 2026-06-06 | `submission_v11_demand.zip` | Ability demand matching model with graded item demand vectors, subject and family skill profiles, gap features, dot product, weakest link, and exceeded skill count; artifact size 49 KB | ADeLe inspired skill demand matching may capture jagged LLM performance better than flat difficulty or raw text features | Unit tests: 5 passed; starter-kit smoke test: 2 predictions, log_loss=0.736715; official ZIP check passed; import about 0.01s and 1000 long-prompt predictions about 0.40s | TBD | Added `train_v11_demand.py` and `v11_demand_artifacts.json` | Submit as the skill demand profile model |
| v12 xgb | 2026-06-06 | `submission_v12_xgb.zip` | XGBoost tabular model trained on the v9 feature table and exported as pure Python JSON tree evaluator; artifact size 4.9 MB uncompressed | Boosted trees may learn nonlinear thresholds and feature interactions better than logistic regression while keeping runtime dependency free | Starter-kit smoke test: 2 predictions, log_loss=0.705564; official ZIP check passed; import about 0.08s and 1000 long-prompt predictions about 0.57s | TBD | Added `train_v12_xgb.py` and `v12_xgb_artifacts.json` with 120 trees and 23 features | Submit as the boosted tree Kaggle candidate |
| v13 blend | 2026-06-06 | `submission_v13_v0_v8_blend.zip` | Conservative blend anchored on the v0 prior with v8 recommender token-neighborhood evidence capped to a 0.012 probability nudge | The public leaderboard suggests v0 is well calibrated and v8 has weak useful signal, so the safest next test is to let recommender evidence adjust only marginal cases | Starter-kit smoke test: 2 predictions, log_loss=0.752529; official ZIP check passed | TBD | Added `submission_v13_blend_dir` with `model.py`, `labeling.py`, and trimmed runtime around the v8 artifact | Submit to test whether small recommender nudges can beat v0 without sacrificing calibration |

## Report Notes To Collect

| Topic | Notes |
| --- | --- |
| Problem formulation | Predict binary correctness probability from benchmark, condition, subject text, and item text under item cold start. |
| Data preprocessing | Public HuggingFace response parquet files are joined to item and subject registry tables. Local validation uses an item-id hash split so validation items are unseen during training. |
| Ablations | Constant prior; lookup priors; lookup plus adaptive calibration; hashed text model; measurement-style ability difficulty model; interpretable evidence model; multidimensional ability model; corroboration ensemble; recommender style local history; tabular logistic feature model; factorization machine feature interactions; ability demand matching; boosted tree tabular model; future embedding features. |
| Failure modes | Track benchmark mismatch, sparse subject metadata, fractional public responses, and overfitting to non-cold-start splits. |

## Local Item Cold Start Validation

Split: deterministic item-id hash split on 220000 public rows.

| Method | Mean prediction | Negative log loss |
| --- | --- | --- |
| Constant 0.62 | 0.6200 | -0.6857 |
| Train global mean | 0.5734 | -0.6816 |
| Prior tables | 0.5843 | -0.6095 |
| Tabular blend 0.15 | 0.5805 | -0.5996 |
| Tabular blend 0.35 | 0.5728 | -0.5844 |
| Tabular blend 0.60 | 0.5627 | -0.5780 |
| Factorization machine | 0.5331 | -0.5998 |
| Ability demand | 0.5974 | -0.5909 |

## Ablation Validation

Script: `run_ablation_validation.py`

Rows: 220000 public response rows. Higher negative log loss is better.

| Split | Variant | Mean prediction | Negative log loss | Delta from full |
| --- | --- | --- | --- | --- |
| Item held out | Full model | 0.5674 | -0.5807 | 0.0000 |
| Item held out | Remove subject mean | 0.5685 | -0.5794 | +0.0013 |
| Item held out | Remove benchmark condition | 0.5709 | -0.5865 | -0.0058 |
| Item held out | Remove item text | 0.5814 | -0.5860 | -0.0053 |
| Item held out | Remove smoothing | 0.5680 | -0.5806 | +0.0001 |
| Item held out | Remove calibration | 0.5492 | -0.5879 | -0.0072 |
| Item held out | With adaptive labels | 0.5447 | -0.5909 | -0.0102 |
| Random row | Full model | 0.5607 | -0.5647 | 0.0000 |
| Random row | Remove subject mean | 0.5628 | -0.5647 | +0.0000 |
| Random row | Remove benchmark condition | 0.5627 | -0.5771 | -0.0124 |
| Random row | Remove item text | 0.5712 | -0.5911 | -0.0265 |
| Random row | Remove smoothing | 0.5607 | -0.5647 | +0.0000 |
| Random row | Remove calibration | 0.5482 | -0.5642 | +0.0005 |
| Random row | With adaptive labels | 0.5349 | -0.5954 | -0.0307 |

Interpretation: benchmark and condition context plus item text features are doing real work locally. Subject mean is not helping on this split, which matches the leaderboard pattern where simple global calibration has been difficult to beat. The adaptive-label simulation here is intentionally crude because it uses the first five validation examples per benchmark rather than Codabench data-category selection, so treat it as a warning about overreacting to labels rather than a final conclusion about active labeling.
