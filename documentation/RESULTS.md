# Verified results

Generated 2026-11-08 12:36 by `scripts/generate_docs.py` from reports written by actual runs (storage mode: `development`). Re-run the script after new experiments; do not edit numbers by hand.

## Datasets

| Dataset | Archive | SHA-256 | Extracted files | Downloaded |
|---|---|---|---|---|
| NASA C-MAPSS Turbofan Engine Degradation Simulation | 12.4 MB | `c9c5dec12a945a82…` | 14 | 2026-11-06T09:55:02+00:00 |
| NASA IMS Bearings (run-to-failure) | 1,075.6 MB | `21001ac266c465f5…` | 9465 | 2026-11-06T10:00:37+00:00 |

## RUL prediction — C-MAPSS FD001

Official test set: one prediction per engine at its last cycle vs `RUL_FD001.txt` (RUL capped at 125). PoF = P(RUL ≤ 30) from the calibrated Gaussian; coverage = share of test engines inside the 90 % conformal interval. Report: `rul_FD001_comparison.json` (2026-11-06 15:40).

| Model | RMSE | MAE | R² | NASA score | PoF ROC-AUC | 90 % interval coverage | Train time (s) |
|---|---|---|---|---|---|---|---|
| lstm | 13.37 | 10.34 | 0.889 | 307 | 0.991 | 94% | 44 |
| gru | 14.04 | 10.56 | 0.877 | 372 | 0.995 | 87% | 35 |
| transformer | 14.60 | 10.38 | 0.867 | 448 | 0.998 | 86% | 92 |
| cnn_lstm | 17.26 | 11.80 | 0.815 | 934 | 0.975 | 87% | 90 |
| catboost | 17.92 | 12.69 | 0.800 | 643 | 0.971 | 84% | 1 |
| xgboost | 18.32 | 12.81 | 0.791 | 701 | 0.972 | 86% | 1 |
| random_forest | 18.82 | 13.39 | 0.779 | 898 | 0.969 | 85% | 12 |
| lightgbm | 18.82 | 13.38 | 0.779 | 792 | 0.967 | 84% | 2 |

## Bearing anomaly detection — NASA IMS

Labels — pseudo-labels: first 25% healthy, last 10% of failed bearings anomalous (see backend/datasets/ims.py). Lead time = hours from the first sustained alarm (3 consecutive snapshots above the 99th-percentile baseline threshold) to the end of the test. Report: `ims_anomaly_comparison.json` (2026-11-06 15:48).

| Test | Model | ROC-AUC | Precision | Recall | F1 | False-alarm rate | Lead time (h) |
|---|---|---|---|---|---|---|---|
| 2nd_test | isolation_forest | 0.950 | 0.373 | 0.788 | 0.506 | 10.2% | b1: 46.83 |
| 2nd_test | one_class_svm | 0.961 | 0.249 | 1.000 | 0.398 | 23.3% | b1: 72.5 |
| 2nd_test | autoencoder | 0.966 | 0.273 | 1.000 | 0.430 | 20.5% | b1: 71.33 |
| 2nd_test | lstm_autoencoder | 0.974 | 0.283 | 1.000 | 0.441 | 19.6% | b1: 69.33 |
| 1st_test | isolation_forest | 0.998 | 0.831 | 1.000 | 0.908 | 3.4% | b3: 231.35, b4: 156.59 |
| 1st_test | one_class_svm | 0.996 | 0.799 | 0.995 | 0.887 | 4.2% | b3: 151.9, b4: 435.47 |
| 1st_test | autoencoder | 0.984 | 0.758 | 0.977 | 0.853 | 5.2% | b3: 81.72, b4: 438.3 |
| 1st_test | lstm_autoencoder | 0.998 | 0.801 | 1.000 | 0.890 | 4.1% | b3: 409.8, b4: 435.14 |
| 3rd_test | isolation_forest | 0.836 | 0.346 | 0.311 | 0.328 | 4.5% | b3: 42.17 |
| 3rd_test | one_class_svm | 0.846 | 0.359 | 0.585 | 0.445 | 8.0% | b3: 59.33 |
| 3rd_test | autoencoder | 0.826 | 0.331 | 0.622 | 0.432 | 9.7% | b3: 74.85 |
| 3rd_test | lstm_autoencoder | 0.890 | 0.349 | 0.570 | 0.433 | 8.2% | b3: 478.18 |
| 2nd_test | random_forest_supervised | 0.810 | 0.714 | 0.101 | 0.177 | 0.3% | b1: 2.33 |
| 1st_test | random_forest_supervised | 0.835 | 0.123 | 0.088 | 0.103 | 10.4% | b3: 385.23, b4: 91.88 |
| 3rd_test | random_forest_supervised | 0.687 | 0.361 | 0.250 | 0.295 | 3.4% | b3: 27.0 |

`random_forest_supervised` is trained on the other two tests and evaluated on the listed one.

## Quantum vs classical (PennyLane statevector simulator)

Classical baselines use the same PCA-reduced inputs. Single runs; **no quantum advantage is claimed.**

| Run | Task | Qubits | Depth | Gates | Params | Quantum | Best classical (same inputs) | Train (s) | Report |
|---|---|---|---|---|---|---|---|---|---|
| q_qnn_regressor_FD001_4q | rul_regression | 4 | 11 | 20 | 33 | rmse 24.990 | svr_rbf 18.619 | 0.7 | 2026-11-06 15:40 |
| q_qnn_regressor_FD001_6q | rul_regression | 6 | 15 | 30 | 61 | rmse 20.038 | svr_rbf 18.241 | 1.2 | 2026-11-06 16:26 |
| q_quantum_kernel_FD001_4q | failure_within_horizon | 4 | 13 | 28 | 66 | roc_auc 0.962 | svc_rbf 0.988 | 0.5 | 2026-11-06 15:39 |
| q_quantum_kernel_FD001_6q | failure_within_horizon | 6 | 19 | 54 | 160 | roc_auc 0.970 | svc_rbf 0.983 | 0.5 | 2026-11-06 16:26 |
| q_vqc_FD001_4q | failure_within_horizon | 4 | 9 | 20 | 26 | roc_auc 0.967 | logistic_regression 0.982 | 3.9 | 2026-11-06 16:05 |
| q_vqc_FD001_6q | failure_within_horizon | 6 | 12 | 30 | 38 | roc_auc 0.975 | svc_rbf 0.983 | 38.6 | 2026-11-06 16:26 |

## Quantum sequence models — C-MAPSS FD001 (QLSTM, Quantum Transformer, Quantum CNN-LSTM)

4-qubit circuits × 2 variational layers (PennyLane `default.qubit`); 24-cycle windows of 15 sensors; 1200 training windows; seeds 42, 43, 44 (mean ± sample SD over 3); run `20261106_201752`, 554 min wall clock (includes any machine sleep or other jobs; see the clean per-epoch times below). Each classical twin is the same architecture with the circuit replaced by a same-width classical layer. Report: `qseq_benchmark_FD001.json` (2026-11-07 05:32). **No quantum advantage is claimed.**

Labels: RMSE/MAE/R²/NASA use RUL capped at 125.0 (the training target; 11 of 100 test engines have a larger true RUL). *Uncapped* compares the same predictions with the raw `RUL_FD001.txt` values. *Ablated*: every circuit (or the twin's counterpart layer) replaced by its batch mean at inference.

### RUL prediction (complete data, 100 official test engines)

| Model | RMSE | MAE | R² | NASA score | RMSE uncapped | RMSE ablated | Params (circuit) | Circuit | Train s/epoch | Infer (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| Transformer (classical twin) | 17.47 ± 0.25 | 13.30 ± 0.12 | 0.810 | 667 | 18.74 | 27.52 | 745 | — | 0.05 | 0.8 |
| Quantum LSTM | 17.50 ± 0.16 | 11.85 ± 0.14 | 0.809 | 1,036 | 18.47 | 42.09 | 649 (96) | 4q×2L, depth 9, 20 gates, 4 circuits | 15.59 | 187.2 |
| LSTM (classical twin) | 18.31 ± 0.22 | 12.20 ± 0.17 | 0.791 | 1,637 | 19.27 | 41.71 | 633 | — | 0.21 | 2.5 |
| Quantum Transformer | 19.65 ± 0.74 | 14.47 ± 0.61 | 0.759 | 1,832 | 20.63 | 24.92 | 761 (96) | 4q×2L, depth 9, 20 gates, 4 circuits | 1.23 | 23.6 |
| CNN-LSTM (classical twin) | 22.51 ± 0.54 | 16.26 ± 0.73 | 0.684 | 3,656 | 23.39 | 47.45 | 741 | — | 0.12 | 1.6 |
| Quantum CNN-LSTM | 23.75 ± 1.78 | 16.93 ± 1.16 | 0.647 | 14,961 | 24.61 | 41.25 | 761 (120) | 4q×2L, depth 9, 20 gates, 5 circuits | 7.84 | 98.0 |

Times are from `scripts/time_models.py` (2026-11-08T12:34:58, Apple M4, 10 CPUs, power: battery, Low Power Mode off; median of 3), not from the benchmark's wall clock, which includes machine sleep and other jobs. Absolute times depend on hardware and power state; the quantum/twin ratios measured in the same session are the robust figure.

### Accuracy: "fails within 30 cycles" (100 official test engines, 25 positive)

Classification view of the same RUL predictions: an engine is predicted to fail when RUL_pred ≤ 30 cycles; ROC-AUC ranks engines by −RUL_pred; *within ±10/±20* = share of engines whose predicted RUL is within 10/20 cycles of the true (capped) RUL. Mean ± SD over seeds, from `qseq_raw_FD001.json`.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | False-alarm rate | Within ±10 | Within ±20 |
|---|---|---|---|---|---|---|---|---|
| Quantum LSTM | 0.927 ± 0.025 | 0.919 ± 0.031 | 0.773 ± 0.083 | 0.839 ± 0.061 | 0.975 ± 0.004 | 0.022 ± 0.008 | 0.643 ± 0.021 | 0.823 ± 0.021 |
| LSTM (classical twin) | 0.917 ± 0.012 | 0.933 ± 0.020 | 0.720 ± 0.069 | 0.811 ± 0.035 | 0.969 ± 0.001 | 0.018 ± 0.008 | 0.627 ± 0.012 | 0.830 ± 0.010 |
| Quantum Transformer | 0.910 ± 0.010 | 0.930 ± 0.022 | 0.693 ± 0.061 | 0.793 ± 0.032 | 0.964 ± 0.005 | 0.018 ± 0.008 | 0.477 ± 0.015 | 0.743 ± 0.006 |
| Transformer (classical twin) | 0.903 ± 0.023 | 0.912 ± 0.024 | 0.680 ± 0.106 | 0.776 ± 0.066 | 0.977 ± 0.004 | 0.022 ± 0.008 | 0.493 ± 0.012 | 0.770 ± 0.020 |
| Quantum CNN-LSTM | 0.897 ± 0.012 | 0.871 ± 0.066 | 0.693 ± 0.023 | 0.771 ± 0.018 | 0.923 ± 0.015 | 0.036 ± 0.020 | 0.417 ± 0.051 | 0.733 ± 0.029 |
| CNN-LSTM (classical twin) | 0.893 ± 0.006 | 0.882 ± 0.049 | 0.667 ± 0.061 | 0.757 ± 0.025 | 0.952 ± 0.001 | 0.031 ± 0.015 | 0.427 ± 0.055 | 0.767 ± 0.021 |

### Paired comparison: quantum vs classical twin (RUL)

paired; 95% percentile bootstrap over engines (clusters), same resample for all seeds; Wilcoxon signed-rank on per-engine MSE differences averaged over seeds; Holm-adjusted within each family; seed-level paired-t CI; 'significant' requires Holm p < 0.05 and both CIs excluding 0

| A vs B | RMSE(A) − RMSE(B) | 95% CI (engines) | 95% CI (seeds) | Holm p | Verdict |
|---|---|---|---|---|---|
| Quantum LSTM vs LSTM (classical twin) | -0.81 | [-2.09, 0.24] | [-1.26, -0.35] | 0.901 | no significant difference |
| Quantum Transformer vs Transformer (classical twin) | 2.18 | [0.54, 3.81] | [-0.13, 4.50] | 0.122 | no significant difference |
| Quantum CNN-LSTM vs CNN-LSTM (classical twin) | 1.24 | [-0.70, 3.00] | [-1.86, 4.35] | 0.086 | no significant difference |

### Imputation RMSE on removed values — sensor outages (block gaps)

Standardised sensor units; 400 windows from 93 test engines; identical seeded masks for every method. Sorted by the 30 % column.

| Method | 10% missing | 20% missing | 30% missing | 40% missing | 50% missing |
|---|---|---|---|---|---|
| Transformer (classical twin) | 0.6034 ± 0.0173 | 0.6215 ± 0.0003 | 0.6291 ± 0.0052 | 0.6334 ± 0.0064 | 0.6311 ± 0.0028 |
| Quantum Transformer | 0.6040 ± 0.0137 | 0.6226 ± 0.0047 | 0.6319 ± 0.0039 | 0.6346 ± 0.0065 | 0.6322 ± 0.0043 |
| LSTM (classical twin) | 0.6086 ± 0.0163 | 0.6266 ± 0.0044 | 0.6353 ± 0.0039 | 0.6379 ± 0.0045 | 0.6364 ± 0.0012 |
| Quantum LSTM | 0.6166 ± 0.0180 | 0.6360 ± 0.0013 | 0.6451 ± 0.0077 | 0.6499 ± 0.0072 | 0.6479 ± 0.0061 |
| CNN-LSTM (classical twin) | 0.6486 ± 0.0220 | 0.6699 ± 0.0067 | 0.6786 ± 0.0174 | 0.6839 ± 0.0152 | 0.6821 ± 0.0128 |
| Quantum CNN-LSTM | 0.6737 ± 0.0224 | 0.6964 ± 0.0110 | 0.7024 ± 0.0024 | 0.7086 ± 0.0082 | 0.7067 ± 0.0109 |
| linear interpolation | 0.6942 ± 0.0195 | 0.7197 ± 0.0038 | 0.7262 ± 0.0089 | 0.7304 ± 0.0089 | 0.7291 ± 0.0063 |
| LOCF | 0.7937 ± 0.0218 | 0.7916 ± 0.0158 | 0.8028 ± 0.0038 | 0.8037 ± 0.0271 | 0.8035 ± 0.0155 |
| mean fill | 0.8564 ± 0.0124 | 0.8658 ± 0.0016 | 0.8717 ± 0.0019 | 0.8715 ± 0.0054 | 0.8695 ± 0.0038 |

Paired comparisons at 30 % missing (block):

| A vs B | RMSE(A) − RMSE(B) | 95% CI (engines) | 95% CI (seeds) | Holm p | Verdict |
|---|---|---|---|---|---|
| Quantum LSTM vs LSTM (classical twin) | 0.0098 | [0.0081, 0.0115] | [-0.0017, 0.0213] | 0.000 | consistent on these engines, not across seeds |
| Quantum Transformer vs Transformer (classical twin) | 0.0028 | [0.0016, 0.0039] | [-0.0031, 0.0087] | 0.001 | consistent on these engines, not across seeds |
| Quantum CNN-LSTM vs CNN-LSTM (classical twin) | 0.0238 | [0.0168, 0.0312] | [-0.0141, 0.0618] | 0.000 | consistent on these engines, not across seeds |
| Quantum LSTM vs linear interpolation | -0.0811 | [-0.0936, -0.0692] | [-0.0882, -0.0740] | 0.000 | A lower error (significant) |
| Quantum Transformer vs linear interpolation | -0.0943 | [-0.1090, -0.0809] | [-0.1079, -0.0807] | 0.000 | A lower error (significant) |
| Quantum CNN-LSTM vs linear interpolation | -0.0238 | [-0.0288, -0.0189] | [-0.0416, -0.0060] | 0.000 | A lower error (significant) |
| LSTM (classical twin) vs linear interpolation | -0.0909 | [-0.1043, -0.0785] | [-0.1034, -0.0783] | 0.000 | A lower error (significant) |
| Transformer (classical twin) vs linear interpolation | -0.0971 | [-0.1116, -0.0838] | [-0.1064, -0.0878] | 0.000 | A lower error (significant) |
| CNN-LSTM (classical twin) vs linear interpolation | -0.0476 | [-0.0594, -0.0365] | [-0.0702, -0.0251] | 0.000 | A lower error (significant) |

### Imputation RMSE on removed values — random missingness (MCAR)

Standardised sensor units; 400 windows from 93 test engines; identical seeded masks for every method. Sorted by the 30 % column.

| Method | 10% missing | 20% missing | 30% missing | 40% missing | 50% missing |
|---|---|---|---|---|---|
| Transformer (classical twin) | 0.6150 ± 0.0089 | 0.6183 ± 0.0124 | 0.6225 ± 0.0051 | 0.6237 ± 0.0039 | 0.6259 ± 0.0056 |
| Quantum Transformer | 0.6173 ± 0.0132 | 0.6204 ± 0.0149 | 0.6245 ± 0.0073 | 0.6258 ± 0.0056 | 0.6283 ± 0.0037 |
| LSTM (classical twin) | 0.6214 ± 0.0094 | 0.6242 ± 0.0119 | 0.6295 ± 0.0053 | 0.6317 ± 0.0032 | 0.6347 ± 0.0044 |
| Quantum LSTM | 0.6299 ± 0.0087 | 0.6323 ± 0.0131 | 0.6400 ± 0.0060 | 0.6415 ± 0.0051 | 0.6453 ± 0.0094 |
| CNN-LSTM (classical twin) | 0.6591 ± 0.0040 | 0.6609 ± 0.0165 | 0.6668 ± 0.0105 | 0.6697 ± 0.0072 | 0.6753 ± 0.0143 |
| Quantum CNN-LSTM | 0.6783 ± 0.0075 | 0.6812 ± 0.0102 | 0.6897 ± 0.0045 | 0.6916 ± 0.0080 | 0.6991 ± 0.0084 |
| linear interpolation | 0.6946 ± 0.0040 | 0.6963 ± 0.0128 | 0.7083 ± 0.0085 | 0.7100 ± 0.0076 | 0.7190 ± 0.0052 |
| LOCF | 0.7890 ± 0.0047 | 0.7872 ± 0.0067 | 0.7994 ± 0.0087 | 0.8001 ± 0.0066 | 0.7973 ± 0.0107 |
| mean fill | 0.8624 ± 0.0071 | 0.8686 ± 0.0084 | 0.8678 ± 0.0054 | 0.8695 ± 0.0030 | 0.8676 ± 0.0027 |

Paired comparisons at 30 % missing (mcar):

| A vs B | RMSE(A) − RMSE(B) | 95% CI (engines) | 95% CI (seeds) | Holm p | Verdict |
|---|---|---|---|---|---|
| Quantum LSTM vs LSTM (classical twin) | 0.0105 | [0.0090, 0.0120] | [-0.0003, 0.0212] | 0.000 | consistent on these engines, not across seeds |
| Quantum Transformer vs Transformer (classical twin) | 0.0020 | [0.0008, 0.0033] | [-0.0063, 0.0104] | 0.002 | consistent on these engines, not across seeds |
| Quantum CNN-LSTM vs CNN-LSTM (classical twin) | 0.0230 | [0.0172, 0.0286] | [-0.0058, 0.0517] | 0.000 | consistent on these engines, not across seeds |
| Quantum LSTM vs linear interpolation | -0.0683 | [-0.0767, -0.0591] | [-0.0786, -0.0580] | 0.000 | A lower error (significant) |
| Quantum Transformer vs linear interpolation | -0.0838 | [-0.0935, -0.0732] | [-0.0881, -0.0795] | 0.000 | A lower error (significant) |
| Quantum CNN-LSTM vs linear interpolation | -0.0185 | [-0.0221, -0.0149] | [-0.0342, -0.0029] | 0.000 | A lower error (significant) |
| LSTM (classical twin) vs linear interpolation | -0.0788 | [-0.0876, -0.0691] | [-0.0882, -0.0694] | 0.000 | A lower error (significant) |
| Transformer (classical twin) vs linear interpolation | -0.0858 | [-0.0957, -0.0753] | [-0.0951, -0.0765] | 0.000 | A lower error (significant) |
| CNN-LSTM (classical twin) vs linear interpolation | -0.0415 | [-0.0496, -0.0324] | [-0.0603, -0.0228] | 0.000 | A lower error (significant) |

### Learned imputers — training diagnostics

| Imputer | Val RMSE | Final train loss | Circuit/counterpart grad norm, epoch 1 → last | RMSE vs ablated (MCAR 30 %) |
|---|---|---|---|---|
| CNN-LSTM (classical twin) | 0.6283 ± 0.0131 | 0.4075 | 0.0021 → 0.0054 | 0.6668 vs 0.7088 |
| LSTM (classical twin) | 0.5868 ± 0.0074 | 0.3556 | 0.0030 → 0.0067 | 0.6295 vs 0.7106 |
| Transformer (classical twin) | 0.5826 ± 0.0074 | 0.3492 | 0.0065 → 0.0042 | 0.6225 vs 0.6244 |
| Quantum CNN-LSTM | 0.6403 ± 0.0042 | 0.4267 | 0.0008 → 0.0029 | 0.6897 vs 0.7089 |
| Quantum LSTM | 0.5969 ± 0.0081 | 0.3677 | 0.0016 → 0.0058 | 0.6400 vs 0.7100 |
| Quantum Transformer | 0.5849 ± 0.0057 | 0.3518 | 0.0036 → 0.0022 | 0.6245 vs 0.6252 |

### Downstream RUL RMSE (cycles) at 50 % missing — block

Rows: imputer; columns: RUL model. Mean ± SD over seeds.

| Imputer | Quantum LSTM | LSTM (classical twin) | Quantum Transformer | Transformer (classical twin) | Quantum CNN-LSTM | CNN-LSTM (classical twin) |
|---|---|---|---|---|---|---|
| **complete data** | 17.50 ± 0.16 | 18.31 ± 0.22 | 19.65 ± 0.74 | 17.47 ± 0.25 | 23.75 ± 1.78 | 22.51 ± 0.54 |
| Quantum CNN-LSTM | 17.77 ± 0.54 | 18.56 ± 0.33 | 20.12 ± 1.35 | 18.71 ± 1.14 | 23.75 ± 2.13 | 22.38 ± 1.33 |
| CNN-LSTM (classical twin) | 17.78 ± 0.53 | 18.53 ± 0.31 | 20.09 ± 1.30 | 18.51 ± 1.10 | 23.97 ± 2.20 | 22.57 ± 1.38 |
| linear interpolation | 17.80 ± 0.44 | 18.50 ± 0.28 | 20.14 ± 1.47 | 18.80 ± 0.98 | 24.23 ± 2.19 | 22.59 ± 1.43 |
| Quantum Transformer | 17.85 ± 0.50 | 18.51 ± 0.28 | 19.81 ± 1.19 | 18.20 ± 0.79 | 23.41 ± 1.71 | 22.03 ± 1.54 |
| Quantum LSTM | 17.93 ± 0.28 | 18.52 ± 0.32 | 19.76 ± 1.40 | 18.27 ± 0.97 | 23.32 ± 2.21 | 22.01 ± 1.35 |
| Transformer (classical twin) | 17.98 ± 0.37 | 18.50 ± 0.34 | 19.73 ± 1.03 | 18.34 ± 0.98 | 23.46 ± 1.76 | 21.79 ± 1.25 |
| LSTM (classical twin) | 18.02 ± 0.34 | 18.57 ± 0.21 | 19.85 ± 1.14 | 18.54 ± 0.92 | 23.40 ± 2.18 | 22.20 ± 1.36 |
| LOCF | 18.09 ± 0.59 | 18.80 ± 0.18 | 21.47 ± 2.12 | 20.39 ± 1.52 | 25.73 ± 2.77 | 23.29 ± 1.65 |
| mean fill | 21.42 ± 0.41 | 21.52 ± 1.38 | 25.02 ± 1.34 | 29.42 ± 1.29 | 27.88 ± 1.76 | 26.19 ± 1.33 |

### Downstream RUL RMSE (cycles) at 50 % missing — mcar

Rows: imputer; columns: RUL model. Mean ± SD over seeds.

| Imputer | Quantum LSTM | LSTM (classical twin) | Quantum Transformer | Transformer (classical twin) | Quantum CNN-LSTM | CNN-LSTM (classical twin) |
|---|---|---|---|---|---|---|
| **complete data** | 17.50 ± 0.16 | 18.31 ± 0.22 | 19.65 ± 0.74 | 17.47 ± 0.25 | 23.75 ± 1.78 | 22.51 ± 0.54 |
| CNN-LSTM (classical twin) | 19.10 ± 0.55 | 20.05 ± 0.66 | 21.30 ± 1.19 | 20.16 ± 0.90 | 23.38 ± 1.81 | 22.99 ± 0.26 |
| Quantum CNN-LSTM | 19.18 ± 0.49 | 20.12 ± 0.73 | 21.22 ± 1.08 | 20.12 ± 0.93 | 23.66 ± 1.40 | 23.06 ± 0.34 |
| linear interpolation | 19.21 ± 0.63 | 20.13 ± 0.80 | 21.30 ± 1.27 | 19.98 ± 0.77 | 23.65 ± 1.73 | 22.99 ± 0.27 |
| Transformer (classical twin) | 19.21 ± 0.31 | 19.78 ± 0.52 | 20.66 ± 0.54 | 19.81 ± 0.90 | 23.60 ± 0.97 | 22.66 ± 0.58 |
| LSTM (classical twin) | 19.28 ± 0.25 | 19.91 ± 0.59 | 20.63 ± 0.95 | 19.79 ± 0.84 | 23.23 ± 1.47 | 22.60 ± 0.18 |
| LOCF | 19.29 ± 0.68 | 20.28 ± 0.75 | 21.69 ± 1.23 | 20.41 ± 0.39 | 23.57 ± 2.17 | 23.16 ± 0.65 |
| Quantum Transformer | 19.33 ± 0.52 | 19.96 ± 0.62 | 20.73 ± 0.67 | 19.72 ± 0.65 | 23.01 ± 1.35 | 22.42 ± 0.26 |
| Quantum LSTM | 19.34 ± 0.40 | 19.91 ± 0.67 | 20.92 ± 1.07 | 19.82 ± 0.91 | 23.25 ± 1.71 | 22.59 ± 0.31 |
| mean fill | 26.50 ± 0.45 | 25.97 ± 0.10 | 26.14 ± 0.58 | 27.94 ± 1.47 | 28.45 ± 1.19 | 27.68 ± 2.06 |

### Quantum vs classical twin (means)

| Architecture | RUL RMSE quantum / twin | Mean imputation RMSE quantum / twin |
|---|---|---|
| lstm | 17.50 / 18.31 | 0.6385 / 0.6286 |
| transformer | 19.65 / 17.47 | 0.6242 / 0.6224 |
| cnn_lstm | 23.75 / 22.51 | 0.6928 / 0.6695 |

### Qiskit cross-check (simulator vs simulator — no quantum hardware)

Circuit level (16 cases incl. zeros, input ±π/2 bounds, large weights, weights = π): forward max 6.7e-16 / mean 1.8e-16; ∂/∂inputs (parameter shift vs autograd) max 1.6e-15 / mean 2.5e-16; ∂/∂weights max 1.4e-15 / mean 1.6e-16; parameter mapping max 7.2e-16 / mean 2.1e-16.

| Model | Task | Windows | Qiskit circuit evaluations | Max |Δ| | Mean |Δ| |
|---|---|---|---|---|---|
| Quantum LSTM | rul | 37 | 3,552 | 3.9e-16 | 8.5e-17 |
| Quantum Transformer | rul | 37 | 3,552 | 3.3e-16 | 3.4e-17 |
| Quantum CNN-LSTM | rul | 37 | 2,220 | 6.7e-16 | 2.7e-16 |
| Quantum LSTM | impute | 37 | 3,552 | 2.2e-15 | 1.6e-16 |
| Quantum Transformer | impute | 37 | 3,552 | 1.3e-15 | 1.0e-16 |
| Quantum CNN-LSTM | impute | 37 | 4,440 | 2.1e-15 | 1.2e-16 |

## Maintenance scheduling: QAOA vs classical

Costs evaluated with the original cost model; gap relative to the exact MILP (HiGHS) optimum. QAOA's plan is the cheapest feasible bitstring among its most probable outcomes; `P(plan)` is the probability the circuit itself assigned to it.

| Run | Assets | QUBO vars | MILP cost | Greedy gap | Annealing gap | QAOA gap | QAOA p / depth | P(plan) | QAOA time (s) |
|---|---|---|---|---|---|---|---|---|---|
| schedule_20261106_160528 | 5 | 14 | 1,366,044 | 0.00% | 0.00% | 10.98% | 2 / 28 | 0.044% | 1.5 |
| schedule_20261106_181509 | 5 | 14 | 1,366,044 | 0.00% | 0.00% | 10.98% | 2 / 28 | 0.044% | 1.3 |

## Explainability (top drivers)

| Model | Top SHAP features | Top permutation-importance sensors |
|---|---|---|
| catboost | cycle_norm, s9_rm5, s15_rm5, s4_rm5 | cycle_norm (cycle_norm), s9 (Nc core speed), s4 (T50 LPT outlet temp) |
| lstm | n/a (sequence model) | s14 (NRc corrected core speed), s13 (NRf corrected fan speed), s11 (Ps30 HPC static pressure) |
| xgboost | cycle_norm, s4_rm5, s11_rm5, s15_rm5 | cycle_norm (cycle_norm), s11 (Ps30 HPC static pressure), s4 (T50 LPT outlet temp) |
