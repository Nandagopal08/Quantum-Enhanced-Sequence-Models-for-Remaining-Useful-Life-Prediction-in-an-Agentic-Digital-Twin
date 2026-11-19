# Final reproducibility report

> **Note (2026-11-09):** this report predates the conversion to fully local storage. Paths such as
> `.dev_storage/experiments/comparison_reports/…` now live under the project folder (e.g.
> `results/comparison_reports/…`); Colab / Google Drive steps mentioned here no longer apply. See
> [LOCAL_MIGRATION_REPORT.md](LOCAL_MIGRATION_REPORT.md) for the mapping.

How every reported quantum-sequence number was reproduced and checked. Machine: Apple M4 (10 CPUs), macOS,
Python 3.12.2, PyTorch 2.15.0, PennyLane 0.45.1, Qiskit 2.6.2 (`requirements-lock.txt`); storage `development`
(`.dev_storage`), **not Google Drive**.

## 1. Runs compared

| Run | When | Command | Purpose |
|---|---|---|---|
| Original | 2026-11-06, before the audit (`run_tag` none) | `run_quantum_seq.py FD001 --seeds 42,43,44` | the results reported before this audit (kept in `backups/` and `comparison_reports/_history/`) |
| Rerun 1 | 2026-11-06 18:51 (`20261106_185135`) | same, audited code | adds per-seed predictions, uncapped metrics, ablation, statistics |
| Rerun 2 | 2026-11-06 20:17 (`20261106_201752`), finished 2026-11-07 05:32 | same | adds per-seed models and per-seed downstream values (full recomputation possible). **This is the published run.** |

The configuration was identical in all three runs (window 24, 1,200/400/400 windows, 4 qubits, 2 layers, hidden 8,
10 RUL / 8 imputation epochs, lr 0.01, batch 32, seeds 42/43/44). The only differences are bookkeeping fields
(`run_tag`, `n_boot`, `save_logs`).

## 2. Classification of every reported result

| Result | Status | Evidence |
|---|---|---|
| RUL RMSE / MAE / R² / NASA score, every (model, seed) — 18 runs | **Exactly reproduced** (bit-identical in all 3 runs) | max difference 0.0 vs the original and vs rerun 1; identical best epochs and validation scores |
| Per-engine RUL predictions (100 engines) | **Exactly reproduced** | seed 42: max difference 0.0 across all 3 runs; seeds 43–44: identical between reruns 1 and 2 (not saved in the original) |
| Imputation RMSE, 90 conditions (2 patterns × 5 rates × 9 methods) | **Exactly reproduced** | max difference 0.0 across all 3 runs |
| Imputer validation scores | **Exactly reproduced** | max difference 0.0 |
| Paired statistics (bootstrap CIs, Wilcoxon, Holm) | **Exactly reproduced** | identical between reruns 1 and 2 (not computed in the original) |
| Downstream RUL after imputation (546 means) | **Exactly reproduced** between reruns 1 and 2; **not comparable** with the original | the original used a different protocol (one RUL model picked per seed, rows with 1–2 seeds); from rerun 1 on, every model is evaluated for every seed |
| Accuracy table ("fails within 30 cycles") | **Exactly reproduced** | recomputed with scikit-learn from the per-engine predictions: difference 0.0 |
| Qiskit vs PennyLane equivalence | **Numerically reproduced within tolerance** | max 2.2×10⁻¹⁵ (floating-point round-off), same in both verifications |
| Training / inference wall-clock times in the benchmark reports | **Differ — not reproducible, not used** | rerun 2's clock includes machine sleep (one Quantum LSTM seed shows 5,702 s); rerun 1 shared the CPU with tests |
| Clean per-epoch times (`time_models.py`) | **Measured once, under recorded conditions** | battery power, Low Power Mode off; a run with Low Power Mode on was ~2× slower and was discarded |
| Google Colab / Google Drive persistence | **Unverified** | no Colab runtime available; `scripts/validate_colab_drive.py` checked in development mode only (13/13, code path only) |
| Results from before this audit not re-run (classical full-size RUL models, IMS detectors, VQC / kernel / QNN, QAOA) | **Not re-run in this audit** | reports inventoried and backed up, unchanged |

## 3. Independent verification of the published run (`scripts/verify_results.py`)

Run 2026-11-08 12:14 on run `20261106_201752`: **VERIFIED, 16 / 16 checks**.

| Check | Result |
|---|---|
| Seeds distinct | 42, 43, 44 |
| Test set = official engines 1–100 of `RUL_FD001.txt` | pass |
| Capped truth = min(RUL file, 125); uncapped = RUL file | pass |
| Every model has every seed | 6 × 3 |
| RUL metrics recomputed from predictions | max relative difference 0 |
| Summary mean ± SD recomputed | max difference 0 |
| Imputation RMSE from per-window errors | 90 conditions, max difference 2.6×10⁻¹² |
| Downstream rows cover every seed; means from per-seed rows | 546 rows; difference 0 |
| Paired statistics use the 100 official engines | 3 comparisons |
| Accuracy table recomputed with scikit-learn | difference 0 |
| Evaluation data rebuilt identically | 100 test, 400 imputation windows |
| **Saved models re-run**: per-engine RUL predictions | 1,800 predictions, max difference 0 |
| **Saved models re-run**: per-window imputation errors | 108,000 windows, max difference 5×10⁻⁹ (stored rounding) |
| **Saved models re-run**: downstream RUL RMSEs | 1,620 values, max difference 0 |

The report is in `.dev_storage/reports/results_verification_FD001.json`.

## 4. How to reproduce

```bash
export QADT_STORAGE_MODE=development QADT_DRIVE_ROOT="$PWD/.dev_storage"
caffeinate -i .venv/bin/python scripts/run_quantum_seq.py FD001 --seeds 42,43,44   # ≈ 35–80 min; keep the Mac awake
.venv/bin/python scripts/verify_results.py                                         # ≈ 5 min
.venv/bin/python scripts/run_quantum_experiments.py --suite qiskit
caffeinate -i .venv/bin/python scripts/time_models.py                             # on AC power, Low Power Mode off
.venv/bin/python scripts/generate_docs.py --publish
```

Determinism holds for this software stack on this machine. Other CPUs, BLAS builds or library versions may change
the last digits; the verifier's tolerances are 10⁻⁹ (predictions, downstream) and 10⁻⁶ (stored imputation errors).
