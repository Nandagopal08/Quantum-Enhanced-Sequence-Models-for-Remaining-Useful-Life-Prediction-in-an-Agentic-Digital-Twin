# Development checklist (status 2026-11-09)

✅ done and verified · ⚠️ done with a stated limitation · ⬜ not done

## Acceptance criteria

| Criterion | Status | Evidence |
|---|---|---|
| Both datasets download and are stored locally | ✅ | C-MAPSS 12.4 MB, IMS 1.07 GB; CRC + official SHA-256; resumable; valid copies never re-downloaded (`datasets/raw/`, `datasets/processed/`) |
| Dataset preprocessing works | ✅ | C-MAPSS drops the 6 constant FD001 sensors, finds 6 regimes in FD004, engine-level split; IMS features on all 9 464 snapshots |
| ≥1 classical baseline per task | ✅ | 8 RUL models (FD001), 4 detectors × 3 IMS tests + cross-test supervised model |
| Quantum experiments execute and are recorded | ✅ | VQC, quantum kernel, QNN at 4/6 qubits; Quantum LSTM / Transformer / CNN-LSTM vs twins (3 seeds) |
| Predictions and risk assessment | ✅ | Fleet forecast and risk for 100 FD001 test engines and IMS bearings (pipeline stages 11, 14) |
| Digital twin simulations | ✅ | Turbofan + bearing twins; labelled simulations |
| Agents execute real tasks | ✅ | Seven-agent maintenance workflow with human approval; single missing-data agent with bounded retry |
| Counterfactual comparisons computed | ✅ | 5 scenarios, Monte Carlo, cost breakdown |
| QAOA + classical baselines execute | ✅ | MILP, greedy, SA, QAOA; QUBO verified by exhaustive search |
| Explainability outputs | ✅ | SHAP, occlusion, permutation importance, counterfactual explanations, uncertainty |
| Frontend ↔ backend integrated | ✅ | built dashboard on :8000 and `npm run dev` on :5173 (proxy to :8000) verified; 22 frontend tests |
| Critical tests pass | ✅ | 92 backend (pytest) + 22 frontend (vitest) |
| Runs fully locally from the terminal | ✅ | no Colab, no Drive; `scripts/run_pipeline.py` 18 stages verified end to end on a fresh project (quick profile, 138 s) |
| Documentation | ✅ | README, HOW_TO_RUN, installation/execution, architecture, methodology, results, API, local migration report |

## Phases

- [x] 1 Audit ([AUDIT.md](AUDIT.md), [AUDIT_REPORT.md](AUDIT_REPORT.md))
- [x] 2 Storage — **local project folder** (atomic writes, `_history/` versions, resume, checkpoints). *Replaced the
      Google Drive / Colab storage on 2026-11-09; see [LOCAL_MIGRATION_REPORT.md](LOCAL_MIGRATION_REPORT.md).*
- [x] 3 Dataset pipelines and EDA (separate C-MAPSS and IMS)
- [x] 4 Classical models and metrics (MAE, RMSE, R², NASA score, accuracy, precision, recall, F1, ROC-AUC, false-alarm rate, lead time)
- [x] 5 Quantum-enhanced models ⚠️ simulator only
- [x] 6 Risk engine (configurable thresholds, human-approval gate)
- [x] 7 LangGraph/LangChain agents ⚠️ paused maintenance runs expire on API restart (in-memory checkpointer)
- [x] 8 Digital twins
- [x] 9 Counterfactual analysis
- [x] 10 QAOA scheduling ⚠️ ≤ 16 qubits by default (≤ 20 allowed); relies on classical post-selection
- [x] 11 Explainability
- [x] 12 React dashboard (15 pages + agent-only page) + FastAPI (REST, SSE, background jobs, optional token auth)
- [x] 13 Integration and tests
- [x] 14 Documentation and verified results

## Quantum sequence models and missing data (2026-11-06 → 08)

- [x] Quantum LSTM, Quantum Transformer, Quantum CNN-LSTM + same-size classical twins ([QUANTUM_SEQUENCE_MODELS.md](QUANTUM_SEQUENCE_MODELS.md))
- [x] RUL on C-MAPSS FD001 (official test engines), 3 seeds, bit-identical in three runs
- [x] Imputation at 10–50 % missing, MCAR and block outages, vs mean / LOCF / linear; downstream RUL
- [x] Single-agent LangGraph missing-data workflow; API, CLI and dashboard / agent-only page
- [x] Qiskit execution of every trained circuit, verified against PennyLane (forward + gradients)
- [x] Python-only execution: no notebooks; single entry point `scripts/run_pipeline.py`

## Local terminal conversion (2026-11-09)

- [x] Colab / Google Drive code removed (`storage/drive.py`, `make_colab_bundle.py`, `validate_colab_drive.py`,
      tunnel and Ollama installer in `run_backend.py`); copies kept in `backups/removed_colab/`
- [x] Centralised, project-relative storage (`backend/config.py`, `backend/storage/local.py`, `paths.py`)
- [x] Hardware detection and device selection (`backend/device.py`): MPS for classical PyTorch, CPU for quantum
- [x] Checkpoints are configuration-aware and archived when training completes (fixes a retrain-resumes-old-run bug)
- [x] Existing models and reports are never overwritten without `--retrain` (previous version archived)
- [x] `run_pipeline.py`: 18 stages, profiles quick / standard / full, resume after Ctrl+C or a crash (both tested)
- [x] New scripts: `run_classical_experiments.py`, `run_agent.py`, `verify_project.py`, `validate_storage.py`,
      `migrate_storage.py`, `time_models.py`
- [x] `verify_project.py --all`: 17 / 17 checks on a fresh project
- [ ] **Move the existing `.dev_storage` data into the new layout** — `scripts/migrate_storage.py --apply`
      (needs the running backend stopped first; see LOCAL_MIGRATION_REPORT.md)
- [ ] Re-run `verify_project.py --all` and `verify_results.py` on the migrated real data

## Research evaluation framework (2026-11-14)

- [x] Framework: run cache + resumable parallel single-thread workers (`backend/research/`), configs in
      `experiments/`, scripts `scripts/run_*` + `run_research_experiments.py`, optional pipeline stage 19 `research`
- [x] Stacked Quantum LSTM layers (`rnn_layers`) and optimizer choice (`optimizer`) added without changing the
      published architecture (default state dict unchanged; published runs reproduced bit-for-bit, 15/18 exactly and
      3/18 to the 15th significant digit)
- [x] Extra baselines on identical windows: standard `torch.nn.LSTM`, GRU, ridge regression, random forest
- [x] Tests: `backend/tests/test_research.py` (caching/resumption, model extensions, statistics, MAR masks, MICE
      leakage, complexity theory, preprocessing helpers, script `--help`)
- [x] Verified Latin-American sources (all Brazil, CC BY 4.0): Petrobras 3W, ONS hourly load, ONS hourly reservoirs
- [x] Run: 10-model statistics (50 runs), ablation (38), missing-data comparison (45 conditions), Latin-American
      datasets (96 runs + naive references), complexity (62 measurements, sequential on an idle machine)
- [ ] **Parameter sensitivity: paused at the user's request** (43 of 207 runs saved); resume with
      `python scripts/run_parameter_sensitivity.py` (≈ 3–4 h), then `python scripts/run_research_experiments.py --report`
- Consolidated report: `reports/ADDITIONAL_RESEARCH_EXPERIMENTS_REPORT.md` (generated from saved results only)

## Not yet done

- [ ] Train and report FD002–FD004
- [ ] Multi-seed statistics for the VQC/kernel/QNN and QAOA comparisons (done for the quantum sequence models: 3 seeds)
- [ ] Quantum hardware run (optional by design)
- [ ] A real LLM narrative run (tested with fake LLM objects; the core pipeline does not need an LLM)
