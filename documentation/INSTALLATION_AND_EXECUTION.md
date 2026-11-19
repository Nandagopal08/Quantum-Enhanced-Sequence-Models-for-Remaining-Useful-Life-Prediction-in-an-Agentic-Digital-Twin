# Installation and execution guide (local, macOS Terminal)

The whole project runs locally. The backend, training, experiments and agents are Python files (`backend/` modules,
`scripts/` entry points); the dashboard is React (`frontend/`). There are no notebooks and no Colab or Google Drive
steps. The beginner walk-through is [../HOW_TO_RUN.md](../HOW_TO_RUN.md).

## Requirements

| Item | Version / note |
|---|---|
| macOS on Apple Silicon (tested: MacBook Air M4, 24 GB) | Intel Macs and Linux also work (CPU / CUDA) |
| Python | 3.11 or 3.12 (`python3.12 -m venv .venv`) |
| Node.js | 18+ for the dashboard (`brew install node`) |
| `libomp` | `brew install libomp` — lets PyTorch and XGBoost/LightGBM share one OpenMP runtime |
| Disk | ≈ 10 GB (the IMS dataset is 1.07 GB compressed, ≈ 6 GB extracted) |
| Optional | Ollama for LLM narratives; nothing else |

## Install

```bash
python3.12 -m venv .venv
.venv/bin/python scripts/setup_environment.py          # pip install -r requirements.txt, OpenMP fix, checks
(cd frontend && npm install && npm run build)          # dashboard (served by the backend on port 8000)
```

Exact tested versions are in `requirements-lock.txt` (`.venv/bin/python -m pip install -r requirements-lock.txt`).

## Devices (automatic)

| Workload | Device | Why |
|---|---|---|
| Classical PyTorch models (RUL LSTM / GRU / CNN-LSTM / Transformer, IMS autoencoders) | Apple **MPS** when available, else CUDA / CPU | measured 1.1× (GRU) – 7.7× (CNN-LSTM) faster than the M4 CPU at batch 256 |
| Tree models (Random Forest, XGBoost, LightGBM, CatBoost), SVMs | CPU | these libraries do not use MPS |
| Quantum circuits: PennyLane `default.qubit`, Qiskit `Statevector`; quantum sequence models; QAOA | **CPU** | float64 statevectors; MPS has no float64 and the simulators have no Apple-GPU backend |

`QADT_DEVICE=cpu|mps|cuda|auto` (or `--device` on any script) overrides the classical choice. Models are always
saved as CPU models, so they load on any machine. MPS results are not bit-identical to CPU results; the published
quantum-sequence numbers were produced on the CPU and reproduce exactly there.

## Local storage

All persistent data lives under the project root — by default the repository folder; set `QADT_PROJECT_ROOT` (or
`--project-root`) to use another folder. Paths are built with `pathlib` from `backend/config.py`; nothing is
machine-specific. Folders are created automatically.

| Folder | Contents |
|---|---|
| `datasets/raw/<dataset>/` | original archives (resumable `.part` downloads; never silently replaced) |
| `datasets/processed/<dataset>/` | extracted files and cleaned data |
| `datasets/processed/features/` | engineered features, train/validation/test splits |
| `datasets/metadata/` | `dataset_metadata.json` (source URL, version, citation, SHA-256, sizes, dates), EDA and labelling reports |
| `models/<classical_ai \| quantum_ai \| agentic_ai>/<name>/` | trained models (`model.pt` for PyTorch modules, `model.pkl` otherwise) + `model_info.json` (config, metrics, time) |
| `checkpoints/<category>/<run>/` | per-epoch training checkpoints (`index.json` + files); training resumes from the latest |
| `logs/training/` | JSON-lines training logs (per run, with run tag) |
| `logs/scripts/` | one log file per script |
| `results/` | `comparison_reports/` (with `_history/`), `evaluation_metrics/`, `digital_twin/`, `optimization/`, `explainability/`, `visualizations/`, `qadt.db` (SQLite: jobs, agent runs) |
| `reports/` | generated documents (`reports/docs/`), verification and migration reports |
| `configs/` | `app_settings.json`, `pipeline_state.json` |

Writes are atomic (temporary file + rename). A report or model that is overwritten keeps its previous five versions
under `_history/`. Storage problems (folder not writable, disk full, read-only volume) stop with a clear
`StorageUnavailableError` instead of a half-written file.

Moving from the earlier Colab / `.dev_storage` layout: `scripts/migrate_storage.py` (dry run) then `--apply`.

## Entry points

| Script | What it does | Main options |
|---|---|---|
| `setup_environment.py` | install requirements, macOS fixes, stack + hardware check, create folders | `--skip-install`, `--check-only` |
| `migrate_storage.py` | move an old `.dev_storage` / Drive folder into the local layout | `--apply`, `--source` |
| `download_datasets.py` | download + verify + extract (resumable; skips valid copies) | `--datasets`, `--force` |
| `preprocess_datasets.py` | C-MAPSS preprocessing and splits, IMS features | `--subsets`, `--ims-tests` |
| `run_classical_experiments.py` | classical RUL models + IMS detectors | `--subset`, `--rul-models`, `--epochs`, `--ims-tests`, `--retrain` |
| `train_all_models.py`, `train_all_rul.py`, `train_all_anomaly.py` | same, older names | as above |
| `run_quantum_experiments.py` | VQC / kernel / QNN; quantum sequence models; Qiskit check | `--suite qml\|sequence\|qiskit\|all`, `--seeds`, `--retrain` |
| `run_quantum_seq.py` | quantum sequence models + missing-data benchmark only | `--seeds`, `--models`, `--rates`, `--quick`, `--retrain` |
| `run_agent.py` | the missing-data agent (or `--maintenance` workflow) in the terminal | `--asset`, `--missing-rate`, `--pattern`, `--imputer` |
| `run_agent_workflow.py` | both agent workflows (older interface) | `maintenance \| missing-data` |
| `run_digital_twin.py`, `run_optimization.py` | twin simulation; QAOA vs classical scheduling | `--assets`, `--horizon`, `--qaoa-layers` |
| `evaluate_all.py` | explainability + RESULTS.md / API.md into `reports/docs/` | `--publish-docs` |
| `verify_results.py` | recompute every quantum-sequence number from raw predictions and re-run saved models | `--no-recompute` |
| `time_models.py` | clean per-epoch / inference timing of the sequence models | `--repeats` |
| `validate_storage.py` | persistence check across a terminal close / reboot | `--phase write\|verify\|all` |
| `verify_project.py` | whole-project verification table | `--tests`, `--frontend`, `--all` |
| `run_tests.py` | backend + frontend tests | `--backend-only` |
| **`run_pipeline.py`** | **all 18 stages in order, resumable** | `--profile quick\|standard\|full`, `--stages`, `--from`, `--restart`, `--retrain`, `--list` |
| `run_backend.py` | FastAPI + dashboard on 127.0.0.1:8000 | `--agent-only`, `--port`, `--reload`, `--host`, `--token` |
| `run_parameter_sensitivity.py` | one-factor-at-a-time sensitivity of Quantum LSTM / twin / standard LSTM | `--quick`, `--workers`, `--seeds`, `--config` |
| `run_ablation_study.py` | standard LSTM vs Quantum LSTM vs circuit→classical, depth / qubit variants | same |
| `run_statistical_analysis.py` | 10 models × 5 seeds; Friedman, Wilcoxon + Holm, rank-biserial, bootstrap CIs | same |
| `run_missing_data_comparison.py` | 10–50 % × MCAR / MAR / outages × zero, mean, median, MICE, LOCF, linear, learned imputers | same |
| `run_latin_america_comparison.py` | Petrobras 3W, ONS load, ONS reservoirs (Brazil): download, preprocessing, models, cross-domain | same |
| `run_complexity_analysis.py` | theoretical + measured cost, scalability sweeps (run on an idle machine) | same + `--force` |
| **`run_research_experiments.py`** | **the six research experiments in order + consolidated report** | `--all`, `--only`, `--report`, `--quick`, `--list` |

Every script accepts `--project-root`, `--device`, `--log-level`, `--log-file` and `--summary-json`, logs to the
console and to `logs/scripts/<script>.log`, and exits with `0` success · `1` error · `2` storage unavailable ·
`3` missing prerequisite · `130` interrupted.

## Pipeline profiles

| Profile | Settings | Use |
|---|---|---|
| `quick` | 3 RUL models × 3 epochs, 1 IMS test × 5 epochs, VQC only, quantum sequence models 2 epochs / 256 windows / 1 seed | checks every stage end to end in minutes; not for results |
| `standard` (default) | all 8 RUL models × 40 epochs, IMS 2nd test, VQC/kernel/QNN at 4 qubits, quantum sequence models 10/8 epochs / 1,200 windows / 1 seed | normal run |
| `full` | as published: 3 seeds, all three IMS tests + cross-test model, 4 and 6 qubits | research results (several hours) |

Profiles only matter for models that do not exist yet: an existing model or report is reused unless `--retrain`.

## Research experiments (optional)

Six experiments extend the evaluation; none is started by the backend or by the default pipeline (stage 19 `research`
runs only with `run_pipeline.py --research`). Each has a configuration in `experiments/<name>/config.json`, a script in
`scripts/`, and writes a new `results/<name>/<timestamp>/` folder (`summary.json`, `tables/*.md|csv`, `figures/*.png`)
— earlier reports are never overwritten; `LATEST` names the newest complete one.

```bash
.venv/bin/python scripts/run_research_experiments.py --all --quick   # code-path check, minutes (results/_quick/)
caffeinate -i .venv/bin/python scripts/run_research_experiments.py --all   # full run, several hours, resumable
.venv/bin/python scripts/run_research_experiments.py --report        # rebuild reports/ADDITIONAL_RESEARCH_EXPERIMENTS_REPORT.md
.venv/bin/python scripts/verify_research_experiments.py --all       # audit all six from saved artefacts → reports/verification/
.venv/bin/python scripts/verify_research_experiments.py --all --reproduce        # + retrain a few cheap runs (≈ 10 s)
.venv/bin/python scripts/verify_research_experiments.py --downstream-accuracy    # accuracy/F1 under imputation (evaluation only, ≈ 2 min)
```

Training runs execute in parallel single-thread worker processes (default: CPUs − 2, at most 8; `--workers`). Each
finished run is stored once in `results/research_runs/<hash>.json` and reused by every experiment that needs it, so an
interrupted command resumes where it stopped (Ctrl+C is safe). With one thread per process training is bit-for-bit
deterministic. The complexity analysis runs last, sequentially, and refuses to start while other research runs are
active (timings would be contaminated). The Latin-American datasets (about 470 MB) are downloaded on first use into
`datasets/raw/latin_america/` and preprocessed into `datasets/processed/latin_america/`.

## Backend and dashboard

```bash
.venv/bin/python scripts/run_backend.py                      # http://localhost:8000 (API + built dashboard)
cd frontend && npm run dev                                   # optional live-reload dashboard on :5173
```

The API listens on 127.0.0.1 by default. Authentication (`--token` / `QADT_API_TOKEN`), CORS allow-list
(`QADT_CORS_ORIGINS`), request validation, path confinement and security headers are unchanged; with a token the
interactive API docs are hidden.

## LLM (optional)

- **Ollama (local):** install from ollama.com, `ollama serve`, `ollama pull llama3.1`, then pick it in System
  Settings or set `QADT_LLM_MODEL`.
- **OpenAI-compatible API:** `OPENAI_API_KEY` (and optionally `OPENAI_BASE_URL`), provider `openai`.
- **None:** the core pipeline never needs an LLM. Agent narratives are then deterministic, and every run records
  whether an LLM narrative was used (`report.llm.used`); an LLM narrative is rejected if it cites a number that is
  not in the tool outputs.

## Tests

```bash
.venv/bin/python scripts/run_tests.py            # backend (pytest) + frontend (vitest)
.venv/bin/python scripts/verify_project.py --all # whole-project verification
```

## Configuration reference

| Variable | Purpose |
|---|---|
| `QADT_PROJECT_ROOT` | storage root (default: the repository folder) |
| `QADT_LOCAL_SCRATCH` | temporary working folder (default `<project>/.scratch`) |
| `QADT_DEVICE` | `auto` · `cpu` · `mps` · `cuda` for classical PyTorch models |
| `QADT_DATABASE_URL` | optional PostgreSQL URL (default: SQLite in `results/qadt.db`) |
| `QADT_API_TOKEN` | require this token on every API call |
| `QADT_CORS_ORIGINS` | browser origins allowed to call the API (default: local dev ports) |
| `QADT_LLM_PROVIDER` / `QADT_LLM_MODEL` / `QADT_LLM_BASE_URL` | LLM defaults (overridable in System Settings) |
| `QADT_QUANTUM_DEVICE` | PennyLane device for the VQC/kernel/QNN experiments (default `default.qubit`) |
| `QADT_MAX_UPLOAD_BYTES`, `QADT_MAX_EXTRACT_BYTES` | dataset upload and extraction limits |
| `VITE_API_URL` / `VITE_API_PROXY` | frontend: API base URL / dev-server proxy target |

Removed: `QADT_STORAGE_MODE=colab|desktop` and `QADT_DRIVE_MOUNT`. `QADT_DRIVE_ROOT` is still accepted (with a
warning) as an alias of `QADT_PROJECT_ROOT`, and `QADT_STORAGE_MODE=development` as an alias of `local`.
