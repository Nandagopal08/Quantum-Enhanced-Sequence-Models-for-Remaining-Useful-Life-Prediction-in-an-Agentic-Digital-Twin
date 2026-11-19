# Quantum-Enhanced Risk-Aware Counterfactual Agentic Digital Twin

Explainable, cost-optimised predictive maintenance on NASA C-MAPSS (turbofan engines) and NASA IMS
(bearings). It combines:
- classical and quantum ML;
- a risk engine (risk = PoF × consequence);
- software digital twins;
- counterfactual maintenance scenarios;
- QAOA scheduling against classical optimisers;
- SHAP-based explanations;
- seven LangGraph agents with human approval;
- quantum sequence models (Quantum LSTM, Quantum Transformer, Quantum CNN-LSTM) for RUL and for imputing
  missing sensor data, with a single LangGraph agent that imputes and forecasts.

Everything runs from standalone Python files (`backend/` modules, `scripts/` entry points); there are no notebooks.

It is delivered as a FastAPI backend and a React dashboard and runs entirely on a local machine (tested on a MacBook Air,
Apple M4, macOS) from the terminal. All datasets, models, checkpoints, logs and results are stored in the project folder.

| | |
|---|---|
| Frontend | React 18 · Vite · Tailwind CSS · Recharts · React Router · Axios · Lucide (15 pages) |
| Backend | FastAPI (REST + Server-Sent Events) · background jobs · SQLite (PostgreSQL optional) |
| Agents | LangGraph (state, routing, interrupt-based approval) · LangChain (tools, prompts, structured output) · Ollama / OpenAI-compatible |
| ML | scikit-learn · XGBoost · LightGBM · CatBoost · PyTorch · SHAP |
| Quantum | PennyLane (VQC, quantum kernel, hybrid QNN, Quantum LSTM / Transformer / CNN-LSTM, QAOA) · Qiskit (circuit execution and verification) |
| Storage | local project folder: `datasets/`, `models/`, `checkpoints/`, `logs/`, `results/`, `reports/`, `configs/` |
| Hardware | Apple MPS for classical PyTorch models, CPU for quantum circuit simulation (automatic; `QADT_DEVICE`) |

## Start here

- **New here? Follow [HOW_TO_RUN.md](HOW_TO_RUN.md)** — step-by-step macOS Terminal instructions.
- **Full setup reference:** [documentation/INSTALLATION_AND_EXECUTION.md](documentation/INSTALLATION_AND_EXECUTION.md):
  requirements, devices, storage layout, every script, profiles, configuration.
- **Local conversion (Colab/Drive removed):** [documentation/LOCAL_MIGRATION_REPORT.md](documentation/LOCAL_MIGRATION_REPORT.md).
- **Quantum sequence models and missing data:** [documentation/QUANTUM_SEQUENCE_MODELS.md](documentation/QUANTUM_SEQUENCE_MODELS.md).
- **Measured results:** [documentation/RESULTS.md](documentation/RESULTS.md), generated from saved run
  reports and never edited by hand.
- **How it works:** [documentation/ARCHITECTURE.md](documentation/ARCHITECTURE.md) ·
  [documentation/METHODOLOGY.md](documentation/METHODOLOGY.md) (with limitations and future work) ·
  [documentation/API.md](documentation/API.md).
- **Project status:** [documentation/FINAL_AUDIT_REPORT.md](documentation/FINAL_AUDIT_REPORT.md) (latest audit: issues,
  fixes, tests, verified vs unverified results) · [documentation/AUDIT_REPORT.md](documentation/AUDIT_REPORT.md) ·
  [documentation/AUDIT.md](documentation/AUDIT.md) · [documentation/CHECKLIST.md](documentation/CHECKLIST.md).
- **Research experiments** (parameter sensitivity, LSTM ablation, 10-model statistics, missing-data comparison,
  Latin-American datasets, computational complexity): [experiments/README.md](experiments/README.md); consolidated
  report `reports/ADDITIONAL_RESEARCH_EXPERIMENTS_REPORT.md` (generated from saved results).
- **Verify it yourself:** `python scripts/verify_project.py --all` checks the whole project;
  `python scripts/verify_results.py` recomputes every quantum-sequence metric from the raw predictions;
  `python scripts/validate_storage.py --phase write` / `--phase verify` checks persistence across a restart.

## Quick start (macOS Terminal)

```bash
python3.12 -m venv .venv
.venv/bin/python scripts/setup_environment.py               # install + check (hardware, devices, storage)
(cd frontend && npm install && npm run build)               # dashboard
.venv/bin/python scripts/download_datasets.py               # NASA C-MAPSS + IMS (resumable, verified, once)
.venv/bin/python scripts/run_pipeline.py --profile standard # all 18 stages; resumes after an interruption
.venv/bin/python scripts/run_backend.py                     # → http://localhost:8000 (local only)
.venv/bin/python scripts/run_agent.py                       # the missing-data agent in the terminal
.venv/bin/python scripts/verify_project.py                  # check everything
.venv/bin/python scripts/run_research_experiments.py --all  # optional: six research experiments (hours; resumable)
```

Coming from the old Colab / `.dev_storage` setup: `.venv/bin/python scripts/migrate_storage.py --apply` moves the
existing data into the local layout once (dry run without `--apply`).

## Ground rules the code enforces

- **Storage:** persistent data is written only through the storage layer (atomic writes, project-relative paths). If
  the folder is unusable (not writable, disk full) the code stops with a clear error; existing models and reports
  are never silently overwritten (previous versions are kept in `_history/`).
- **Numbers:** every number shown or reported comes from a model, simulation or optimiser run. LLM text is
  checked against tool outputs and replaced if it cites an unsupported number.
- **Labels:** simulated values are tagged `simulated` in the API and UI; measured values are tagged `measured`.
- **Approval:** maintenance actions at or above the configured risk gate need an engineer's approval.
- **Claims:** quantum and QAOA results are reported against classical baselines as measured. No advantage is
  claimed.
