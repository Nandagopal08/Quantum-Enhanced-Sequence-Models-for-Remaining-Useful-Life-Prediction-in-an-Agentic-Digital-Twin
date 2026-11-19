# System architecture

```mermaid
flowchart TD
    UI["React dashboard (Vite · Tailwind · Recharts · React Router · Axios)<br/>14 pages"]
    API["FastAPI backend<br/>REST + Server-Sent Events · token auth (optional)"]
    JOBS["Background jobs<br/>training · features · quantum · optimisation"]
    LG["LangGraph workflow<br/>7 agents + human-approval gate · shared state · MemorySaver"]
    LC["LangChain tools<br/>predict_rul · assess_risk · simulate_digital_twin · compare_maintenance_scenarios<br/>optimize_maintenance_schedule · explain_prediction · check_data_quality"]
    LLM["LLM (Ollama / OpenAI-compatible)<br/>narrative only, numbers validated"]
    ML["Classical ML<br/>RF · XGBoost · LightGBM · CatBoost · LSTM · GRU · CNN-LSTM · Transformer<br/>Isolation Forest · OC-SVM · AE · LSTM-AE"]
    Q["Quantum (PennyLane)<br/>VQC · quantum kernel · hybrid QNN · QAOA"]
    DT["Digital twin · risk engine · counterfactuals · QUBO solvers (MILP · greedy · SA) · XAI"]
    DS["Dataset pipelines<br/>C-MAPSS (RUL) · IMS (vibration features)"]
    ST[("Local storage (project folder)<br/>datasets · models · checkpoints · logs · results · SQLite DB")]

    UI -- "Axios / EventSource" --> API
    API --> JOBS
    API --> LG
    LG --> LC
    LG -. "narrative" .-> LLM
    LC --> ML & Q & DT
    JOBS --> ML & Q & DS
    ML & Q & DT & DS --> ST
    API --> ST
```

## LangGraph workflow

Generated from the compiled graph (`documentation/agent_graph.mmd`):

```mermaid
flowchart LR
    S([start]) --> DM[Data Monitoring]
    DM -- usable data --> PM[Predictive Maintenance]
    DM -- fatal error --> E([end: failed])
    PM -- predictions --> RA[Risk Assessment]
    PM -- fatal error --> E
    RA -- "≥1 asset medium+ risk" --> TW[Digital Twin]
    RA -- all low risk --> DC[Decision Coordination]
    TW --> CF[Counterfactual Reasoning]
    CF -- "≥2 assets need maintenance" --> QO[Quantum Optimization]
    CF -- otherwise --> DC
    QO --> DC
    DC -- "action ≥ approval gate" --> HA[Human Approval<br/>interrupt]
    DC -- no approval needed --> F([end: completed])
    HA --> F2([end: approved / rejected])
```

| Agent | Tools | Output (shared state) | On error |
|---|---|---|---|
| Data Monitoring | `check_data_quality` | `monitoring`, `valid_assets` | fatal → run ends `failed` |
| Predictive Maintenance | `predict_rul` | `predictions` | per asset; fatal if all fail |
| Risk Assessment | `assess_risk` | `risk`, routing | per asset |
| Digital Twin | `simulate_digital_twin` | `twin` (simulated) | non-fatal |
| Counterfactual Reasoning | `compare_maintenance_scenarios` | `counterfactual`, routing | non-fatal |
| Quantum Optimization | `optimize_maintenance_schedule` | `optimization` | non-fatal |
| Decision Coordination | LLM (narrative) | `decision` | non-fatal; deterministic narrative |
| Human Approval | — (`interrupt`) | `approval`, work orders | run stays paused |

## Data flow and storage

```
<project root>  (default: the repository folder; QADT_PROJECT_ROOT to change)
├── datasets/raw/<dataset>/            ← archives (backend/storage/datasets.py)
├── datasets/processed/<dataset>/, datasets/processed/features/   ← extracted data, features, splits (backend/datasets/*)
├── datasets/metadata/                 ← dataset_metadata.json, EDA and labelling reports
├── models/classical_ai|quantum_ai|agentic_ai/<name>/   ← model.pt / model.pkl + model_info.json; agent run traces
├── checkpoints/<category>/<run>/      ← per-epoch training checkpoints (archived to _history/ when training completes)
├── logs/training/, logs/scripts/
├── results/comparison_reports|evaluation_metrics|digital_twin|optimization|explainability|visualizations, qadt.db
├── reports/                           ← generated docs, verification and migration reports
└── configs/                           ← app_settings.json, pipeline_state.json
```

All writes are atomic (temp file + `os.replace`); every storage call goes through `require_storage()`
(`backend/storage/local.py`), which stops with a clear error when the folder is unusable. `<project>/.scratch` is used
only for temporary serialisation. Device selection (`backend/device.py`): classical PyTorch models on MPS/CUDA/CPU,
quantum simulation always on the CPU.

## Code layout

| Path | Contents |
|---|---|
| `backend/main.py` | FastAPI app, middleware (token auth, access log), static dashboard |
| `backend/api/` | Routers: system, datasets, training, assets (prediction/twin/counterfactual/XAI), optimisation, agents, qseq (quantum sequence models + missing-data agents) |
| `backend/agents/` | `state.py`, `graph.py`, `nodes/`, `runner.py` (background execution, approval), `llm.py`, `chat.py`; `missing_data/` (single agent: data quality → plan → impute → check (retry loop) → forecast → report) |
| `backend/langchain_tools/` | LangChain `StructuredTool`s over the real computations |
| `backend/datasets/` | C-MAPSS and IMS pipelines (separate) |
| `backend/classical_models/` | RUL models, anomaly detectors, metrics, PyTorch networks |
| `backend/quantum_models/` | PennyLane experiments (`qml.py`); Quantum LSTM / Transformer / CNN-LSTM and classical twins (`qseq.py`, `seq_experiments.py`); Qiskit execution and verification (`qiskit_backend.py`) |
| `backend/missing_data/` | Missingness masks (MCAR, block outages), profiling, baseline imputers |
| `backend/research/` | Research evaluation framework: `common.py` (run cache `results/research_runs/`, resumable parallel single-thread workers, tables, plots), `tasks.py` (training/evaluation tasks), `models.py` (standard LSTM/GRU, ridge, random forest), one module per experiment (`sensitivity`, `ablation`, `statistical`, `missing`, `latam` + `latam_data`, `complexity`) and `report.py` (consolidated report from saved results) |
| `experiments/` | One folder per research experiment with its `config.json` (see experiments/README.md) |
| `backend/workflows.py` | One function per pipeline stage, called by the scripts |
| `backend/risk/`, `digital_twin/`, `counterfactual/`, `optimization/`, `explainability/` | Domain engines |
| `backend/services/fleet.py` | Asset IDs → data, models, predictions, twins (cached) |
| `backend/storage/` | local storage layer (availability, datasets, checkpoints, artefacts, history, storage page) |
| `backend/device.py` | hardware detection and PyTorch device selection |
| `backend/db.py`, `jobs.py`, `events.py`, `settings.py` | Database, background jobs, SSE bus, configurable assumptions |
| `frontend/src/` | `pages/` (15), `layouts/`, `components/`, `hooks/`, `services/api.js` |
| `scripts/` | Python entry points for every stage (`setup_environment.py` … `run_pipeline.py`, `run_backend.py`); see INSTALLATION_AND_EXECUTION.md. No notebooks. |

## Research experiments

```
experiments/<name>/config.json ──► scripts/run_<name>.py ──► backend/research/<module>.run(config)
                                                              │  specs (model, seed, overrides)
                                                              ▼
                       results/research_runs/<hash>.json ◄── run_specs: missing runs only, parallel
                       (one file per finished run, reused)    single-thread processes (spawn, fresh each)
                                                              │
                                                              ▼
                     results/<name>/<timestamp>/{summary.json, tables/, figures/}  (+ LATEST pointer)
                                                              │
                                                              ▼
                     reports/ADDITIONAL_RESEARCH_EXPERIMENTS_REPORT.md  (backend/research/report.py)
```

The quantum and twin models are trained by the published `seq_experiments.train_rul`; new options (`rnn_layers`,
`optimizer`) default to the published values. The backend never starts these experiments.

## Module layout vs. the requested structure

The requested layout (`backend/data/`, `classical_ai/`, `quantum_ai/`, `*_routes.py`, one file per agent…) is met
by responsibility; file names differ where the existing modules already separate the same concerns and renaming
would break saved-model pickles and every import:

| Requested | Implemented as |
|---|---|
| `backend/data/` (storage manager, downloader, validator, loaders, preprocessing, features, EDA) | `backend/storage/` (local storage, download, verify, checkpoints, artefacts) + `backend/datasets/cmapss.py`, `ims.py` (load, preprocess, features, EDA) + `backend/missing_data/` |
| `backend/classical_ai/` | `backend/classical_models/` (`rul.py`, `anomaly.py`, `nets.py`, `metrics.py`) |
| `backend/quantum_ai/` | `backend/quantum_models/` (`qml.py` VQC/kernel/QNN, `qseq.py` + `seq_experiments.py`, `qiskit_backend.py`) |
| `backend/api/*_routes.py` | `backend/api/` (`datasets.py`, `training.py`, `assets.py`, `optimization.py`, `agents.py`, `qseq.py`, `system.py`) |
| `backend/agents/*_agent.py`, `workflow.py` | `backend/agents/nodes/*.py` (one file per agent), `graph.py`, `runner.py`; `agents/missing_data/` |
| `backend/langchain_tools/*_tools.py` | `backend/langchain_tools/tools.py`, `agents/missing_data/tools.py` |
| `backend/storage/database.py`, `model_registry.py`, `checkpoint_manager.py` | `backend/db.py`, `storage/artifacts.py`, `storage/checkpoints.py` |
| `scripts/*.py` | identical names, plus `run_pipeline.py` (single entry point), `run_backend.py`, `run_quantum_seq.py` |

## Security controls

| Area | Control | Where | Test |
|---|---|---|---|
| Static files | Only files inside `frontend/dist` are served; `../` in any encoding falls back to `index.html`; unknown `/api/*` → 404 | `backend/main.py` | `test_security.py::test_static_route_*` |
| Result files | `/api/files/{area}/{name}` resolves inside the result area, image/HTML suffixes only | `backend/api/assets.py` | `test_result_file_endpoint_is_confined` |
| Authentication | optional `QADT_API_TOKEN` (`run_backend.py --token`) required on every `/api` call except `/api/health`; constant-time byte comparison | `backend/main.py` | `test_token_required_when_configured` |
| Token hygiene | `Referrer-Policy: no-referrer`; the dashboard removes `?token=` from the address bar after storing it | `main.py`, `services/api.js` | `test_security_headers_and_cors` |
| Docs exposure | `/docs`, `/redoc`, `/openapi.json` disabled when a token is set | `backend/main.py` | `test_docs_and_schema_hidden_when_token_set` |
| CORS | Allow-list from `QADT_CORS_ORIGINS` (default: local dev origins); the dashboard is same-origin | `backend/main.py` | `test_security_headers_and_cors` |
| Headers | `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY` | `backend/main.py` | same |
| Settings | Unknown keys, wrong types, out-of-range values rejected (e.g. `max_qubits` ≤ 20, Monte-Carlo samples ≤ 200k, `llm.base_url` http(s) only, ordered risk thresholds) | `backend/settings.py` | `test_settings_reject_*` |
| Dataset upload | ≤ `QADT_MAX_UPLOAD_BYTES` (2 GiB), valid ZIP, SHA-256 must equal the official NASA archive unless `allow_unofficial=true`; previous archive kept | `backend/api/datasets.py` | `test_dataset_upload_limits_*` |
| Archive extraction | Members confined to the destination (zip-slip), total size ≤ `QADT_MAX_EXTRACT_BYTES` (20 GiB) | `backend/storage/datasets.py` | `test_zip_slip_is_rejected`, `test_zip_bomb_guard` |
| Agent requests | Asset id pattern, missing rate in [0, 1), uploaded windows ≤ 500 × 64 | `backend/api/qseq.py` | `test_agent_request_limits` |
| Error messages | Absolute storage paths replaced by `<project>` / `<scratch>` | `backend/api/common.py` | `test_error_messages_do_not_leak_storage_paths` |
| Secrets | LLM keys only from the environment (never stored in settings or returned by the API); No cloud credentials are used; are handled by Google's mount, never by this code | `backend/agents/llm.py` | — |

Residual risks: the backend binds to 127.0.0.1 by default; if it is exposed with `--host`, the token is a bearer secret; no
rate limiting; the optional Ollama installer in `run_backend.py --ollama-model` runs the vendor's shell script.
