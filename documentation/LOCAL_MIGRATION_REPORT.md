# Local terminal conversion — report (2026-11-09)

The project now runs entirely on the local machine from macOS Terminal: no Google Colab, no Google Drive, no tunnel.
The quantum and classical models, LangChain/LangGraph agents, FastAPI backend, React dashboard, datasets and research
history are preserved. Verified on a MacBook Air (Apple M4, 10 CPUs, 24 GB, MPS available).

## 1. Local project structure

```
ISI Project/                     (project root = storage root by default; QADT_PROJECT_ROOT to change)
├── backend/                     Python backend (unchanged module layout; new: device.py, storage/local.py)
├── frontend/                    React + Vite dashboard
├── scripts/                     Python entry points (run_pipeline.py is the main one)
├── documentation/               docs (kept under its existing name; links unchanged)
├── backend/tests/               backend tests (kept in place)
├── datasets/raw/                original archives
├── datasets/processed/          extracted data; processed/features/ = features and splits
├── datasets/metadata/           dataset metadata, EDA and labelling reports
├── models/classical_ai|quantum_ai|agentic_ai/   trained models + model_info.json
├── checkpoints/<category>/<run>/                training checkpoints
├── logs/training/, logs/scripts/
├── results/                     comparison_reports, evaluation_metrics, digital_twin, optimization, explainability,
│                                visualizations, qadt.db
├── reports/                     generated docs, verification and migration reports
├── configs/                     app_settings.json, pipeline_state.json
├── requirements.txt, requirements-lock.txt, README.md, HOW_TO_RUN.md, .gitignore, .env.example
```

The suggested `models/quantum_lstm/ …` split and `docs/` / top-level `tests/` renames were **not** applied: model
names already encode the architecture (`qseq_rul_q_lstm_FD001`, `rul_lstm_FD001`, …), and moving them would break
saved-model loading and every import. The data folders (`datasets/`, `models/`, `checkpoints/`, `logs/`, `results/`,
`reports/`, `configs/`) are git-ignored.

## 2. Files

**New**

| File | Purpose |
|---|---|
| `backend/storage/local.py` | local storage: `require_storage`, `StorageUnavailableError`, `storage_guard` (disk full / read-only / permission), folder creation |
| `backend/device.py` | hardware report; device selection (MPS/CUDA/CPU for classical PyTorch, CPU for quantum) |
| `scripts/migrate_storage.py` | move an old `.dev_storage` / Drive folder into the new layout (dry run, no overwrite, manifest) |
| `scripts/run_classical_experiments.py` | classical RUL models + IMS detectors |
| `scripts/run_agent.py` | missing-data agent (or `--maintenance` workflow) in the terminal |
| `scripts/verify_project.py` | whole-project verification table |
| `scripts/validate_storage.py` | two-phase persistence check across a terminal close / reboot (replaces the Drive validator) |
| `documentation/LOCAL_MIGRATION_REPORT.md` | this report |

**Modified (main ones)**

| File | Change |
|---|---|
| `backend/config.py` | local-only config; project root defaults to the repository (pathlib); `QADT_PROJECT_ROOT`; removed modes rejected with a clear message; `development` / `QADT_DRIVE_ROOT` accepted as aliases |
| `backend/storage/paths.py` | new layout (`checkpoints/`, `logs/`, `results/`, `datasets/metadata`, `configs/`) |
| `backend/storage/{__init__,artifacts,checkpoints,datasets,fileio,status,__main__}.py` | Drive calls → local storage; checkpoint `archive()`; metadata paths stored project-relative (self-healing); storage report fields `disk_*` |
| `backend/classical_models/rul.py`, `anomaly.py` | device selection (MPS), CPU-saved models/checkpoints, device recorded; **config-aware checkpoints, archived on completion** (bug fix, §5) |
| `backend/workflows.py` | new stages (dataset validation, EDA, missing-data validation, comparison, imputation, forecasting, risk, counterfactuals); training never silently replaces existing models (`retrain`) |
| `backend/main.py`, `backend/api/*.py`, `backend/db.py` | storage renames; health reports `available` / `persistent`; DB at `results/qadt.db`; error code `storage_unavailable` |
| `scripts/run_pipeline.py` | 18 stages, profiles quick / standard / full, `--stages/--from/--list/--restart/--retrain`, progress + timings, resume |
| `scripts/run_backend.py` | local only (127.0.0.1); tunnel, cloudflared download and Ollama installer removed; `--token`, `--agent-only`, `--reload` kept |
| `scripts/setup_environment.py`, `_cli.py` | Colab/Drive removed; `--project-root`, `--device`; hardware report; logs in `logs/scripts/` |
| training scripts | `--retrain` |
| `frontend/src/…` (`AppLayout`, `StorageManagement`, `AgentOnly`, `ui.jsx`, `api.js`), `vite.config.js` | Drive texts and fields replaced by local storage |
| tests (`conftest.py`, `test_storage.py`, `test_system.py`, `test_security.py`) | Drive tests replaced by equivalent local ones (§6) |
| README, HOW_TO_RUN, INSTALLATION_AND_EXECUTION, CHECKLIST, ARCHITECTURE, METHODOLOGY, `.env.example`, `.env.development`, `.gitignore` | macOS terminal instructions; Colab/Drive steps removed |

**Removed** (copies in `backups/removed_colab/`; earlier doc versions in `backups/*_colab_version.md`)

| File / feature | Why |
|---|---|
| `backend/storage/drive.py` | Google Drive mounting, FUSE-disconnect handling |
| `scripts/make_colab_bundle.py` | Colab code bundle |
| `scripts/validate_colab_drive.py` | Drive validator (→ `validate_storage.py`) |
| `run_backend.py --tunnel`, `--cloudflared`, `--ollama-model` (Linux auto-install) | public tunnel / Colab-only |
| storage modes `colab`, `desktop`; `QADT_DRIVE_MOUNT` | cloud storage |

No package was removed or added (`google.colab` was never a dependency).

## 3. Commands

```bash
python3.12 -m venv .venv && .venv/bin/python scripts/setup_environment.py
(cd frontend && npm install && npm run build)
.venv/bin/python scripts/migrate_storage.py --apply        # once, if you have the old .dev_storage
.venv/bin/python scripts/download_datasets.py
.venv/bin/python scripts/run_pipeline.py --profile standard
.venv/bin/python scripts/run_backend.py                     # http://localhost:8000
cd frontend && npm run dev                                  # optional, second terminal → http://localhost:5173
.venv/bin/python scripts/run_agent.py
.venv/bin/python scripts/verify_project.py --all
```

## 4. Verification performed (actual results)

| Check | Result |
|---|---|
| `python -m compileall backend scripts` | clean |
| `pip check` | no broken requirements |
| Backend tests | **92 passed** |
| Frontend tests | **22 passed**; `npm run build` succeeds |
| Full pipeline, **fresh** project, quick profile, all 18 stages | **18 / 18 completed in 138 s** (LSTM trained on MPS; agents, forecast, twin, counterfactuals, risk, QAOA, explainability, docs, verification all produced outputs) |
| Results recomputation of that run (`verify_results.py`) | 16 / 16 |
| Re-run of the pipeline | finished stages skipped; record counts unchanged |
| Ctrl+C during stage 7 | stage recorded `interrupted` (exit 130); re-run skips stages 5–6 and runs 7–8 |
| Crash (SIGKILL) during stage 7 | stage stays `running` (never `completed`); re-run resumes there |
| Training interrupted at epoch 3 of 12 (LSTM, MPS) | re-run "resuming … from step 3", completes 12 epochs; checkpoints then archived |
| `run_backend.py` | listens on 127.0.0.1 only; `/api/health` 200; SIGTERM stops it with nothing left listening; `--tunnel` rejected |
| Backend + `npm run dev` | dashboard on :5173, `/api` proxied to the backend, built dashboard on the backend port |
| `verify_project.py --all` (fresh project) | **17 / 17 PASS** (incl. model loading, storage persistence, Qiskit = PennyLane, both agent workflows, twin/counterfactual/QAOA, FastAPI, dashboard build, both test suites) |
| CPU vs MPS (M4, training step, batch 256) | MPS faster for LSTM 5.5×, GRU 1.1×, CNN-LSTM 7.7×, Transformer 3.7× |

The fresh-project runs used a scratch storage root linked read-only to the existing raw/extracted datasets (so the
1 GB archive was not downloaded again), with its own copies of metadata and features.

## 5. Bugs found and fixed during the conversion

| Bug | Fix |
|---|---|
| A completed training run left its checkpoints in place, so any later training of the same model (incl. `--retrain`, other epochs or seeds) silently resumed the finished run — e.g. a retrain of an early-stopped LSTM would stop almost immediately | checkpoints carry their configuration; a mismatched one is ignored and archived; checkpoints are archived when training completes |
| Storage report looked for checkpoints inside model folders | reads `checkpoints/<category>/<run>/` |
| `verify_project.py` crashed when a sub-command printed nothing | robust output handling |

## 6. Tests changed (none deleted to make anything pass)

| Old test | Replaced by | Why |
|---|---|---|
| Drive not mounted → error with mount instructions | unwritable project folder → error with `QADT_PROJECT_ROOT` hint; nothing written | Drive removed; same property for local storage |
| Root outside the Drive mount rejected | removed cloud modes rejected; legacy aliases accepted; default root = repository | same intent |
| FUSE disconnect errno → reconnect error | disk full / read-only errno → storage error naming the action | local failure modes |
| Failed tunnel stops the API | `run_backend.py` binds 127.0.0.1, stops cleanly on SIGTERM, rejects `--tunnel` | tunnel removed |
| Checkpoint "resume" by training 2 then 3 epochs | crash in epoch 2 → resume at epoch 2; archived after completion; retrain starts fresh | the old test encoded the bug in §5 |
| Health/storage field assertions | new fields `available` / `persistent` / `disk_*` | field rename |

## 7. Remaining items and limitations

| Item | Status |
|---|---|
| **Moving the existing `.dev_storage` (7.2 GB: datasets, 41 models, results, logs) into the new layout** | **not yet applied** — a backend server started earlier (localhost:8000) is still running and using that folder; the migration refuses to run while it is active, and stopping it was not permitted from this session. Stop it (Ctrl+C in its terminal) and run `scripts/migrate_storage.py --apply`, then `scripts/verify_project.py --all` and `scripts/verify_results.py`. Until then the new code does **not** see the existing models and results (it expects the new folder names), so the app and pipeline start from empty folders in the project root |
| Published quantum-sequence results | reproduce exactly on the CPU; MPS training of classical models is faster but not bit-identical to CPU (set `QADT_DEVICE=cpu` to reproduce CPU numbers) |
| Quantum simulation | CPU only (float64 statevectors); no Apple-GPU quantum simulator is used or claimed; no hardware runs |
| Interrupted quantum-sequence benchmark | resumes at stage level (the stage re-runs); individual sequence models inside the benchmark do not checkpoint mid-run |
| LLM narratives | optional; the core pipeline is deterministic; tested with fake LLM objects only |
| FD002–FD004 | supported by the code, not run |
