# How to run the project (macOS Terminal, fully local)

Everything runs on your Mac: datasets, training, quantum simulation, agents, the API and the dashboard. Nothing
needs Google Colab, Google Drive or an internet connection after the datasets are downloaded. All data is stored
inside the project folder and survives closing the terminal or restarting the computer.

Tested on a MacBook Air (Apple M4, 24 GB) with macOS, Python 3.12 and Node.js.

## 1. One-time setup

```bash
cd "/path/to/ISI Project"                       # the project folder
python3.12 -m venv .venv                        # Python 3.11 or 3.12
.venv/bin/python scripts/setup_environment.py   # installs requirements.txt, macOS OpenMP fix, checks everything
```

`setup_environment.py` prints your hardware and the devices it will use: **classical PyTorch models on Apple MPS**
(the GPU), **quantum circuit simulation on the CPU** (the simulators need float64, which MPS does not support).
Set `QADT_DEVICE=cpu` to force the CPU everywhere.

For the dashboard you also need Node.js (`brew install node`):

```bash
cd frontend && npm install && npm run build && cd ..
```

**Coming from the old Colab / `.dev_storage` setup?** Move the old data into the new layout once (dry run first):

```bash
.venv/bin/python scripts/migrate_storage.py            # shows what would move
.venv/bin/python scripts/migrate_storage.py --apply    # moves it (instant, never overwrites, writes a manifest)
```

Stop any running backend first; the script refuses to run while one is active.

## 2. Get the datasets

```bash
.venv/bin/python scripts/download_datasets.py           # NASA C-MAPSS (12 MB) + NASA IMS bearings (1.07 GB)
.venv/bin/python scripts/download_datasets.py --datasets cmapss     # only C-MAPSS
```

Downloads resume if interrupted, are checked (CRC and SHA-256 of the official archives), and a dataset that is
already present and valid is never downloaded again. Files go to `datasets/raw/` (archives) and
`datasets/processed/` (extracted).

## 3. Run the pipeline (one command)

```bash
.venv/bin/python scripts/run_pipeline.py --profile quick       # every stage end to end, small settings (minutes)
.venv/bin/python scripts/run_pipeline.py --profile standard    # the normal run (default; ≈ 1–2 h on an M4)
.venv/bin/python scripts/run_pipeline.py --profile full        # published settings: 3 seeds, all IMS tests (several hours)
```

The pipeline runs 18 stages in order (environment → datasets → preprocessing → EDA → missing-data masks →
classical models → quantum models → comparison → imputation → agents → forecasting → digital twin →
counterfactuals → risk → QAOA → explainability → results → verification). It prints `[i/N] stage …` with timings,
saves its progress in `configs/pipeline_state.json`, and **resumes where it stopped** if you re-run it after an
interruption (Ctrl+C, a crash or a reboot). Stages that already finished are skipped.

**Existing trained models are never replaced silently.** If a model or report already exists, the pipeline reuses
it and says so. Pass `--retrain` to train again; the previous version is archived under `_history/`.

Useful options:

```bash
.venv/bin/python scripts/run_pipeline.py --list                       # the 18 stages
.venv/bin/python scripts/run_pipeline.py --stages forecasting,risk    # only these
.venv/bin/python scripts/run_pipeline.py --from agents                # this stage and everything after it
.venv/bin/python scripts/run_pipeline.py --restart                    # run every stage again (models still reused)
```

Keep the Mac awake during long runs: prefix the command with `caffeinate -i`.

## 4. Run parts separately

```bash
.venv/bin/python scripts/run_classical_experiments.py                  # classical RUL models + IMS detectors
.venv/bin/python scripts/run_quantum_experiments.py                    # VQC / kernel / QNN + quantum sequence models
.venv/bin/python scripts/run_quantum_seq.py FD001 --seeds 42           # only the quantum sequence models (+ missing data)
.venv/bin/python scripts/run_agent.py                                  # the missing-data agent on one engine
.venv/bin/python scripts/run_agent.py --asset FD001-test-unit20 --missing-rate 0.4 --pattern block
.venv/bin/python scripts/run_agent.py --imputer mean                   # watch the agent reject a poor method
.venv/bin/python scripts/run_agent.py --maintenance --n-assets 5 --decision approve   # seven-agent workflow
.venv/bin/python scripts/run_digital_twin.py
.venv/bin/python scripts/run_optimization.py                           # QAOA vs MILP / greedy / annealing
.venv/bin/python scripts/evaluate_all.py                               # explanations + RESULTS.md (into reports/docs/)
```

## 5. Start the backend and dashboard

```bash
.venv/bin/python scripts/run_backend.py              # API + built dashboard → http://localhost:8000
.venv/bin/python scripts/run_backend.py --agent-only # a page with only the missing-data agent
```

For a live-reloading dashboard while editing the frontend, use two terminals:

```bash
# Terminal 1
.venv/bin/python scripts/run_backend.py
# Terminal 2
cd frontend && npm install && npm run dev            # → http://localhost:5173 (talks to the API on port 8000)
```

The backend listens on `127.0.0.1` only, so it is not reachable from other computers and needs no password. To
make it reachable on your network (not recommended), use `--host 0.0.0.0 --token <secret>`. Press Ctrl+C to stop it.

Optional AI narratives for the agents: install Ollama yourself (<https://ollama.com>), run `ollama serve` and
`ollama pull llama3.1`, then choose the model in **System Settings**. Without it, the agents write a deterministic
report, and the output always says which one was used.

## 6. Check that everything works

```bash
.venv/bin/python scripts/verify_project.py           # core checks (models, agents, quantum, API, storage …)
.venv/bin/python scripts/verify_project.py --all     # + test suites, dashboard build, full result recomputation
.venv/bin/python scripts/run_tests.py                # backend + frontend tests only
.venv/bin/python scripts/validate_storage.py --phase write   # then close the terminal / restart the Mac, and:
.venv/bin/python scripts/validate_storage.py --phase verify  # everything is still there and loads
```

## Where things are stored

| What | Folder |
|---|---|
| Original archives | `datasets/raw/<dataset>/` |
| Extracted + processed data, features, splits | `datasets/processed/` |
| Dataset metadata, EDA and labelling reports | `datasets/metadata/` |
| Trained models (`.pt` / `.pkl`, with `model_info.json`) | `models/classical_ai/`, `models/quantum_ai/`, `models/agentic_ai/` |
| Training checkpoints (resume after an interruption) | `checkpoints/<category>/<run>/` |
| Training logs, script logs | `logs/training/`, `logs/scripts/` |
| Results: comparison reports, metrics, twin / QAOA / explanation outputs, database | `results/` |
| Generated documents, verification reports | `reports/` |
| Settings and pipeline progress | `configs/` |

`QADT_PROJECT_ROOT=/another/folder` moves all of this elsewhere (e.g. an external disk).

## Common problems

| Problem | Fix |
|---|---|
| `Local storage is not available` | The project folder (or `QADT_PROJECT_ROOT`) is not writable or the disk is full. |
| Exit code 3, "missing prerequisite" | An earlier step has not run: `scripts/run_pipeline.py` runs them in order. |
| The agent page says "not ready" | Train its models once: `scripts/run_quantum_seq.py FD001 --seeds 42`. |
| macOS crash with exit code 139 | `.venv/bin/python scripts/fix_macos_openmp.py` (needs `brew install libomp`). |
| `Cannot reach the backend` in the browser | Start `scripts/run_backend.py`. |
| Port 8000 already in use | `scripts/run_backend.py --port 8001` (and `VITE_API_PROXY=http://localhost:8001 npm run dev`). |
| Very slow training | The Mac may be in Low Power Mode or asleep; plug in, turn Low Power Mode off, use `caffeinate -i`. |
| `.venv/bin/pip` "bad interpreter" | The folder was moved after creating the venv: use `.venv/bin/python -m pip …`. |
