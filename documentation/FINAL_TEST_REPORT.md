# Final test report — 2026-11-08

> **Note (2026-11-09):** this report predates the conversion to fully local storage. Paths such as
> `.dev_storage/experiments/comparison_reports/…` now live under the project folder (e.g.
> `results/comparison_reports/…`); Colab / Google Drive steps mentioned here no longer apply. See
> [LOCAL_MIGRATION_REPORT.md](LOCAL_MIGRATION_REPORT.md) for the mapping.

All results below were produced on the build machine (Apple M4, macOS, Python 3.12.2, Node, `.venv` repaired in
place). Nothing was weakened or skipped to make a test pass; the failures found during the audit were fixed in the
code (see [FINAL_AUDIT_REPORT.md](FINAL_AUDIT_REPORT.md)).

## 1. Summary

| Check | Command | Result |
|---|---|---|
| Python compilation | `python -m compileall backend scripts` | clean |
| Dependency consistency | `python -m pip check` | no broken requirements |
| Backend tests | `python -m pytest backend/tests` | **91 passed** (baseline before the audit: 59) |
| Frontend tests | `npx vitest run` | **22 passed** (baseline: 18) |
| Frontend production build | `npx vite build` | success |
| Notebook files in the project | search for `*.ipynb` | **0** |
| Independent result verification | `scripts/verify_results.py` | **16 / 16** (see the reproducibility report) |
| Qiskit vs PennyLane | `scripts/run_quantum_experiments.py --suite qiskit` | max error 2.2×10⁻¹⁵ |
| Full pipeline, every step (quick profile, scratch storage) | `scripts/run_pipeline.py --profile quick --restart` | 11 / 11 steps completed (186 s) |
| Pipeline re-run | same, without `--restart` | finished steps skipped; no record counts changed; `documentation/RESULTS.md` untouched |
| Agent on the real models | 17 scenarios (below) | **17 / 17** |
| Live server checks | `run_backend.py` with token, `--agent-only`, fake-tunnel success and failure | all as expected (below) |
| Drive validation script (code path only) | `validate_colab_drive.py --allow-development` | 9/9 write + 4/4 verify; **real Drive not tested** |

## 2. Backend tests (91)

| File | Tests | Covers |
|---|---|---|
| `test_system.py` | 20 | dataset pipelines and leakage, classical models, risk, twin, counterfactuals, QUBO/QAOA, the 7-agent maintenance workflow, API |
| `test_storage.py` | 20 | Drive modes, downloads, extraction, checkpoints, artefacts |
| `test_qseq.py` | 28 | masks and imputers; all 6 sequence models (shapes, gradients reaching circuits); quantum/twin size parity; VQC = direct PennyLane circuit; save/reload; benchmark report structure; the single missing-data agent (normal run, rejection and re-planning, too much missing, missing imputer, missing RUL model, retry limit, bounded loop when the check misbehaves or crashes, invalid / ungrounded / failing LLM output, hidden truth never in state or events, uploaded-window validation, interruption and rerun, agent status); Qiskit model equivalence; no notebooks; scripts `--help`; static-route confinement |
| `test_security.py` | 15 | path traversal (8 encodings), result-file confinement, token auth (incl. non-ASCII), docs hidden with token, headers and CORS, settings validation, upload size/official-hash/zip checks, zip bomb, zip slip, agent request limits, error-path redaction, failed tunnel stops the API, agent-only API allow-list, health hides paths with a token |
| `test_verification.py` | 8 | Qiskit gradients/mapping/edge cases (3 circuit sizes), a deliberately wrong circuit is detected, paired statistics are conservative, circuit ablation restores, report/model history on overwrite, trimmed report API, environment check, accuracy table vs hand-computed values |

## 3. Frontend tests (22)

| File | Tests | Covers |
|---|---|---|
| `navigation.test.jsx` | 16 | all 15 pages render (error state when the backend is down) + sidebar |
| `useAction.test.jsx` | 2 | forms submit current values |
| `quantumSequenceLab.test.jsx` | 1 | values come from the report (RMSE, uncapped, ablated, circuit, accuracy, CIs, downstream); "unavailable" shown when data is missing; no hard-coded runtime |
| `singleAgent.test.jsx` | 1 | a saved run shows the single agent's step log including the retry |
| `agentOnly.test.jsx` | 2 | agent-only mode shows only the agent on any URL, with the not-ready hint; `/agent` in the full dashboard |

## 4. Agent scenarios on the real trained models (17 / 17)

Run on 2026-11-08 against run `20261106_201752`'s models, LLM disabled.

| Scenario | Outcome |
|---|---|
| Normal runs, engine 34, MCAR and block, 10 / 20 / 30 / 40 / 50 % (10 runs) | all completed and accepted; imputation error below linear interpolation in every run (e.g. MCAR 30 %: 0.424 vs 0.521); RUL 4.7–7.6 vs true 7 |
| `mean` forced first (engine 20, 40 %) | rejected by the check, re-planned, Transformer-twin imputer accepted; RUL 17.4 vs true 16 |
| `mean` forced, `max_attempts = 1` | one attempt only, kept as fallback with **low** confidence (RUL 43.7 vs true 16, which shows why retries matter) |
| Quantum LSTM imputer forced (engine 50) | rejected by the check and replaced by the Quantum Transformer imputer |
| Forecast restricted to the LSTM twin | forecast made with `c_lstm` |
| 97 % missing | stopped after the data-quality step (`insufficient_data`) |
| Uploaded valid window | completed, no hidden-truth scoring |
| Uploaded window with wrong channel count | failed cleanly with an explanatory message |
| All 17 | no ground truth in the state or the event stream |

## 5. Live server checks

| Check | Result |
|---|---|
| Token required (`--token`) | 401 without / with wrong token, 200 with the right one |
| `/openapi.json` with token | not served |
| Traversal (`/%2e%2e/%2e%2e/.env.example`) | dashboard HTML only |
| Security headers | `nosniff`, `no-referrer`, `DENY` |
| Report payload | summary 98 KB vs full 161 KB |
| `--agent-only` | `ui_mode=agent`; agent ready with 6 models; `/api/settings`, `/api/qseq/report`, `/api/fleet/turbofan` → 404; a forced-`mean` run rejected and recovered (RUL 6.7 vs true 7.0) |
| `--tunnel` with a fake failing `cloudflared` | error shown, exit 1, no server left |
| `--tunnel` with a fake succeeding `cloudflared` | real-looking hostname printed; API stopped when the tunnel exited |
| Open services at the end | only a localhost (127.0.0.1:8000) agent-only server started by the user; no tunnel, nothing on other interfaces |

## 6. Not tested

- Real Google Colab runtime and real Google Drive (mount, persistence across a runtime restart).
- A real public Cloudflare tunnel (deliberately not opened; see the incident note in the audit report).
- A real LLM (Ollama/OpenAI); the narrative path was tested with fake LLM objects.
- Quantum hardware.
