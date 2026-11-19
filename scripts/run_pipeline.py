"""Single entry point: the whole research pipeline, locally, in dependency order, resumably.

    python scripts/run_pipeline.py                              # profile "standard" (default)
    python scripts/run_pipeline.py --profile quick              # small settings: checks every stage end to end
    python scripts/run_pipeline.py --profile full               # published settings (3 seeds, all IMS tests, …)
    python scripts/run_pipeline.py --stages forecasting,risk    # only these stages
    python scripts/run_pipeline.py --from agents                # this stage and everything after it
    python scripts/run_pipeline.py --list                       # show the stages and exit
    python scripts/run_pipeline.py --restart                    # forget the stage log and run every stage again
    python scripts/run_pipeline.py --retrain                    # also replace already-trained models / reports

Stages:
     1 environment    environment, packages, hardware (CPU / MPS), storage
     2 datasets       dataset validation (download only what is missing; never re-download a valid copy)
     3 preprocess     C-MAPSS preprocessing and splits; IMS feature extraction
     4 eda            exploratory data analysis reports
     5 missing_data   generate MCAR / sensor-outage masks and validate them
     6 classical      classical RUL models (C-MAPSS) and IMS anomaly detectors
     7 quantum        VQC / quantum kernel / QNN, and the quantum sequence models vs classical twins
     8 comparison     classical-vs-quantum comparison table
     9 imputation     imputation of masked test windows with every available imputer
    10 agents         LangGraph agents: missing-data agent + seven-agent maintenance workflow
    11 forecasting    RUL / failure-probability forecast for every test engine
    12 digital_twin   simulated future operation
    13 counterfactual maintenance scenario comparison
    14 risk           risk assessment and approval gate
    15 qaoa           QAOA maintenance scheduling vs MILP / greedy / annealing
    16 explainability SHAP, permutation importance, counterfactual explanations
    17 results        RESULTS.md / API.md (into reports/docs/; --publish-docs → documentation/)
    18 verification   independent recomputation of the quantum-sequence results + Qiskit check
    19 research       OPTIONAL (only with --research or --stages research): the six research experiments —
                      parameter sensitivity, LSTM ablation, 10-model statistics, missing-data comparison,
                      Latin-American datasets, complexity (scripts/run_research_experiments.py)

Progress and timings are recorded in configs/pipeline_state.json; logs in logs/scripts/run_pipeline.log. A stage
that fails stops the run (exit code 1) and is recorded as failed — never as completed; re-running resumes at the
first stage that is not completed. Training never silently replaces an existing model or report: without
--retrain it is kept and reused, and with --retrain the previous version is archived under _history/.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from _cli import csv, log, parser, run

STAGES = ("environment", "datasets", "preprocess", "eda", "missing_data", "classical", "quantum", "comparison",
          "imputation", "agents", "forecasting", "digital_twin", "counterfactual", "risk", "qaoa", "explainability",
          "results", "verification")
ALWAYS_RUN = {"environment", "verification"}      # cheap checks repeated on every invocation
OPTIONAL_STAGES = ("research",)    # opt-in only (--stages research or --research): hours of training
PROFILES = {
    # quick: every stage end to end with small settings (minutes on an M-series laptop; pipeline check, not results)
    "quick": {"subsets": ["FD001"], "rul_models": ["random_forest", "xgboost", "lstm"], "rul_epochs": 3,
              "ims_tests": ["2nd_test"], "anomaly_epochs": 5, "qml_models": ["vqc"], "qubits": [4], "qml_epochs": 3,
              "qml_train": 80, "seeds": [42], "seq_epochs": 2, "seq_imp_epochs": 2, "seq_train": 256,
              "rates": [0.1, 0.3, 0.5], "agent_cases": [(0.3, "mcar")], "n_assets": 2, "explain": ["xgboost"]},
    # standard: one seed, all models on FD001, one IMS test (≈ 1–2 h on an Apple M4)
    "standard": {"subsets": ["FD001"], "rul_models": None, "rul_epochs": 40, "ims_tests": ["2nd_test"],
                 "anomaly_epochs": 60, "qml_models": ["quantum_kernel", "vqc", "qnn_regressor"], "qubits": [4],
                 "qml_epochs": 20, "qml_train": 200, "seeds": [42], "seq_epochs": 10, "seq_imp_epochs": 8,
                 "seq_train": 1200, "rates": [0.1, 0.2, 0.3, 0.4, 0.5], "agent_cases": [(0.2, "mcar"), (0.5, "block")],
                 "n_assets": 3, "explain": ["xgboost", "catboost", "lstm"]},
    # full: the published settings — 3 seeds, all three IMS tests (+ cross-test model), 4 and 6 qubits (several hours)
    "full": {"subsets": ["FD001"], "rul_models": None, "rul_epochs": 40, "ims_tests": ["2nd_test", "1st_test", "3rd_test"],
             "anomaly_epochs": 60, "qml_models": ["quantum_kernel", "vqc", "qnn_regressor"], "qubits": [4, 6],
             "qml_epochs": 20, "qml_train": 200, "seeds": [42, 43, 44], "seq_epochs": 10, "seq_imp_epochs": 8,
             "seq_train": 1200, "rates": [0.1, 0.2, 0.3, 0.4, 0.5], "agent_cases": [(0.2, "mcar"), (0.5, "block")],
             "n_assets": 5, "explain": ["xgboost", "catboost", "lstm"]},
}

ap = parser(__doc__)
ap.add_argument("--profile", choices=tuple(PROFILES), default="standard")
ap.add_argument("--stages", default=None, help="comma-separated stages to run (default: all)")
ap.add_argument("--skip", default="", help="comma-separated stages to leave out")
ap.add_argument("--from", dest="start", default=None, help="start at this stage")
ap.add_argument("--subset", default="FD001")
ap.add_argument("--list", action="store_true", help="list the stages and exit")
ap.add_argument("--restart", action="store_true", help="ignore the stage log and run every selected stage")
ap.add_argument("--retrain", action="store_true", help="replace existing trained models / reports (old ones archived)")
ap.add_argument("--keep-going", action="store_true", help="record a failed stage and continue with the next")
ap.add_argument("--no-llm", action="store_true", help="agents use deterministic narratives only")
ap.add_argument("--publish-docs", action="store_true", help="results stage writes into documentation/ (repository)")
ap.add_argument("--research", action="store_true",
                help="also run the optional stage 19 'research' (six research experiments; hours of training)")
a = ap.parse_args()


def stage_functions(p: dict) -> dict:
    from backend import workflows as w

    s = a.subset
    llm = not a.no_llm
    return {
        "environment": lambda: w.check_environment(),
        "datasets": lambda: w.validate_datasets(),
        "preprocess": lambda: w.preprocess_datasets([s], p["ims_tests"], eda=False),
        "eda": lambda: w.run_eda([s], p["ims_tests"]),
        "missing_data": lambda: w.validate_missing_data(s, p["rates"]),
        "classical": lambda: {"rul": w.train_rul_suite(s, p["rul_models"], p["rul_epochs"], retrain=a.retrain),
                              "anomaly": w.train_anomaly_suite(p["ims_tests"], p["anomaly_epochs"], retrain=a.retrain)},
        "quantum": lambda: {"qml": w.quantum_qml_suite(s, p["qml_models"], p["qubits"], n_train=p["qml_train"],
                                                       epochs=p["qml_epochs"], retrain=a.retrain),
                            "sequence": w.quantum_sequence_suite(s, p["seeds"], epochs=p["seq_epochs"],
                                                                 imputation_epochs=p["seq_imp_epochs"],
                                                                 n_train=p["seq_train"], missing_rates=p["rates"],
                                                                 retrain=a.retrain)},
        "comparison": lambda: w.compare_classical_quantum(s),
        "imputation": lambda: w.run_imputation(s),
        "agents": lambda: {"missing_data": [w.run_missing_data_agents(f"{s}-test-unit34", rate, pat, use_llm=llm)
                                            for rate, pat in p["agent_cases"]],
                           "maintenance": w.run_maintenance_agents(subset=s, n_assets=p["n_assets"], decision="approve",
                                                                   reviewer="pipeline", use_llm=llm)},
        "forecasting": lambda: w.run_forecasting(s),
        "digital_twin": lambda: w.run_digital_twin(subset=s, n_assets=p["n_assets"]),
        "counterfactual": lambda: w.run_counterfactual(subset=s, n_assets=p["n_assets"]),
        "risk": lambda: w.run_risk_assessment(s),
        "qaoa": lambda: w.run_optimization(subset=s, n_assets=max(p["n_assets"], 3)),
        "explainability": lambda: w.run_explainability(s, p["explain"]),
        "results": lambda: w.evaluate_all(publish=a.publish_docs),
        "verification": lambda: {"results": w.verify_results(s), "qiskit": _qiskit_summary(w.verify_with_qiskit(s))},
        "research": _research_stage,
    }


def _qiskit_summary(r: dict) -> dict:
    rows = r.get("rows", [])
    return {"models": len(rows), "max_abs_diff": max((x["max_abs_output_diff"] for x in rows), default=None)}


def _select() -> list[str]:
    every = STAGES + OPTIONAL_STAGES
    wanted = csv(a.stages) or (list(STAGES) + (list(OPTIONAL_STAGES) if a.research else []))
    unknown = [x for x in wanted + (csv(a.skip) or []) + ([a.start] if a.start else []) if x not in every]
    if unknown:
        raise ValueError(f"unknown stage(s) {unknown}; choose from: {', '.join(every)}")
    if a.start:
        wanted = [x for x in wanted if every.index(x) >= every.index(a.start)]
    return [x for x in every if x in wanted and x not in (csv(a.skip) or [])]


def _research_stage() -> dict:
    """The six research experiments, in a separate process (they start their own worker processes)."""
    import subprocess

    cmd = [sys.executable, str(Path(__file__).resolve().parent / "run_research_experiments.py"), "--all"]
    if a.profile == "quick":
        cmd.append("--quick")
    if a.project_root:                                   # keep the experiments in the same project root
        cmd += ["--project-root", str(a.project_root)]
    rc = subprocess.call(cmd)
    if rc != 0:
        raise RuntimeError(f"research experiments failed (exit code {rc}); see logs/scripts/run_*.log")
    return {"research_experiments": "completed", "quick": a.profile == "quick"}


def main():
    from backend.langchain_tools.tools import to_jsonable
    from backend.storage import paths
    from backend.storage.fileio import read_json, write_json

    selected = _select()
    state_file = paths.configuration / "pipeline_state.json"
    state = {} if a.restart else (read_json(state_file) or {})
    state.setdefault("stages", {})
    state.setdefault("runs", []).append({"started": time.strftime("%Y-%m-%dT%H:%M:%S"), "profile": a.profile,
                                         "subset": a.subset, "stages": selected, "retrain": a.retrain})
    fns = stage_functions(PROFILES[a.profile])
    failed = []
    t_run = time.time()
    for i, name in enumerate(selected, 1):
        n = (STAGES + OPTIONAL_STAGES).index(name) + 1
        tag = f"[{i}/{len(selected)}] stage {n:2d} {name}"
        prev = state["stages"].get(name, {})
        if (name not in ALWAYS_RUN and not a.retrain and prev.get("status") == "completed"
                and prev.get("profile") == a.profile and prev.get("subset") == a.subset):
            log.info("%s: already completed %s — skipping (--restart to run it again)", tag, prev.get("finished"))
            continue
        log.info("%s: starting", tag)
        t0 = time.time()
        state["stages"][name] = {"status": "running", "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                 "profile": a.profile, "subset": a.subset}
        write_json(state_file, state)
        try:
            result = fns[name]()
            summary = json.loads(json.dumps(to_jsonable(result), default=str))
            state["stages"][name].update(status="completed", seconds=round(time.time() - t0, 1),
                                         finished=time.strftime("%Y-%m-%dT%H:%M:%S"),
                                         summary=summary if len(json.dumps(summary)) < 20000 else "saved")
            log.info("%s: completed in %.0f s", tag, time.time() - t0)
        except KeyboardInterrupt:
            state["stages"][name].update(status="interrupted", seconds=round(time.time() - t0, 1))
            write_json(state_file, state)
            raise
        except Exception as exc:
            state["stages"][name].update(status="failed", error=f"{exc.__class__.__name__}: {exc}",
                                         seconds=round(time.time() - t0, 1))
            write_json(state_file, state)
            log.exception("%s: FAILED", tag)
            failed.append(name)
            if not a.keep_going:
                raise
        write_json(state_file, state)
    log.info("pipeline finished in %.0f s — stage status:", time.time() - t_run)
    for name in STAGES + OPTIONAL_STAGES:
        st = state["stages"].get(name)
        if st:
            log.info("  %2d %-15s %-11s %s", (STAGES + OPTIONAL_STAGES).index(name) + 1, name, st["status"],
                     f"{st.get('seconds', 0):.0f} s" if st.get("seconds") is not None else "")
    if failed:
        raise RuntimeError(f"stage(s) failed: {failed}")
    return {k: v["status"] for k, v in state["stages"].items()}


if a.list:
    for i, s_ in enumerate(STAGES + OPTIONAL_STAGES, 1):
        print(f"{i:2d} {s_}" + ("   (optional: --research)" if s_ in OPTIONAL_STAGES else ""))
    sys.exit(0)
sys.exit(run("run_pipeline", a, main))
