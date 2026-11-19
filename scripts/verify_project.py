"""Verify the whole local project and print a PASS / FAIL / SKIP table (saved to reports/project_verification_*.json).

    python scripts/verify_project.py                 # core checks (≈ 2–5 min)
    python scripts/verify_project.py --tests         # + backend (pytest) and frontend (vitest) test suites
    python scripts/verify_project.py --frontend      # + production build of the React dashboard
    python scripts/verify_project.py --all           # everything above + full result recomputation (≈ 10–15 min)

Checks: Python compilation; dependency consistency (pip check); key imports and hardware/device selection; storage
folders writable; no notebooks; datasets present and valid (no download); every saved model loads; checkpoint and
storage persistence (validate_storage.py); quantum circuit execution and Qiskit = PennyLane; LangGraph agents
(missing-data agent + maintenance workflow); digital twin, counterfactuals, QAOA; FastAPI startup and key endpoints;
dashboard build present; and (with --all) the independent recomputation of the published results.
A check is SKIPPED only when its prerequisite is genuinely missing (e.g. models not trained yet) — the reason is shown.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import traceback

from _cli import ROOT, log, parser, run

ap = parser(__doc__)
ap.add_argument("--tests", action="store_true", help="also run the backend and frontend test suites")
ap.add_argument("--frontend", action="store_true", help="also build the React dashboard")
ap.add_argument("--all", action="store_true", help="tests + frontend build + full result recomputation")
ap.add_argument("--subset", default="FD001")
a = ap.parse_args()


class Skip(Exception):
    pass


def main():
    results: list[dict] = []

    def check(name, fn):
        t0 = time.time()
        try:
            detail = fn()
            results.append({"check": name, "status": "PASS", "detail": detail, "seconds": round(time.time() - t0, 1)})
        except Skip as exc:
            results.append({"check": name, "status": "SKIP", "detail": str(exc), "seconds": round(time.time() - t0, 1)})
        except Exception as exc:  # every failure is recorded, the next check still runs
            results.append({"check": name, "status": "FAIL", "detail": f"{exc.__class__.__name__}: {exc}"[:400],
                            "trace": traceback.format_exc(limit=3), "seconds": round(time.time() - t0, 1)})
        r = results[-1]
        (log.info if r["status"] != "FAIL" else log.error)("%-4s  %-44s %s", r["status"], name, str(r["detail"])[:110])

    def last(text: str, default: str) -> str:
        lines = [l for l in text.strip().splitlines() if l.strip()]
        return lines[-1] if lines else default

    def sub(cmd, cwd=ROOT, timeout=3600):
        out = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
        if out.returncode != 0:
            raise RuntimeError((out.stdout + out.stderr)[-600:])
        return out.stdout + out.stderr

    s = a.subset
    check("Python compilation", lambda: (sub([sys.executable, "-m", "compileall", "-q", "backend", "scripts"]),
                                         "backend/ and scripts/ compile")[1])
    check("dependencies (pip check)", lambda: last(sub([sys.executable, "-m", "pip", "check"]), "ok"))

    def env():
        from backend.workflows import check_environment

        e = check_environment()
        hw = e["hardware"]
        return (f"{len(e['versions'])} key packages · {hw['cpu']} · classical PyTorch on {hw['classical_device']}, "
                f"quantum on {hw['quantum_device']} · no notebooks")
    check("environment, hardware, no notebooks", env)

    def storage():
        from backend.config import PROJECT_DIRS
        from backend.storage import paths, require_storage

        require_storage()
        missing = [d for d in PROJECT_DIRS if not (paths.root / d).is_dir()]
        if missing:
            raise RuntimeError(f"missing folders: {missing}")
        return f"{paths.root} · {len(PROJECT_DIRS)} folders"
    check("local storage folders", storage)

    def datasets():
        from backend.storage import DATASETS, verify_dataset

        rep = {n: verify_dataset(n) for n in DATASETS}
        bad = [n for n, r in rep.items() if not r["ready"]]
        if len(bad) == len(rep):
            raise Skip("no dataset downloaded yet: python scripts/download_datasets.py")
        if bad:
            raise RuntimeError(f"not ready: {bad}: {[rep[n]['problems'] for n in bad]}")
        return ", ".join(f"{n} ({r['file_count']} files)" for n, r in rep.items())
    check("datasets valid (no download)", datasets)

    def models():
        from backend.storage import list_models, load_model

        infos = list_models()
        if not infos:
            raise Skip("no trained models yet: python scripts/run_pipeline.py")
        failed = []
        for info in infos:
            try:
                load_model(info["category"], info["name"])
            except Exception as exc:
                failed.append(f"{info['name']}: {exc.__class__.__name__}")
        if failed:
            raise RuntimeError(f"{len(failed)} model(s) failed to load: {failed[:5]}")
        return f"{len(infos)} saved models load"
    check("saved models load", models)

    check("storage persistence (validate_storage.py)",
          lambda: (sub([sys.executable, "scripts/validate_storage.py", "--phase", "all", "--skip-datasets",
                        "--log-level", "WARNING"]), "write → reload in a new process → verify: all checks passed")[1])

    def quantum():
        from backend.quantum_models.qiskit_backend import verify_circuit_equivalence

        r = verify_circuit_equivalence(4, 2, n_cases=6)
        worst = max(r[k]["max_abs"] for k in ("forward", "grad_inputs", "grad_weights", "parameter_mapping"))
        if worst > 1e-9:
            raise RuntimeError(f"Qiskit and PennyLane differ by {worst:.1e}")
        return f"circuits run; Qiskit = PennyLane (forward + gradients) within {worst:.1e}"
    check("quantum circuits, Qiskit = PennyLane", quantum)

    def qseq_models():
        from backend.quantum_models.qiskit_backend import compare_backends
        from backend.quantum_models.qseq import QUANTUM_SEQ_MODELS
        from backend.quantum_models.seq_experiments import load_seq_model

        import numpy as np

        done = []
        for m in QUANTUM_SEQ_MODELS:
            try:
                b = load_seq_model("rul", m, s)
            except FileNotFoundError:
                continue
            x = np.random.default_rng(0).normal(size=(2, b["window"], len(b["sensors"])))
            d = compare_backends(b["model"], x)["max_abs_diff"]
            if d > 1e-9:
                raise RuntimeError(f"{m}: Qiskit and PennyLane differ by {d:.1e}")
            done.append(m)
        if not done:
            raise Skip("quantum sequence models not trained: python scripts/run_quantum_seq.py FD001 --seeds 42")
        return f"{', '.join(done)} run on Qiskit and PennyLane identically"
    check("saved quantum models on Qiskit", qseq_models)

    def agent():
        from backend.workflows import run_missing_data_agents

        try:
            from backend.quantum_models.seq_experiments import load_seq_model

            load_seq_model("rul", "q_lstm", s)
        except FileNotFoundError:
            raise Skip("needs the quantum sequence models (run_quantum_seq.py)") from None
        r = run_missing_data_agents(f"{s}-test-unit34", 0.4, "mcar", seed=1, imputer="mean", use_llm=False)
        if r["status"] != "completed" or "mean" not in (r["summary"] or {}).get("rejected", []):
            raise RuntimeError(f"unexpected agent outcome: {r['status']} {r.get('summary')}")
        return f"rejected 'mean', used {r['summary']['imputer']}, RUL {r['summary']['rul_pred']:.1f}"
    check("LangGraph missing-data agent", agent)

    def rul_ready():
        from backend.services import fleet

        if not fleet.trained_rul_models(s):
            raise Skip("classical RUL models not trained: python scripts/run_classical_experiments.py")

    def maintenance():
        rul_ready()
        from backend.workflows import run_maintenance_agents

        r = run_maintenance_agents(subset=s, n_assets=2, decision="approve", reviewer="verify", use_llm=False)
        if r["status"] not in ("completed", "approved"):
            raise RuntimeError(f"run status {r['status']}")
        return f"7-agent workflow {r['status']} on {len(r['assets'])} engines"
    check("LangGraph maintenance workflow", maintenance)

    def domain():
        rul_ready()
        from backend import workflows as w

        twin = w.run_digital_twin(subset=s, n_assets=1)
        cf = w.run_counterfactual(subset=s, n_assets=1)
        q = w.run_optimization(subset=s, n_assets=3)
        best = {r["solver"]: r.get("gap_percent") for r in q["results"]}
        return f"twin {len(twin)} engine · counterfactual best {list(cf.values())[0]['best']} · QAOA gap {best.get('qaoa')}%"
    check("digital twin, counterfactuals, QAOA", domain)

    def api():
        from fastapi.testclient import TestClient

        from backend.main import app

        with TestClient(app) as c:
            codes = {p: c.get(p).status_code for p in ("/api/health", "/api/overview", "/api/storage", "/api/datasets",
                                                        "/api/models", "/api/qseq/models", "/api/agents/specs")}
            if c.get("/api/health").json()["storage"]["mode"] != "local":
                raise RuntimeError("storage mode is not local")
        bad = {p: v for p, v in codes.items() if v != 200}
        if bad:
            raise RuntimeError(f"endpoints failed: {bad}")
        return f"FastAPI starts; {len(codes)} endpoints return 200"
    check("FastAPI startup and endpoints", api)

    def dashboard():
        if a.frontend or a.all:
            sub(["npm", "run", "build"], cwd=ROOT / "frontend", timeout=600)
        if not (ROOT / "frontend" / "dist" / "index.html").exists():
            raise Skip("dashboard not built: cd frontend && npm install && npm run build")
        return "frontend/dist built" + (" (rebuilt now)" if a.frontend or a.all else "")
    check("React dashboard build", dashboard)

    if a.tests or a.all:
        check("backend tests (pytest)", lambda: last(sub([sys.executable, "-m", "pytest", "backend/tests", "-q",
                                                          "-p", "no:cacheprovider"]), "passed"))
        check("frontend tests (vitest)", lambda: [l for l in sub(["npx", "vitest", "run"], cwd=ROOT / "frontend")
                                                  .splitlines() if "Tests" in l][-1].strip())

    def recompute():
        from backend.quantum_models.seq_experiments import load_report

        if load_report(s) is None:
            raise Skip("no quantum sequence benchmark report yet")
        if not a.all:
            raise Skip("use --all for the full recomputation (≈ 5–10 min)")
        sub([sys.executable, "scripts/verify_results.py", "--subset", s, "--log-level", "WARNING"])
        from backend.storage import paths
        from backend.storage.fileio import read_json

        v = read_json(paths.root / "reports" / f"results_verification_{s}.json") or {}
        if not v.get("passed"):
            raise RuntimeError("verification report does not say passed")
        return f"{sum(c['ok'] for c in v['checks'])}/{len(v['checks'])} checks (run {v.get('run_tag')})"
    check("published results recompute (verify_results.py)", recompute)

    from backend.storage import paths
    from backend.storage.fileio import write_json

    counts = {k: sum(r["status"] == k for r in results) for k in ("PASS", "FAIL", "SKIP")}
    out = paths.root / "reports" / f"project_verification_{time.strftime('%Y%m%d_%H%M%S')}.json"
    write_json(out, {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "counts": counts, "results": results})
    print("\n" + "\n".join(f"  {r['status']:4s}  {r['check']}" for r in results))
    log.info("%d passed · %d failed · %d skipped — %s", counts["PASS"], counts["FAIL"], counts["SKIP"], out)
    if counts["FAIL"]:
        raise RuntimeError(f"{counts['FAIL']} check(s) failed")
    return counts


sys.exit(run("verify_project", a, main))
