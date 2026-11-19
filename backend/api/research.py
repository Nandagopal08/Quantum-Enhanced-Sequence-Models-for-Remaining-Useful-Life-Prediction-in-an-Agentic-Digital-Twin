"""Read-only API over the research experiments' saved results (results/<experiment>/LATEST/summary.json).

Nothing is computed or started here: the page shows exactly what the experiment scripts saved, plus the status of
each experiment (complete / incomplete / running / not run) so partial work is never presented as a final result.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from ..storage import paths, require_storage

router = APIRouter(prefix="/api/research", tags=["research experiments"])

EXPERIMENTS = [  # (result folder, title, script)
    ("parameter_sensitivity", "Parameter sensitivity", "run_parameter_sensitivity"),
    ("ablation_study", "Ablation: standard LSTM vs Quantum LSTM", "run_ablation_study"),
    ("statistical_analysis", "Ten-model statistical comparison", "run_statistical_analysis"),
    ("missing_data_comparison", "Missing-data imputation comparison", "run_missing_data_comparison"),
    ("latin_america_dataset_comparison", "Latin-American sequential datasets", "run_latin_america_comparison"),
    ("complexity_analysis", "Computational complexity", "run_complexity_analysis"),
]
_NAMES = {e[0] for e in EXPERIMENTS}
_FIG = re.compile(r"^[A-Za-z0-9_\-]+\.png$")
LATAM_LIMITATIONS = [
    "All three verified datasets are Brazilian (Petrobras 3W, ONS hourly load, ONS hourly reservoirs; CC BY 4.0). "
    "Openly licensed, anonymously downloadable hourly series could not be verified for Chile, Argentina, Mexico, "
    "Colombia or Uruguay.",
    "None of the datasets has remaining-useful-life labels: the tasks are load forecasting, reservoir-level "
    "forecasting and oil-well event classification — not RUL. No RUL labels were fabricated.",
    "3W uses the 5 variables recorded in at least 70 % of real instances (269 instances); event classes 1, 6 and 8 "
    "have no test instance.",
    "Test windows of one series are autocorrelated, so differences are reported per seed, without window-level "
    "p-values.",
]


def _running(script: str) -> bool:
    try:
        import psutil
    except ImportError:  # pragma: no cover
        return False
    for p in psutil.process_iter(["cmdline"]):
        try:
            if any(f"scripts/{script}.py" in c for c in (p.info["cmdline"] or [])):
                return True
        except Exception:  # pragma: no cover
            continue
    return False


def _latest(name: str) -> Path | None:
    base = paths.root / "results" / name
    ptr = base / "LATEST"
    if ptr.exists() and (base / ptr.read_text().strip() / "summary.json").exists():
        return base / ptr.read_text().strip()
    runs = sorted(p for p in base.glob("2*") if (p / "summary.json").exists()) if base.exists() else []
    return runs[-1] if runs else None


def _sensitivity_progress() -> dict | None:
    try:
        from ..research.common import run_path
        from ..research.sensitivity import design

        cfg = json.loads((Path(__file__).resolve().parents[2] / "experiments" / "parameter_sensitivity" /
                          "config.json").read_text())
        uniq = {json.dumps(c["spec"], sort_keys=True): c["spec"] for c in design(cfg)}
        return {"done": sum(1 for s in uniq.values() if run_path(s).exists()), "total": len(uniq)}
    except Exception:  # informational only
        return None


def _trim(name: str, s: dict) -> dict:
    """The parts of a summary the page shows (all values exactly as saved)."""
    keep = {
        "parameter_sensitivity": ("rows", "importance", "best"),
        "ablation_study": ("rows", "comparisons", "sweeps", "accuracy", "accuracy_horizon"),
        "statistical_analysis": ("table", "friedman", "pairs", "registry", "accuracy", "accuracy_horizon"),
        "missing_data_comparison": ("rows", "best", "complete_data_rul"),
        "latin_america_dataset_comparison": ("datasets", "statistics", "performance", "quantum_vs_classical"),
        "complexity_analysis": ("rows", "fits"),
    }[name]
    out = {k: s.get(k) for k in keep}
    if name == "missing_data_comparison" and out.get("rows"):
        out["rows"] = [{k: v for k, v in r.items() if k in ("mechanism", "rate", "method", "rmse", "mae", "bias",
                                                           "rul_rmse_q_lstm", "rul_degradation_q_lstm")}
                       for r in out["rows"]]
    if name == "statistical_analysis" and out.get("pairs"):
        out["pairs"] = [{k: c.get(k) for k in ("a", "b", "rmse_diff", "bootstrap_ci95", "seed_t_ci95", "wilcoxon_p",
                                               "wilcoxon_p_holm", "rank_biserial", "significant", "holm_significant",
                                               "practically_significant", "verdict")} for c in out["pairs"]]
    return out


@router.get("/experiments")
def experiments():
    require_storage()
    out = []
    for name, title, script in EXPERIMENTS:
        d = _latest(name)
        running = _running(script)
        rec = {"name": name, "title": title, "script": f"scripts/{script}.py", "running": running,
               "experiment_id": None, "figures": [], "interpretation": [], "data": None, "progress": None}
        if name == "parameter_sensitivity":
            rec["progress"] = _sensitivity_progress()
        if d is not None:
            s = json.loads((d / "summary.json").read_text())
            complete = (d.parent / "LATEST").exists() and (d.parent / "LATEST").read_text().strip() == d.name
            rec.update(experiment_id=d.name, figures=[Path(f).name for f in s.get("figures", [])],
                       interpretation=s.get("interpretation", []), data=_trim(name, s), complete=complete)
            if rec["progress"] is None and s.get("n_runs"):
                rec["progress"] = {"done": s.get("n_completed", s["n_runs"]), "total": s["n_runs"]}
        rec["status"] = ("running" if running else "complete" if d is not None and rec.get("complete")
                         else "incomplete" if d is not None else "not run")
        if name == "latin_america_dataset_comparison":
            rec["limitations"] = LATAM_LIMITATIONS
        out.append(rec)
    return {"experiments": out, "report": "reports/ADDITIONAL_RESEARCH_EXPERIMENTS_REPORT.md"}


@router.get("/figures/{experiment}/{name}")
def figure(experiment: str, name: str):
    require_storage()
    if experiment not in _NAMES or not _FIG.match(name):
        raise HTTPException(404, "unknown figure")
    d = _latest(experiment)
    if d is None:
        raise HTTPException(404, "experiment has no results")
    f = (d / "figures" / name).resolve()
    if not f.is_relative_to((d / "figures").resolve()) or not f.exists():
        raise HTTPException(404, "unknown figure")
    return FileResponse(f, media_type="image/png")
