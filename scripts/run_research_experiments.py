"""Run the six research experiments (any subset) and build the consolidated report.

    python scripts/run_research_experiments.py --all                 # all six, then the report
    python scripts/run_research_experiments.py --only ablation,statistical
    python scripts/run_research_experiments.py --report              # only rebuild reports/ADDITIONAL_RESEARCH_EXPERIMENTS_REPORT.md
    python scripts/run_research_experiments.py --all --quick         # code-path check with tiny settings (results/_quick/)
    python scripts/run_research_experiments.py --list

Experiments run one after another (each uses parallel single-thread workers internally; the complexity analysis runs
last and alone so that its timings are not disturbed). Every experiment is resumable: finished training runs are
cached in results/research_runs/ and reused. Nothing here is started by the FastAPI backend.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORDER = {   # short name → script (dependency-free order; complexity last)
    "statistical": "run_statistical_analysis.py",
    "ablation": "run_ablation_study.py",
    "sensitivity": "run_parameter_sensitivity.py",
    "missing": "run_missing_data_comparison.py",
    "latam": "run_latin_america_comparison.py",
    "complexity": "run_complexity_analysis.py",
}


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true", help="run all six experiments")
    ap.add_argument("--only", default=None, help=f"comma-separated subset of: {', '.join(ORDER)}")
    ap.add_argument("--report", action="store_true", help="(re)build the consolidated report only")
    ap.add_argument("--quick", action="store_true", help="tiny settings, written to results/_quick/")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--keep-going", action="store_true", help="continue with the next experiment after a failure")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--project-root", default=None)
    a = ap.parse_args()
    if a.list:
        for k, v in ORDER.items():
            print(f"  {k:12s} scripts/{v}")
        return 0
    chosen = list(ORDER) if a.all else [x.strip() for x in (a.only or "").split(",") if x.strip()]
    bad = [x for x in chosen if x not in ORDER]
    if bad:
        ap.error(f"unknown experiment(s) {bad}; choose from {list(ORDER)}")
    if not chosen and not a.report:
        ap.error("nothing to do: use --all, --only … or --report")
    common = (["--quick"] if a.quick else []) + (["--workers", str(a.workers)] if a.workers else []) + \
             (["--project-root", a.project_root] if a.project_root else [])
    failed = []
    for name in chosen:
        t0 = time.time()
        print(f"\n=== {name}: scripts/{ORDER[name]} {' '.join(common)}", flush=True)
        extra = ["--force"] if (name == "complexity" and a.quick) else []
        rc = subprocess.call([sys.executable, str(ROOT / "scripts" / ORDER[name]), *common, *extra], cwd=ROOT)
        print(f"=== {name}: exit code {rc} after {time.time() - t0:.0f} s", flush=True)
        if rc != 0:
            failed.append(name)
            if not a.keep_going:
                break
    if (a.report or a.all) and not a.quick:
        sys.path.insert(0, str(ROOT))
        import os

        if a.project_root:
            os.environ["QADT_PROJECT_ROOT"] = a.project_root
        from backend.research.report import build

        print(f"report written: {build()}")
    if failed:
        print(f"failed: {failed}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
