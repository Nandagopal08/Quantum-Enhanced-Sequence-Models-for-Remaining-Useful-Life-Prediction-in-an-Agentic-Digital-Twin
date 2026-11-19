"""Set up and check the local environment: Python packages, macOS fixes, hardware, and the storage folders.

    python3.12 -m venv .venv
    .venv/bin/python scripts/setup_environment.py                 # install requirements + check everything
    .venv/bin/python scripts/setup_environment.py --check-only    # report only, change nothing

Options: --skip-install (no pip), --check-only, --requirements FILE, --project-root PATH.
This script imports nothing from ``backend`` until the dependencies are installed.
"""

from __future__ import annotations

import argparse
import importlib
import json
import logging
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("qadt.setup")
CHECK = ["fastapi", "uvicorn", "pydantic", "sqlalchemy", "numpy", "pandas", "sklearn", "xgboost", "lightgbm",
         "catboost", "torch", "shap", "pennylane", "qiskit", "langchain_core", "langgraph", "py7zr", "pyarrow"]


def sh(cmd: list[str], check: bool = True) -> int:
    log.info("$ %s", " ".join(cmd))
    return subprocess.run(cmd, check=check).returncode


def install(requirements: Path) -> None:
    sh([sys.executable, "-m", "pip", "install", "-q", "-r", str(requirements)])
    if platform.system() == "Darwin":
        sh([sys.executable, str(ROOT / "scripts" / "fix_macos_openmp.py")], check=False)   # PyTorch/XGBoost OpenMP clash
        if not shutil.which("unrar"):
            log.info("unrar not found; the IMS archive's .rar parts are extracted with bsdtar (built into macOS)")


def check_stack() -> dict:
    report = {}
    for mod in CHECK:
        try:
            m = importlib.import_module(mod)
            report[mod] = getattr(m, "__version__", "installed")
        except Exception as exc:          # noqa: BLE001 - report every failure
            report[mod] = f"MISSING ({exc.__class__.__name__})"
    for name, value in report.items():
        (log.info if not str(value).startswith("MISSING") else log.error)("  %-15s %s", name, value)
    node = shutil.which("node")
    log.info("  %-15s %s", "node", subprocess.run([node, "--version"], capture_output=True, text=True).stdout.strip()
             if node else "not found (needed for the React dashboard: brew install node)")
    dist = ROOT / "frontend" / "dist" / "index.html"
    log.info("  %-15s %s", "dashboard", "built" if dist.exists() else "not built: cd frontend && npm install && npm run build")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-root", default=None, help="storage root (default: the repository folder)")
    ap.add_argument("--requirements", default=str(ROOT / "requirements.txt"))
    ap.add_argument("--skip-install", action="store_true")
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s", force=True)
    if a.project_root:
        os.environ["QADT_PROJECT_ROOT"] = str(Path(a.project_root).expanduser().resolve())
    log.info("Python %s on %s (%s)", platform.python_version(), platform.platform(), platform.machine())
    if sys.version_info[:2] not in ((3, 11), (3, 12)):
        log.warning("tested with Python 3.11–3.12; you are running %s", platform.python_version())
    if not (a.skip_install or a.check_only):
        install(Path(a.requirements))
    report = check_stack()
    missing = [k for k, v in report.items() if str(v).startswith("MISSING")]
    if missing:
        log.error("missing packages: %s (run without --check-only to install requirements.txt)", ", ".join(missing))
        return 1

    sys.path.insert(0, str(ROOT))
    from backend import config
    from backend.device import hardware_report
    from backend.storage import StorageUnavailableError

    config.reset_config()
    hw = hardware_report()
    log.info("hardware: %s · %s CPUs · %s GB memory · PyTorch %s · MPS %s", hw["cpu"], hw["cpus"], hw["memory_gb"],
             hw["torch"], "available" if hw["mps_available"] else "not available")
    log.info("devices: classical PyTorch models → %s · quantum circuit simulation → %s (QADT_DEVICE to override)",
             hw["classical_device"], hw["quantum_device"])
    if a.check_only:
        log.info("storage root would be %s", config.get_config().project_root)
        return 0
    from backend.workflows import setup_storage_step

    try:
        info = setup_storage_step()
    except StorageUnavailableError as exc:
        log.error("%s", exc)
        return 2
    free = shutil.disk_usage(info["root"]).free / 2**30
    log.info("local storage ready at %s (%.0f GB free; the datasets need about 8 GB)", info["root"], free)
    legacy = ROOT / ".dev_storage"
    if legacy.is_dir() and any(legacy.iterdir()):
        log.warning("found an old .dev_storage folder: move it into the new layout with "
                    "python scripts/migrate_storage.py --apply")
    log.info("next: python scripts/download_datasets.py, then python scripts/run_pipeline.py --profile standard")
    print(json.dumps({"hardware": hw, "storage_root": info["root"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
