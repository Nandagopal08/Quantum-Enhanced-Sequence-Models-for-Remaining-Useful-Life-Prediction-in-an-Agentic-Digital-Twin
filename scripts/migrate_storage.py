"""Move an old storage folder (``.dev_storage`` or a downloaded Google Drive project folder) into the local layout.

    python scripts/migrate_storage.py                    # dry run: show what would move
    python scripts/migrate_storage.py --apply            # move it
    python scripts/migrate_storage.py --source ~/Downloads/Quantum_Agentic_Digital_Twin --apply

Old layout → new layout (under the project root, default: the repository folder)::

    datasets/raw, datasets/processed        → unchanged
    datasets/features                       → datasets/processed/features
    datasets/dataset_reports                → datasets/metadata
    models/<category>/<run>/checkpoints     → checkpoints/<category>/<run>
    models/...                              → models/...
    experiments/training_logs               → logs/training
    experiments/evaluation_metrics          → results/evaluation_metrics
    experiments/comparison_reports          → results/comparison_reports
    experiments/qadt.db                     → results/qadt.db
    digital_twin/, optimization/, explainability/, visualizations/  → results/<same>
    reports/logs                            → logs/scripts
    reports/                                → reports/
    configuration/                          → configs/

Files are moved with ``os.rename`` (same disk: instant, no copy), never overwritten: if the target already exists
the file is skipped and listed. Every move is recorded in ``reports/storage_migration_<time>.json`` (enough to
undo it). Refuses to run while a backend server is running, unless ``--ignore-running``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MAP = [  # (old relative path, new relative path) — order matters: specific before general
    ("datasets/features", "datasets/processed/features"),
    ("datasets/dataset_reports", "datasets/metadata"),
    ("datasets/raw", "datasets/raw"),
    ("datasets/processed", "datasets/processed"),
    ("experiments/training_logs", "logs/training"),
    ("experiments/evaluation_metrics", "results/evaluation_metrics"),
    ("experiments/comparison_reports", "results/comparison_reports"),
    ("experiments/qadt.db", "results/qadt.db"),
    ("experiments/qadt.db-journal", "results/qadt.db-journal"),
    ("digital_twin", "results/digital_twin"),
    ("optimization", "results/optimization"),
    ("explainability", "results/explainability"),
    ("visualizations", "results/visualizations"),
    ("reports/logs", "logs/scripts"),
    ("reports", "reports"),
    ("configuration", "configs"),
]


def _move_tree(src: Path, dst: Path, moves: list, skipped: list, apply: bool) -> None:
    """Move src to dst; if dst is an existing directory, merge file by file (never overwrite)."""
    if not src.exists() and not src.is_symlink():
        return
    if not dst.exists():
        moves.append((str(src), str(dst)))
        if apply:
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.rename(src, dst)
        return
    if src.is_dir() and dst.is_dir():
        for child in sorted(src.iterdir()):
            _move_tree(child, dst / child.name, moves, skipped, apply)
        if apply:
            try:
                src.rmdir()              # only if now empty
            except OSError:
                pass
        return
    skipped.append({"source": str(src), "target": str(dst), "reason": "target exists"})


def _running_servers() -> list[str]:
    try:
        out = subprocess.run(["pgrep", "-fl", "uvicorn backend.main:app"], capture_output=True, text=True).stdout
    except FileNotFoundError:
        return []
    return [l for l in out.splitlines() if l.strip()]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default=str(ROOT / ".dev_storage"), help="old storage folder")
    ap.add_argument("--target", default=None, help="project root (default: $QADT_PROJECT_ROOT or the repository)")
    ap.add_argument("--apply", action="store_true", help="actually move (default: dry run)")
    ap.add_argument("--ignore-running", action="store_true", help="do not refuse while a backend server runs")
    a = ap.parse_args()
    if a.target:
        os.environ["QADT_PROJECT_ROOT"] = str(Path(a.target).expanduser().resolve())
    os.environ.pop("QADT_DRIVE_ROOT", None)
    os.environ.pop("QADT_STORAGE_MODE", None)
    from backend import config

    config.reset_config()
    target = config.get_config().project_root
    src = Path(a.source).expanduser().resolve()
    if not src.is_dir():
        print(f"nothing to migrate: {src} does not exist")
        return 0
    if src == target:
        print("source and target are the same folder; nothing to do")
        return 0
    running = _running_servers()
    if running and a.apply and not a.ignore_running:
        print("A backend server is running and may be using the old storage; stop it first (Ctrl+C in its terminal):")
        print("\n".join(f"  {r}" for r in running))
        return 2

    moves: list = []
    skipped: list = []
    # checkpoints first: models/<cat>/<run>/checkpoints → checkpoints/<cat>/<run>
    models = src / "models"
    if models.is_dir():
        for ck in sorted(models.glob("*/*/checkpoints")):
            cat, run = ck.parent.parent.name, ck.parent.name
            _move_tree(ck, target / "checkpoints" / cat / run, moves, skipped, a.apply)
        _move_tree(models, target / "models", moves, skipped, a.apply)
    for old, new in MAP:
        _move_tree(src / old, target / new, moves, skipped, a.apply)
    # anything left over (not in the map) is reported, not moved
    leftovers = sorted(str(p.relative_to(src)) for p in src.rglob("*")
                       if p.is_file() and p.name != ".DS_Store") if a.apply else []

    print(f"{'Moved' if a.apply else 'Would move'} {len(moves)} item(s) from {src} → {target}")
    for s_, d_ in moves[:40]:
        print(f"  {Path(s_).relative_to(src)}  →  {Path(d_).relative_to(target)}")
    if len(moves) > 40:
        print(f"  … and {len(moves) - 40} more")
    if skipped:
        print(f"Skipped {len(skipped)} item(s) because the target already exists (nothing was overwritten):")
        for s_ in skipped[:20]:
            print(f"  {s_['source']}")
    if not a.apply:
        print("\nDry run only. Re-run with --apply to move the files.")
        return 0

    from backend.storage.datasets import update_metadata, load_metadata
    from backend.storage.local import ensure_project_structure

    ensure_project_structure()
    for name in load_metadata():                       # rewrite stored paths as project-relative
        update_metadata(name)
    manifest = target / "reports" / f"storage_migration_{time.strftime('%Y%m%d_%H%M%S')}.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps({"source": str(src), "target": str(target), "moved": moves, "skipped": skipped,
                                    "left_in_source": leftovers, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=1))
    print(f"\nManifest: {manifest}")
    if leftovers:
        print(f"{len(leftovers)} file(s) were not part of the known layout and stay in {src}")
    else:
        try:
            for d in sorted((p for p in src.rglob("*") if p.is_dir()), key=lambda p: -len(p.parts)):
                d.rmdir()
            src.rmdir()
            print(f"{src} is now empty and was removed")
        except OSError:
            print(f"{src} still contains empty folders or system files (e.g. .DS_Store); safe to delete by hand")
    return 0


if __name__ == "__main__":
    sys.exit(main())
