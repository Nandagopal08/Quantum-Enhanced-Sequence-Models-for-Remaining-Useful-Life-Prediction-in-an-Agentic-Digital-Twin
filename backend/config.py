"""Project-wide storage configuration — local, persistent storage on this machine.

All datasets, models, checkpoints, logs and results live under one project root, which defaults to the
repository folder itself (resolved with ``pathlib`` from this file, so nothing is machine-specific). Override it
with ``QADT_PROJECT_ROOT`` (absolute, or relative to the repository) or :func:`set_project_root`.

Layout under the project root (created automatically, see ``PROJECT_DIRS``)::

    datasets/raw/<dataset>/            original archives (never silently replaced)
    datasets/processed/<dataset>/      extracted files + cleaned data
    datasets/processed/features/       engineered features, splits
    datasets/metadata/                 dataset metadata, EDA and labelling reports
    models/<category>/<name>/          trained models (classical_ai, quantum_ai, agentic_ai)
    checkpoints/<category>/<run>/      training checkpoints (resume after an interruption)
    logs/training/, logs/scripts/      training logs (JSON lines) and script logs
    results/...                        comparison reports, metrics, twin / QAOA / explainability outputs, database
    reports/                           generated documents and verification reports
    configs/                           application settings and pipeline state

Earlier versions stored data in Google Drive (Colab) or in a ``.dev_storage`` folder; that is no longer
supported — ``scripts/migrate_storage.py`` moves an old ``.dev_storage`` into this layout.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

ENV_PROJECT_ROOT = "QADT_PROJECT_ROOT"
ENV_LOCAL_SCRATCH = "QADT_LOCAL_SCRATCH"
ENV_STORAGE_MODE = "QADT_STORAGE_MODE"
LEGACY_ENV_PROJECT_ROOT = "QADT_DRIVE_ROOT"        # accepted (with a warning) for older shell setups

STORAGE_MODES = ("local",)
_LEGACY_MODES = {"development": "local"}            # old name for the same thing
_REMOVED_MODES = ("colab", "desktop")

# Every directory below is created automatically under the project root.
PROJECT_DIRS: tuple[str, ...] = (
    "datasets/raw/cmapss",
    "datasets/raw/ims_bearings",
    "datasets/processed/cmapss",
    "datasets/processed/ims_bearings",
    "datasets/processed/features",
    "datasets/metadata",
    "models/classical_ai",
    "models/quantum_ai",
    "models/agentic_ai",
    "checkpoints",
    "logs/training",
    "logs/scripts",
    "results/comparison_reports",
    "results/evaluation_metrics",
    "results/digital_twin/simulation_results",
    "results/digital_twin/equipment_states",
    "results/optimization/qaoa_results",
    "results/optimization/maintenance_schedules",
    "results/explainability/shap",
    "results/explainability/counterfactuals",
    "results/visualizations",
    "reports",
    "configs",
)

log = logging.getLogger("qadt.config")


def _resolve(value: str) -> Path:
    p = Path(value).expanduser()
    return (p if p.is_absolute() else REPO_ROOT / p).resolve()


@dataclass(frozen=True)
class StorageConfig:
    project_root: Path
    local_scratch: Path
    storage_mode: str = "local"

    @classmethod
    def from_env(cls) -> "StorageConfig":
        mode = os.environ.get(ENV_STORAGE_MODE, "local").strip().lower() or "local"
        if mode in _REMOVED_MODES:
            raise ValueError(f"{ENV_STORAGE_MODE}={mode!r} is no longer supported: the project now runs locally only. "
                             f"Unset {ENV_STORAGE_MODE} (or set it to 'local').")
        mode = _LEGACY_MODES.get(mode, mode)
        if mode not in STORAGE_MODES:
            raise ValueError(f"{ENV_STORAGE_MODE}={mode!r}; expected 'local'")
        root = os.environ.get(ENV_PROJECT_ROOT)
        if not root and os.environ.get(LEGACY_ENV_PROJECT_ROOT):
            root = os.environ[LEGACY_ENV_PROJECT_ROOT]
            log.warning("%s is deprecated; use %s instead", LEGACY_ENV_PROJECT_ROOT, ENV_PROJECT_ROOT)
        project_root = _resolve(root) if root else REPO_ROOT
        scratch = os.environ.get(ENV_LOCAL_SCRATCH)
        return cls(project_root=project_root,
                   local_scratch=_resolve(scratch) if scratch else project_root / ".scratch",
                   storage_mode=mode)


_config: StorageConfig = StorageConfig.from_env()


def get_config() -> StorageConfig:
    return _config


def configure(project_root: str | os.PathLike | None = None, local_scratch: str | os.PathLike | None = None,
              storage_mode: str | None = None) -> StorageConfig:
    """Override storage locations for this process and return the new config."""
    global _config
    changes = {}
    if storage_mode is not None:
        storage_mode = _LEGACY_MODES.get(storage_mode, storage_mode)
        if storage_mode not in STORAGE_MODES:
            raise ValueError(f"storage_mode must be one of {STORAGE_MODES}")
        changes["storage_mode"] = storage_mode
    if project_root is not None:
        changes["project_root"] = Path(project_root)
        if local_scratch is None:
            changes["local_scratch"] = Path(project_root) / ".scratch"
    if local_scratch is not None:
        changes["local_scratch"] = Path(local_scratch)
    _config = replace(_config, **changes)
    return _config


def set_project_root(project_root: str | os.PathLike) -> StorageConfig:
    return configure(project_root=project_root)


def reset_config() -> StorageConfig:
    """Reload configuration from environment variables."""
    global _config
    _config = StorageConfig.from_env()
    return _config
