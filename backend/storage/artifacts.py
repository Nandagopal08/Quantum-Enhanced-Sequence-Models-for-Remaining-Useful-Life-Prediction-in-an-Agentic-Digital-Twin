"""Saving and loading everything the project produces, always into local project storage.

Backend modules should use these helpers instead of writing files themselves,
so locations and atomic-write behaviour stay consistent.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
from pathlib import Path
from typing import Any, Mapping

from .checkpoints import deserialize, resolve_format, serialize
from .local import storage_guard, local_scratch_dir, require_storage
from .fileio import atomic_write, copy_file, read_json, utc_now, write_json, write_text
from .paths import MODEL_CATEGORIES, paths

# ---------------------------------------------------------------- models


def model_dir(category: str, name: str) -> Path:
    return paths.models(category) / name


HISTORY_KEEP = 5                         # previous versions kept per report / model
HISTORY_AREAS = {"comparison_reports"}   # result areas whose files are versioned on overwrite


_STAMP_SEQ = [0]


def _stamp() -> str:
    """Sortable, unique version stamp: microsecond wall-clock time plus a per-process counter."""
    from datetime import datetime

    _STAMP_SEQ[0] += 1
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f") + f"_{_STAMP_SEQ[0]:06d}"


def _prune(folder: Path, keep: int = HISTORY_KEEP) -> None:
    entries = sorted(folder.iterdir(), key=lambda p: p.name)
    for old in entries[:-keep] if len(entries) > keep else []:
        shutil.rmtree(old) if old.is_dir() else old.unlink(missing_ok=True)


def archive_existing_file(path: Path) -> Path | None:
    """Move ``path`` to ``<dir>/_history/<stem>/<timestamp><suffix>`` before it is overwritten."""
    if not path.is_file():
        return None
    target = path.parent / "_history" / path.stem / f"{_stamp()}{path.suffix}"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, target)
    _prune(target.parent)
    return target


def archive_existing_model(category: str, name: str) -> Path | None:
    """Copy a saved model folder to ``models/<category>/_history/<name>/<timestamp>/`` before overwriting it."""
    src = model_dir(category, name)
    if not (src / "model_info.json").is_file():
        return None
    target = paths.models(category) / "_history" / name / _stamp()
    shutil.copytree(src, target)
    _prune(target.parent)
    return target


def save_model(model: Any, category: str, name: str, config: Mapping | None = None,
               metrics: Mapping | None = None, serializer: str = "auto", keep_history: bool = True) -> Path:
    """Save a trained model (classical, quantum or agentic) plus its config and metrics. The previous version, if
    any, is kept under ``models/<category>/_history/<name>/`` (last 5)."""
    require_storage()
    if keep_history:
        with storage_guard(f"Archiving previous model {category}/{name}"):
            archive_existing_model(category, name)
    fmt = resolve_format(serializer)
    filename = "model.pt" if fmt == "torch" else "model.pkl"
    local = local_scratch_dir("models", category, name) / filename
    serialize(model, local, fmt)
    target = copy_file(local, model_dir(category, name) / filename)
    local.unlink(missing_ok=True)
    write_json(model_dir(category, name) / "model_info.json", {
        "name": name, "category": category, "file": filename, "format": fmt,
        "saved_at": utc_now(), "config": dict(config or {}), "metrics": dict(metrics or {}),
    })
    return target


def load_model(category: str, name: str, map_location: Any = None) -> Any:
    """Load a model from local storage."""
    require_storage()
    info = read_json(model_dir(category, name) / "model_info.json")
    if info is None:
        raise FileNotFoundError(f"No saved model {category}/{name} in {paths.models(category)}")
    with storage_guard(f"Loading model {category}/{name}"):
        return deserialize(model_dir(category, name) / info["file"], info["format"], map_location)


def list_models(category: str | None = None) -> list[dict]:
    require_storage()
    found = []
    with storage_guard("Listing models"):
        for cat in [category] if category else MODEL_CATEGORIES:
            base = paths.models(cat)
            if base.is_dir():
                for info_file in sorted(base.glob("*/model_info.json")):
                    found.append(read_json(info_file))
    return found


# ---------------------------------------------------------------- configuration


def save_config(name: str, config: Mapping) -> Path:
    require_storage()
    return write_json(paths.configuration / f"{name}.json", dict(config))


def load_config(name: str, default: Any = None) -> Any:
    require_storage()
    return read_json(paths.configuration / f"{name}.json", default=default)


# ---------------------------------------------------------------- tabular data


def save_dataframe(df, path: Path, fmt: str = "auto") -> Path:
    """Write a pandas DataFrame as Parquet (when pyarrow is installed) or CSV."""
    require_storage()
    path = Path(path)
    if fmt == "auto":
        fmt = "parquet" if importlib.util.find_spec("pyarrow") else "csv"
    path = path.with_suffix(".parquet" if fmt == "parquet" else ".csv")
    if fmt == "parquet":
        return atomic_write(path, lambda tmp: df.to_parquet(tmp, index=False))
    return atomic_write(path, lambda tmp: df.to_csv(tmp, index=False))


def load_dataframe(path: Path):
    import pandas as pd

    require_storage()
    path = Path(path)
    with storage_guard(f"Reading {path}"):
        if not path.exists():
            for suffix in (".parquet", ".csv"):
                if path.with_suffix(suffix).exists():
                    path = path.with_suffix(suffix)
                    break
        return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def save_cleaned(dataset: str, name: str, df) -> Path:
    return save_dataframe(df, paths.cleaned(dataset) / name)


def save_features(dataset: str, name: str, df) -> Path:
    return save_dataframe(df, paths.features(dataset) / name)


def save_splits(dataset: str, splits: Mapping[str, Any], tag: str = "default") -> dict[str, Path]:
    """Save e.g. ``{"train": df, "test": df}`` under ``datasets/features/<dataset>/splits/<tag>/``."""
    out = {name: save_dataframe(df, paths.splits(dataset) / tag / name) for name, df in splits.items()}
    write_json(paths.splits(dataset) / tag / "splits.json", {
        "dataset": dataset, "tag": tag, "saved_at": utc_now(),
        "splits": {name: {"file": p.name, "rows": len(splits[name])} for name, p in out.items()},
    })
    return out


def load_splits(dataset: str, tag: str = "default") -> dict[str, Any]:
    info = read_json(paths.splits(dataset) / tag / "splits.json")
    if info is None:
        raise FileNotFoundError(f"No saved splits {dataset}/{tag} in {paths.splits(dataset)}")
    return {name: load_dataframe(paths.splits(dataset) / tag / meta["file"]) for name, meta in info["splits"].items()}


# ---------------------------------------------------------------- results, logs, figures


def save_result(area: str, name: str, data: Any) -> Path:
    """Save a JSON result into a named area, e.g. ``save_result("qaoa_results", "run_03", {...})``.

    Areas: simulation_results, equipment_states, evaluation_metrics, comparison_reports,
    qaoa_results, maintenance_schedules, shap, counterfactuals, reports, configuration, ...
    """
    require_storage()
    if hasattr(data, "to_csv"):
        return save_dataframe(data, paths.area(area) / name)
    target = paths.area(area) / f"{name}.json"
    if area in HISTORY_AREAS:
        with storage_guard(f"Archiving previous {target.name}"):
            archive_existing_file(target)      # never silently lose an earlier report
    return write_json(target, data)


def save_metrics(run_name: str, metrics: Mapping) -> Path:
    return save_result("evaluation_metrics", run_name, {"run_name": run_name, "saved_at": utc_now(), **metrics})


def save_figure(fig, name: str, area: str = "visualizations", dpi: int = 150) -> Path:
    """Save a matplotlib figure as PNG."""
    require_storage()
    path = paths.area(area) / f"{name}.png"
    return atomic_write(path, lambda tmp: fig.savefig(tmp, dpi=dpi, bbox_inches="tight", format="png"))


def save_report(name: str, text: str, suffix: str = ".md") -> Path:
    require_storage()
    return write_text(paths.reports / f"{name}{suffix}", text)


class ExperimentLogger:
    """Append-only JSON-lines training log in ``experiments/training_logs/<run>.jsonl``.

    Each line is flushed and fsynced, so the log survives a runtime disconnect up to the last record.
    """

    def __init__(self, run_name: str, config: Mapping | None = None):
        require_storage()
        self.run_name = run_name
        self.path = paths.area("training_logs") / f"{run_name}.jsonl"
        with storage_guard("Creating training log"):
            self.path.parent.mkdir(parents=True, exist_ok=True)
        if config is not None:
            save_result("training_logs", f"{run_name}_config", dict(config))

    def log(self, **record: Any) -> None:
        line = json.dumps({"time": utc_now(), **record}, default=str)
        with storage_guard(f"Writing {self.path}"), open(self.path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    def records(self) -> list[dict]:
        with storage_guard(f"Reading {self.path}"):
            if not self.path.exists():
                return []
            return [json.loads(l) for l in self.path.read_text(encoding="utf-8").splitlines() if l.strip()]
