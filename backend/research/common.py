"""Shared machinery: run cache, resumable parallel execution, extra baseline models, measurement helpers.

Reproducibility: every run executes in its own fresh process with ``torch.set_num_threads(1)``. With one thread the
float64 training of this code base is bit-for-bit deterministic for a given seed and reproduces the published
quantum-sequence benchmark exactly (checked for ``c_lstm`` and ``q_transformer``, seed 42); with many threads the
last digits can differ. Running several single-thread workers side by side does not change any result, only the
wall-clock times (which are recorded together with the number of parallel workers).
"""

from __future__ import annotations

import concurrent.futures as cf
import hashlib
import io
import json
import logging
import multiprocessing as mp
import os
import platform
import resource
import time
import traceback
from pathlib import Path
from typing import Callable

import numpy as np

from ..storage import paths
from ..storage.fileio import write_text as atomic_write_text

log = logging.getLogger("qadt.research")
CODE_VERSION = "research-v1"          # bump when a change to the training code makes cached runs incomparable
DEFAULT_WORKERS = max(1, min(8, (os.cpu_count() or 2) - 2))


# ---------------------------------------------------------------- locations


QUICK = os.environ.get("QADT_RESEARCH_QUICK") == "1"     # --quick: tiny settings, kept in results/_quick/
QUICK_OVERRIDES = {"n_train": 64, "n_val": 32, "epochs": 1}


def results_root() -> Path:
    return paths.root / "results" / ("_quick" if os.environ.get("QADT_RESEARCH_QUICK") == "1" else "")


def runs_dir() -> Path:
    override = os.environ.get("QADT_RESEARCH_RUNS_DIR")       # tests / smoke checks keep their runs apart
    p = Path(override) if override else results_root() / "research_runs"
    if not override and os.environ.get("QADT_RESEARCH_QUICK") == "1":
        p = paths.root / "results" / "_quick" / "research_runs"
    p.mkdir(parents=True, exist_ok=True)
    return p


def new_experiment_dir(name: str) -> tuple[str, Path]:
    """A fresh folder ``results/<name>/<id>/`` (id = timestamp); never reuses an existing one."""
    base = results_root() / name
    base.mkdir(parents=True, exist_ok=True)
    exp_id = time.strftime("%Y%m%d_%H%M%S")
    d = base / exp_id
    k = 1
    while d.exists():
        d = base / f"{exp_id}_{k}"
        k += 1
    d.mkdir(parents=True)
    (d / "figures").mkdir()
    (d / "tables").mkdir()
    return d.name, d


def mark_latest(name: str, exp_dir: Path) -> None:
    """``results/<name>/LATEST`` names the most recent complete report (a pointer; the reports themselves stay)."""
    atomic_write_text(results_root() / name / "LATEST", exp_dir.name + "\n")


def latest_dir(name: str) -> Path | None:
    p = results_root() / name / "LATEST"
    if not p.exists():
        return None
    d = results_root() / name / p.read_text().strip()
    return d if d.exists() else None


def write_json(path: Path, obj) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2, default=_json_default))


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


# ---------------------------------------------------------------- run cache


def run_key(spec: dict) -> str:
    blob = json.dumps({"code": CODE_VERSION, **spec}, sort_keys=True, default=_json_default)
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


def run_path(spec: dict) -> Path:
    return runs_dir() / f"{run_key(spec)}.json"


def load_run(spec: dict) -> dict | None:
    p = run_path(spec)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except json.JSONDecodeError:      # a half-written file cannot exist (atomic writes), but be safe
        return None


def environment() -> dict:
    import torch

    try:
        import pennylane as qml
        pl = qml.__version__
    except Exception:  # pragma: no cover
        pl = None
    return {"python": platform.python_version(), "torch": torch.__version__, "pennylane": pl,
            "machine": platform.machine(), "processor": platform.processor(), "system": platform.platform(),
            "cpu_count": os.cpu_count()}


# ---------------------------------------------------------------- execution


def _child_init() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


def _execute(spec: dict, workers: int) -> dict:
    """Runs in a fresh child process. Dispatches on ``spec['task']``."""
    _child_init()
    import torch

    torch.set_num_threads(1)
    from . import tasks

    t0 = time.time()
    fn = tasks.TASKS[spec["task"]]
    out = fn(spec)
    out.update(spec=spec, key=run_key(spec), code_version=CODE_VERSION, wall_seconds=round(time.time() - t0, 2),
               peak_rss_mb=peak_rss_mb(), parallel_workers=workers, threads=1,
               finished=time.strftime("%Y-%m-%dT%H:%M:%S"), environment=environment())
    return out


def peak_rss_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(r / (1024 * 1024) if platform.system() == "Darwin" else r / 1024, 1)   # bytes on macOS, KiB on Linux


def current_rss_mb() -> float:
    import psutil

    return round(psutil.Process().memory_info().rss / (1024 * 1024), 1)


def run_specs(specs: list[dict], workers: int = DEFAULT_WORKERS, label: str = "",
              progress: Callable[[str], None] | None = None, stop_on_error: bool = False) -> list[dict | None]:
    """Run every spec that has no cached result (in parallel, one fresh single-thread process each) and return the
    results in the order of ``specs``. Finished runs are written immediately, so an interrupted call resumes where it
    stopped. A failed run is logged and returned as ``None`` (and retried on the next call)."""
    progress = progress or (lambda m: log.info(m))
    uniq: dict[str, dict] = {}
    for s in specs:
        uniq.setdefault(run_key(s), s)
    todo = [s for k, s in uniq.items() if not run_path(s).exists()]
    # longest-processing-time-first scheduling: start the slowest runs first so the pool does not end with a long
    # tail on a few cores. Order only — every configuration and result is unchanged.
    todo.sort(key=estimated_cost, reverse=True)
    progress(f"{label}: {len(uniq)} distinct runs, {len(uniq) - len(todo)} cached, {len(todo)} to run "
             f"({workers} parallel worker(s))")
    if todo:
        done = 0
        t0 = time.time()
        ctx = mp.get_context("spawn")
        import signal

        def _term(signum, frame):                  # `kill` behaves like Ctrl+C: stop workers, keep finished runs
            raise KeyboardInterrupt
        old_term = signal.signal(signal.SIGTERM, _term)
        with cf.ProcessPoolExecutor(max_workers=workers, mp_context=ctx, max_tasks_per_child=1) as pool:
            futs = {pool.submit(_execute, s, workers): s for s in todo}
            try:
                for fut in cf.as_completed(futs):
                    s = futs[fut]
                    done += 1
                    try:
                        res = fut.result()
                        write_json(run_path(s), res)
                        progress(f"{label}: [{done}/{len(todo)}] {describe_spec(s)} → "
                                 f"{headline(res)} ({res['wall_seconds']:.0f} s; elapsed {time.time() - t0:.0f} s)")
                    except Exception as exc:  # keep going; the run is retried next time
                        progress(f"{label}: [{done}/{len(todo)}] FAILED {describe_spec(s)}: {exc}")
                        log.debug("".join(traceback.format_exception(exc)))
                        if stop_on_error:
                            raise
            except KeyboardInterrupt:
                progress(f"{label}: interrupted — finished runs are saved; re-run the same command to resume")
                for f in futs:
                    f.cancel()
                for proc in list((getattr(pool, "_processes", None) or {}).values()):
                    proc.terminate()                # never leave orphaned training processes behind
                pool.shutdown(wait=False, cancel_futures=True)
                raise
            finally:
                signal.signal(signal.SIGTERM, old_term)
    return [load_run(s) for s in specs]


def estimated_cost(s: dict) -> float:
    """Rough relative run time, used only to order the queue (Quantum LSTM simulation dominates)."""
    c = s.get("cfg") or {}
    m = str(s.get("model", ""))
    base = c.get("epochs", 10) * c.get("window", 24) * c.get("rnn_layers", 1) * c.get("n_train", 1200) / 1200
    if m.startswith("q_"):
        q, L = c.get("n_qubits", 4), c.get("layers", 2)
        return base * 50 * (1 + L) * max(1.0, 2 ** (q - 4)) ** 0.8 * (32 / c.get("batch", 32)) ** 0.3
    return base


def describe_spec(s: dict) -> str:
    extra = ",".join(f"{k}={v}" for k, v in sorted((s.get("cfg") or {}).items()))
    return f"{s['task']}:{s.get('dataset', '')}:{s['model']} seed {s['seed']}" + (f" [{extra}]" if extra else "")


def headline(res: dict) -> str:
    t = res.get("test") or {}
    for k in ("rmse", "f1", "accuracy"):
        if k in t and t[k] is not None:
            return f"test {k} {t[k]:.4f}"
    return "done"


# ---------------------------------------------------------------- model size


def model_bytes(model) -> int:
    """Size of the serialised parameters (torch.save of the state dict, or pickle of a fitted sklearn model)."""
    buf = io.BytesIO()
    try:
        import torch

        if isinstance(model, torch.nn.Module):
            torch.save(model.state_dict(), buf)
            return buf.getbuffer().nbytes
    except Exception:  # pragma: no cover
        pass
    import pickle

    pickle.dump(model, buf)
    return buf.getbuffer().nbytes


# ---------------------------------------------------------------- statistics helpers


def mean_sd(vals) -> tuple[float | None, float | None]:
    a = np.asarray([v for v in vals if v is not None], float)
    if len(a) == 0:
        return None, None
    return float(a.mean()), (float(a.std(ddof=1)) if len(a) > 1 else None)


def fmt(m, s=None, d: int = 2) -> str:
    if m is None:
        return "—"
    return f"{m:.{d}f}" + (f" ± {s:.{d}f}" if s is not None else "")


def md_table(rows: list[dict], cols: list[tuple[str, str]]) -> str:
    """Markdown table from dict rows; ``cols`` = [(key, header)]."""
    head = "| " + " | ".join(h for _, h in cols) + " |\n|" + "---|" * len(cols) + "\n"
    body = "".join("| " + " | ".join(str(r.get(k, "")) for k, _ in cols) + " |\n" for r in rows)
    return head + body


def save_table(exp_dir: Path, name: str, rows: list[dict], cols: list[tuple[str, str]] | None = None) -> str:
    """Writes ``tables/<name>.csv`` (all keys) and ``tables/<name>.md``; returns the markdown."""
    import csv

    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(exp_dir / "tables" / f"{name}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()})
    md = md_table(rows, cols or [(k, k) for k in keys])
    (exp_dir / "tables" / f"{name}.md").write_text(md)
    return md


def plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as p

    p.rcParams.update({"figure.dpi": 120, "savefig.dpi": 150, "font.size": 9, "axes.spines.top": False,
                       "axes.spines.right": False})
    return p


MODEL_LABELS = {"q_lstm": "Quantum LSTM", "c_lstm": "LSTM twin (circuit→classical)", "lstm": "LSTM (standard)",
                "gru": "GRU (standard)", "q_transformer": "Quantum Transformer", "c_transformer": "Transformer twin",
                "q_cnn_lstm": "Quantum CNN-LSTM", "c_cnn_lstm": "CNN-LSTM twin", "ridge": "Ridge regression",
                "random_forest": "Random forest", "persistence": "Persistence baseline"}
QUANTUM = {"q_lstm", "q_transformer", "q_cnn_lstm"}


def label(m: str) -> str:
    return MODEL_LABELS.get(m, m)
