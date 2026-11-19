"""Clean timing of the quantum sequence models and their twins (nothing else should be running).

    caffeinate -i python scripts/time_models.py [--subset FD001] [--repeats 3]

Measures, for each model: seconds per training epoch (RUL task, 1,200 windows, batch 32), seconds per imputation
training epoch, and inference time for the 100 official test windows — each the median of ``--repeats`` runs.
Writes reports/timing_<subset>.json. Benchmark wall-clock times can be inflated by other jobs or by the machine
sleeping; these measurements exist so reported times are trustworthy.
"""

from __future__ import annotations

import os
import platform
import sys
import time

import numpy as np

from _cli import log, parser, run

ap = parser(__doc__)
ap.add_argument("--subset", default="FD001")
ap.add_argument("--repeats", type=int, default=3)
a = ap.parse_args()


def _cpu_name() -> str:
    try:
        if platform.system() == "Darwin":
            import subprocess

            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def main():
    import torch

    from backend.missing_data import linear_fill
    from backend.quantum_models import seq_experiments as sx
    from backend.quantum_models.qseq import SEQ_MODELS, build_model
    from backend.storage import paths
    from backend.storage.fileio import write_json

    cfg = sx.SeqExperimentConfig(subset=a.subset)
    d = sx.load_sequences(cfg)
    C = len(d["sensors"])
    X = torch.as_tensor(d["X_train"])
    y = torch.as_tensor(d["y_train"] / d["cap"])
    rng = np.random.default_rng(0)
    mask = sx._random_masks(d["X_train"].shape, rng, cfg)
    base = linear_fill(np.where(mask > 0, d["X_train"], 0.0), mask, d["means"])
    Xi = torch.as_tensor(np.concatenate([base, mask], -1))
    Ti = torch.as_tensor(d["X_train"] - base)
    Mi = torch.as_tensor(1 - mask)
    rows = []
    for name in SEQ_MODELS:
        rec = {"model": name}
        for task in ("rul", "impute"):
            times = []
            for rep in range(a.repeats):
                if task == "rul":
                    m = build_model(cfg.model_config(name, C, "regression"), seed=rep)
                else:
                    mc = cfg.model_config(name, C, "sequence")
                    mc.n_features, mc.n_out = 2 * C, C
                    m = build_model(mc, seed=rep)
                opt = torch.optim.Adam(m.parameters(), lr=cfg.lr)
                perm = np.random.default_rng(rep).permutation(len(X))
                t0 = time.perf_counter()
                for i in range(0, len(X), cfg.batch):
                    b = perm[i:i + cfg.batch]
                    opt.zero_grad()
                    if task == "rul":
                        loss = torch.nn.functional.mse_loss(m(X[b]), y[b])
                    else:
                        loss = (((m(Xi[b]) - Ti[b]) ** 2) * Mi[b]).sum() / Mi[b].sum().clamp(min=1)
                    loss.backward()
                    opt.step()
                times.append(time.perf_counter() - t0)
            rec[f"{task}_epoch_seconds"] = float(np.median(times))
            if task == "rul":
                m.eval()
                inf = []
                for _ in range(a.repeats):
                    t0 = time.perf_counter()
                    sx.predict_rul_windows(m, d["X_test"], d["cap"])
                    inf.append(time.perf_counter() - t0)
                rec["inference_ms_100_engines"] = 1000 * float(np.median(inf))
        rec["rul_train_seconds_10_epochs_est"] = rec["rul_epoch_seconds"] * cfg.epochs
        rows.append(rec)
        log.info("%-14s RUL %.2f s/epoch · impute %.2f s/epoch · inference %.1f ms", name, rec["rul_epoch_seconds"],
                 rec["impute_epoch_seconds"], rec["inference_ms_100_engines"])
    power = {}
    if platform.system() == "Darwin":           # absolute times depend on power state (battery / Low Power Mode)
        import subprocess

        batt = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
        cfgp = subprocess.run(["pmset", "-g"], capture_output=True, text=True).stdout
        power = {"source": "battery" if "Battery Power" in batt else "AC" if "AC Power" in batt else "unknown",
                 "low_power_mode": any(l.split()[:2] == ["lowpowermode", "1"] for l in cfgp.splitlines())}
        if power["source"] == "battery" or power["low_power_mode"]:
            log.warning("measuring on %s with Low Power Mode %s — absolute times will be slower than on AC power",
                        power["source"], "on" if power["low_power_mode"] else "off")
    by = {r["model"]: r for r in rows}
    ratios = {arch: {k: by[f"q_{arch}"][k] / by[f"c_{arch}"][k]
                     for k in ("rul_epoch_seconds", "impute_epoch_seconds", "inference_ms_100_engines")}
              for arch in ("lstm", "transformer", "cnn_lstm")}
    out = {"subset": a.subset, "measured": time.strftime("%Y-%m-%dT%H:%M:%S"), "repeats": a.repeats, "power": power,
           "quantum_to_twin_ratio": ratios,
           "machine": {"platform": platform.platform(), "processor": platform.processor(), "cpu": _cpu_name(),
                       "cpus": os.cpu_count(),
                       "torch_threads": torch.get_num_threads(), "python": platform.python_version()},
           "train_windows": len(X), "batch": cfg.batch, "rows": rows}
    write_json(paths.root / "reports" / f"timing_{a.subset}.json", out)
    return out


sys.exit(run("time_models", a, main))
