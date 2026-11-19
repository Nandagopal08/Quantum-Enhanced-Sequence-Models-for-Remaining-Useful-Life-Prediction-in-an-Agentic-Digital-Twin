"""Parameter sensitivity of the Quantum LSTM and classical LSTMs (one factor at a time).

Design: a baseline configuration (the published one: lr 0.01, batch 32, hidden 8, 1 recurrent layer, window 24,
10 epochs, 4 qubits, 2 variational layers, Adam) and one-factor-at-a-time variations around it, each for the same
seeds. Data split, preprocessing, training-window sampling and the official test engines are those of the main
benchmark. Changing the window necessarily changes the windows themselves (and therefore the training sample).

Models: ``q_lstm`` (Quantum LSTM), ``c_lstm`` (its classical twin: identical except each circuit is a same-width
classical layer) and ``lstm`` (a standard ``torch.nn.LSTM``). Quantum-only factors are run only where they change the
model: number of qubits (= the bottleneck width for the twin) for q_lstm and c_lstm, variational layers for q_lstm
(in this architecture the circuit depth is determined by the number of variational layers, so "circuit depth" and
"variational layers" are the same factor; the measured depth is reported for every value).

Selection of a "best configuration" uses the **validation** RMSE only; the test RMSE of that configuration is
reported afterwards. Importance = range (max − min) of the seed-mean validation and test RMSE across a factor's
values. One-factor-at-a-time analysis does not measure interactions between factors.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np

from ..quantum_models.seq_experiments import SeqExperimentConfig
from .common import (QUICK_OVERRIDES, fmt, label, mark_latest, mean_sd, new_experiment_dir, plt, run_specs, save_table, write_json)

log = logging.getLogger("qadt.research.sensitivity")
NAME = "parameter_sensitivity"
DEFAULTS = SeqExperimentConfig()
FACTOR_LABELS = {"lr": "Learning rate", "batch": "Batch size", "hidden": "Hidden dimension",
                 "rnn_layers": "LSTM layers", "window": "Sequence length (window)", "epochs": "Epochs",
                 "n_qubits": "Qubits (twin: bottleneck width)", "layers": "Variational layers (= circuit depth)",
                 "optimizer": "Optimizer"}


def canonical_cfg(overrides: dict) -> dict:
    """Only the fields that differ from the published defaults, so identical runs share one cache entry."""
    return {k: v for k, v in sorted(overrides.items()) if getattr(DEFAULTS, k) != v}


def spec(model: str, seed: int, overrides: dict | None = None, subset: str = "FD001") -> dict:
    o = dict(overrides or {})
    if os.environ.get("QADT_RESEARCH_QUICK") == "1":     # smoke-test mode: tiny data and 1 epoch (separate cache)
        o = {**QUICK_OVERRIDES, **{k: v for k, v in o.items() if k != "epochs"}}
    return {"task": "cmapss_rul", "dataset": subset, "model": model, "seed": int(seed), "cfg": canonical_cfg(o)}


def design(config: dict) -> list[dict]:
    """Every (model, factor, value, seed) cell of the one-factor-at-a-time design."""
    cells = []
    applies = config.get("applies_to", {})
    for model in config["models"]:
        for factor, values in config["factors"].items():
            if factor in applies and model not in applies[factor]:
                continue
            for v in values:
                for s in config["seeds"]:
                    cells.append({"model": model, "factor": factor, "value": v, "seed": s,
                                  "spec": spec(model, s, {factor: v}, config.get("subset", "FD001"))})
    return cells


def run(config: dict, workers: int, progress=None) -> dict:
    cells = design(config)
    results = run_specs([c["spec"] for c in cells], workers=workers, label=NAME, progress=progress)
    for c, r in zip(cells, results):
        c["result"] = r
    exp_id, out = new_experiment_dir(NAME)
    summary = analyse(cells, config, out)
    summary.update(experiment_id=exp_id, config=config)
    write_json(out / "summary.json", summary)
    write_json(out / "config.json", config)
    missing = [c for c in cells if c["result"] is None]
    if not missing:
        mark_latest(NAME, out)
    summary["incomplete_runs"] = len(missing)
    return summary


def _row(cells: list[dict]) -> dict:
    rs = [c["result"] for c in cells if c["result"]]
    get = lambda f: mean_sd([f(r) for r in rs])                          # noqa: E731
    test, mae, r2 = get(lambda r: r["test"]["rmse"]), get(lambda r: r["test"]["mae"]), get(lambda r: r["test"]["r2"])
    val = get(lambda r: r["val_rmse"])
    tr, inf = get(lambda r: r["train_seconds"]), get(lambda r: r.get("inference_seconds_median"))
    mem = get(lambda r: r["peak_rss_mb"] - r["rss_after_data_mb"])
    first = rs[0] if rs else {}
    circ = first.get("circuit") or {}
    return {"n_seeds": len(rs), "test_rmse": test[0], "test_rmse_sd": test[1], "test_mae": mae[0], "test_mae_sd": mae[1],
            "r2": r2[0], "val_rmse": val[0], "val_rmse_sd": val[1], "train_seconds": tr[0], "train_seconds_sd": tr[1],
            "infer_ms_100": None if inf[0] is None else 1000 * inf[0], "train_memory_mb": mem[0],
            "params": first.get("trainable_params"), "quantum_params": first.get("quantum_params"),
            "model_kb": None if not first else round(first["model_bytes"] / 1024, 1),
            "circuit_depth": circ.get("depth"), "circuit_gates": circ.get("gates"),
            "best_epoch": mean_sd([r.get("best_epoch") for r in rs])[0]}


def analyse(cells: list[dict], config: dict, out: Path) -> dict:
    models, factors = config["models"], list(config["factors"])
    rows, importance = [], []
    base_vals = {k: v for k, v in config["baseline"].items()}
    for m in models:
        for f in factors:
            cf = [c for c in cells if c["model"] == m and c["factor"] == f]
            if not cf:
                continue
            for v in config["factors"][f]:
                r = _row([c for c in cf if c["value"] == v])
                rows.append({"model": m, "factor": f, "value": v, "is_baseline": v == base_vals.get(f), **r})
            fr = [r for r in rows if r["model"] == m and r["factor"] == f and r["test_rmse"] is not None]
            if len(fr) >= 2:
                t = [r["test_rmse"] for r in fr]
                va = [r["val_rmse"] for r in fr]
                tm = [r["train_seconds"] for r in fr]
                importance.append({"model": m, "factor": f, "test_rmse_range": max(t) - min(t),
                                   "val_rmse_range": max(va) - min(va),
                                   "best_value_by_val": fr[int(np.argmin(va))]["value"],
                                   "worst_value_by_val": fr[int(np.argmax(va))]["value"],
                                   "train_time_ratio_max_min": (max(tm) / max(min(tm), 1e-9)) if tm else None})
    for m in models:
        imp = sorted([i for i in importance if i["model"] == m], key=lambda i: -i["val_rmse_range"])
        for k, i in enumerate(imp, 1):
            i["rank"] = k
    best = []
    for m in models:
        cand = [r for r in rows if r["model"] == m and r["val_rmse"] is not None]
        if cand:
            b = min(cand, key=lambda r: r["val_rmse"])
            base = next((r for r in cand if r["is_baseline"]), None)
            best.append({"model": m, "factor": b["factor"], "value": b["value"], "val_rmse": b["val_rmse"],
                         "test_rmse": b["test_rmse"], "test_rmse_sd": b["test_rmse_sd"],
                         "baseline_val_rmse": base["val_rmse"] if base else None,
                         "baseline_test_rmse": base["test_rmse"] if base else None})
    # tables
    disp = [{"model": label(r["model"]), "factor": FACTOR_LABELS.get(r["factor"], r["factor"]),
             "value": f"{r['value']}{' (baseline)' if r['is_baseline'] else ''}", "seeds": r["n_seeds"],
             "test RMSE": fmt(r["test_rmse"], r["test_rmse_sd"]), "test MAE": fmt(r["test_mae"], r["test_mae_sd"]),
             "R²": fmt(r["r2"], d=3), "val RMSE": fmt(r["val_rmse"], r["val_rmse_sd"]),
             "train s": fmt(r["train_seconds"], d=0), "infer ms/100": fmt(r["infer_ms_100"], d=1),
             "mem MB": fmt(r["train_memory_mb"], d=0), "params": r["params"], "depth": r["circuit_depth"] or "—"}
            for r in rows]
    save_table(out, "sensitivity_all", rows)
    md_all = save_table(out, "sensitivity_display", disp, [(k, k) for k in disp[0]] if disp else None)
    imp_disp = [{"model": label(i["model"]), "rank": i["rank"], "factor": FACTOR_LABELS.get(i["factor"], i["factor"]),
                 "val RMSE range": fmt(i["val_rmse_range"]), "test RMSE range": fmt(i["test_rmse_range"]),
                 "best (val)": i["best_value_by_val"], "worst (val)": i["worst_value_by_val"],
                 "train-time max/min": fmt(i["train_time_ratio_max_min"], d=1)}
                for i in sorted(importance, key=lambda i: (i["model"], i["rank"]))]
    md_imp = save_table(out, "importance_ranking", imp_disp, [(k, k) for k in imp_disp[0]] if imp_disp else None)
    best_disp = [{"model": label(b["model"]), "best single change (val)": f"{FACTOR_LABELS.get(b['factor'])} = {b['value']}",
                  "val RMSE": fmt(b["val_rmse"]), "test RMSE": fmt(b["test_rmse"], b["test_rmse_sd"]),
                  "baseline val": fmt(b["baseline_val_rmse"]), "baseline test": fmt(b["baseline_test_rmse"])}
                 for b in best]
    md_best = save_table(out, "best_configuration", best_disp, [(k, k) for k in best_disp[0]] if best_disp else None)
    figs = _plots(rows, importance, models, factors, config, out)
    return {"name": NAME, "rows": rows, "importance": importance, "best": best, "figures": figs,
            "interpretation": _interpret(rows, importance, best, models),
            "markdown": {"all": md_all, "importance": md_imp, "best": md_best},
            "n_runs": len(cells), "n_completed": sum(1 for c in cells if c["result"])}


def _interpret(rows, importance, best, models, practical: float = 1.0) -> list[str]:
    """Plain-language findings computed from the saved numbers (nothing typed by hand)."""
    out = []
    flab = lambda f: FACTOR_LABELS.get(f, f)                              # noqa: E731
    for m in models:
        imp = sorted([i for i in importance if i["model"] == m], key=lambda i: i["rank"])
        if imp:
            top = imp[:2]
            out.append(f"{label(m)}: the most influential factors on validation RMSE were "
                       + " and ".join(f"{flab(i['factor'])} (range {i['val_rmse_range']:.2f}; best {i['best_value_by_val']}, "
                                      f"worst {i['worst_value_by_val']})" for i in top)
                       + f"; the least influential was {flab(imp[-1]['factor'])} (range {imp[-1]['val_rmse_range']:.2f}).")
    for b in best:
        if b["baseline_test_rmse"] is None or b["test_rmse"] is None:
            continue
        d = b["test_rmse"] - b["baseline_test_rmse"]
        verdict = ("a practically relevant improvement" if d <= -practical else
                   "a test change below the 1-cycle practical threshold" if abs(d) < practical else
                   "worse on test despite being best on validation")
        out.append(f"{label(b['model'])}: the best single change selected on validation was {flab(b['factor'])} = "
                   f"{b['value']} (val {b['val_rmse']:.2f} vs baseline {b['baseline_val_rmse']:.2f}); on test it gives "
                   f"{b['test_rmse']:.2f} vs {b['baseline_test_rmse']:.2f} (Δ {d:+.2f}) — {verdict}.")
    sgd = [r for r in rows if r["factor"] == "optimizer" and r["value"] == "sgd" and r["test_rmse"] is not None]
    if sgd and all(i["worst_value_by_val"] == "sgd" for i in importance if i["factor"] == "optimizer"):
        out.append("SGD (momentum 0.9) was the worst optimizer for every model at the baseline learning rate.")
    out.append("One-factor-at-a-time results around the published configuration: they show local sensitivity, not "
               "interactions or a global optimum, and with 3 seeds per cell small differences are within seed noise.")
    return out


COLORS = {"q_lstm": "#d98c00", "c_lstm": "#2a9d8f", "lstm": "#5c677d"}


def _plots(rows, importance, models, factors, config, out: Path) -> list[str]:
    p = plt()
    figs = []
    n = len(factors)
    cols = 3
    for metric, ylabel, fname in (("test_rmse", "test RMSE (cycles)", "sensitivity_test_rmse.png"),
                                  ("val_rmse", "validation RMSE (cycles)", "sensitivity_val_rmse.png"),
                                  ("train_seconds", "training time (s)", "sensitivity_train_time.png")):
        fig, axes = p.subplots((n + cols - 1) // cols, cols, figsize=(11, 3.0 * ((n + cols - 1) // cols)))
        for ax, f in zip(np.ravel(axes), factors):
            vals = config["factors"][f]
            xs = list(range(len(vals)))
            for m in models:
                fr = {r["value"]: r for r in rows if r["model"] == m and r["factor"] == f}
                if not fr:
                    continue
                y = [fr[v][metric] if v in fr else np.nan for v in vals]
                sd = [(fr[v].get(metric + "_sd") or 0) if v in fr else 0 for v in vals]
                ax.errorbar(xs, y, yerr=sd, marker="o", ms=4, capsize=3, label=label(m), color=COLORS.get(m))
            ax.set_xticks(xs, [str(v) for v in vals])
            ax.set_title(FACTOR_LABELS.get(f, f))
            ax.set_ylabel(ylabel)
            if metric == "train_seconds":
                ax.set_yscale("log")
        for ax in np.ravel(axes)[n:]:
            ax.axis("off")
        np.ravel(axes)[0].legend(fontsize=7)
        fig.suptitle(f"One-factor-at-a-time sensitivity — {ylabel}, mean ± SD over seeds {config['seeds']}")
        fig.tight_layout()
        fig.savefig(out / "figures" / fname)
        p.close(fig)
        figs.append(f"figures/{fname}")
    # heatmap of importance (validation RMSE range)
    M = np.full((len(models), len(factors)), np.nan)
    for i in importance:
        M[models.index(i["model"]), factors.index(i["factor"])] = i["val_rmse_range"]
    fig, ax = p.subplots(figsize=(9, 2.2 + 0.4 * len(models)))
    im = ax.imshow(M, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(factors)), [FACTOR_LABELS.get(f, f).split(" (")[0] for f in factors], rotation=30, ha="right")
    ax.set_yticks(range(len(models)), [label(m) for m in models])
    for a in range(len(models)):
        for b in range(len(factors)):
            if not np.isnan(M[a, b]):
                ax.text(b, a, f"{M[a, b]:.1f}", ha="center", va="center", color="w" if M[a, b] < np.nanmax(M) * 0.6 else "k",
                        fontsize=8)
    fig.colorbar(im, label="range of validation RMSE (cycles)")
    ax.set_title("Factor importance: spread of seed-mean validation RMSE across the factor's values (blank = not applicable)")
    fig.tight_layout()
    fig.savefig(out / "figures" / "importance_heatmap.png")
    p.close(fig)
    figs.append("figures/importance_heatmap.png")
    return figs
