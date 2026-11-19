"""Ablation study: standard LSTM vs Quantum LSTM, and which component of the Quantum LSTM matters.

Variants (all trained on identical windows, preprocessing, target, seeds and training loop; Adam, lr 0.01, batch 32,
10 epochs, best-validation checkpoint):

* **A  LSTM (standard)** — ``torch.nn.LSTM``, hidden 8 (809 parameters).
* **A′ LSTM (standard, parameter-matched)** — hidden 7, so its parameter count is close to the Quantum LSTM's.
* **B  Quantum LSTM** — each of the 4 gate transforms is Linear → 4-qubit circuit (2 variational layers) → Linear.
* **C  Quantum LSTM with the circuit replaced by a classical layer** (the "classical twin": Linear(q,q)+tanh in place
  of the circuit; everything else identical).
* **B₀ Quantum LSTM, circuits ablated at inference** — the trained model B with every circuit output replaced by its
  batch mean (shows how much the trained model relies on the circuits).
* **Depth / qubit variants of B** — 1–4 variational layers, 2–8 qubits (from the sensitivity study, same seeds).

None of the LSTM variants in this project has an attention mechanism, so "with / without attention" is not
applicable and is not reported as an experiment.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..quantum_models import stats
from .common import (fmt, label, mark_latest, mean_sd, new_experiment_dir, plt, run_specs, save_table, write_json)
from .sensitivity import spec

NAME = "ablation_study"
ACCURACY_HORIZON = 30          # classification view: engine fails within 30 cycles
VARIANTS = {   # key: (model, overrides, description)
    "A_lstm": ("lstm", {}, "A  LSTM (standard torch.nn.LSTM, hidden 8)"),
    "A_lstm_matched": ("lstm", {"hidden": 7}, "A′ LSTM (standard, hidden 7 ≈ parameter-matched)"),
    "B_q_lstm": ("q_lstm", {}, "B  Quantum LSTM (4 qubits, 2 variational layers)"),
    "C_q_lstm_classical": ("c_lstm", {}, "C  Quantum LSTM with circuit → classical layer (twin)"),
}


def run(config: dict, workers: int, progress=None) -> dict:
    seeds = config["seeds"]
    main = {k: [spec(m, s, o) for s in seeds] for k, (m, o, _) in VARIANTS.items()}
    sweep_seeds = config.get("sweep_seeds", seeds[:3])
    sweeps = {("layers", v): [spec("q_lstm", s, {"layers": v}) for s in sweep_seeds] for v in config["layers"]}
    sweeps.update({("n_qubits", v): [spec("q_lstm", s, {"n_qubits": v}) for s in sweep_seeds] for v in config["qubits"]})
    all_specs = [s for v in main.values() for s in v] + [s for v in sweeps.values() for s in v]
    res = run_specs(all_specs, workers=workers, label=NAME, progress=progress)
    by = {id(s): r for s, r in zip(all_specs, res)}
    main_res = {k: [by[id(s)] for s in v] for k, v in main.items()}
    sweep_res = {k: [by[id(s)] for s in v] for k, v in sweeps.items()}
    exp_id, out = new_experiment_dir(NAME)
    summary = analyse(main_res, sweep_res, config, out)
    summary.update(experiment_id=exp_id, config=config)
    write_json(out / "summary.json", summary)
    write_json(out / "config.json", config)
    if all(r for v in main_res.values() for r in v) and all(r for v in sweep_res.values() for r in v):
        mark_latest(NAME, out)
    return summary


def _agg(rs: list[dict]) -> dict:
    rs = [r for r in rs if r]
    g = lambda f: mean_sd([f(r) for r in rs])                            # noqa: E731
    return {"n_seeds": len(rs), "rmse": g(lambda r: r["test"]["rmse"]), "mae": g(lambda r: r["test"]["mae"]),
            "r2": g(lambda r: r["test"]["r2"]), "val_rmse": g(lambda r: r["val_rmse"]),
            "train_s": g(lambda r: r["train_seconds"]), "infer_ms": g(lambda r: 1000 * r["inference_seconds_median"]),
            "mem_mb": g(lambda r: r["peak_rss_mb"] - r["rss_after_data_mb"]),
            "best_epoch": g(lambda r: r.get("best_epoch")),
            "params": rs[0].get("trainable_params") if rs else None, "quantum_params": rs[0].get("quantum_params") if rs else 0,
            "model_kb": round(rs[0]["model_bytes"] / 1024, 1) if rs else None,
            "circuit": (rs[0].get("circuit") or {}) if rs else {}}


def _se(rs, key="rul_true"):
    return np.array([[(p["rul_pred"] - p[key]) ** 2 for p in r["test_predictions"]] for r in rs])


def analyse(main_res: dict, sweep_res: dict, config: dict, out: Path) -> dict:
    rows = []
    for k, rs in main_res.items():
        a = _agg(rs)
        rows.append({"variant": k, "description": VARIANTS[k][2], **a})
    # B0: circuits ablated at inference (stored with every q_lstm run)
    b = [r for r in main_res["B_q_lstm"] if r]
    if b:
        ab = mean_sd([r["ablation"]["rmse_ablated"] for r in b])
        rows.append({"variant": "B0_circuits_ablated", "description": "B₀ Quantum LSTM, circuits replaced by batch mean "
                     "at inference (no retraining)", "n_seeds": len(b), "rmse": ab, "mae": (None, None),
                     "r2": (None, None), "val_rmse": (None, None), "train_s": (None, None), "infer_ms": (None, None),
                     "mem_mb": (None, None), "best_epoch": (None, None), "params": b[0]["trainable_params"],
                     "quantum_params": b[0]["quantum_params"], "model_kb": None, "circuit": {}})
    # paired comparisons (engines = clusters; one window per official test engine), Holm within the family
    comps = []
    units = None
    for a_key, b_key in (("B_q_lstm", "A_lstm"), ("B_q_lstm", "A_lstm_matched"), ("B_q_lstm", "C_q_lstm_classical"),
                         ("C_q_lstm_classical", "A_lstm")):
        A, B = [r for r in main_res[a_key] if r], [r for r in main_res[b_key] if r]
        seeds = sorted({r["seed"] for r in A} & {r["seed"] for r in B})
        if len(seeds) < 2:
            continue
        A = sorted([r for r in A if r["seed"] in seeds], key=lambda r: r["seed"])
        B = sorted([r for r in B if r["seed"] in seeds], key=lambda r: r["seed"])
        units = np.array([p["unit"] for p in A[0]["test_predictions"]])
        c = stats.paired_rmse_difference(_se(A), np.ones((len(A), len(units))), _se(B), np.ones((len(B), len(units))),
                                         units, n_boot=config.get("n_boot", 2000))
        comps.append({"a": a_key, "b": b_key, "metric": "test RMSE (cycles)", **c})
    stats.finalize(comps)
    sweep_rows = []
    for (f, v), rs in sorted(sweep_res.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        a = _agg(rs)
        sweep_rows.append({"factor": f, "value": v, **a})
    # ---- tables
    disp = [{"variant": r["description"], "seeds": r["n_seeds"], "test RMSE": fmt(*r["rmse"]), "test MAE": fmt(*r["mae"]),
             "R²": fmt(r["r2"][0], r["r2"][1], 3), "val RMSE": fmt(*r["val_rmse"]), "best epoch": fmt(r["best_epoch"][0], d=1),
             "train s": fmt(r["train_s"][0], r["train_s"][1], 1), "infer ms/100 eng.": fmt(r["infer_ms"][0], d=1),
             "train mem MB": fmt(r["mem_mb"][0], d=0), "params (circuit)": f"{r['params']} ({r['quantum_params'] or 0})",
             "size KB": r["model_kb"] or "—"} for r in rows]
    md_main = save_table(out, "ablation_main", disp, [(k, k) for k in disp[0]])
    cdisp = [{"A vs B": f"{c['a']} vs {c['b']}", "RMSE(A)−RMSE(B)": f"{c['rmse_diff']:+.2f}",
              "95% CI engines": f"[{c['bootstrap_ci95'][0]:+.2f}, {c['bootstrap_ci95'][1]:+.2f}]",
              "95% CI seeds": "—" if c["seed_t_ci95"][0] is None else f"[{c['seed_t_ci95'][0]:+.2f}, {c['seed_t_ci95'][1]:+.2f}]",
              "Wilcoxon p (Holm)": f"{c['wilcoxon_p_holm']:.3g}", "seeds": c["seeds"], "verdict": c["verdict"]} for c in comps]
    md_comp = save_table(out, "ablation_paired_tests", cdisp, [(k, k) for k in cdisp[0]] if cdisp else None)
    sdisp = [{"factor": "variational layers (circuit depth)" if r["factor"] == "layers" else "qubits", "value": r["value"],
              "seeds": r["n_seeds"], "test RMSE": fmt(*r["rmse"]), "val RMSE": fmt(*r["val_rmse"]),
              "circuit depth": r["circuit"].get("depth", "—"), "gates/circuit": r["circuit"].get("gates", "—"),
              "params (circuit)": f"{r['params']} ({r['quantum_params']})", "train s": fmt(r["train_s"][0], d=0),
              "infer ms/100": fmt(r["infer_ms"][0], d=1)} for r in sweep_rows]
    md_sweep = save_table(out, "ablation_depth_qubits", sdisp, [(k, k) for k in sdisp[0]] if sdisp else None)
    # classification view of the same predictions (engine fails within 30 cycles); B0 stores no predictions
    from ..quantum_models.seq_experiments import rul_accuracy_table
    accuracy = rul_accuracy_table({k: {str(r["seed"]): r["test_predictions"] for r in rs if r} for k, rs in main_res.items()
                                   if any(rs)}, horizon=ACCURACY_HORIZON)
    order = list(VARIANTS)
    accuracy = sorted(({**{k: v for k, v in a.items() if k != "model"}, "variant": a["model"],
                        "description": VARIANTS[a["model"]][2]} for a in accuracy),
                      key=lambda a: order.index(a["variant"]))
    adisp = [{"variant": a["description"], "accuracy": fmt(a["accuracy"], a["accuracy_std"], 3),
              "precision": fmt(a["precision"], a["precision_std"], 3), "recall": fmt(a["recall"], a["recall_std"], 3),
              "F1": fmt(a["f1"], a["f1_std"], 3), "ROC-AUC": fmt(a["roc_auc"], a["roc_auc_std"], 3),
              "false-alarm rate": fmt(a["false_alarm_rate"], a["false_alarm_rate_std"], 3)} for a in accuracy]
    md_acc = save_table(out, "ablation_accuracy", adisp, [(k, k) for k in adisp[0]]) if adisp else ""
    figs = _plots(main_res, sweep_rows, out)
    q = next(r for r in rows if r["variant"] == "B_q_lstm")
    return {"name": NAME, "rows": [{k: v for k, v in r.items() if k != "circuit"} for r in rows], "comparisons": comps,
            "sweeps": [{k: v for k, v in r.items()} for r in sweep_rows], "figures": figs,
            "accuracy": accuracy, "accuracy_horizon": ACCURACY_HORIZON,
            "markdown": {"main": md_main, "paired": md_comp, "sweeps": md_sweep, "accuracy": md_acc},
            "interpretation": _interpret(rows, comps, q)}


def _interpret(rows, comps, q) -> list[str]:
    out = []
    by = {c["b"]: c for c in comps if c["a"] == "B_q_lstm"}
    for b, name in (("A_lstm", "the standard LSTM"), ("A_lstm_matched", "the parameter-matched standard LSTM"),
                    ("C_q_lstm_classical", "the same model with its circuits replaced by classical layers")):
        c = by.get(b)
        if not c:
            continue
        direction = "lower" if c["rmse_diff"] < 0 else "higher"
        out.append(f"Quantum LSTM vs {name}: test RMSE {abs(c['rmse_diff']):.2f} cycles {direction}; {c['verdict']} "
                   f"(Holm-adjusted Wilcoxon p = {c['wilcoxon_p_holm']:.3g}, {c['seeds']} seeds).")
        if c["engine_ci_excludes_0"] and c["seed_ci_excludes_0"] and not c["significant"]:
            out.append(f"  Both RMSE confidence intervals exclude 0, but the engine-wise test does not (raw Wilcoxon "
                       f"p = {c['wilcoxon_p']:.2f}; Quantum LSTM lower error on {c['a_better_clusters']} of "
                       f"{c['clusters']} engines): the RMSE gap comes from a few engines with large errors, not from "
                       "the typical engine.")
    abl = next((r for r in rows if r["variant"] == "B0_circuits_ablated"), None)
    if abl and q["rmse"][0] is not None:
        out.append(f"Replacing the trained circuits' outputs by their batch mean raises the Quantum LSTM's RMSE from "
                   f"{q['rmse'][0]:.2f} to {abl['rmse'][0]:.2f}: the trained model depends on the circuit outputs. This "
                   "shows the circuits are used, not that a circuit is better than a classical layer of the same width "
                   "(that is comparison B vs C).")
    return out


def _plots(main_res, sweep_rows, out: Path) -> list[str]:
    p = plt()
    figs = []
    cols = {"A_lstm": "#5c677d", "A_lstm_matched": "#8d99ae", "B_q_lstm": "#d98c00", "C_q_lstm_classical": "#2a9d8f"}
    # loss curves
    fig, axes = p.subplots(1, 2, figsize=(10, 3.4))
    for k, rs in main_res.items():
        rs = [r for r in rs if r and r.get("history")]
        if not rs:
            continue
        tl = np.array([[h["train_loss"] for h in r["history"]] for r in rs])
        vl = np.array([[h["val"] for h in r["history"]] for r in rs])
        ep = np.arange(1, tl.shape[1] + 1)
        for ax, Y in ((axes[0], tl), (axes[1], vl)):
            m, s = Y.mean(0), Y.std(0)
            ax.plot(ep, m, label=VARIANTS[k][2][:2].strip() + " " + label(VARIANTS[k][0]), color=cols[k])
            ax.fill_between(ep, m - s, m + s, color=cols[k], alpha=0.15)
    axes[0].set(title="Training loss (MSE on RUL/125)", xlabel="epoch", yscale="log")
    axes[1].set(title="Validation RMSE (cycles)", xlabel="epoch")
    axes[0].legend(fontsize=7)
    fig.suptitle("Convergence, mean ± SD over seeds")
    fig.tight_layout()
    fig.savefig(out / "figures" / "loss_curves.png")
    p.close(fig)
    figs.append("figures/loss_curves.png")
    # actual vs predicted + residuals (first seed)
    keys = ["A_lstm", "B_q_lstm", "C_q_lstm_classical"]
    fig, axes = p.subplots(1, 3, figsize=(11, 3.5), sharey=True)
    for ax, k in zip(axes, keys):
        r = next((x for x in main_res[k] if x), None)
        if not r:
            continue
        t = np.array([q["rul_true"] for q in r["test_predictions"]])
        y = np.array([q["rul_pred"] for q in r["test_predictions"]])
        ax.scatter(t, y, s=10, color=cols[k], alpha=0.8)
        ax.plot([0, 125], [0, 125], "k--", lw=0.8)
        ax.set(title=f"{VARIANTS[k][2][:2].strip()} {label(VARIANTS[k][0])} (seed {r['seed']})", xlabel="true RUL (capped)")
    axes[0].set_ylabel("predicted RUL")
    fig.tight_layout()
    fig.savefig(out / "figures" / "actual_vs_predicted.png")
    p.close(fig)
    figs.append("figures/actual_vs_predicted.png")
    fig, axes = p.subplots(1, 2, figsize=(10, 3.4))
    data, names = [], []
    for k in VARIANTS:
        rs = [r for r in main_res[k] if r]
        if not rs:
            continue
        res = np.concatenate([[q["rul_pred"] - q["rul_true"] for q in r["test_predictions"]] for r in rs])
        axes[0].hist(res, bins=40, histtype="step", lw=1.4, color=cols[k], label=label(VARIANTS[k][0]) +
                     (" (h7)" if k == "A_lstm_matched" else ""), density=True)
        data.append(np.abs(res))
        names.append(VARIANTS[k][2][:2].strip())
    axes[0].set(title="Residuals (pred − true), all seeds", xlabel="cycles")
    axes[0].legend(fontsize=7)
    axes[1].boxplot(data, tick_labels=names, showfliers=False)
    axes[1].set(title="Absolute error per engine, all seeds", ylabel="cycles")
    fig.tight_layout()
    fig.savefig(out / "figures" / "residuals_error_distribution.png")
    p.close(fig)
    figs.append("figures/residuals_error_distribution.png")
    if sweep_rows:
        fig, axes = p.subplots(1, 2, figsize=(10, 3.2))
        for ax, f, xl in ((axes[0], "layers", "variational layers"), (axes[1], "n_qubits", "qubits")):
            rr = [r for r in sweep_rows if r["factor"] == f]
            ax.errorbar([r["value"] for r in rr], [r["rmse"][0] for r in rr], yerr=[r["rmse"][1] or 0 for r in rr],
                        marker="o", capsize=3, color="#d98c00", label="test")
            ax.errorbar([r["value"] for r in rr], [r["val_rmse"][0] for r in rr], yerr=[r["val_rmse"][1] or 0 for r in rr],
                        marker="s", capsize=3, color="#5c677d", label="validation")
            ax.set(xlabel=xl, ylabel="RMSE (cycles)", title=f"Quantum LSTM vs {xl}")
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "figures" / "depth_qubits.png")
        p.close(fig)
        figs.append("figures/depth_qubits.png")
    return figs
