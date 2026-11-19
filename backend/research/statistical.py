"""Statistical comparison of 10 RUL models on one common task.

Task: NASA C-MAPSS FD001 RUL; every model is trained on the same 1,200 training windows (engine-level split, scalers
fitted on training engines), selects hyper-parameters / its checkpoint on the same validation windows, and is evaluated
on the same 100 official test engines (one window per engine, RUL capped at 125). Each model is trained with the same
seeds (default 42–46). Different seeds of one model are not counted as different models.

Evaluation blocks: the 100 test engines are independent units (one prediction each), so they are the blocks of the
Friedman test and the pairs of the Wilcoxon tests; the per-engine squared error is averaged over seeds first, so each
engine contributes one value per model (no pseudo-replication across seeds or overlapping windows). A second Friedman
test uses the seeds as blocks (per-seed test RMSE) to check that the ranking also holds across training runs.

Pairwise tests: Wilcoxon signed-rank on per-engine mean squared error, Holm-adjusted over all 45 pairs; effect size =
matched-pairs rank-biserial correlation; 95 % CI of the RMSE difference by engine bootstrap (same resample for every
seed) and a seed-level paired-t interval. A difference is called statistically significant (strict rule, as in the
main benchmark) only if the Holm p < 0.05 and both intervals exclude 0. Practical significance: |ΔRMSE| ≥ 1 cycle
(a threshold chosen here — about 5 % of the typical RMSE — and stated as such).
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import stats as sps

from ..quantum_models import stats
from .common import (QUANTUM, fmt, label, mark_latest, mean_sd, new_experiment_dir, plt, run_specs, save_table,
                     write_json)
from .sensitivity import spec

NAME = "statistical_analysis"
PRACTICAL_CYCLES = 1.0
ACCURACY_HORIZON = 30          # classification view: an engine is "positive" when it fails within 30 cycles
REGISTRY = {
    "q_lstm": ("quantum", "LSTM recurrence; each of 4 gates = Linear→4-qubit VQC (2 layers)→Linear"),
    "q_transformer": ("quantum", "1 encoder layer; Q/K/V and FFN = VQC blocks; classical softmax attention"),
    "q_cnn_lstm": ("quantum", "quanvolution (VQC per 4-step patch, stride 2) → Quantum LSTM"),
    "c_lstm": ("classical twin", "Quantum LSTM with every circuit replaced by Linear(q,q)+tanh"),
    "c_transformer": ("classical twin", "Quantum Transformer with every circuit replaced by Linear(q,q)+tanh"),
    "c_cnn_lstm": ("classical twin", "Quantum CNN-LSTM with every circuit replaced by Linear(q,q)+tanh"),
    "lstm": ("classical deep", "torch.nn.LSTM, hidden 8, 1 layer → linear head"),
    "gru": ("classical deep", "torch.nn.GRU, hidden 8, 1 layer → linear head"),
    "ridge": ("classical ML", "ridge regression on the flattened window; alpha chosen on validation"),
    "random_forest": ("classical ML", "random forest (200 trees) on the flattened window; leaf size chosen on validation"),
}


def rank_biserial(d: np.ndarray) -> float:
    """Matched-pairs rank-biserial correlation of differences ``d`` (zeros dropped). > 0: A has the larger values."""
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    r = sps.rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def run(config: dict, workers: int, progress=None) -> dict:
    models, seeds = config["models"], config["seeds"]
    specs = {m: [spec(m, s) for s in seeds] for m in models}
    flat_specs = [s for v in specs.values() for s in v]
    res = run_specs(flat_specs, workers=workers, label=NAME, progress=progress)
    by = {id(s): r for s, r in zip(flat_specs, res)}
    results = {m: [by[id(s)] for s in v] for m, v in specs.items()}
    exp_id, out = new_experiment_dir(NAME)
    summary = analyse(results, config, out)
    summary.update(experiment_id=exp_id, config=config)
    write_json(out / "summary.json", summary)
    write_json(out / "config.json", config)
    write_json(out / "predictions.json", {m: {str(r["seed"]): r["test_predictions"] for r in rs if r}
                                          for m, rs in results.items()})
    if all(r for rs in results.values() for r in rs):
        mark_latest(NAME, out)
    return summary


def analyse(results: dict, config: dict, out: Path) -> dict:
    models = [m for m in config["models"] if all(results[m])]
    seeds = config["seeds"]
    n_boot = config.get("n_boot", 2000)
    units = np.array([p["unit"] for p in results[models[0]][0]["test_predictions"]])
    SE = {m: np.array([[(p["rul_pred"] - p["rul_true"]) ** 2 for p in r["test_predictions"]]
                       for r in sorted(results[m], key=lambda r: r["seed"])]) for m in models}     # (seeds, engines)
    for m in models:
        assert [p["unit"] for p in results[m][0]["test_predictions"]] == units.tolist(), "evaluation engines differ"
    engine_mse = {m: SE[m].mean(0) for m in models}
    # ---- registry and main table
    registry, table = [], []
    rng = np.random.default_rng(0)
    boot_idx = [rng.integers(0, len(units), len(units)) for _ in range(n_boot)]
    for m in models:
        rs = results[m]
        cat, arch = REGISTRY[m]
        rm = mean_sd([r["test"]["rmse"] for r in rs])
        rmse_boot = [float(np.sqrt(SE[m][:, b].mean(1)).mean()) for b in boot_idx]
        registry.append({"model": m, "name": label(m), "category": cat, "architecture": arch,
                         "trainable_params": rs[0]["trainable_params"], "quantum_params": rs[0].get("quantum_params", 0),
                         "training": "Adam lr 0.01, batch 32, 10 epochs, best-validation epoch" if m not in
                         ("ridge", "random_forest") else f"closed form / fitted; hyper-parameters {rs[0].get('hyperparameters')}",
                         "dataset": "C-MAPSS FD001 (1,200 train / 400 val windows; 100 official test engines)",
                         "seeds": seeds})
        table.append({"model": m, "category": cat, "rmse": rm, "rmse_ci95": list(np.percentile(rmse_boot, [2.5, 97.5])),
                      "mae": mean_sd([r["test"]["mae"] for r in rs]), "r2": mean_sd([r["test"]["r2"] for r in rs]),
                      "val_rmse": mean_sd([r["val_rmse"] for r in rs]),
                      "train_s": mean_sd([r["train_seconds"] for r in rs]),
                      "params": rs[0]["trainable_params"]})
    # ---- Friedman (engines as blocks) and average ranks
    M = np.stack([engine_mse[m] for m in models], axis=1)                    # (engines, models)
    fr = sps.friedmanchisquare(*[M[:, j] for j in range(M.shape[1])])
    ranks = sps.rankdata(M, axis=1).mean(0)
    k, N = len(models), M.shape[0]
    iman_davenport = (N - 1) * fr.statistic / (N * (k - 1) - fr.statistic)
    p_id = float(sps.f.sf(iman_davenport, k - 1, (k - 1) * (N - 1)))
    R = np.stack([[r["test"]["rmse"] for r in sorted(results[m], key=lambda r: r["seed"])] for m in models], axis=1)
    fr_seed = sps.friedmanchisquare(*[R[:, j] for j in range(k)])
    seed_ranks = sps.rankdata(R, axis=1).mean(0)
    friedman = {"blocks": "100 official test engines (per-engine MSE averaged over seeds)", "n_blocks": int(N),
                "k_models": k, "chi2": float(fr.statistic), "p_value": float(fr.pvalue),
                "iman_davenport_F": float(iman_davenport), "iman_davenport_p": p_id,
                "average_rank": {m: float(r) for m, r in zip(models, ranks)},
                "seed_blocks": {"n_blocks": int(R.shape[0]), "chi2": float(fr_seed.statistic),
                                "p_value": float(fr_seed.pvalue),
                                "average_rank": {m: float(r) for m, r in zip(models, seed_ranks)}}}
    # ---- pairwise
    pairs = []
    for a, b in combinations(models, 2):
        c = stats.paired_rmse_difference(SE[a], np.ones_like(SE[a]), SE[b], np.ones_like(SE[b]), units, n_boot=n_boot)
        d = engine_mse[a] - engine_mse[b]
        c.update(a=a, b=b, rank_biserial=rank_biserial(d))
        pairs.append(c)
    stats.finalize(pairs)
    for c in pairs:
        c["holm_significant"] = bool(c["wilcoxon_p_holm"] < 0.05)
        c["practically_significant"] = bool(abs(c["rmse_diff"]) >= PRACTICAL_CYCLES)
    # ---- tables
    order = sorted(table, key=lambda r: r["rmse"][0])
    tdisp = [{"model": label(r["model"]), "category": r["category"], "test RMSE": fmt(*r["rmse"]),
              "95% CI (engines)": f"[{r['rmse_ci95'][0]:.2f}, {r['rmse_ci95'][1]:.2f}]", "MAE": fmt(*r["mae"]),
              "R²": fmt(r["r2"][0], r["r2"][1], 3), "val RMSE": fmt(*r["val_rmse"]),
              "avg rank (engines)": f"{friedman['average_rank'][r['model']]:.2f}",
              "avg rank (seeds)": f"{friedman['seed_blocks']['average_rank'][r['model']]:.2f}",
              "params": r["params"], "train s": fmt(r["train_s"][0], d=1)} for r in order]
    md_table = save_table(out, "ten_model_comparison", tdisp, [(k, k) for k in tdisp[0]])
    save_table(out, "model_registry", registry)
    pdisp = [{"A": label(c["a"]), "B": label(c["b"]), "ΔRMSE (A−B)": f"{c['rmse_diff']:+.2f}",
              "95% CI engines": f"[{c['bootstrap_ci95'][0]:+.2f}, {c['bootstrap_ci95'][1]:+.2f}]",
              "95% CI seeds": "—" if c["seed_t_ci95"][0] is None else
              f"[{c['seed_t_ci95'][0]:+.2f}, {c['seed_t_ci95'][1]:+.2f}]",
              "Wilcoxon p": f"{c['wilcoxon_p']:.2g}", "Holm p": f"{c['wilcoxon_p_holm']:.2g}",
              "rank-biserial": f"{c['rank_biserial']:+.2f}", "strict verdict": c["verdict"],
              "practical (≥1 cycle)": "yes" if c["practically_significant"] else "no"} for c in pairs]
    md_pairs = save_table(out, "pairwise_tests", pdisp, [(k, k) for k in pdisp[0]])
    fdisp = [{"test": "Friedman (blocks = 100 engines)", "statistic": f"χ² = {friedman['chi2']:.1f}",
              "df": k - 1, "p": f"{friedman['p_value']:.2g}"},
             {"test": "Iman–Davenport F (same blocks)", "statistic": f"F = {iman_davenport:.2f}",
              "df": f"{k - 1}, {(k - 1) * (N - 1)}", "p": f"{p_id:.2g}"},
             {"test": f"Friedman (blocks = {R.shape[0]} seeds)", "statistic": f"χ² = {fr_seed.statistic:.1f}",
              "df": k - 1, "p": f"{fr_seed.pvalue:.2g}"}]
    md_fr = save_table(out, "friedman", fdisp, [(k, k) for k in fdisp[0]])
    # ---- classification view of the same predictions: "fails within 30 cycles" (project definition)
    from ..quantum_models.seq_experiments import rul_accuracy_table
    accuracy = rul_accuracy_table({m: {str(r["seed"]): r["test_predictions"] for r in results[m]} for m in models},
                                  horizon=ACCURACY_HORIZON)
    adisp = [{"model": label(a["model"]), "accuracy": fmt(a["accuracy"], a["accuracy_std"], 3),
              "precision": fmt(a["precision"], a["precision_std"], 3), "recall": fmt(a["recall"], a["recall_std"], 3),
              "F1": fmt(a["f1"], a["f1_std"], 3), "ROC-AUC": fmt(a["roc_auc"], a["roc_auc_std"], 3),
              "false-alarm rate": fmt(a["false_alarm_rate"], a["false_alarm_rate_std"], 3),
              "within ±20 cycles": fmt(a["within_20"], a["within_20_std"], 3)} for a in accuracy]
    md_acc = save_table(out, "accuracy_table", adisp, [(k, k) for k in adisp[0]])
    figs = _plots(models, order, pairs, friedman, out)
    return {"name": NAME, "registry": registry, "table": table, "friedman": friedman, "pairs": pairs,
            "accuracy": accuracy, "accuracy_horizon": ACCURACY_HORIZON,
            "figures": figs, "markdown": {"table": md_table, "pairs": md_pairs, "friedman": md_fr, "accuracy": md_acc},
            "interpretation": _interpret(models, order, pairs, friedman)}


def _interpret(models, order, pairs, friedman) -> list[str]:
    best = order[0]["model"]
    out = [f"Lowest mean test RMSE: {label(best)} ({order[0]['rmse'][0]:.2f} cycles); "
           f"highest: {label(order[-1]['model'])} ({order[-1]['rmse'][0]:.2f}).",
           f"Friedman test over the 100 engines: χ² = {friedman['chi2']:.1f}, p = {friedman['p_value']:.2g} — "
           + ("the models do not all perform alike." if friedman["p_value"] < 0.05 else
              "no evidence that the models differ.")]
    for q in [m for m in models if m in QUANTUM]:
        twin = "c_" + q[2:]
        c = next((c for c in pairs if {c["a"], c["b"]} == {q, twin}), None)
        if c:
            sign = 1 if c["a"] == q else -1
            out.append(f"{label(q)} vs its classical twin: ΔRMSE = {sign * c['rmse_diff']:+.2f} cycles; "
                       f"{'statistically significant' if c['significant'] else 'not statistically significant'} "
                       f"(strict rule), {'practically relevant' if c['practically_significant'] else 'below the 1-cycle practical threshold'}.")
    qc = [c for c in pairs if (c["a"] in QUANTUM) != (c["b"] in QUANTUM)]          # quantum vs classical pairs only
    q_better = [c for c in qc if c["significant"] and ((c["a"] in QUANTUM) == (c["rmse_diff"] < 0))]
    c_better = [c for c in qc if c["significant"] and ((c["a"] in QUANTUM) != (c["rmse_diff"] < 0))]
    fmt_pairs = lambda cs: "; ".join(f"{label(c['a'])} vs {label(c['b'])}" for c in cs)       # noqa: E731
    out.append(f"Quantum-vs-classical pairs ({len(qc)}): quantum model significantly better (strict rule) in "
               f"{len(q_better)}" + (f" ({fmt_pairs(q_better)})" if q_better else "") + f"; classical model "
               f"significantly better in {len(c_better)}" + (f" ({fmt_pairs(c_better)})" if c_better else "") + ".")
    qq = [c for c in pairs if c["a"] in QUANTUM and c["b"] in QUANTUM and c["significant"]]
    if qq:
        out.append("Among the quantum models themselves, significant differences: " + fmt_pairs(qq) + ".")
    return out


def _plots(models, order, pairs, friedman, out: Path) -> list[str]:
    p = plt()
    figs = []
    names = [r["model"] for r in order]
    fig, ax = p.subplots(figsize=(7.5, 4))
    y = np.arange(len(order))[::-1]
    for yi, r in zip(y, order):
        col = "#d98c00" if r["model"] in QUANTUM else "#2a9d8f" if r["category"] == "classical twin" else "#5c677d"
        ax.errorbar(r["rmse"][0], yi, xerr=[[r["rmse"][0] - r["rmse_ci95"][0]], [r["rmse_ci95"][1] - r["rmse"][0]]],
                    fmt="o", color=col, capsize=3)
    ax.set_yticks(y, [label(n) for n in names])
    ax.set(xlabel="test RMSE (cycles): mean over seeds, 95 % engine-bootstrap CI",
           title="Ten models on C-MAPSS FD001\n(orange = quantum, teal = classical twin, grey = other classical)")
    fig.tight_layout()
    fig.savefig(out / "figures" / "rmse_confidence_intervals.png")
    p.close(fig)
    figs.append("figures/rmse_confidence_intervals.png")
    ar = friedman["average_rank"]
    srt = sorted(ar, key=ar.get)
    fig, ax = p.subplots(figsize=(7.5, 3.6))
    ax.barh(range(len(srt))[::-1], [ar[m] for m in srt],
            color=["#d98c00" if m in QUANTUM else "#5c677d" for m in srt])
    ax.set_yticks(range(len(srt))[::-1], [label(m) for m in srt])
    ax.set(xlabel="average rank over the 100 engines (1 = lowest error)",
           title=f"Model ranking (Friedman χ² = {friedman['chi2']:.1f}, p = {friedman['p_value']:.2g})")
    fig.tight_layout()
    fig.savefig(out / "figures" / "model_ranking.png")
    p.close(fig)
    figs.append("figures/model_ranking.png")
    k = len(names)
    S = np.full((k, k), np.nan)
    for c in pairs:
        i, j = names.index(c["a"]), names.index(c["b"])
        S[i, j] = c["rmse_diff"]
        S[j, i] = -c["rmse_diff"]
    fig, ax = p.subplots(figsize=(8, 6.5))
    lim = np.nanmax(np.abs(S))
    im = ax.imshow(S, cmap="RdBu_r", vmin=-lim, vmax=lim)
    for c in pairs:
        i, j = names.index(c["a"]), names.index(c["b"])
        mark = "**" if c["significant"] else ("*" if c["holm_significant"] else "")
        for (a, b) in ((i, j), (j, i)):
            ax.text(b, a, f"{S[a, b]:+.1f}{mark}", ha="center", va="center", fontsize=6.5)
    ax.set_xticks(range(k), [label(n) for n in names], rotation=40, ha="right", fontsize=7)
    ax.set_yticks(range(k), [label(n) for n in names], fontsize=7)
    fig.colorbar(im, label="RMSE(row) − RMSE(column), cycles")
    ax.set_title("Pairwise RMSE differences (row − column)\n* Holm p < 0.05 · ** strict rule: Holm p < 0.05 and "
                 "engine and seed CIs exclude 0", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "figures" / "significance_matrix.png")
    p.close(fig)
    figs.append("figures/significance_matrix.png")
    return figs
