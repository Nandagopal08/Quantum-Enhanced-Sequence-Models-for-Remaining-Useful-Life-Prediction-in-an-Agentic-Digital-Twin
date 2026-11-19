"""Missing-data percentage × mechanism × imputation-method comparison on C-MAPSS FD001.

Data: the evaluation windows of the main benchmark (400 windows from 93 held-out *test* engines, standardised sensor
units) for imputation accuracy, and the 100 official test windows for downstream RUL. C-MAPSS is complete, so the
true value behind every removed reading is known; errors are computed **only on removed values**.

Mechanisms (rates 10–50 %, the same mask for every method in a condition):

* ``mcar``  – each reading removed independently (the benchmark's seeded masks, identical to the published run).
* ``block`` – contiguous sensor outages (the benchmark's seeded masks).
* ``mar``   – missing at random: one *driver* sensor (the first sensor, always observed) controls the probability that
  every other sensor is missing at the same time step: p = sigmoid(a + 1.5·z_driver), with ``a`` calibrated by bisection
  so that the overall missing rate (all channels, driver included) equals the target. Missingness depends only on an
  observed value, which is the definition of MAR. The learned imputers were trained on MCAR/outage masks only, so MAR is
  out of their training distribution (stated, not hidden).

MNAR is not implemented: no defensible, documented MNAR mechanism for these sensors is available.

Methods: ``zero`` (0 in standardised units — with this preprocessing ≈ the training mean, so it is close to ``mean``
by construction), ``mean`` and ``median`` (per-sensor statistics of the *training* engines), ``mice`` (scikit-learn
IterativeImputer, BayesianRidge, 10 rounds; each time step is a row with the sensor values at t, t−1 and t+1 so the
chained equations see temporal context; fitted on the *training* windows masked with the same mechanism and rate —
no validation/test data), ``locf`` and ``linear`` (existing baselines), and the six learned imputers of the benchmark
(per seed, trained earlier on training engines only). Observed values are always kept; imputed values are not clipped.

Downstream: the 100 test windows are masked with the same mechanism/rate, imputed by each method and passed to the
saved RUL models of the same seed (Quantum LSTM, LSTM twin, Transformer twin); degradation = RUL RMSE − RUL RMSE on
complete data.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..classical_models.metrics import regression_metrics
from ..missing_data import impute_baseline
from ..missing_data.masks import make_mask
from ..quantum_models import seq_experiments as sx
from ..quantum_models import stats
from ..quantum_models.qseq import SEQ_MODELS, model_from_state
from ..storage.artifacts import load_model
from .common import fmt, label, mark_latest, mean_sd, new_experiment_dir, plt, run_specs, save_table, write_json

NAME = "missing_data_comparison"
MECHANISMS = ("mcar", "mar", "block")
SIMPLE = ("zero", "mean", "median", "mice", "locf", "linear")
LEARNED = SEQ_MODELS
RUL_MODELS = ("q_lstm", "c_lstm", "c_transformer")


# ---------------------------------------------------------------- masks


def mar_mask(x: np.ndarray, rate: float, rng: np.random.Generator, driver: int = 0, strength: float = 1.5) -> np.ndarray:
    """MAR mask (1 = observed): channel ``driver`` always observed; other channels missing with probability
    sigmoid(a + strength·x[..., driver]); ``a`` calibrated so the expected overall rate equals ``rate``."""
    N, T, C = x.shape
    target = rate * C / (C - 1)                      # rate over non-driver channels
    if not 0 <= target < 1:
        raise ValueError("rate too high for MAR with one always-observed driver")
    z = np.clip(x[..., driver], -6, 6)

    def mean_p(a):
        return float(np.mean(1 / (1 + np.exp(-(a + strength * z)))))

    lo, hi = -30.0, 30.0
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if mean_p(mid) < target else (lo, mid)
    p = 1 / (1 + np.exp(-((lo + hi) / 2 + strength * z)))            # (N, T)
    miss = rng.random((N, T, C)) < p[..., None]
    miss[..., driver] = False
    return (~miss).astype(float)


def condition_masks(seed: int, rate: float, mech: str, d: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(eval mask, test mask, training mask for fitting MICE). MCAR/block eval+test masks are the published ones."""
    if mech in ("mcar", "block"):
        ev, te = sx.evaluation_masks(seed, rate, mech, d["X_eval"].shape, d["X_test"].shape)
        rng = np.random.default_rng(seed * 1000 + int(round(rate * 100)) + 503 + (17 if mech == "block" else 0))
        tr = make_mask(d["X_train"].shape, rate, mech, rng)
    else:
        rng = np.random.default_rng(seed * 1000 + int(round(rate * 100)) + 31)
        ev, te = mar_mask(d["X_eval"], rate, rng), mar_mask(d["X_test"], rate, rng)
        tr = mar_mask(d["X_train"], rate, np.random.default_rng(seed * 1000 + int(round(rate * 100)) + 531))
    return ev, te, tr


# ---------------------------------------------------------------- MICE


def _rows(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    v = np.where(mask > 0, x, np.nan)
    prev = np.concatenate([np.full_like(v[:, :1], np.nan), v[:, :-1]], axis=1)
    nxt = np.concatenate([v[:, 1:], np.full_like(v[:, :1], np.nan)], axis=1)
    return np.concatenate([v, prev, nxt], axis=-1).reshape(-1, 3 * x.shape[-1])


def fit_mice(x_train: np.ndarray, mask_train: np.ndarray, seed: int):
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    from sklearn.impute import IterativeImputer
    from sklearn.linear_model import BayesianRidge

    imp = IterativeImputer(estimator=BayesianRidge(), max_iter=10, tol=1e-3, initial_strategy="mean",
                           random_state=seed, keep_empty_features=True)
    imp.fit(_rows(x_train, mask_train))
    return imp


def mice_impute(imp, x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    C = x.shape[-1]
    out = imp.transform(_rows(np.where(mask > 0, x, 0.0), mask))[:, :C].reshape(x.shape)
    return np.where(mask > 0, x, out)


# ---------------------------------------------------------------- one condition (runs in a worker process)


def evaluate_condition(spec: dict) -> dict:
    seed, rate, mech = int(spec["seed"]), float(spec["rate"]), spec["mechanism"]
    cfg = sx.SeqExperimentConfig(save_logs=False)
    d = sx.load_sequences(cfg)
    train_df = d["data"].train
    medians = train_df[d["sensors"]].to_numpy(float)
    medians = np.median(medians, axis=0)
    means = d["means"]
    ev_mask, te_mask, tr_mask = condition_masks(seed, rate, mech, d)
    mice = fit_mice(d["X_train"], tr_mask, seed)
    learned = {m: model_from_state(**_bundle(load_model("quantum_ai", f"qseq_impute_{m}_{cfg.subset}_s{seed}")))
               for m in LEARNED}
    rul = {m: model_from_state(**_bundle(load_model("quantum_ai", f"qseq_rul_{m}_{cfg.subset}_s{seed}")))
           for m in RUL_MODELS}

    def impute(method, x, mask):
        hidden = np.where(mask > 0, x, 0.0)            # no method can read the removed values
        if method == "zero":
            return np.where(mask > 0, x, 0.0)
        if method == "mean":
            return np.where(mask > 0, x, means[None, None, :])
        if method == "median":
            return np.where(mask > 0, x, medians[None, None, :])
        if method == "mice":
            return mice_impute(mice, hidden, mask)
        if method in ("locf", "linear"):
            return impute_baseline(method, hidden, mask, means)
        return sx.model_impute(learned[method], hidden, mask, means)

    out = {"seed": seed, "rate": rate, "mechanism": mech, "observed_missing_rate_eval": float(1 - ev_mask.mean()),
           "observed_missing_rate_test": float(1 - te_mask.mean()), "methods": {}, "downstream": {},
           "eval_units": d["eval_units"].tolist()}
    clean = {m: sx.predict_rul_windows(rul[m], d["X_test"], d["cap"]) for m in RUL_MODELS}
    out["complete_data_rul"] = {m: regression_metrics(d["y_test"], clean[m]) for m in RUL_MODELS}
    for method in SIMPLE + LEARNED:
        imp = impute(method, d["X_eval"], ev_mask)
        miss = ev_mask == 0
        e = imp[miss] - d["X_eval"][miss]
        se, n = sx.window_errors(d["X_eval"], imp, ev_mask)
        sd_true = float(np.std(d["X_eval"][miss]))
        out["methods"][method] = {"rmse": float(np.sqrt(np.mean(e ** 2))), "mae": float(np.mean(np.abs(e))),
                                  "nrmse": float(np.sqrt(np.mean(e ** 2)) / sd_true), "bias": float(np.mean(e)),
                                  "n_missing": int(miss.sum()), "se": se.round(8).tolist(), "n": n.astype(int).tolist()}
        imp_t = impute(method, d["X_test"], te_mask)
        out["downstream"][method] = {m: regression_metrics(d["y_test"], sx.predict_rul_windows(rul[m], imp_t, d["cap"]))
                                     for m in RUL_MODELS}
    return out


def _bundle(b: dict) -> dict:
    return {"config": b["config"], "state": b["state"]}


# ---------------------------------------------------------------- experiment


def specs_for(config: dict) -> list[dict]:
    return [{"task": "missing_eval", "model": "all", "seed": int(s), "rate": float(r), "mechanism": m}
            for m in config["mechanisms"] for r in config["rates"] for s in config["seeds"]]


def run(config: dict, workers: int, progress=None) -> dict:
    import os

    if os.environ.get("QADT_RESEARCH_QUICK") == "1":          # smoke test: one rate, one seed
        config = {**config, "rates": config["rates"][2:3], "seeds": config["seeds"][:1]}
    specs = specs_for(config)
    res = run_specs(specs, workers=min(workers, config.get("max_workers", 6)), label=NAME, progress=progress)
    exp_id, out = new_experiment_dir(NAME)
    summary = analyse([r for r in res if r], config, out)
    summary.update(experiment_id=exp_id, config=config, n_conditions=len(specs), n_completed=sum(1 for r in res if r))
    write_json(out / "summary.json", summary)
    write_json(out / "config.json", config)
    if all(res):
        mark_latest(NAME, out)
    return summary


def analyse(res: list[dict], config: dict, out: Path) -> dict:
    mechs, rates, methods = config["mechanisms"], config["rates"], list(SIMPLE + LEARNED)
    seeds = sorted({r["seed"] for r in res})
    rows = []
    for mech in mechs:
        for rate in rates:
            cond = [r for r in res if r["mechanism"] == mech and r["rate"] == rate]
            if not cond:
                continue
            for m in methods:
                g = lambda k: mean_sd([c["methods"][m][k] for c in cond])               # noqa: E731
                dn = {rm: mean_sd([c["downstream"][m][rm]["rmse"] for c in cond]) for rm in RUL_MODELS}
                cl = {rm: mean_sd([c["complete_data_rul"][rm]["rmse"] for c in cond]) for rm in RUL_MODELS}
                rows.append({"mechanism": mech, "rate": rate, "method": m, "n_seeds": len(cond),
                             "rmse": g("rmse"), "mae": g("mae"), "nrmse": g("nrmse"), "bias": g("bias"),
                             "observed_rate": mean_sd([c["observed_missing_rate_eval"] for c in cond])[0],
                             **{f"rul_rmse_{rm}": dn[rm] for rm in RUL_MODELS},
                             **{f"rul_degradation_{rm}": (dn[rm][0] - cl[rm][0], None) for rm in RUL_MODELS}})
    complete = {rm: mean_sd([c["complete_data_rul"][rm]["rmse"] for c in res if c["rate"] == rates[0]
                             and c["mechanism"] == mechs[0]]) for rm in RUL_MODELS}
    # best method per condition
    best = []
    for mech in mechs:
        for rate in rates:
            cr = [r for r in rows if r["mechanism"] == mech and r["rate"] == rate]
            if cr:
                b = min(cr, key=lambda r: r["rmse"][0])
                bd = min(cr, key=lambda r: r["rul_rmse_q_lstm"][0])
                bs = min([r for r in cr if r["method"] in SIMPLE], key=lambda r: r["rmse"][0])
                best.append({"mechanism": mech, "rate": rate, "best_imputation": b["method"], "rmse": b["rmse"][0],
                             "best_non_learned": bs["method"], "rmse_non_learned": bs["rmse"][0],
                             "best_downstream_q_lstm": bd["method"], "rul_rmse": bd["rul_rmse_q_lstm"][0]})
    # paired tests per condition: Friedman across methods (engine clusters), and three planned Wilcoxon comparisons
    tests = []
    for mech in mechs:
        for rate in rates:
            cond = sorted([r for r in res if r["mechanism"] == mech and r["rate"] == rate], key=lambda r: r["seed"])
            if len(cond) < 1:
                continue
            units = np.asarray(cond[0]["eval_units"])
            uniq, inv = np.unique(units, return_inverse=True)

            def cluster_mse(m):
                vals = []
                for c in cond:
                    S = np.zeros(len(uniq)); N = np.zeros(len(uniq))
                    np.add.at(S, inv, c["methods"][m]["se"]); np.add.at(N, inv, c["methods"][m]["n"])
                    vals.append(S / np.maximum(N, 1))
                return np.mean(vals, 0)

            from scipy import stats as sps
            Mx = np.stack([cluster_mse(m) for m in methods], 1)
            fr = sps.friedmanchisquare(*[Mx[:, j] for j in range(Mx.shape[1])])
            cr = [r for r in rows if r["mechanism"] == mech and r["rate"] == rate]
            best_learned = min([r for r in cr if r["method"] in LEARNED], key=lambda r: r["rmse"][0])["method"]
            fam = []
            for a, b in ((best_learned, "mice"), (best_learned, "linear"), ("mice", "linear")):
                c = stats.paired_rmse_difference([x["methods"][a]["se"] for x in cond], [x["methods"][a]["n"] for x in cond],
                                                 [x["methods"][b]["se"] for x in cond], [x["methods"][b]["n"] for x in cond],
                                                 units, n_boot=config.get("n_boot", 1000))
                fam.append({"mechanism": mech, "rate": rate, "a": a, "b": b, **c})
            stats.finalize(fam)
            for f in fam:
                f["friedman_chi2"], f["friedman_p"] = float(fr.statistic), float(fr.pvalue)
            tests.extend(fam)
    # ---- tables
    disp = [{"mechanism": r["mechanism"].upper(), "missing": f"{int(r['rate'] * 100)}%", "method": label(r["method"]),
             "imputation RMSE": fmt(*r["rmse"], d=3), "MAE": fmt(*r["mae"], d=3), "NRMSE": fmt(r["nrmse"][0], d=3),
             "bias": fmt(r["bias"][0], d=3), "RUL RMSE (Q-LSTM)": fmt(*r["rul_rmse_q_lstm"]),
             "RUL RMSE (LSTM twin)": fmt(*r["rul_rmse_c_lstm"]),
             "Δ vs complete (Q-LSTM)": f"{r['rul_degradation_q_lstm'][0]:+.2f}"} for r in rows]
    md_all = save_table(out, "imputation_all_conditions", disp, [(k, k) for k in disp[0]])
    save_table(out, "imputation_all_conditions_raw", [{k: (v[0] if isinstance(v, tuple) else v) for k, v in r.items()}
                                                      for r in rows])
    bdisp = [{"mechanism": b["mechanism"].upper(), "missing": f"{int(b['rate'] * 100)}%",
              "best imputer (RMSE)": f"{label(b['best_imputation'])} ({b['rmse']:.3f})",
              "best non-learned": f"{b['best_non_learned']} ({b['rmse_non_learned']:.3f})",
              "best for downstream RUL (Q-LSTM)": f"{label(b['best_downstream_q_lstm'])} ({b['rul_rmse']:.2f})"}
             for b in best]
    md_best = save_table(out, "best_method_per_condition", bdisp, [(k, k) for k in bdisp[0]])
    mech_rows = []
    for m in methods:
        rec = {"method": label(m)}
        for mech in mechs:
            v = [r["rmse"][0] for r in rows if r["method"] == m and r["mechanism"] == mech]
            rec[f"{mech.upper()} mean RMSE (10–50%)"] = f"{np.mean(v):.3f}" if v else "—"
        mech_rows.append(rec)
    md_mech = save_table(out, "mechanism_comparison", mech_rows, [(k, k) for k in mech_rows[0]])
    tdisp = [{"mechanism": t["mechanism"].upper(), "missing": f"{int(t['rate'] * 100)}%",
              "A vs B": f"{label(t['a'])} vs {t['b']}", "ΔRMSE": f"{t['rmse_diff']:+.4f}",
              "95% CI engines": f"[{t['bootstrap_ci95'][0]:+.4f}, {t['bootstrap_ci95'][1]:+.4f}]",
              "Holm p": f"{t['wilcoxon_p_holm']:.2g}", "verdict": t["verdict"],
              "Friedman p (all methods)": f"{t['friedman_p']:.2g}"} for t in tests]
    md_tests = save_table(out, "paired_tests", tdisp, [(k, k) for k in tdisp[0]] if tdisp else None)
    figs = _plots(rows, mechs, rates, methods, complete, out)
    return {"name": NAME, "seeds": seeds, "rows": rows, "best": best, "tests": tests, "complete_data_rul": complete,
            "figures": figs, "markdown": {"all": md_all, "best": md_best, "mechanisms": md_mech, "tests": md_tests},
            "interpretation": _interpret(rows, best, tests, mechs)}


def _interpret(rows, best, tests, mechs) -> list[str]:
    out = []
    for mech in mechs:
        bb = [b for b in best if b["mechanism"] == mech]
        if bb:
            winners = sorted({b["best_imputation"] for b in bb})
            out.append(f"{mech.upper()}: lowest imputation RMSE at 10–50 % by " + ", ".join(label(w) for w in winners) +
                       f"; best non-learned method(s): {', '.join(sorted({b['best_non_learned'] for b in bb}))}.")
    sig = [t for t in tests if t["b"] == "mice" and t["significant"]]
    out.append(f"Best learned imputer vs MICE: significantly different (strict rule) in {len(sig)} of "
               f"{sum(1 for t in tests if t['b'] == 'mice')} conditions "
               f"({sum(1 for t in sig if t['rmse_diff'] < 0)} in favour of the learned imputer).")
    return out


def _plots(rows, mechs, rates, methods, complete, out: Path) -> list[str]:
    p = plt()
    figs = []
    cmap = p.get_cmap("tab20")
    colors = {m: cmap(i) for i, m in enumerate(methods)}
    for metric, ylabel, fname in (("rmse", "imputation RMSE (standardised units)", "rate_vs_imputation_rmse.png"),
                                  ("rul_rmse_q_lstm", "downstream RUL RMSE, Quantum LSTM (cycles)", "rate_vs_downstream_rul.png")):
        fig, axes = p.subplots(1, len(mechs), figsize=(4.2 * len(mechs), 3.8), sharey=True)
        for ax, mech in zip(np.atleast_1d(axes), mechs):
            for m in methods:
                rr = sorted([r for r in rows if r["mechanism"] == mech and r["method"] == m], key=lambda r: r["rate"])
                if rr:
                    ax.errorbar([100 * r["rate"] for r in rr], [r[metric][0] for r in rr],
                                yerr=[r[metric][1] or 0 for r in rr], marker="o", ms=3, capsize=2, label=label(m),
                                color=colors[m], ls="--" if m in LEARNED and m.startswith("c_") else "-")
            if metric.startswith("rul"):
                ax.axhline(complete["q_lstm"][0], color="k", lw=0.8, ls=":", label="complete data")
            ax.set(title=mech.upper(), xlabel="missing (%)")
        np.atleast_1d(axes)[0].set_ylabel(ylabel)
        np.atleast_1d(axes)[-1].legend(fontsize=6, ncol=1, loc="upper left", bbox_to_anchor=(1.01, 1))
        fig.tight_layout()
        fig.savefig(out / "figures" / fname)
        p.close(fig)
        figs.append(f"figures/{fname}")
    fig, axes = p.subplots(1, len(mechs), figsize=(4.4 * len(mechs), 4.6))
    for ax, mech in zip(np.atleast_1d(axes), mechs):
        H = np.array([[next((r["rmse"][0] for r in rows if r["mechanism"] == mech and r["rate"] == rt and r["method"] == m),
                            np.nan) for rt in rates] for m in methods])
        im = ax.imshow(H, cmap="magma_r", aspect="auto")
        ax.set_xticks(range(len(rates)), [f"{int(100 * r)}%" for r in rates])
        ax.set_yticks(range(len(methods)), [label(m) for m in methods], fontsize=7)
        for i in range(H.shape[0]):
            for j in range(H.shape[1]):
                ax.text(j, i, f"{H[i, j]:.2f}", ha="center", va="center", fontsize=6,
                        color="w" if H[i, j] > np.nanmean(H) else "k")
        ax.set_title(f"{mech.upper()} imputation RMSE")
        fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout()
    fig.savefig(out / "figures" / "imputation_heatmap.png")
    p.close(fig)
    figs.append("figures/imputation_heatmap.png")
    return figs
