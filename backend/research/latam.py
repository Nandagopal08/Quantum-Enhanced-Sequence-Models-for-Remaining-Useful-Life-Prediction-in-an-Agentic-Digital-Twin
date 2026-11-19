"""Latin-American sequential dataset comparison (Quantum LSTM vs classical models), see ``latam_data`` for sources.

Per dataset and domain (ONS load: the four subsystems; ONS hydro: three plants; 3W: one domain) each model is trained
with the same seeds on the domain's chronological training split, selects its checkpoint on the validation split and is
evaluated on the test split. Every trained model is also evaluated on the test split of the *other* domains of the same
dataset (identical feature definitions and target, each domain scaled with its own training-period statistics) — the
cross-domain generalisation matrix. No transfer between different datasets is attempted (features/targets differ).

Statistics: test windows of one series overlap in time and are strongly autocorrelated, so they are **not** treated as
independent samples. Model differences are reported per seed (mean ± SD over seeds and the number of seeds in which the
sign agrees); no window-level p-values are computed.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from ..quantum_models import seq_experiments as sx
from ..quantum_models.qseq import SeqModelConfig, build_model
from .common import (current_rss_mb, fmt, label, mark_latest, mean_sd, model_bytes, new_experiment_dir, plt,
                     run_specs, save_table, write_json)
from .latam_data import DATASETS, PREP_VERSION, load_arrays, load_meta, prep_version, prepare
from .models import build_torch_rnn

NAME = "latin_america_dataset_comparison"


# ---------------------------------------------------------------- metrics


def _reg_metrics(y, p, unit_scale: float, offset: float = 0.0, mape: bool = False) -> dict:
    yt, yp = y * unit_scale + offset, p * unit_scale + offset
    e = yp - yt
    out = {"rmse": float(np.sqrt(np.mean(e ** 2))), "mae": float(np.mean(np.abs(e))),
           "r2": float(1 - np.sum(e ** 2) / np.sum((yt - yt.mean()) ** 2)), "n": int(len(y))}
    if mape:
        out["mape"] = float(np.mean(np.abs(e) / np.abs(yt)) * 100)
    return out


def _cls_metrics(y, prob) -> dict:
    from ..classical_models.metrics import classification_metrics

    c = classification_metrics(y.astype(int), prob, threshold=0.5)
    pred = (prob >= 0.5).astype(int)
    tpr = pred[y == 1].mean() if (y == 1).any() else np.nan
    tnr = 1 - pred[y == 0].mean() if (y == 0).any() else np.nan
    c["balanced_accuracy"] = float(np.nanmean([tpr, tnr]))
    return c


def evaluate(meta: dict, dom_meta: dict, X, y, predict) -> dict:
    p = predict(X)
    sc = dom_meta["scale"]
    if meta["task_type"] == "classification":
        return _cls_metrics(y, p)
    if meta["name"] == "ons_load":
        return _reg_metrics(y, p, sc["std"], sc["mean"], mape=True)
    return _reg_metrics(y, p, 100 * sc["std"])            # hydro: level change in cm


def baselines(meta: dict, dom_meta: dict, X, y) -> dict:
    """Naive references computed on the same test windows (not trained models)."""
    sc = dom_meta["scale"]
    if meta["task_type"] == "classification":
        return {"always_event": _cls_metrics(y, np.ones(len(y))), "always_normal": _cls_metrics(y, np.zeros(len(y)))}
    if meta["name"] == "ons_load":
        return {"persistence": _reg_metrics(y, X[:, -1, 0], sc["std"], sc["mean"], mape=True),
                "same_hour_previous_day": _reg_metrics(y, X[:, 0, 0], sc["std"], sc["mean"], mape=True)}
    return {"no_change": _reg_metrics(y, np.zeros(len(y)), 100 * sc["std"])}


# ---------------------------------------------------------------- one run (worker process)


def run_task(spec: dict) -> dict:
    ds, dom, name, seed = spec["dataset"], spec["domain"], spec["model"], int(spec["seed"])
    tc = {"epochs": 10, "lr": 0.01, "batch": 32, "hidden": 8, "n_qubits": 4, "layers": 2, **(spec.get("cfg") or {})}
    A, meta = load_arrays(ds), load_meta(ds)
    D = A[dom]
    clf = meta["task_type"] == "classification"
    F = D["train"]["X"].shape[-1]
    rss_base = current_rss_mb()
    t0 = time.time()
    history, best_epoch = None, None
    if name in ("q_lstm", "c_lstm"):
        model = build_model(SeqModelConfig(name=name, n_features=F, n_out=1, task="regression", window=D["train"]["X"].shape[1],
                                           n_qubits=tc["n_qubits"], layers=tc["layers"], hidden=tc["hidden"]), seed=seed)
    elif name == "lstm":
        model = build_torch_rnn("lstm", F, tc["hidden"], 1, seed)
    elif name == "ridge":
        model = None
    else:
        raise ValueError(name)
    if model is not None:
        Xtr, ytr = sx._t(D["train"]["X"]), sx._t(D["train"]["y"])
        lossf = torch.nn.functional.binary_cross_entropy_with_logits if clf else torch.nn.functional.mse_loss

        def batches(rng):
            return [(lambda b=b: lossf(model(Xtr[b]), ytr[b])) for b in sx._minibatches(len(Xtr), tc["batch"], rng)]

        def raw(X):
            with torch.no_grad():
                return np.concatenate([model(sx._t(X[i:i + 512])).numpy() for i in range(0, len(X), 512)])

        def val():
            r = raw(D["val"]["X"])
            yv = D["val"]["y"]
            if clf:
                return float(torch.nn.functional.binary_cross_entropy_with_logits(sx._t(r), sx._t(yv)))
            return float(np.sqrt(np.mean((r - yv) ** 2)))

        fit = sx._train(model, batches, val, tc["epochs"], tc["lr"], seed, sx._NullLogger(), lambda *a: None, name)
        history, best_epoch, best_val = fit["history"], fit["best_epoch"], fit["best_val"]
        predict = (lambda X: 1 / (1 + np.exp(-raw(X)))) if clf else raw
        params = int(sum(p.numel() for p in model.parameters()))
        qparams = model.describe().get("quantum_params", 0) if hasattr(model, "describe") else 0
        size = model_bytes(model)
    else:
        from sklearn.linear_model import LogisticRegression, Ridge

        flat = lambda X: X.reshape(len(X), -1)                                    # noqa: E731
        best = None
        for c in (0.01, 0.1, 1.0, 10.0):
            m = (LogisticRegression(C=c, max_iter=2000) if clf else Ridge(alpha=c)).fit(flat(D["train"]["X"]), D["train"]["y"])
            pv = m.predict_proba(flat(D["val"]["X"]))[:, 1] if clf else m.predict(flat(D["val"]["X"]))
            yv = D["val"]["y"]
            score = (-np.mean(yv * np.log(np.clip(pv, 1e-9, 1)) + (1 - yv) * np.log(np.clip(1 - pv, 1e-9, 1))) if clf
                     else np.sqrt(np.mean((pv - yv) ** 2)))
            if best is None or score < best[1]:
                best = (m, score)
        sk, best_val = best
        predict = (lambda X: sk.predict_proba(flat(X))[:, 1]) if clf else (lambda X: sk.predict(flat(X)))
        params, qparams, size = int(np.size(sk.coef_) + 1), 0, model_bytes(sk)
    train_s = time.time() - t0
    predict(D["test"]["X"][:8])
    t1 = time.perf_counter()
    p_own = predict(D["test"]["X"])
    infer_s = time.perf_counter() - t1
    tests = {d: evaluate(meta, meta["domains"][d], A[d]["test"]["X"], A[d]["test"]["y"], predict) for d in A}
    return {"dataset": ds, "domain": dom, "model": name, "seed": seed, "task_type": meta["task_type"],
            "test": tests[dom], "cross_domain": tests, "val_score": float(best_val), "history": history,
            "best_epoch": best_epoch, "train_seconds": round(train_s, 2), "inference_seconds": infer_s,
            "n_test": int(len(D["test"]["y"])), "trainable_params": params, "quantum_params": qparams,
            "model_bytes": size, "rss_after_data_mb": rss_base,
            "predictions_head": {"y": D["test"]["y"][:500].tolist(), "p": p_own[:500].tolist()}}


# ---------------------------------------------------------------- experiment


def run(config: dict, workers: int, progress=None) -> dict:
    import os

    progress = progress or print
    quick = os.environ.get("QADT_RESEARCH_QUICK") == "1"
    metas = {}
    for ds, dcfg in config["datasets"].items():
        progress(f"preparing {ds} (downloads only missing files)")
        metas[ds] = prepare(ds, dcfg, progress)
    tc = dict(config.get("train", {}))
    if quick:
        tc["epochs"] = 1
    specs = []
    for ds, meta in metas.items():
        doms = list(meta["domains"])[:1] if quick else list(meta["domains"])
        for dom in doms:
            for m in config["models"]:
                for s in config["seeds"]:
                    sp = {"task": "latam", "dataset": ds, "domain": dom, "model": m, "seed": int(s), "cfg": tc}
                    if prep_version(ds) != PREP_VERSION:              # preprocessing changed → distinct cached runs
                        sp["prep"] = prep_version(ds)
                    specs.append(sp)
    res = run_specs(specs, workers=workers, label=NAME, progress=progress)
    exp_id, out = new_experiment_dir(NAME)
    summary = analyse([r for r in res if r], metas, config, out)
    summary.update(experiment_id=exp_id, config=config, n_runs=len(specs), n_completed=sum(1 for r in res if r))
    write_json(out / "summary.json", summary)
    write_json(out / "config.json", config)
    if all(res):
        mark_latest(NAME, out)
    return summary


def _main_metric(task_type: str) -> tuple[str, str, bool]:
    return ("f1", "F1", False) if task_type == "classification" else ("rmse", "RMSE", True)


def analyse(res: list[dict], metas: dict, config: dict, out: Path) -> dict:
    # ---- dataset information
    info, stats_rows = [], []
    for ds, m in metas.items():
        info.append({"dataset": ds, "title": m["title"], "country": m["country"], "publisher": m["publisher"],
                     "license": m["license"], "source": m["source"], "files": m["files"], "citation": m["citation"],
                     "domain": m["domain"], "sampling": m["sampling"], "task": m["task"], "labels": m["labels"]})
        for dom, dm in m["domains"].items():
            stats_rows.append({"dataset": ds, "domain": dom, "features": m["n_features"], "window": m["window"],
                               "train windows": dm["n_train"], "val windows": dm["n_val"], "test windows": dm["n_test"],
                               "period": " → ".join(str(x)[:10] for x in m["stats"]["period"]),
                               "downloaded MB": round(m["stats"]["download_bytes"] / 1e6, 1),
                               "event share (train/val/test)": "—" if not dm.get("positive_share") else
                               "/".join(f"{dm['positive_share'][k]:.2f}" for k in ("train", "val", "test"))})
    md_info = save_table(out, "dataset_information", info, [(k, k) for k in ("dataset", "country", "publisher", "license",
                                                                                  "source", "sampling", "task")])
    md_stats = save_table(out, "dataset_statistics", stats_rows, [(k, k) for k in stats_rows[0]])
    # ---- performance per dataset / domain / model
    perf = []
    for ds, meta in metas.items():
        key, mname, lower = _main_metric(meta["task_type"])
        for dom in meta["domains"]:
            rr = [r for r in res if r["dataset"] == ds and r["domain"] == dom]
            if not rr:
                continue
            first = rr[0]
            base = baselines_from(first)
            for m in config["models"]:
                mr = [r for r in rr if r["model"] == m]
                if not mr:
                    continue
                row = {"dataset": ds, "domain": dom, "model": m, "n_seeds": len(mr),
                       "params": mr[0]["trainable_params"], "train_s": mean_sd([r["train_seconds"] for r in mr])}
                for k in mr[0]["test"]:
                    if isinstance(mr[0]["test"][k], (int, float)) and k not in ("n", "positives", "threshold"):
                        row[k] = mean_sd([r["test"][k] for r in mr])
                perf.append(row)
            for bname, bm in base.items():
                perf.append({"dataset": ds, "domain": dom, "model": bname, "n_seeds": 0, "params": 0,
                             "train_s": (None, None), **{k: (v, None) for k, v in bm.items()
                                                         if isinstance(v, (int, float)) and k not in ("n", "positives", "threshold")}})
    pdisp = []
    for r in perf:
        meta = metas[r["dataset"]]
        if meta["task_type"] == "classification":
            cols = {"accuracy": 3, "precision": 3, "recall": 3, "f1": 3, "roc_auc": 3, "balanced_accuracy": 3}
        elif r["dataset"] == "ons_load":
            cols = {"rmse": 0, "mae": 0, "mape": 2, "r2": 4}
        else:
            cols = {"rmse": 2, "mae": 2, "r2": 3}
        name = "Logistic regression" if (r["model"] == "ridge" and meta["task_type"] == "classification") else label(r["model"])
        rec = {"dataset": r["dataset"], "domain": r["domain"], "model": name, "seeds": r["n_seeds"] or "—"}
        for k, dgt in cols.items():
            v = r.get(k, (None, None))
            rec[k] = fmt(v[0], v[1], dgt) if v[0] is not None else "—"
        rec["params"] = r["params"] or "—"
        rec["train s"] = fmt(r["train_s"][0], d=1)
        pdisp.append(rec)
    md_perf = {}
    for ds in metas:
        rows = [p for p in pdisp if p["dataset"] == ds]
        md_perf[ds] = save_table(out, f"performance_{ds}", rows, [(k, k) for k in rows[0] if k != "dataset"])
    # ---- quantum vs classical, per seed
    qc = []
    for ds, meta in metas.items():
        key, mname, lower = _main_metric(meta["task_type"])
        for dom in meta["domains"]:
            for other in ("c_lstm", "lstm", "ridge"):
                pairs = []
                for s in config["seeds"]:
                    a = next((r for r in res if (r["dataset"], r["domain"], r["model"], r["seed"]) == (ds, dom, "q_lstm", s)), None)
                    b = next((r for r in res if (r["dataset"], r["domain"], r["model"], r["seed"]) == (ds, dom, other, s)), None)
                    if a and b and a["test"].get(key) is not None and b["test"].get(key) is not None:
                        pairs.append(a["test"][key] - b["test"][key])
                if pairs:
                    better = sum(1 for p in pairs if (p < 0 if lower else p > 0))
                    qc.append({"dataset": ds, "domain": dom, "vs": other, "metric": mname,
                               "difference (Q-LSTM − other)": fmt(*mean_sd(pairs), d=3),
                               "Q-LSTM better in seeds": f"{better}/{len(pairs)}"})
    md_qc = save_table(out, "quantum_vs_classical", qc, [(k, k) for k in qc[0]] if qc else None)
    # ---- cross-domain matrices
    cross = {}
    for ds, meta in metas.items():
        doms = list(meta["domains"])
        if len(doms) < 2:
            continue
        key, mname, lower = _main_metric(meta["task_type"])
        for m in config["models"]:
            M = np.full((len(doms), len(doms)), np.nan)
            for i, tr in enumerate(doms):
                for j, te in enumerate(doms):
                    v = [r["cross_domain"][te][key] for r in res if r["dataset"] == ds and r["domain"] == tr and r["model"] == m]
                    if v:
                        M[i, j] = float(np.mean(v))
            cross[f"{ds}|{m}"] = {"domains": doms, "matrix": M.tolist(), "metric": mname}
    cdisp = []
    for k, v in cross.items():
        ds, m = k.split("|")
        M = np.array(v["matrix"])
        for j, te in enumerate(v["domains"]):
            own = M[j, j]
            others = [M[i, j] for i in range(len(v["domains"])) if i != j and not np.isnan(M[i, j])]
            if others and not np.isnan(own):
                cdisp.append({"dataset": ds, "model": label(m), "test domain": te, f"in-domain {v['metric']}": f"{own:.3f}",
                              f"transferred {v['metric']} (mean of other domains)": f"{np.mean(others):.3f}",
                              "relative change": f"{100 * (np.mean(others) - own) / own:+.1f}%"})
    md_cross = save_table(out, "cross_domain_generalisation", cdisp, [(k, k) for k in cdisp[0]] if cdisp else None)
    figs = _plots(res, metas, perf, cross, config, out)
    return {"name": NAME, "datasets": info, "statistics": stats_rows, "performance": perf, "quantum_vs_classical": qc,
            "cross_domain": cross, "figures": figs,
            "markdown": {"info": md_info, "stats": md_stats, "performance": md_perf, "quantum_vs_classical": md_qc,
                         "cross": md_cross},
            "metas": {ds: {k: v for k, v in m.items() if k not in ("series", "distribution", "example", "domains")}
                      for ds, m in metas.items()},
            "interpretation": _interpret(qc, cdisp) + _vs_naive(perf, metas, config)}


def baselines_from(run: dict) -> dict:
    ds, dom = run["dataset"], run["domain"]
    A, meta = load_arrays(ds), load_meta(ds)
    return baselines(meta, meta["domains"][dom], A[dom]["test"]["X"], A[dom]["test"]["y"])


def _vs_naive(perf, metas, config) -> list[str]:
    """Does the best trained model beat the best naive reference on the same test windows?"""
    out = []
    for ds, meta in metas.items():
        key, mname, lower = _main_metric(meta["task_type"])
        for dom in meta["domains"]:
            rows = [r for r in perf if r["dataset"] == ds and r["domain"] == dom and r.get(key, (None,))[0] is not None]
            trained = [r for r in rows if r["model"] in config["models"]]
            naive = [r for r in rows if r["model"] not in config["models"]]
            if not trained or not naive:
                continue
            pick = min if lower else max
            bt, bn = pick(trained, key=lambda r: r[key][0]), pick(naive, key=lambda r: r[key][0])
            beats = bt[key][0] < bn[key][0] if lower else bt[key][0] > bn[key][0]
            q = next((r for r in trained if r["model"] == "q_lstm"), None)
            q_beats = q and (q[key][0] < bn[key][0] if lower else q[key][0] > bn[key][0])
            nm = lambda m: "logistic regression" if (m == "ridge" and meta["task_type"] == "classification") else label(m)  # noqa: E731
            out.append(f"{ds}/{dom}: best trained model {nm(bt['model'])} ({mname} {bt[key][0]:.3g}) "
                       f"{'beats' if beats else 'does NOT beat'} the best naive reference {bn['model']} "
                       f"({bn[key][0]:.3g}); Quantum LSTM {'beats' if q_beats else 'does not beat'} it.")
    return out


def _interpret(qc, cdisp) -> list[str]:
    out = []
    for vs in ("c_lstm", "lstm", "ridge"):
        rows = [r for r in qc if r["vs"] == vs]
        if rows:
            wins = sum(int(r["Q-LSTM better in seeds"].split("/")[0]) for r in rows)
            tot = sum(int(r["Q-LSTM better in seeds"].split("/")[1]) for r in rows)
            out.append(f"Quantum LSTM better than {label(vs)} in {wins} of {tot} (dataset, domain, seed) comparisons.")
    return out


def _plots(res, metas, perf, cross, config, out: Path) -> list[str]:
    p = plt()
    figs = []
    fig, axes = p.subplots(1, 3, figsize=(13, 3.4))
    if "ons_load" in metas:
        for d, s in metas["ons_load"].get("series", {}).items():
            axes[0].plot(s, lw=0.8, label=d)
        axes[0].set(title="ONS hourly load, last 14 days of 2023", xlabel="hour", ylabel="MWmed")
        axes[0].legend(fontsize=7)
    if "ons_hydro" in metas:
        for d, s in metas["ons_hydro"].get("series", {}).items():
            s = np.asarray(s, float)
            axes[1].plot(s - np.nanmean(s), lw=0.8, label=d)
        axes[1].set(title="ONS upstream reservoir level, last 30 days (minus mean)", xlabel="hour", ylabel="m")
        axes[1].legend(fontsize=7)
    if "petrobras_3w" in metas:
        ex = metas["petrobras_3w"].get("example")
        if ex:
            v, lab = np.asarray(ex["values"], float), np.asarray(ex["label"], float)
            axes[2].plot(v, lw=0.8, color="#264653")
            ax2 = axes[2].twinx()
            ax2.fill_between(range(len(lab)), 0, (lab > 0).astype(float), color="#e76f51", alpha=0.2, step="mid")
            ax2.set_yticks([])
            axes[2].set(title=f"3W {ex['file'][:10]} {ex['variable']} (shaded = event label)", xlabel="minute")
    fig.tight_layout()
    fig.savefig(out / "figures" / "time_series_examples.png")
    p.close(fig)
    figs.append("figures/time_series_examples.png")
    if "ons_load" in metas and metas["ons_load"].get("distribution"):
        fig, ax = p.subplots(figsize=(6, 3.2))
        for d, (cnt, edges) in metas["ons_load"]["distribution"].items():
            e = np.asarray(edges)
            ax.step((e[:-1] + e[1:]) / 2, np.asarray(cnt) / np.sum(cnt), where="mid", label=d)
        ax.set(title="Load distribution per subsystem (2016–2023)", xlabel="MWmed", ylabel="share of hours")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "figures" / "feature_distributions.png")
        p.close(fig)
        figs.append("figures/feature_distributions.png")
    # performance bars
    fig, axes = p.subplots(1, len(metas), figsize=(4.4 * len(metas), 3.6))
    for ax, (ds, meta) in zip(np.atleast_1d(axes), metas.items()):
        key, mname, lower = _main_metric(meta["task_type"])
        doms = list(meta["domains"])
        models = config["models"]
        w = 0.8 / len(models)
        for k, m in enumerate(models):
            vals = [next((r[key] for r in perf if r["dataset"] == ds and r["domain"] == d and r["model"] == m), (np.nan, 0))
                    for d in doms]
            ax.bar(np.arange(len(doms)) + k * w, [v[0] for v in vals], w, yerr=[v[1] or 0 for v in vals], capsize=2,
                   label=label(m), color={"q_lstm": "#d98c00", "c_lstm": "#2a9d8f", "lstm": "#5c677d"}.get(m, "#a8b0bd"))
        ax.set_xticks(np.arange(len(doms)) + 0.4 - w / 2, doms, fontsize=7)
        unit = {"ons_load": "MWmed", "ons_hydro": "cm"}.get(ds, "")
        ax.set(title=ds, ylabel=f"test {mname} {unit}")
    np.atleast_1d(axes)[0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(out / "figures" / "per_dataset_performance.png")
    p.close(fig)
    figs.append("figures/per_dataset_performance.png")
    cks = [k for k in cross if k.split("|")[1] in ("q_lstm", "lstm")]
    if cks:
        fig, axes = p.subplots(1, len(cks), figsize=(3.6 * len(cks), 3.4))
        for ax, k in zip(np.atleast_1d(axes), cks):
            v = cross[k]
            M = np.array(v["matrix"])
            R = M / np.diag(M)[None, :]                # relative to the in-domain model of the test domain
            im = ax.imshow(R, cmap="Reds", vmin=1, vmax=max(1.5, np.nanmax(R)))
            for i in range(len(R)):
                for j in range(len(R)):
                    ax.text(j, i, f"{R[i, j]:.2f}", ha="center", va="center", fontsize=7)
            ax.set_xticks(range(len(v["domains"])), v["domains"], rotation=30, fontsize=7)
            ax.set_yticks(range(len(v["domains"])), v["domains"], fontsize=7)
            ax.set(title=f"{k.split('|')[0]} · {label(k.split('|')[1])}", xlabel="test domain", ylabel="trained on")
        fig.suptitle(f"Cross-domain {v['metric']} relative to the in-domain model (1.00 = no loss)")
        fig.tight_layout()
        fig.savefig(out / "figures" / "cross_domain_heatmaps.png")
        p.close(fig)
        figs.append("figures/cross_domain_heatmaps.png")
    return figs
