"""Training/evaluation tasks executed by :func:`backend.research.common.run_specs` in child processes.

``cmapss_rul`` — RUL on NASA C-MAPSS with the published protocol (``seq_experiments.load_sequences``: engine-level
train/validation split, scalers fitted on training engines, the official 100 test engines, RUL capped at 125).
The six quantum / twin models are trained by the published ``seq_experiments.train_rul`` unchanged; the standard
LSTM/GRU use the same training loop (optimizer, clipping, best-validation checkpoint); Ridge / random forest use the
same windows flattened. Spec: ``{"task": "cmapss_rul", "dataset": "FD001", "model": ..., "seed": ..., "cfg": {...}}``
where ``cfg`` overrides fields of :class:`SeqExperimentConfig`.
"""

from __future__ import annotations

import os
import time

import numpy as np
import torch

from ..classical_models.metrics import regression_metrics
from ..quantum_models import seq_experiments as sx
from ..quantum_models.qseq import SEQ_MODELS
from .common import current_rss_mb, model_bytes
from .models import FLAT_MODELS, TORCH_RNNS, build_torch_rnn, fit_flat_model, flat


def _quiet(*_):
    pass


def seq_config(spec: dict) -> sx.SeqExperimentConfig:
    return sx.SeqExperimentConfig(subset=spec.get("dataset", "FD001"), save_logs=False, **(spec.get("cfg") or {}))


def _predictions(d, pred):
    return [{"unit": int(u), "rul_true": float(t), "rul_true_uncapped": float(tu), "rul_pred": float(p)}
            for u, t, tu, p in zip(d["test_units"], d["y_test"], d["y_test_uncapped"], pred)]


def _timed_predict(predict, X, repeats: int = 3) -> tuple[np.ndarray, float]:
    predict(X[:4])                                  # warm-up
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        out = predict(X)
        times.append(time.perf_counter() - t)
    return out, float(np.median(times))


def cmapss_rul(spec: dict) -> dict:
    cfg = seq_config(spec)
    name, seed = spec["model"], int(spec["seed"])
    t_load = time.time()
    d = sx.load_sequences(cfg)
    load_s = time.time() - t_load
    rss_base = current_rss_mb()
    cap = d["cap"]
    if name in SEQ_MODELS:
        res, model = sx.train_rul(name, cfg, d, _quiet, seed)
        predict = lambda X: sx.predict_rul_windows(model, X, cap)          # noqa: E731
        _, infer = _timed_predict(predict, d["X_test"])
        res["inference_seconds_median"] = infer
        res["val_loss_history"] = [h["val"] for h in res["history"]]
        res["test_predictions"] = res.pop("predictions")
    elif name in TORCH_RNNS:
        model = build_torch_rnn(name, d["X_train"].shape[-1], cfg.hidden, cfg.rnn_layers, seed)
        Xtr, ytr = sx._t(d["X_train"]), sx._t(d["y_train"] / cap)

        def batches(rng):
            return [(lambda b=b: torch.nn.functional.mse_loss(model(Xtr[b]), ytr[b]))
                    for b in sx._minibatches(len(Xtr), cfg.batch, rng)]

        def val():
            p = sx.predict_rul_windows(model, d["X_val"], cap)
            return float(np.sqrt(np.mean((p - d["y_val"]) ** 2)))

        fit = sx._train(model, batches, val, cfg.epochs, cfg.lr, seed, sx._NullLogger(), _quiet, name, cfg.optimizer)
        predict = lambda X: sx.predict_rul_windows(model, X, cap)          # noqa: E731
        pred, infer = _timed_predict(predict, d["X_test"])
        res = {"model": name, "seed": seed, "test": regression_metrics(d["y_test"], pred),
               "test_uncapped": regression_metrics(d["y_test_uncapped"], pred), "val_rmse": fit["best_val"],
               "train_seconds": fit["train_seconds"], "best_epoch": fit["best_epoch"], "history": fit["history"],
               "inference_seconds": infer, "inference_seconds_median": infer, **model.describe(),
               "test_predictions": _predictions(d, pred)}
    elif name in FLAT_MODELS:
        t0 = time.time()
        model, hp, val_rmse = fit_flat_model(name, d["X_train"], d["y_train"], d["X_val"], d["y_val"], seed)
        train_s = time.time() - t0
        predict = lambda X: np.clip(model.predict(flat(X)), 0, cap)        # noqa: E731
        pred, infer = _timed_predict(predict, d["X_test"])
        res = {"model": name, "seed": seed, "test": regression_metrics(d["y_test"], pred),
               "test_uncapped": regression_metrics(d["y_test_uncapped"], pred), "val_rmse": val_rmse,
               "train_seconds": round(train_s, 2), "hyperparameters": hp, "inference_seconds": infer,
               "inference_seconds_median": infer, "quantum": False, "arch": name,
               "trainable_params": _flat_params(model), "test_predictions": _predictions(d, pred)}
    else:
        raise ValueError(f"unknown model {name}")
    res.update(model_bytes=model_bytes(model), rss_after_data_mb=rss_base, data_seconds=round(load_s, 2),
               n_features=int(d["X_train"].shape[-1]), window=cfg.window, n_train=int(len(d["X_train"])),
               n_test=int(len(d["X_test"])), config={k: v for k, v in vars(cfg).items() if not k.startswith("_")})
    res["config"] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in res["config"].items()}
    return res


def _flat_params(model) -> int:
    if hasattr(model, "coef_"):
        return int(np.size(model.coef_) + 1)
    if hasattr(model, "estimators_"):            # tree count of nodes (not gradient-trained parameters)
        return int(sum(e.tree_.node_count for e in model.estimators_))
    return 0


def _latam(spec: dict) -> dict:
    from .latam import run_task

    return run_task(spec)


def _missing(spec: dict) -> dict:
    from .missing import evaluate_condition

    return evaluate_condition(spec)


def _complexity(spec: dict) -> dict:
    from .complexity import measure

    return measure(spec)


def _selftest(spec: dict) -> dict:
    """Trivial task used by the test-suite to check caching / resumption without any data."""
    if spec.get("fail"):
        raise RuntimeError("requested failure")
    if spec.get("sleep"):
        time.sleep(float(spec["sleep"]))
    return {"model": spec["model"], "seed": spec["seed"], "test": {"rmse": float(spec["seed"])}, "pid": os.getpid()}


TASKS = {"selftest": _selftest, "cmapss_rul": cmapss_rul, "latam": _latam, "missing_eval": _missing, "complexity": _complexity}
