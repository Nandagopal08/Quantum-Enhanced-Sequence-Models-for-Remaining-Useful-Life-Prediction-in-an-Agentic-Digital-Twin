"""Theoretical and empirical computational complexity of the classical and quantum sequence models.

Empirical measurements run one configuration per fresh process, sequentially (``workers = 1``), single-threaded, on
the local machine, and should be run when nothing else is computing (the script refuses to start while other research
runs are active unless ``--force``). Per configuration:

* inference latency for a batch of real C-MAPSS windows (2 warm-up passes, then repeated passes until ``repeats`` or a
  time budget): mean, SD, median, 95th percentile; per-window latency;
* one training step (forward + backward + Adam step) on the same batch, same statistics;
* time spent inside the circuits (forward hooks on every circuit layer) and the number of circuit evaluations;
* CPU utilisation = process CPU time / wall time during the inference loop (1.0 = one core fully busy);
* peak memory increase during the timed loops (RSS sampled every 2 ms by a background thread);
* trainable parameters, serialised model size, circuit depth / gate count (PennyLane ``specs``).

Theory (what the expressions count is stated with them): the *circuit* cost (gates, depth, executions, shots) is
distinguished from the cost of *simulating* it classically (statevector of 2^q complex amplitudes; every gate touches
all amplitudes). No quantum speed-up is assumed or claimed.
"""

from __future__ import annotations

import gc
import os
import threading
import time
from pathlib import Path

import numpy as np

from .common import fmt, label, mark_latest, new_experiment_dir, plt, run_specs, save_table, write_json

NAME = "complexity_analysis"
BASE = {"window": 24, "hidden": 8, "batch": 32, "n_qubits": 4, "layers": 2, "rnn_layers": 1}
N_FEATURES = 15


# ---------------------------------------------------------------- theory


def gates_per_circuit(q: int, L: int) -> dict:
    """AngleEmbedding (q RY) + StronglyEntanglingLayers (per layer: q Rot + q CNOT ring; q = 2 → 2 CNOTs; q = 1 → none)."""
    cnot = q if q > 2 else (2 if q == 2 else 0)
    return {"RY": q, "Rot": q * L, "CNOT": cnot * L, "total": q + q * L + cnot * L,
            "trainable_angles": 3 * q * L}


def theory(model: str, c: dict) -> dict:
    """Operation counts for ONE forward pass over a batch (B windows of T steps). MAC = multiply-accumulate."""
    B, T, H, q, L, F, R = c["batch"], c["window"], c["hidden"], c["n_qubits"], c["layers"], N_FEATURES, c["rnn_layers"]
    out = {"expression": "", "classical_macs": None, "circuit_evaluations": 0, "gates_per_circuit": 0,
           "sim_amplitude_updates": 0, "statevector_bytes_per_sample": 0}
    if model in ("lstm", "gru"):
        g = 4 if model == "lstm" else 3
        macs = B * T * sum(g * H * ((F if r == 0 else H) + H) for r in range(R)) + B * H
        out.update(expression=f"O(B·T·{g}H(F+H)) time, O(B·H) state", classical_macs=macs)
        return out
    arch = model.split("_", 1)[1]
    n_blocks_per_step = {"lstm": 4 * R, "transformer": 4, "cnn_lstm": 4}[arch]
    if arch == "lstm":
        n_in = F + H
        per_block = n_in * q + q * H                      # in- and out-projection of each gate block
        steps = B * T
        execs = steps * n_blocks_per_step
        cls = execs * per_block
    elif arch == "transformer":
        per_block = H * q + q * H
        execs = B * T * 4
        cls = execs * per_block + B * T * T * H * 2 + B * T * F * H
    else:
        k, stride = 4, 2
        Tp = (T + stride - 1) // stride
        execs = B * Tp * (1 + 4)
        cls = B * Tp * (F * k * q + q * q) + B * Tp * 4 * ((q + H) * q + q * H)
    if model.startswith("c_"):
        cls += execs * q * q                              # the twin's Linear(q, q)
        out.update(expression="O(B·T·k·(n_in·q + q² + q·H)) — no circuit", classical_macs=int(cls))
        return out
    G = gates_per_circuit(q, L)
    out.update(expression="classical O(B·T·k·(n_in·q + q·H)) + simulation O(B·T·k·G·2^q), G = q(1+2L) gates",
               classical_macs=int(cls), circuit_evaluations=int(execs), gates_per_circuit=G["total"],
               sim_amplitude_updates=int(execs * G["total"] * 2 ** q), statevector_bytes_per_sample=16 * 2 ** q,
               hardware_shots_note="on hardware each evaluation needs S shots per expectation; parameter-shift "
                                   f"gradients need 2·{G['trainable_angles']} extra evaluations per circuit")
    return out


# ---------------------------------------------------------------- measurement (worker process)


class _PeakRSS:
    def __init__(self):
        import psutil

        self.p = psutil.Process()
        self.base = self.p.memory_info().rss
        self.peak = self.base
        self._stop = False
        self.t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop:
            self.peak = max(self.peak, self.p.memory_info().rss)
            time.sleep(0.002)

    def __enter__(self):
        self.t.start()
        return self

    def __exit__(self, *a):
        self._stop = True
        self.t.join()
        self.peak = max(self.peak, self.p.memory_info().rss)


def _stats(ts: list[float]) -> dict:
    a = np.asarray(ts)
    return {"mean": float(a.mean()), "sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0, "p50": float(np.median(a)),
            "p95": float(np.percentile(a, 95)), "n": int(len(a))}


def measure(spec: dict) -> dict:
    import psutil
    import torch

    from ..quantum_models import seq_experiments as sx
    from ..quantum_models.qseq import SEQ_MODELS, SeqModelConfig, VQCBlock, build_model
    from .common import model_bytes
    from .models import FLAT_MODELS, build_torch_rnn, fit_flat_model, flat

    c = {**BASE, **spec["cfg"]}
    name = spec["model"]
    budget, reps = spec.get("budget_s", 20.0), spec.get("repeats", 20)
    d = sx.load_sequences(sx.SeqExperimentConfig(window=c["window"], save_logs=False))
    X = d["X_test"]
    B = c["batch"]
    Xb = np.concatenate([X] * (B // len(X) + 1))[:B]
    gc.collect()
    res = {"model": name, "config": c, "theory": theory(name, c) if name not in FLAT_MODELS else {}}
    if name in FLAT_MODELS:
        m, hp, _ = fit_flat_model(name, d["X_train"], d["y_train"], d["X_val"], d["y_val"], 42)
        f = lambda: m.predict(flat(Xb))                                     # noqa: E731
        model, params = m, None
        res["hyperparameters"] = hp
    else:
        if name in SEQ_MODELS:
            model = build_model(SeqModelConfig(name=name, n_features=X.shape[-1], n_out=1, task="regression",
                                               window=c["window"], n_qubits=c["n_qubits"], layers=c["layers"],
                                               hidden=c["hidden"], rnn_layers=c["rnn_layers"]), seed=42)
        else:
            model = build_torch_rnn(name, X.shape[-1], c["hidden"], c["rnn_layers"], 42)
        model.eval()
        xt = torch.as_tensor(Xb, dtype=torch.float64)
        f = lambda: model(xt)                                               # noqa: E731
        params = int(sum(p.numel() for p in model.parameters()))
    # circuit timing hooks
    circ = {"time": 0.0, "calls": 0, "rows": 0}
    if name in SEQ_MODELS and name.startswith("q_"):
        for b in [m for m in model.modules() if isinstance(m, VQCBlock)]:
            def pre(mod, inp):
                mod._t0 = time.perf_counter()
                circ["calls"] += 1
                circ["rows"] += int(inp[0].shape[0])

            def post(mod, inp, out):
                circ["time"] += time.perf_counter() - mod._t0
            b.q.register_forward_pre_hook(pre)
            b.q.register_forward_hook(post)
        res["circuit"] = model.describe().get("circuit")
    proc = psutil.Process()
    ctx = torch.no_grad() if name not in FLAT_MODELS else _Null()
    with ctx:
        for _ in range(2):
            f()
        circ.update(time=0.0, calls=0, rows=0)
        ts = []
        cpu0, w0 = proc.cpu_times(), time.perf_counter()
        with _PeakRSS() as mem_inf:
            while len(ts) < reps and (sum(ts) < budget or len(ts) < 3):
                t = time.perf_counter()
                f()
                ts.append(time.perf_counter() - t)
        cpu1, w1 = proc.cpu_times(), time.perf_counter()
    n_inf = len(ts)
    res["inference"] = {**_stats(ts), "per_window_ms": 1000 * float(np.mean(ts)) / B,
                        "cpu_utilisation": ((cpu1.user + cpu1.system) - (cpu0.user + cpu0.system)) / (w1 - w0),
                        "peak_rss_increase_mb": (mem_inf.peak - mem_inf.base) / 2 ** 20,
                        "circuit_seconds_per_pass": circ["time"] / n_inf, "circuit_calls_per_pass": circ["calls"] / n_inf,
                        "circuit_rows_per_pass": circ["rows"] / n_inf,
                        "circuit_time_share": circ["time"] / max(sum(ts), 1e-12)}
    if name not in FLAT_MODELS:
        model.train()
        opt = torch.optim.Adam(model.parameters(), lr=0.01)
        yt = torch.as_tensor(d["y_test"][:1].repeat(B) / 125.0, dtype=torch.float64)

        def step():
            opt.zero_grad()
            loss = torch.nn.functional.mse_loss(model(xt), yt)
            loss.backward()
            opt.step()

        step()
        circ.update(time=0.0, calls=0, rows=0)
        ts = []
        with _PeakRSS() as mem_tr:
            while len(ts) < reps and (sum(ts) < budget or len(ts) < 3):
                t = time.perf_counter()
                step()
                ts.append(time.perf_counter() - t)
        steps_per_epoch = int(np.ceil(1200 / 32))
        res["train_step"] = {**_stats(ts), "peak_rss_increase_mb": (mem_tr.peak - mem_tr.base) / 2 ** 20,
                             "circuit_forward_seconds_per_step": circ["time"] / len(ts),
                             "estimated_epoch_seconds_at_b32": None if B != 32 else
                             steps_per_epoch * float(np.median(ts))}
    res.update(params=params, model_bytes=model_bytes(model), threads=1,
               baseline_rss_mb=psutil.Process().memory_info().rss / 2 ** 20)
    return res


class _Null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


# ---------------------------------------------------------------- experiment


def specs_for(config: dict) -> list[dict]:
    rep = config.get("repeat_tag", "1")
    s = [{"task": "complexity", "model": m, "seed": 0, "cfg": {}, "repeat_tag": rep, "repeats": config["repeats"],
          "budget_s": config["budget_s"]} for m in config["models"]]
    for factor, (values, models) in config["sweeps"].items():
        for v in values:
            for m in models:
                if v == BASE.get(factor):
                    continue
                s.append({"task": "complexity", "model": m, "seed": 0, "cfg": {factor: v}, "repeat_tag": rep,
                          "repeats": config["repeats"], "budget_s": config["budget_s"], "sweep": factor})
    return s


def other_research_running() -> bool:
    import psutil

    me = os.getpid()
    for p in psutil.process_iter(["pid", "cmdline"]):
        try:
            cmd = " ".join(p.info["cmdline"] or [])
        except Exception:  # pragma: no cover
            continue
        if p.info["pid"] != me and "scripts/run_" in cmd and "run_complexity_analysis" not in cmd and \
                any(k in cmd for k in ("sensitivity", "ablation", "statistical", "missing_data", "latin_america")):
            return True
    return False


def run(config: dict, workers: int, progress=None) -> dict:
    progress = progress or print
    if other_research_running() and not config.get("_args", {}).get("force"):
        raise RuntimeError("other research experiments are running; timings would be contaminated. Wait for them "
                           "to finish, or pass --force to measure anyway")
    if os.environ.get("QADT_RESEARCH_QUICK") == "1":
        config = {**config, "repeats": 3, "budget_s": 2.0,
                  "sweeps": {k: (v[0][:2], v[1][:1]) for k, v in config["sweeps"].items()}}
    config = {**config, "sweeps": {k: tuple(v) for k, v in config["sweeps"].items()}}
    specs = specs_for(config)
    res = run_specs(specs, workers=1, label=NAME, progress=progress)          # sequential: clean timings
    exp_id, out = new_experiment_dir(NAME)
    summary = analyse([(s, r) for s, r in zip(specs, res) if r], config, out)
    summary.update(experiment_id=exp_id, config={k: v for k, v in config.items() if k != "_args"},
                   n_runs=len(specs), n_completed=sum(1 for r in res if r))
    write_json(out / "summary.json", summary)
    if all(res):
        mark_latest(NAME, out)
    return summary


def analyse(pairs, config, out: Path) -> dict:
    main = [(s, r) for s, r in pairs if not s.get("sweep")]
    rows = []
    for s, r in main:
        th, inf, tr = r.get("theory", {}), r["inference"], r.get("train_step", {})
        circ = r.get("circuit") or {}
        rows.append({"model": r["model"], "params": r["params"], "size_kb": round(r["model_bytes"] / 1024, 1),
                     "infer_ms_mean": 1000 * inf["mean"], "infer_ms_sd": 1000 * inf["sd"], "infer_ms_p50": 1000 * inf["p50"],
                     "infer_ms_p95": 1000 * inf["p95"], "per_window_ms": inf["per_window_ms"],
                     "train_step_ms": 1000 * tr["mean"] if tr else None, "train_step_sd": 1000 * tr["sd"] if tr else None,
                     "epoch_s_est": tr.get("estimated_epoch_seconds_at_b32"),
                     "circuit_share": inf["circuit_time_share"], "circuit_calls": inf["circuit_calls_per_pass"],
                     "circuit_rows": inf["circuit_rows_per_pass"], "cpu_util": inf["cpu_utilisation"],
                     "mem_infer_mb": inf["peak_rss_increase_mb"], "mem_train_mb": tr.get("peak_rss_increase_mb"),
                     "depth": circ.get("depth"), "gates": circ.get("gates"),
                     "macs": th.get("classical_macs"), "sim_updates": th.get("sim_amplitude_updates"),
                     "expression": th.get("expression", "")})
    rows.sort(key=lambda r: r["infer_ms_mean"])
    disp = [{"model": label(r["model"]), "params": r["params"] if r["params"] is not None else "—", "size KB": r["size_kb"],
             "inference ms (B=32) mean ± SD": fmt(r["infer_ms_mean"], r["infer_ms_sd"], 2),
             "p50 / p95 ms": f"{r['infer_ms_p50']:.2f} / {r['infer_ms_p95']:.2f}",
             "train step ms": fmt(r["train_step_ms"], r["train_step_sd"], 1),
             "est. epoch s": fmt(r["epoch_s_est"], d=1), "circuit share of inference": f"{100 * r['circuit_share']:.0f}%",
             "circuit evals/pass": int(r["circuit_calls"]) or "—", "CPU util.": f"{r['cpu_util']:.2f}",
             "Δ peak MB (train)": fmt(r["mem_train_mb"], d=1), "depth / gates": "—" if r["depth"] is None
             else f"{r['depth']} / {r['gates']}"} for r in rows]
    md_main = save_table(out, "complexity_comparison", disp, [(k, k) for k in disp[0]])
    save_table(out, "complexity_raw", rows)
    th = [{"model": label(r["model"]), "time / space expression": r["expression"] or "flattened-window model",
           "classical MACs per forward (B=32)": f"{r['macs']:,}" if r["macs"] else "—",
           "simulated amplitude updates per forward": f"{r['sim_updates']:,}" if r["sim_updates"] else "—"} for r in rows]
    md_th = save_table(out, "theoretical_complexity", th, [(k, k) for k in th[0]])
    # sweeps
    sweeps = {}
    for s, r in pairs:
        f = s.get("sweep")
        if not f:
            continue
        sweeps.setdefault(f, []).append({"model": r["model"], "value": r["config"][f], "infer_ms": 1000 * r["inference"]["mean"],
                                         "infer_sd": 1000 * r["inference"]["sd"],
                                         "train_ms": 1000 * r["train_step"]["mean"] if r.get("train_step") else None,
                                         "mem_train_mb": (r.get("train_step") or {}).get("peak_rss_increase_mb"),
                                         "params": r["params"], "sim_updates": r["theory"].get("sim_amplitude_updates"),
                                         "macs": r["theory"].get("classical_macs"),
                                         "depth": (r.get("circuit") or {}).get("depth"),
                                         "gates": (r.get("circuit") or {}).get("gates")})
    for s, r in main:                       # add the base configuration to every sweep
        for f, rows_f in sweeps.items():
            if any(x["model"] == r["model"] for x in rows_f):
                rows_f.append({"model": r["model"], "value": BASE[f], "infer_ms": 1000 * r["inference"]["mean"],
                               "infer_sd": 1000 * r["inference"]["sd"],
                               "train_ms": 1000 * r["train_step"]["mean"] if r.get("train_step") else None,
                               "mem_train_mb": (r.get("train_step") or {}).get("peak_rss_increase_mb"),
                               "params": r["params"], "sim_updates": r["theory"].get("sim_amplitude_updates"),
                               "macs": r["theory"].get("classical_macs"),
                               "depth": (r.get("circuit") or {}).get("depth"), "gates": (r.get("circuit") or {}).get("gates")})
    md_sweeps = {}
    for f, rr in sweeps.items():
        rr.sort(key=lambda x: (x["model"], x["value"]))
        disp = [{"model": label(x["model"]), f: x["value"], "inference ms": fmt(x["infer_ms"], x["infer_sd"], 2),
                 "train step ms": fmt(x["train_ms"], d=1), "Δ peak MB (train)": fmt(x["mem_train_mb"], d=1),
                 "params": x["params"], "depth / gates": "—" if x["depth"] is None else f"{x['depth']} / {x['gates']}",
                 "sim. amplitude updates": f"{x['sim_updates']:,}" if x["sim_updates"] else "—"} for x in rr]
        md_sweeps[f] = save_table(out, f"scalability_{f}", disp, [(k, k) for k in disp[0]])
    fits = _fits(sweeps)
    figs = _plots(rows, sweeps, out)
    return {"name": NAME, "rows": rows, "sweeps": sweeps, "fits": fits, "figures": figs,
            "markdown": {"main": md_main, "theory": md_th, "sweeps": md_sweeps},
            "interpretation": _interpret(rows, fits)}


def _fits(sweeps) -> dict:
    """Log–log slope of measured time vs the swept factor (empirical scaling exponent) per model."""
    out = {}
    for f, rr in sweeps.items():
        for m in sorted({x["model"] for x in rr}):
            pts = sorted([(x["value"], x["infer_ms"], x["train_ms"]) for x in rr if x["model"] == m])
            if len(pts) >= 3 and all(p[0] > 0 for p in pts):
                v = np.log([p[0] for p in pts])
                out[f"{f}|{m}"] = {"inference_exponent": float(np.polyfit(v, np.log([p[1] for p in pts]), 1)[0]),
                                   "train_exponent": float(np.polyfit(v, np.log([p[2] for p in pts]), 1)[0])
                                   if all(p[2] for p in pts) else None}
            if f == "n_qubits" and m.startswith("q_") and len(pts) >= 3:
                q = np.array([p[0] for p in pts], float)
                t = np.array([p[1] for p in pts], float)
                out[f"{f}|{m}"]["inference_doubling_per_qubit"] = float(np.exp(np.polyfit(q, np.log(t), 1)[0]))
    return out


def _interpret(rows, fits) -> list[str]:
    by = {r["model"]: r for r in rows}
    out = []
    for q in ("q_lstm", "q_transformer", "q_cnn_lstm"):
        c = "c_" + q[2:]
        if q in by and c in by:
            out.append(f"{label(q)}: inference {by[q]['infer_ms_mean'] / by[c]['infer_ms_mean']:.0f}× and training "
                       f"step {by[q]['train_step_ms'] / by[c]['train_step_ms']:.0f}× slower than its classical twin "
                       f"(circuit simulation = {100 * by[q]['circuit_share']:.0f}% of its inference time), with "
                       f"{by[q]['params']} vs {by[c]['params']} parameters.")
    k = fits.get("n_qubits|q_lstm", {})
    if "inference_doubling_per_qubit" in k:
        out.append(f"Quantum LSTM inference time grows ×{k['inference_doubling_per_qubit']:.2f} per added qubit over the "
                   "measured range (statevector simulation is exponential in qubits; small q are dominated by overheads).")
    return out


def _plots(rows, sweeps, out: Path) -> list[str]:
    p = plt()
    figs = []
    cols = lambda m: "#d98c00" if m.startswith("q_") else "#2a9d8f" if m.startswith("c_") else "#5c677d"   # noqa: E731
    fig, axes = p.subplots(1, 4, figsize=(15, 3.8))
    names = [r["model"] for r in rows]
    for ax, key, ttl in ((axes[0], "infer_ms_mean", "inference, batch 32 (ms)"), (axes[1], "train_step_ms", "train step, batch 32 (ms)"),
                         (axes[2], "mem_train_mb", "peak memory increase in training (MB)"), (axes[3], "size_kb", "model size (KB)")):
        vals = [r[key] if r[key] is not None else np.nan for r in rows]
        ax.barh(range(len(rows))[::-1], vals, color=[cols(n) for n in names])
        ax.set_yticks(range(len(rows))[::-1], [label(n) for n in names], fontsize=7)
        ax.set_xscale("log")
        ax.set_title(ttl)
    fig.tight_layout()
    fig.savefig(out / "figures" / "complexity_comparison.png")
    p.close(fig)
    figs.append("figures/complexity_comparison.png")
    if sweeps:
        n = len(sweeps)
        fig, axes = p.subplots(2, n, figsize=(3.4 * n, 6.2))
        axes = np.atleast_2d(axes).reshape(2, n)
        for j, (f, rr) in enumerate(sweeps.items()):
            for m in sorted({x["model"] for x in rr}):
                pts = sorted([x for x in rr if x["model"] == m], key=lambda x: x["value"])
                axes[0, j].plot([x["value"] for x in pts], [x["infer_ms"] for x in pts], "o-", color=cols(m), label=label(m), ms=3)
                if all(x["train_ms"] for x in pts):
                    axes[1, j].plot([x["value"] for x in pts], [x["train_ms"] for x in pts], "s-", color=cols(m), ms=3)
            for i in (0, 1):
                axes[i, j].set_yscale("log")
                axes[i, j].set_xlabel(f)
            axes[0, j].set_title(f"inference vs {f}")
            axes[1, j].set_title(f"train step vs {f}")
        axes[0, 0].set_ylabel("ms (log)")
        axes[1, 0].set_ylabel("ms (log)")
        axes[0, 0].legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(out / "figures" / "scalability.png")
        p.close(fig)
        figs.append("figures/scalability.png")
        if "n_qubits" in sweeps:
            rr = sorted([x for x in sweeps["n_qubits"] if x["model"] == "q_lstm"], key=lambda x: x["value"])
            if rr:
                fig, ax = p.subplots(figsize=(5.5, 3.6))
                ax.plot([x["value"] for x in rr], [x["infer_ms"] for x in rr], "o-", color="#d98c00", label="measured inference")
                su = np.array([x["sim_updates"] for x in rr], float)
                ref = rr[len(rr) // 2]
                ax.plot([x["value"] for x in rr], su / ref["sim_updates"] * ref["infer_ms"], "k--", lw=1,
                        label="theory ∝ G·2^q (scaled at middle point)")
                ax.set(yscale="log", xlabel="qubits", ylabel="ms", title="Quantum LSTM: measured vs theoretical scaling")
                ax.legend(fontsize=7)
                fig.tight_layout()
                fig.savefig(out / "figures" / "qubits_theory_vs_measured.png")
                p.close(fig)
                figs.append("figures/qubits_theory_vs_measured.png")
    return figs
