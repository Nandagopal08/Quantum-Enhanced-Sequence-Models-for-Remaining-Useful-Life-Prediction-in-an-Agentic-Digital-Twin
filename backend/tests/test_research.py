"""Research evaluation framework: run cache / resumption, model extensions, statistics, missing-data mechanisms,
MICE leakage, complexity theory, Latin-American preprocessing helpers. Synthetic data only — reported research
results come from the real datasets."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest
import torch


def test_rnn_layers_default_keeps_the_published_state_dict_and_stacking_works():
    from backend.quantum_models.qseq import SeqModelConfig, build_model

    base = build_model(SeqModelConfig(name="c_lstm", n_features=5, window=8), seed=0)
    assert not any(k.startswith("stack") for k in base.state_dict())          # saved models still load
    two = build_model(SeqModelConfig(name="q_lstm", n_features=5, window=8, rnn_layers=2), seed=0)
    assert any(k.startswith("stack.0") for k in two.state_dict())
    out = two(torch.randn(3, 8, 5, dtype=torch.float64))
    assert out.shape == (3,)
    out.sum().backward()
    assert all(p.grad is not None for n, p in two.named_parameters() if n.startswith("stack"))


def test_optimizer_choice():
    from backend.quantum_models.seq_experiments import OPTIMIZERS, make_optimizer

    p = [torch.nn.Parameter(torch.zeros(2))]
    kinds = {type(make_optimizer(o, p, 0.01)).__name__ for o in OPTIMIZERS}
    assert kinds == {"Adam", "AdamW", "SGD", "RMSprop"}
    with pytest.raises(ValueError):
        make_optimizer("lbfgs", p, 0.01)


def test_spec_is_canonical_so_identical_runs_share_one_cache_entry():
    from backend.research.common import run_key
    from backend.research.sensitivity import design, spec

    assert spec("q_lstm", 42, {"lr": 0.01, "batch": 32}) == spec("q_lstm", 42)       # defaults dropped
    assert run_key(spec("q_lstm", 42, {"lr": 0.05})) != run_key(spec("q_lstm", 42))
    cfg = {"models": ["q_lstm", "lstm"], "seeds": [1], "factors": {"lr": [0.01, 0.05], "layers": [1, 2]},
           "applies_to": {"layers": ["q_lstm"]}}
    cells = design(cfg)
    assert {(c["model"], c["factor"]) for c in cells} == {("q_lstm", "lr"), ("lstm", "lr"), ("q_lstm", "layers")}


def test_run_specs_caches_resumes_and_survives_a_failed_run(tmp_path, monkeypatch):
    from backend.research.common import run_path, run_specs

    monkeypatch.setenv("QADT_RESEARCH_RUNS_DIR", str(tmp_path))
    specs = [{"task": "selftest", "model": "m", "seed": s} for s in (1, 2)] + \
            [{"task": "selftest", "model": "bad", "seed": 3, "fail": True}]
    first = run_specs(specs, workers=2, label="t")
    assert [r["test"]["rmse"] if r else None for r in first] == [1.0, 2.0, None]
    assert not run_path(specs[2]).exists()                                     # failures are not cached
    mtime = run_path(specs[0]).stat().st_mtime
    again = run_specs(specs[:2], workers=2, label="t")
    assert run_path(specs[0]).stat().st_mtime == mtime                        # reused, not re-run / overwritten
    assert [r["pid"] for r in again] == [r["pid"] for r in first[:2]]
    assert first[0]["threads"] == 1 and first[0]["parallel_workers"] == 2


def test_cmapss_task_runs_every_model_family(project):
    from backend.research.tasks import cmapss_rul

    tiny = {"n_train": 32, "n_val": 16, "epochs": 1, "window": 8}
    for m in ("c_lstm", "lstm", "ridge"):
        r = cmapss_rul({"task": "cmapss_rul", "dataset": "FD001", "model": m, "seed": 0, "cfg": tiny})
        assert r["test"]["rmse"] >= 0 and r["model_bytes"] > 0 and r["trainable_params"] > 0
        assert len(r["test_predictions"]) == r["n_test"]


def test_rank_biserial_and_friedman_behave():
    from scipy import stats as sps

    from backend.research.statistical import rank_biserial

    assert rank_biserial(np.array([1.0, 2.0, 3.0])) == 1.0
    assert rank_biserial(np.array([-1.0, -2.0])) == -1.0
    assert abs(rank_biserial(np.array([1.0, -1.0]))) < 1e-12
    rng = np.random.default_rng(0)
    base = rng.normal(size=(60, 1))
    same = base + rng.normal(0, 0.01, (60, 3))
    assert sps.friedmanchisquare(*same.T).pvalue > 0.01
    shifted = same + np.array([0, 1.0, 2.0])
    assert sps.friedmanchisquare(*shifted.T).pvalue < 1e-6


def test_mar_mask_hits_the_rate_keeps_the_driver_and_depends_on_it():
    from backend.research.missing import mar_mask

    rng = np.random.default_rng(1)
    x = rng.normal(size=(400, 24, 10))
    for rate in (0.1, 0.3, 0.5):
        m = mar_mask(x, rate, np.random.default_rng(2))
        assert abs((1 - m.mean()) - rate) < 0.02
        assert m[..., 0].min() == 1.0                                      # driver always observed
        miss = 1 - m[..., 1:].mean(-1)                                     # share missing per time step
        assert np.corrcoef(x[..., 0].ravel(), miss.ravel())[0, 1] > 0.2    # missingness depends on the observed driver


def test_mice_never_reads_hidden_values_and_keeps_observed_ones():
    from backend.research.missing import fit_mice, mice_impute

    rng = np.random.default_rng(0)
    t = np.linspace(0, 6, 24)
    base = np.sin(t)[None, :, None] + rng.normal(0, 0.05, (200, 24, 3))
    x = base + np.array([0.0, 1.0, -1.0])
    mtr = (rng.random(x.shape) > 0.3).astype(float)
    imp = fit_mice(x[:150], mtr[:150], 0)
    mte = (rng.random((50, 24, 3)) > 0.3).astype(float)
    poisoned = np.where(mte > 0, x[150:], 1e6)                            # hidden values replaced by garbage
    out = mice_impute(imp, poisoned, mte)
    assert np.all(out[mte > 0] == x[150:][mte > 0])
    assert np.isfinite(out).all() and np.abs(out).max() < 10
    err = np.sqrt(np.mean((out - x[150:])[mte == 0] ** 2))
    assert err < np.sqrt(np.mean((0 - x[150:])[mte == 0] ** 2))            # better than zero filling


def test_complexity_theory_matches_the_measured_circuit():
    from backend.quantum_models.qseq import SeqModelConfig, build_model
    from backend.research.complexity import gates_per_circuit, theory

    g = gates_per_circuit(4, 2)
    spec = build_model(SeqModelConfig(name="q_lstm", n_features=15, window=24), seed=0).describe()["circuit"]
    assert g["total"] == spec["gates"] == 20
    assert gates_per_circuit(4, 2)["trainable_angles"] == 24                 # 3 angles × 4 qubits × 2 layers
    t = theory("q_lstm", {"batch": 32, "window": 24, "hidden": 8, "n_qubits": 4, "layers": 2, "rnn_layers": 1})
    assert t["circuit_evaluations"] == 32 * 24 * 4 and t["sim_amplitude_updates"] == 32 * 24 * 4 * 20 * 16
    assert theory("c_lstm", {"batch": 1, "window": 1, "hidden": 8, "n_qubits": 4, "layers": 2, "rnn_layers": 1})[
        "circuit_evaluations"] == 0


def test_latam_windows_and_baselines():
    from backend.research.latam import _reg_metrics, baselines
    from backend.research.latam_data import _windows

    F = np.arange(50, dtype=float)[:, None]
    X, y = _windows(F, F[:, 0] + 1, np.array([23, 30]), 24)
    assert X.shape == (2, 24, 1) and X[0, -1, 0] == 23 and X[0, 0, 0] == 0 and y.tolist() == [24, 31]
    m = _reg_metrics(np.array([0.0, 1.0]), np.array([0.0, 1.0]), 10.0, 100.0, mape=True)
    assert m["rmse"] == 0 and m["mape"] == 0
    meta = {"name": "ons_load", "task_type": "regression"}
    Xw = np.zeros((3, 24, 5))
    Xw[:, -1, 0] = [1.0, 2.0, 3.0]
    b = baselines(meta, {"scale": {"mean": 0.0, "std": 1.0}}, Xw, np.array([1.0, 2.0, 3.0]))
    assert b["persistence"]["rmse"] == 0.0


def test_research_scripts_parse_help():
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    for script in ("run_parameter_sensitivity.py", "run_ablation_study.py", "run_statistical_analysis.py",
                   "run_missing_data_comparison.py", "run_latin_america_comparison.py", "run_complexity_analysis.py",
                   "run_research_experiments.py", "verify_research_experiments.py"):
        r = subprocess.run([sys.executable, str(root / "scripts" / script), "--help"], capture_output=True, text=True,
                           timeout=120)
        assert r.returncode == 0 and "usage" in r.stdout.lower(), (script, r.stderr[-500:])
    for name in ("parameter_sensitivity", "ablation_study", "statistical_analysis", "missing_data_comparison",
                 "latin_america_datasets", "complexity_analysis"):
        json.loads((root / "experiments" / name / "config.json").read_text())


def test_ollama_model_name_resolution():
    from backend.agents.llm import resolve_ollama_model

    inst = [{"name": "llama3.1:latest", "digest": "aa", "details": {"parameter_size": "8.0B"}},
            {"name": "llama3.2:3b", "digest": "bb", "details": {"parameter_size": "3.2B"}},
            {"name": "qwen3:8b", "digest": "cc", "details": {"parameter_size": "8.2B"}}]
    assert resolve_ollama_model("llama3.1:latest", inst)[0] == "llama3.1:latest"
    assert resolve_ollama_model("llama3.1", inst)[0] == "llama3.1:latest"                 # implicit :latest
    name, why = resolve_ollama_model("llama3.1:8b", inst)                                   # size alias, reported
    assert name == "llama3.1:latest" and "installed as llama3.1:latest" in why
    assert resolve_ollama_model("llama3.1:70b", inst)[0] is None                           # different size → no switch
    assert resolve_ollama_model("mistral:7b", inst)[0] is None                             # different family → no switch
    name, why = resolve_ollama_model("llama3.2:1b", inst)
    assert name is None and "ollama pull llama3.2:1b" in why and "llama3.2:3b" in why
    two = inst + [{"name": "llama3.1:8b-instruct-q8_0", "digest": "dd", "details": {"parameter_size": "8.0B"}}]
    assert resolve_ollama_model("llama3.1:8b", two)[0] is None                              # ambiguous → explicit error


def test_research_api_reports_status_and_confines_figures(project):
    from fastapi.testclient import TestClient

    from backend.main import app

    c = TestClient(app)
    r = c.get("/api/research/experiments")
    assert r.status_code == 200
    exps = r.json()["experiments"]
    assert [e["name"] for e in exps][0] == "parameter_sensitivity" and len(exps) == 6
    assert all(e["data"] is None and e["status"] in ("not run", "running") for e in exps)    # nothing invented
    lat = next(e for e in exps if e["name"] == "latin_america_dataset_comparison")
    assert any("Brazilian" in x for x in lat["limitations"])
    for bad in ("/api/research/figures/ablation_study/..%2F..%2Fsummary.json", "/api/research/figures/nope/x.png",
                "/api/research/figures/ablation_study/x.txt"):
        assert c.get(bad).status_code == 404
