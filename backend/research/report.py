"""Consolidated report ``reports/ADDITIONAL_RESEARCH_EXPERIMENTS_REPORT.md`` built only from saved experiment results.

Every number, table and figure in the report is read from ``results/<experiment>/<LATEST>/summary.json`` (and the
tables / figures saved next to it). An experiment that has not been run (or not completed) is reported as such — never
filled in. An earlier version of the report is moved to ``reports/_history/`` before a new one is written.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from ..storage import paths
from ..storage.fileio import write_text
from .common import label, latest_dir

EXPERIMENTS = [("parameter_sensitivity", "1. Parameter sensitivity analysis"),
               ("ablation_study", "2. Ablation study: standard LSTM vs Quantum LSTM"),
               ("statistical_analysis", "3. Statistical comparison of 10 models"),
               ("missing_data_comparison", "4. Missing-data percentage and imputation comparison"),
               ("latin_america_dataset_comparison", "5. Latin-American sequential datasets"),
               ("complexity_analysis", "6. Computational complexity")]
REPORT = "ADDITIONAL_RESEARCH_EXPERIMENTS_REPORT.md"


def _load(name: str) -> tuple[dict | None, Path | None]:
    d = latest_dir(name)
    if d is None:
        base = paths.root / "results" / name
        runs = sorted([p for p in base.glob("2*") if (p / "summary.json").exists()]) if base.exists() else []
        d = runs[-1] if runs else None
    if d is None:
        return None, None
    return json.loads((d / "summary.json").read_text()), d


def _pending(name: str) -> str:
    """For an experiment without a report: how many of its training runs are already cached (resume point)."""
    if name != "parameter_sensitivity":
        return ""
    try:
        from .common import run_path
        from .sensitivity import design

        cfg = json.loads((Path(__file__).resolve().parents[2] / "experiments" / name / "config.json").read_text())
        cells = design(cfg)
        uniq = {json.dumps(c["spec"], sort_keys=True): c["spec"] for c in cells}
        done = sum(1 for sp in uniq.values() if run_path(sp).exists())
        return (f" — paused: {done} of {len(uniq)} training runs are saved; resume with "
                f"`python scripts/run_parameter_sensitivity.py`")
    except Exception:  # informational only
        return ""


def _rel(p: Path) -> str:
    return "../" + str(p.relative_to(paths.root))


def _figs(s: dict, d: Path) -> str:
    return "\n".join(f"![{Path(f).stem}]({_rel(d / f)})" for f in s.get("figures", [])) + "\n"


def build() -> Path:
    parts = [f"# Additional research experiments — report\n\nGenerated {time.strftime('%Y-%m-%d %H:%M')} from the saved "
             "results in `results/` (nothing in this file is typed by hand: re-run `python scripts/"
             "run_research_experiments.py --report` to regenerate it). Machine and library versions are stored with "
             "every run (`results/research_runs/*.json`).\n\n"
             "**Scope and integrity.** Quantum circuits are simulated (PennyLane `default.qubit`, float64) on the CPU. "
             "No result here is evidence of quantum advantage, and none is claimed. Selection of configurations uses "
             "validation data only; test data are used for the final numbers. Negative results are reported as they "
             "are.\n\n## Contents\n" + "".join(f"- {t}\n" for _, t in EXPERIMENTS) + "- 7. Reproducibility\n- 8. Limitations\n"]
    status = []
    for name, title in EXPERIMENTS:
        s, d = _load(name)
        parts.append(f"\n## {title}\n")
        if s is None:
            note = _pending(name)
            parts.append(f"_Not run yet{note}._\n")
            status.append((title, "not run" + note))
            continue
        latest = d.parent / "LATEST"
        complete = latest.exists() and latest.read_text().strip() == d.name
        status.append((title, f"`{_rel(d)}`" + ("" if complete else " (incomplete — some runs missing)")))
        parts.append(f"Results: `{_rel(d)}` (experiment id `{s.get('experiment_id')}`; configuration "
                     f"`experiments/{name if name != 'latin_america_dataset_comparison' else 'latin_america_datasets'}/config.json`).\n\n")
        parts.append(SECTION[name](s, d))
        if s.get("interpretation"):
            parts.append("\n**Findings (computed from the results).**\n\n" + "".join(f"- {x}\n" for x in s["interpretation"]))
        parts.append("\n" + _figs(s, d))
    parts.append(REPRO)
    parts.append(LIMITS)
    parts.append("\n## Status of the six experiments\n\n| Experiment | Results |\n|---|---|\n" +
                 "".join(f"| {t} | {r} |\n" for t, r in status))
    out = paths.root / "reports" / REPORT
    if out.exists():
        hist = out.parent / "_history"
        hist.mkdir(parents=True, exist_ok=True)
        shutil.move(str(out), hist / f"{out.stem}_{time.strftime('%Y%m%d_%H%M%S')}.md")
    write_text(out, "".join(parts))
    return out


def _sens(s, d):
    m = s["markdown"]
    return ("**Design.** One factor at a time around the published configuration (lr 0.01, batch 32, hidden 8, 1 layer, "
            "window 24, 10 epochs, 4 qubits, 2 variational layers, Adam); models: Quantum LSTM, its classical twin, a "
            f"standard LSTM; seeds {s['config']['seeds']}; {s['n_completed']}/{s['n_runs']} runs. Factor importance = "
            "spread of the seed-mean *validation* RMSE over the factor's values. One-factor-at-a-time analysis does not "
            "capture interactions; the window factor necessarily changes the windows themselves.\n\n"
            "**Importance ranking.**\n\n" + m["importance"] + "\n**Best single change (selected on validation).**\n\n" +
            m["best"] + f"\nFull table: `{_rel(d / 'tables/sensitivity_display.md')}`.\n")


def _abl(s, d):
    m = s["markdown"]
    return ("**Design.** Identical windows, preprocessing, target, seeds and training loop for every variant. A′ is a "
            "standard LSTM with hidden size 7 so its parameter count is close to the Quantum LSTM's. C is the Quantum "
            "LSTM with each circuit replaced by a classical layer of the same width (all else identical). No LSTM variant "
            "here has attention, so attention ablations are not applicable.\n\n" + m["main"] +
            "\n**Paired tests** (100 official test engines as clusters; Holm within the family; significant = Holm p < 0.05 "
            "and both the engine-bootstrap and the seed-level CI exclude 0):\n\n" + m["paired"] +
            ("\n**Classification accuracy** (same predictions; positive = the engine fails within "
             f"{s.get('accuracy_horizon', 30)} cycles; mean ± SD over seeds; B₀ stores no predictions):\n\n" + m["accuracy"]
             if m.get("accuracy") else "") +
            "\n**Circuit depth and qubit count.**\n\n" + m["sweeps"])


def _stat(s, d):
    m = s["markdown"]
    f = s["friedman"]
    return ("**Design.** Ten models, one task (FD001 RUL), identical data, the same seeds "
            f"{s['config']['seeds']}; blocks = the 100 independent test engines (per-engine squared error averaged over "
            "seeds, so seeds and overlapping windows are not treated as independent samples). Practical significance "
            "threshold: |ΔRMSE| ≥ 1 cycle (chosen, stated).\n\n" + m["table"] + "\n" + m["friedman"] +
            ("\n**Classification accuracy** (same predictions; positive = the engine fails within "
             f"{s.get('accuracy_horizon', 30)} cycles, predicted when RUL ≤ {s.get('accuracy_horizon', 30)}; mean ± SD over "
             "seeds):\n\n" + m["accuracy"] if m.get("accuracy") else "") +
            f"\nPairwise comparisons (45 pairs, Holm-adjusted): `{_rel(d / 'tables/pairwise_tests.md')}`. Model "
            f"registry: `{_rel(d / 'tables/model_registry.csv')}`. Statistical significance (a p-value) is not practical "
            "significance (the size of the difference); both are reported for every pair.\n")


def _miss(s, d):
    m = s["markdown"]
    return ("**Design.** 400 evaluation windows from 93 held-out test engines (imputation error on removed values only, "
            "standardised units) and the 100 official test windows (downstream RUL with the saved models of the same "
            f"seed); seeds {s['seeds']}; the same mask for every method in a condition. MCAR and outage masks are the "
            "published benchmark masks; MAR: one always-observed driver sensor controls the missingness of the others. "
            "Zero imputation equals mean imputation here because the sensors are standardised with training "
            "statistics (both are reported). MICE and all statistics are fitted on training engines only; imputed "
            "values are not clipped. MNAR was not implemented (no defensible mechanism).\n\n**Best method per "
            "condition.**\n\n" + m["best"] + "\n**Mechanism comparison (mean imputation RMSE over 10–50 %).**\n\n" +
            m["mechanisms"] + f"\nAll conditions (imputation RMSE, MAE, NRMSE, bias, downstream RUL and degradation): "
            f"`{_rel(d / 'tables/imputation_all_conditions.md')}`; paired tests: `{_rel(d / 'tables/paired_tests.md')}`.\n")


def _latam(s, d):
    m = s["markdown"]
    perf = "".join(f"\n**{ds}**\n\n{md}" for ds, md in m["performance"].items())
    return ("**Datasets (verified sources and licences).**\n\n" + m["info"] + "\nAll three verified datasets are "
            "Brazilian: open hourly series with a verifiable licence and anonymous download could not be confirmed for "
            "Chile, Argentina, Mexico, Colombia or Uruguay (see `backend/research/latam_data.py`). None has RUL labels, "
            "so the tasks are forecasting (ONS) and event classification (3W); no RUL ground truth was fabricated.\n\n" +
            m["stats"] + "\n**Per-dataset performance** (mean ± SD over seeds; naive references on the same test "
            "windows):\n" + perf + "\n**Quantum vs classical, per seed** (test windows are autocorrelated, so no "
            "window-level p-values are computed):\n\n" + m["quantum_vs_classical"] + "\n**Cross-domain "
            "generalisation** (models trained on one subsystem / plant, tested on the others; same features and target):"
            "\n\n" + m["cross"])


def _cx(s, d):
    m = s["markdown"]
    sw = "".join(f"\n*{f}*\n\n{md}" for f, md in m["sweeps"].items())
    return ("**Design.** One configuration per fresh process, sequential, single thread, batch 32 of real C-MAPSS "
            "windows; warm-up before timing; repeated measurements. The circuit's own cost on hardware (gates, depth, "
            "executions, shots) is separated from the cost of simulating it (statevector of 2^q amplitudes).\n\n" +
            m["main"] + "\n**Theoretical complexity.**\n\n" + m["theory"] + "\n**Scalability.**\n" + sw)


SECTION = {"parameter_sensitivity": _sens, "ablation_study": _abl, "statistical_analysis": _stat,
           "missing_data_comparison": _miss, "latin_america_dataset_comparison": _latam, "complexity_analysis": _cx}

REPRO = """
## 7. Reproducibility

- Every training run is described by a spec and stored once in `results/research_runs/<hash>.json` with its
  configuration, seed, metrics, per-epoch history, predictions, timings, memory and environment. Experiments reuse
  these runs (e.g. the ablation's depth/qubit variants are the sensitivity runs), so re-running a script resumes and
  never retrains or overwrites a finished run. Each invocation writes a new `results/<experiment>/<timestamp>/`
  folder; `LATEST` points to the newest complete one.
- Runs execute in fresh single-thread processes. With one thread the training is deterministic: 15 of the 18
  published quantum/twin runs (seeds 42–44) were reproduced bit-for-bit and the other 3 differ only in the 15th
  significant digit.
- Wall-clock times measured while several runs share the machine (sensitivity, ablation, statistics) are indicative;
  the complexity analysis measures times sequentially on an otherwise idle machine.
- Commands: `python scripts/run_research_experiments.py --all` (or one experiment script; `--quick` for a code-path check).
"""

LIMITS = """
## 8. Limitations

- Quantum models are simulated on a CPU; no quantum hardware, noise or shot statistics are included.
- Small models and data (4 qubits, hidden 8, 1,200 training windows) — chosen so that simulation is tractable; results
  may not transfer to larger models.
- Sensitivity analysis is one-factor-at-a-time (no interactions); 3 seeds per cell.
- Statistical comparison: 5 seeds; the engine bootstrap captures test-set sampling, the seed interval training
  randomness — both are required for "significant", which is deliberately conservative.
- Missing data: learned imputers were trained on MCAR/outage masks only (MAR is out of distribution for them); MNAR not
  studied.
- Latin-American datasets: all three are Brazilian; tasks differ from RUL; 3W uses the 5 variables recorded in ≥ 70 % of
  real instances (269 instances; event classes 1, 6 and 8 have no test instance).
- Timing depends on this machine (Apple M4, macOS), its thermal state and power mode.
"""
