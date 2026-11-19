# Research experiments

Six optional experiments that extend the evaluation of the quantum and classical sequence models. Each folder holds
the experiment's `config.json`; the code is in `backend/research/`, the entry points are in `scripts/`, and every run
writes a new folder `results/<experiment>/<timestamp>/` with `summary.json`, `tables/` (Markdown + CSV) and `figures/`.

| Folder | Script | Question |
|---|---|---|
| `parameter_sensitivity/` | `run_parameter_sensitivity.py` | Which hyper-parameters (learning rate, batch, hidden size, LSTM layers, window, epochs, qubits, circuit depth, optimizer) change the Quantum LSTM / its classical twin / a standard LSTM most, and at what cost? |
| `ablation_study/` | `run_ablation_study.py` | Standard LSTM vs Quantum LSTM vs the Quantum LSTM with its circuits replaced by classical layers; circuits ablated at inference; depth and qubit variants. |
| `statistical_analysis/` | `run_statistical_analysis.py` | Do 10 models (3 quantum, 3 twins, LSTM, GRU, ridge, random forest) differ on the same task? Friedman, Wilcoxon + Holm, rank-biserial effect sizes, bootstrap CIs. |
| `missing_data_comparison/` | `run_missing_data_comparison.py` | 10–50 % missing × MCAR / MAR / outages × zero, mean, median, MICE, LOCF, linear, 6 learned imputers; imputation error and downstream RUL. |
| `latin_america_datasets/` | `run_latin_america_comparison.py` | Does the comparison hold on other sequential data? Petrobras 3W (oil wells), ONS hourly load, ONS hourly reservoirs — all Brazil, CC BY 4.0; per-domain and cross-domain. |
| `complexity_analysis/` | `run_complexity_analysis.py` | Theoretical operation counts vs measured latency, training-step time, memory, model size and circuit cost; scalability. |

```bash
python scripts/run_research_experiments.py --all --quick   # code-path check (minutes; results/_quick/)
caffeinate -i python scripts/run_research_experiments.py --all   # full run (hours; resumable — re-run to continue)
python scripts/run_research_experiments.py --only ablation,statistical
python scripts/run_research_experiments.py --report        # rebuild reports/ADDITIONAL_RESEARCH_EXPERIMENTS_REPORT.md
```

Rules the framework enforces: identical data splits / preprocessing / seeds across compared models; selection on
validation data only; finished runs are cached (`results/research_runs/`) and never retrained or overwritten; a new
report folder per invocation; every table and figure is computed from saved runs.
