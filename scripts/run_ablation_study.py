"""Ablation study: standard LSTM vs Quantum LSTM vs the Quantum LSTM with its circuits replaced by classical layers.

    python scripts/run_ablation_study.py                 # full experiment (resumable: finished runs are reused)
    python scripts/run_ablation_study.py --quick         # tiny check of the code path (results/_quick/)
    python scripts/run_ablation_study.py --workers 4     # parallel single-thread training processes
    python scripts/run_ablation_study.py --seeds 42,43   # override the configured seeds

Configuration: experiments/ablation_study/config.json · output: results/ablation_study/<experiment-id>/
"""
import sys

from _research import main

if __name__ == "__main__":       # required: training runs in spawned worker processes
    sys.exit(main("run_ablation_study", "ablation_study", "ablation", __doc__))
