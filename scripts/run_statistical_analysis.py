"""Ten-model statistical comparison on C-MAPSS FD001 (Friedman, Wilcoxon + Holm, rank-biserial, bootstrap CIs).

    python scripts/run_statistical_analysis.py                 # full experiment (resumable: finished runs are reused)
    python scripts/run_statistical_analysis.py --quick         # tiny check of the code path (results/_quick/)
    python scripts/run_statistical_analysis.py --workers 4     # parallel single-thread training processes
    python scripts/run_statistical_analysis.py --seeds 42,43   # override the configured seeds

Configuration: experiments/statistical_analysis/config.json · output: results/statistical_analysis/<experiment-id>/
"""
import sys

from _research import main

if __name__ == "__main__":       # required: training runs in spawned worker processes
    sys.exit(main("run_statistical_analysis", "statistical_analysis", "statistical", __doc__))
