"""Parameter sensitivity of the Quantum LSTM, its classical twin and a standard LSTM (one factor at a time).

    python scripts/run_parameter_sensitivity.py                 # full experiment (resumable: finished runs are reused)
    python scripts/run_parameter_sensitivity.py --quick         # tiny check of the code path (results/_quick/)
    python scripts/run_parameter_sensitivity.py --workers 4     # parallel single-thread training processes
    python scripts/run_parameter_sensitivity.py --seeds 42,43   # override the configured seeds

Configuration: experiments/parameter_sensitivity/config.json · output: results/parameter_sensitivity/<experiment-id>/
"""
import sys

from _research import main

if __name__ == "__main__":       # required: training runs in spawned worker processes
    sys.exit(main("run_parameter_sensitivity", "parameter_sensitivity", "sensitivity", __doc__))
