"""Missing-data comparison: 10–50 % missing × MCAR / MAR / sensor outages × zero, mean, median, MICE, LOCF, linear and
the six learned imputers; imputation error and downstream RUL error.

    python scripts/run_missing_data_comparison.py             # full experiment (resumable per condition)
    python scripts/run_missing_data_comparison.py --quick     # one rate, one seed (results/_quick/)

Needs the trained quantum-sequence imputers and RUL models (scripts/run_quantum_seq.py --seeds 42,43,44).
Configuration: experiments/missing_data_comparison/config.json · output: results/missing_data_comparison/<id>/
"""
import sys

from _research import main

if __name__ == "__main__":
    sys.exit(main("run_missing_data_comparison", "missing_data_comparison", "missing", __doc__))
