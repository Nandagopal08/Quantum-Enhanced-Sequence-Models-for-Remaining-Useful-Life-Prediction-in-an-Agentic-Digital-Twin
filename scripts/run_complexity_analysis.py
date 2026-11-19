"""Computational complexity: theoretical operation counts and measured latency / training-step time / memory / model
size / circuit cost of the classical and quantum models, plus scalability sweeps (sequence length, hidden size, batch,
qubits, circuit depth, layers).

    python scripts/run_complexity_analysis.py            # full analysis (sequential; run on an idle Mac on mains power)
    python scripts/run_complexity_analysis.py --quick    # tiny check (results/_quick/)
    python scripts/run_complexity_analysis.py --force    # measure even if other research runs are active

Configuration: experiments/complexity_analysis/config.json · output: results/complexity_analysis/<id>/
"""
import sys

from _research import main


def extra(ap):
    ap.add_argument("--force", action="store_true", help="measure although other experiments are running")


if __name__ == "__main__":
    sys.exit(main("run_complexity_analysis", "complexity_analysis", "complexity", __doc__, extra))
