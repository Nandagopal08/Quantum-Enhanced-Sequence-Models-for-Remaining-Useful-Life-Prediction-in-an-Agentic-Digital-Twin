"""Latin-American sequential datasets (Brazil: Petrobras 3W, ONS hourly load, ONS hourly reservoir data): download,
dataset-specific preprocessing, Quantum LSTM vs classical models per domain, cross-domain generalisation.

    python scripts/run_latin_america_comparison.py            # full experiment (downloads only missing files; resumable)
    python scripts/run_latin_america_comparison.py --quick    # 1 epoch, 1 domain per dataset (results/_quick/)

Sources, licences and preprocessing: backend/research/latam_data.py · configuration:
experiments/latin_america_datasets/config.json · output: results/latin_america_dataset_comparison/<id>/
"""
import sys

from _research import main

if __name__ == "__main__":
    sys.exit(main("run_latin_america_comparison", "latin_america_datasets", "latam", __doc__))
