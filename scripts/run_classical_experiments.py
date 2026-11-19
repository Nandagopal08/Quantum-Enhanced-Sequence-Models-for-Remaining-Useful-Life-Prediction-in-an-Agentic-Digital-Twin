"""Classical experiments only: C-MAPSS RUL models (Random Forest, XGBoost, LightGBM, CatBoost, LSTM, GRU, CNN-LSTM,
Transformer) and IMS bearing anomaly detectors. Deep models train on Apple MPS when available (see --device).

    python scripts/run_classical_experiments.py                         # FD001, all RUL models, IMS 2nd_test
    python scripts/run_classical_experiments.py --subset FD002 --rul-models lstm,xgboost --epochs 40
    python scripts/run_classical_experiments.py --ims-tests 2nd_test,1st_test,3rd_test   # + cross-test model
    python scripts/run_classical_experiments.py --skip-anomaly --retrain

Existing trained models are kept (and reused) unless --retrain; the old version is then archived under
models/classical_ai/_history/. Training resumes from checkpoints/ after an interruption.
"""
import sys

from _cli import csv, parser, run

ap = parser(__doc__)
ap.add_argument("--subset", default="FD001", choices=("FD001", "FD002", "FD003", "FD004"))
ap.add_argument("--rul-models", default=None, help="default: all 8")
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--ims-tests", default="2nd_test")
ap.add_argument("--anomaly-epochs", type=int, default=60)
ap.add_argument("--skip-rul", action="store_true")
ap.add_argument("--skip-anomaly", action="store_true")
ap.add_argument("--retrain", action="store_true", help="replace existing trained models (old versions archived)")
a = ap.parse_args()


def main():
    from backend.workflows import train_anomaly_suite, train_rul_suite
    out = {}
    if not a.skip_rul:
        out["rul"] = train_rul_suite(a.subset, csv(a.rul_models), a.epochs, a.seed, retrain=a.retrain)
    if not a.skip_anomaly:
        out["anomaly"] = train_anomaly_suite(csv(a.ims_tests), a.anomaly_epochs, retrain=a.retrain)
    return out


sys.exit(run("run_classical_experiments", a, main))
