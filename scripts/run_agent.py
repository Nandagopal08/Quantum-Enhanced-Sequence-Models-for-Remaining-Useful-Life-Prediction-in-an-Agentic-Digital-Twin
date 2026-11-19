"""Run the missing-data maintenance agent (single LangGraph agent) on one engine, in the terminal.

    python scripts/run_agent.py                                             # engine 34, 30 % random gaps
    python scripts/run_agent.py --asset FD001-test-unit20 --missing-rate 0.4 --pattern block
    python scripts/run_agent.py --imputer mean                              # watch the check reject a poor method
    python scripts/run_agent.py --maintenance --n-assets 5 --decision approve   # the seven-agent maintenance workflow

Steps: data quality → plan → impute → check (retries the next-best imputer on rejection) → forecast → report.
Needs the trained quantum sequence models (python scripts/run_quantum_seq.py FD001 --seeds 42). The narrative is
deterministic unless a local LLM is configured (QADT_LLM_PROVIDER / System Settings); the output says which.
"""
import sys

from _cli import csv, log, parser, run

ap = parser(__doc__)
ap.add_argument("--asset", default="FD001-test-unit34")
ap.add_argument("--missing-rate", type=float, default=0.3)
ap.add_argument("--pattern", choices=("mcar", "block"), default="mcar")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--imputer", default=None, help="force the first imputer (the check may reject it)")
ap.add_argument("--max-attempts", type=int, default=3)
ap.add_argument("--no-llm", action="store_true", help="deterministic narrative only")
ap.add_argument("--maintenance", action="store_true", help="run the seven-agent maintenance workflow instead")
ap.add_argument("--assets", default=None)
ap.add_argument("--n-assets", type=int, default=5)
ap.add_argument("--decision", choices=("approve", "reject"), default=None)
a = ap.parse_args()


def main():
    from backend import workflows as w
    if a.maintenance:
        return w.run_maintenance_agents(csv(a.assets), a.asset.split("-")[0], a.n_assets, decision=a.decision,
                                        use_llm=not a.no_llm)
    r = w.run_missing_data_agents(a.asset, a.missing_rate, a.pattern, a.seed, a.imputer, not a.no_llm, a.max_attempts)
    rep = r.get("summary") or {}
    log.info("result: status %s · imputer %s · RUL %s · confidence %s", r["status"], rep.get("imputer"),
             rep.get("rul_pred"), rep.get("confidence"))
    ev = r.get("evaluation") or {}
    if ev:
        log.info("scored against the hidden true values (missingness was simulated): imputation RMSE %.3f "
                 "(linear %.3f), true RUL %s", ev.get("imputation_rmse_true", float("nan")),
                 ev.get("linear_rmse_true", float("nan")), ev.get("rul_true"))
    return r


sys.exit(run("run_agent", a, main))
