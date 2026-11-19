"""Shared command line for the research-experiment scripts (run_parameter_sensitivity.py, …)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from _cli import ROOT, csv, log, parser, run


def make_parser(doc: str, name: str):
    ap = parser(doc)
    g = ap.add_argument_group("experiment")
    g.add_argument("--config", default=str(ROOT / "experiments" / name / "config.json"), help="experiment configuration")
    g.add_argument("--seeds", default=None, help="override the configured seeds, e.g. 42,43")
    g.add_argument("--workers", type=int, default=None,
                   help="parallel single-thread training processes (default: CPUs − 2, at most 8)")
    g.add_argument("--quick", action="store_true",
                   help="tiny settings (64 windows, 1 epoch, 1 seed) to check the code path; written to results/_quick/")
    return ap


def load_config(args) -> dict:
    cfg = json.loads(Path(args.config).read_text())
    if args.seeds:
        cfg["seeds"] = csv(args.seeds, int)
        if "sweep_seeds" in cfg:
            cfg["sweep_seeds"] = cfg["seeds"][:3]
    if args.quick:
        os.environ["QADT_RESEARCH_QUICK"] = "1"
        if "seeds" in cfg:
            cfg["seeds"] = cfg["seeds"][:1] if not args.seeds else cfg["seeds"]
        if "sweep_seeds" in cfg:
            cfg["sweep_seeds"] = cfg["seeds"][:1]
    return cfg


def main(script: str, name: str, module: str, doc: str, extra=None) -> int:
    ap = make_parser(doc, name)
    if extra:
        extra(ap)
    args = ap.parse_args()

    def go():
        import importlib

        from backend.research.common import DEFAULT_WORKERS

        cfg = load_config(args)
        if extra:
            cfg["_args"] = {k: v for k, v in vars(args).items() if k not in ("config",)}
        mod = importlib.import_module(f"backend.research.{module}")
        summary = mod.run(cfg, args.workers or cfg.get("workers") or DEFAULT_WORKERS, progress=log.info)
        log.info("report: results/%s%s/%s/ (summary.json, tables/, figures/)", "_quick/" if args.quick else "",
                 getattr(mod, "NAME", name), summary.get("experiment_id"))
        for line in summary.get("interpretation", []):
            log.info("  %s", line)
        return {k: summary.get(k) for k in ("experiment_id", "n_runs", "n_completed", "incomplete_runs") if k in summary}

    return run(script, args, go)
