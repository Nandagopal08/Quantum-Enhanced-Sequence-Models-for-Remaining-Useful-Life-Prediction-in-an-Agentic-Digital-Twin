"""Research evaluation framework (sensitivity, ablation, statistics, missing data, extra datasets, complexity).

Every training run is described by a *spec* (a small JSON-able dict). Its result is stored once under
``results/research_runs/<key>.json`` (key = hash of the spec) and reused by every experiment that needs the same
run, so experiments are resumable and never retrain or overwrite a finished run. Experiment reports are written
to ``results/<experiment>/<experiment_id>/`` — a new folder per invocation, never overwriting an earlier one.
"""
