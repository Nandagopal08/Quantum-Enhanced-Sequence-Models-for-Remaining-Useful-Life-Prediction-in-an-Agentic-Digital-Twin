import { useState } from "react";
import { RefreshCw } from "lucide-react";
import { api } from "../services/api";
import { useApi } from "../hooks/useApi";
import { Badge, Button, Card, Empty, ErrorBox, Loading, Notice, PageHeader, ProgressBar, Table, cx, fmt } from "../components/ui";

// Saved summaries store "mean ± SD" as [mean, sd]; plain numbers are shown as they are.
const ms = (v, d = 2) => {
  if (v === null || v === undefined) return "—";
  if (Array.isArray(v)) return v[0] === null || v[0] === undefined ? "—" : `${fmt.n(v[0], d)}${v[1] != null ? ` ± ${fmt.n(v[1], d)}` : ""}`;
  return fmt.n(v, d);
};
const p = (v) => (v === null || v === undefined ? "—" : v < 0.001 ? v.toExponential(1) : fmt.n(v, 3));
const ci = (c, d = 2) => (c && c[0] != null ? `[${fmt.n(c[0], d)}, ${fmt.n(c[1], d)}]` : "—");
const LABEL = {
  q_lstm: "Quantum LSTM", c_lstm: "LSTM twin", lstm: "LSTM (standard)", gru: "GRU (standard)", q_transformer: "Quantum Transformer",
  c_transformer: "Transformer twin", q_cnn_lstm: "Quantum CNN-LSTM", c_cnn_lstm: "CNN-LSTM twin", ridge: "Ridge regression",
  random_forest: "Random forest",
};
const L = (m) => LABEL[m] || m;
const STATUS_TONE = { complete: "green", running: "blue", incomplete: "amber", "not run": "slate" };

function Figures({ exp }) {
  if (!exp.figures?.length) return null;
  return (
    <div className="mt-4 grid gap-4 xl:grid-cols-2">
      {exp.figures.map((f) => (
        <figure key={f} className="rounded-lg border border-slate-200 bg-white p-2">
          <img src={api.researchFigureUrl(exp.name, f)} alt={f} className="w-full" loading="lazy" />
          <figcaption className="mt-1 text-xs text-slate-500">{f.replace(/_/g, " ").replace(".png", "")}</figcaption>
        </figure>
      ))}
    </div>
  );
}

function Sensitivity({ d }) {
  return (<>
    <Card title="Factor importance" subtitle="Spread of the seed-mean validation RMSE over each factor's values (one factor at a time)" className="mb-4">
      <Table rows={[...d.importance].sort((a, b) => (a.model + a.rank).localeCompare(b.model + b.rank))} columns={[
        { key: "model", label: "Model", render: (r) => L(r.model) }, { key: "rank", label: "Rank", align: "right" },
        { key: "factor", label: "Factor" }, { key: "v", label: "Val RMSE range", align: "right", render: (r) => fmt.n(r.val_rmse_range, 2) },
        { key: "t", label: "Test RMSE range", align: "right", render: (r) => fmt.n(r.test_rmse_range, 2) },
        { key: "b", label: "Best (val)", render: (r) => String(r.best_value_by_val) }]} maxHeight={360} />
    </Card>
    <Card title="Best single change, selected on validation" className="mb-4">
      <Table rows={d.best} columns={[{ key: "model", label: "Model", render: (r) => L(r.model) },
        { key: "c", label: "Change", render: (r) => `${r.factor} = ${r.value}` },
        { key: "v", label: "Val RMSE", align: "right", render: (r) => fmt.n(r.val_rmse, 2) },
        { key: "t", label: "Test RMSE", align: "right", render: (r) => `${fmt.n(r.test_rmse, 2)} ± ${fmt.n(r.test_rmse_sd, 2)}` },
        { key: "bt", label: "Baseline test", align: "right", render: (r) => fmt.n(r.baseline_test_rmse, 2) }]} />
    </Card>
  </>);
}

function Ablation({ d }) {
  return (<>
    <Card title="Variants (5 seeds)" className="mb-4"><Table rows={d.rows} columns={[
      { key: "description", label: "Variant" }, { key: "rmse", label: "Test RMSE", align: "right", render: (r) => ms(r.rmse) },
      { key: "mae", label: "MAE", align: "right", render: (r) => ms(r.mae) }, { key: "r2", label: "R²", align: "right", render: (r) => ms(r.r2, 3) },
      { key: "params", label: "Params (circuit)", align: "right", render: (r) => `${r.params ?? "—"} (${r.quantum_params || 0})` },
      { key: "train", label: "Train s", align: "right", render: (r) => ms(r.train_s, 1) }]} /></Card>
    {d.accuracy?.length ? (
      <Card title={`Classification accuracy — engine fails within ${d.accuracy_horizon ?? 30} cycles (100 test engines, mean ± SD over seeds)`} className="mb-4">
        <Table rows={d.accuracy} rowKey={(r) => r.variant} columns={[
          { key: "description", label: "Variant" },
          { key: "accuracy", label: "Accuracy", align: "right", render: (r) => ms([r.accuracy, r.accuracy_std], 3) },
          { key: "precision", label: "Precision", align: "right", render: (r) => ms([r.precision, r.precision_std], 3) },
          { key: "recall", label: "Recall", align: "right", render: (r) => ms([r.recall, r.recall_std], 3) },
          { key: "f1", label: "F1", align: "right", render: (r) => ms([r.f1, r.f1_std], 3) },
          { key: "auc", label: "ROC-AUC", align: "right", render: (r) => ms([r.roc_auc, r.roc_auc_std], 3) },
          { key: "far", label: "False-alarm rate", align: "right", render: (r) => ms([r.false_alarm_rate, r.false_alarm_rate_std], 3) }]} />
        <p className="mt-2 text-xs text-slate-500">From the same saved per-engine predictions as the RMSE table. B₀ (circuits removed at inference)
          stores only its RMSE, so it has no accuracy row.</p>
      </Card>) : null}
    <Card title="Paired tests (100 test engines; Holm-adjusted)" className="mb-4"><Table rows={d.comparisons} columns={[
      { key: "ab", label: "A vs B", render: (r) => `${r.a} vs ${r.b}` }, { key: "d", label: "ΔRMSE", align: "right", render: (r) => fmt.n(r.rmse_diff, 2) },
      { key: "ce", label: "95% CI engines", render: (r) => ci(r.bootstrap_ci95) }, { key: "cs", label: "95% CI seeds", render: (r) => ci(r.seed_t_ci95) },
      { key: "p", label: "Holm p", align: "right", render: (r) => p(r.wilcoxon_p_holm) }, { key: "verdict", label: "Verdict" }]} /></Card>
    <Card title="Quantum LSTM: circuit depth and qubits (3 seeds)" className="mb-4"><Table rows={d.sweeps} columns={[
      { key: "factor", label: "Factor", render: (r) => (r.factor === "layers" ? "variational layers" : "qubits") }, { key: "value", label: "Value", align: "right" },
      { key: "rmse", label: "Test RMSE", align: "right", render: (r) => ms(r.rmse) }, { key: "val", label: "Val RMSE", align: "right", render: (r) => ms(r.val_rmse) },
      { key: "params", label: "Params", align: "right" }, { key: "t", label: "Train s", align: "right", render: (r) => ms(r.train_s, 0) }]} /></Card>
  </>);
}

function Statistical({ d }) {
  const f = d.friedman;
  const rows = [...d.table].sort((a, b) => a.rmse[0] - b.rmse[0]);
  return (<>
    <Card title="Ten models on C-MAPSS FD001 (5 seeds, same data and engines)" className="mb-4"><Table rows={rows} rowKey={(r) => r.model} columns={[
      { key: "model", label: "Model", render: (r) => L(r.model) }, { key: "category", label: "Category" },
      { key: "rmse", label: "Test RMSE", align: "right", render: (r) => ms(r.rmse) }, { key: "ci", label: "95% CI (engines)", render: (r) => ci(r.rmse_ci95) },
      { key: "mae", label: "MAE", align: "right", render: (r) => ms(r.mae) }, { key: "r2", label: "R²", align: "right", render: (r) => ms(r.r2, 3) },
      { key: "rank", label: "Avg rank", align: "right", render: (r) => fmt.n(f.average_rank[r.model], 2) },
      { key: "params", label: "Params", align: "right", render: (r) => fmt.int(r.params) }]} /></Card>
    {d.accuracy?.length ? (
      <Card title={`Classification accuracy — engine fails within ${d.accuracy_horizon ?? 30} cycles (100 test engines, mean ± SD over seeds)`} className="mb-4">
        <Table rows={d.accuracy} rowKey={(r) => r.model} columns={[
          { key: "model", label: "Model", render: (r) => L(r.model) },
          { key: "accuracy", label: "Accuracy", align: "right", render: (r) => ms([r.accuracy, r.accuracy_std], 3) },
          { key: "precision", label: "Precision", align: "right", render: (r) => ms([r.precision, r.precision_std], 3) },
          { key: "recall", label: "Recall", align: "right", render: (r) => ms([r.recall, r.recall_std], 3) },
          { key: "f1", label: "F1", align: "right", render: (r) => ms([r.f1, r.f1_std], 3) },
          { key: "auc", label: "ROC-AUC", align: "right", render: (r) => ms([r.roc_auc, r.roc_auc_std], 3) },
          { key: "far", label: "False-alarm rate", align: "right", render: (r) => ms([r.false_alarm_rate, r.false_alarm_rate_std], 3) }]} />
        <p className="mt-2 text-xs text-slate-500">Computed from the same saved per-engine predictions as the RMSE table: an engine is predicted
          positive when its predicted RUL ≤ {d.accuracy_horizon ?? 30} cycles and is truly positive when its actual RUL ≤ {d.accuracy_horizon ?? 30}.</p>
      </Card>) : null}
    <Notice>Friedman test (blocks = 100 engines): χ² = {fmt.n(f.chi2, 1)}, p = {p(f.p_value)}; seeds as blocks: χ² = {fmt.n(f.seed_blocks.chi2, 1)}, p = {p(f.seed_blocks.p_value)}.
      “Significant” below requires Holm p &lt; 0.05 and both confidence intervals excluding 0; practical relevance = |ΔRMSE| ≥ 1 cycle.</Notice>
    <Card title="Pairwise comparisons (45 pairs)" className="my-4"><Table maxHeight={420} rows={d.pairs} columns={[
      { key: "a", label: "A", render: (r) => L(r.a) }, { key: "b", label: "B", render: (r) => L(r.b) },
      { key: "d", label: "ΔRMSE (A−B)", align: "right", render: (r) => fmt.n(r.rmse_diff, 2) }, { key: "ci", label: "95% CI engines", render: (r) => ci(r.bootstrap_ci95) },
      { key: "p", label: "Holm p", align: "right", render: (r) => p(r.wilcoxon_p_holm) }, { key: "rb", label: "Rank-biserial", align: "right", render: (r) => fmt.n(r.rank_biserial, 2) },
      { key: "s", label: "Significant", render: (r) => (r.significant ? <Badge tone="blue">yes</Badge> : "no") },
      { key: "pr", label: "≥ 1 cycle", render: (r) => (r.practically_significant ? "yes" : "no") }]} /></Card>
  </>);
}

function Missing({ d }) {
  const [mech, setMech] = useState("mcar");
  const rows = d.rows.filter((r) => r.mechanism === mech);
  const methods = [...new Set(rows.map((r) => r.method))];
  const rates = [...new Set(rows.map((r) => r.rate))].sort();
  const table = methods.map((m) => ({ method: m, ...Object.fromEntries(rates.map((rt) => [rt, rows.find((r) => r.method === m && r.rate === rt)])) }));
  return (<>
    <Card title="Best method per condition" className="mb-4"><Table rows={d.best} columns={[
      { key: "mechanism", label: "Mechanism", render: (r) => r.mechanism.toUpperCase() }, { key: "rate", label: "Missing", render: (r) => fmt.pct(r.rate, 0) },
      { key: "b", label: "Best imputer (RMSE)", render: (r) => `${L(r.best_imputation)} (${fmt.n(r.rmse, 3)})` },
      { key: "n", label: "Best non-learned", render: (r) => `${r.best_non_learned} (${fmt.n(r.rmse_non_learned, 3)})` },
      { key: "d", label: "Best for RUL (Quantum LSTM)", render: (r) => `${L(r.best_downstream_q_lstm)} (${fmt.n(r.rul_rmse, 2)})` }]} /></Card>
    <Card title="Imputation RMSE (standardised units, mean ± SD over 3 seeds)" className="mb-4"
      actions={<div className="flex gap-1">{["mcar", "mar", "block"].map((m) => (
        <button key={m} onClick={() => setMech(m)} className={cx("rounded-md px-2 py-1 text-xs font-medium", mech === m ? "bg-indigo-600 text-white" : "bg-slate-100 text-slate-700")}>{m.toUpperCase()}</button>))}</div>}>
      <Table rows={table} rowKey={(r) => r.method} columns={[{ key: "method", label: "Method", render: (r) => L(r.method) },
        ...rates.map((rt) => ({ key: String(rt), label: fmt.pct(rt, 0), align: "right", render: (r) => ms(r[rt]?.rmse, 3) })),
        { key: "rul", label: "RUL RMSE @30%", align: "right", render: (r) => ms(r[0.3]?.rul_rmse_q_lstm) }]} />
    </Card>
    <Notice>Zero imputation equals mean imputation here because sensors are standardised with training statistics. MAR is outside the learned imputers' training distribution (they were trained on MCAR and outage masks).</Notice>
  </>);
}

function Latam({ d, limitations }) {
  const metric = (r) => (r.f1 ? ms(r.f1, 3) : ms(r.rmse, r.dataset === "ons_load" ? 0 : 2));
  return (<>
    <Notice tone="warn"><ul className="list-disc pl-4">{limitations.map((l) => <li key={l}>{l}</li>)}</ul></Notice>
    <Card title="Datasets (verified source and licence)" className="my-4"><Table rows={d.datasets} rowKey={(r) => r.dataset} columns={[
      { key: "dataset", label: "Dataset" }, { key: "country", label: "Country" }, { key: "publisher", label: "Publisher" },
      { key: "license", label: "Licence" }, { key: "task", label: "Task" },
      { key: "source", label: "Source", render: (r) => <a className="text-indigo-600 underline" href={r.source} target="_blank" rel="noreferrer">link</a> }]} /></Card>
    <Card title="Per-domain performance (test split; RMSE in MWmed for load, cm for reservoirs; F1 for 3W)" className="mb-4">
      <Table maxHeight={460} rows={d.performance} columns={[{ key: "dataset", label: "Dataset" }, { key: "domain", label: "Domain" },
        { key: "model", label: "Model", render: (r) => (r.dataset === "petrobras_3w" && r.model === "ridge" ? "Logistic regression" : L(r.model)) },
        { key: "seeds", label: "Seeds", align: "right", render: (r) => r.n_seeds || "naive" }, { key: "m", label: "RMSE / F1", align: "right", render: metric },
        { key: "r2", label: "R² / ROC-AUC", align: "right", render: (r) => (r.roc_auc ? ms(r.roc_auc, 3) : ms(r.r2, 3)) }]} /></Card>
    <Card title="Quantum LSTM vs classical, per seed" className="mb-4"><Table rows={d.quantum_vs_classical} columns={[
      { key: "dataset", label: "Dataset" }, { key: "domain", label: "Domain" }, { key: "vs", label: "vs", render: (r) => L(r.vs) },
      { key: "metric", label: "Metric" }, { key: "difference (Q-LSTM − other)", label: "Q-LSTM − other", align: "right" },
      { key: "Q-LSTM better in seeds", label: "Q-LSTM better in", align: "right" }]} /></Card>
  </>);
}

function Complexity({ d }) {
  return (<Card title="Measured cost (batch 32, single thread, sequential on an idle machine)" className="mb-4"><Table rows={d.rows} rowKey={(r) => r.model} columns={[
    { key: "model", label: "Model", render: (r) => L(r.model) }, { key: "params", label: "Params", align: "right", render: (r) => fmt.int(r.params) },
    { key: "inf", label: "Inference ms", align: "right", render: (r) => `${fmt.n(r.infer_ms_mean, 2)} ± ${fmt.n(r.infer_ms_sd, 2)}` },
    { key: "p95", label: "p95 ms", align: "right", render: (r) => fmt.n(r.infer_ms_p95, 2) },
    { key: "tr", label: "Train step ms", align: "right", render: (r) => fmt.n(r.train_step_ms, 1) },
    { key: "ep", label: "Est. epoch s", align: "right", render: (r) => fmt.n(r.epoch_s_est, 1) },
    { key: "cs", label: "Circuit share", align: "right", render: (r) => fmt.pct(r.circuit_share, 0) },
    { key: "mem", label: "Δ train MB", align: "right", render: (r) => fmt.n(r.mem_train_mb, 1) },
    { key: "size", label: "Size KB", align: "right", render: (r) => fmt.n(r.size_kb, 1) },
    { key: "dg", label: "Depth / gates", render: (r) => (r.depth ? `${r.depth} / ${r.gates}` : "—") }]} /></Card>);
}

const VIEWS = { parameter_sensitivity: Sensitivity, ablation_study: Ablation, statistical_analysis: Statistical,
  missing_data_comparison: Missing, latin_america_dataset_comparison: Latam, complexity_analysis: Complexity };

export default function ResearchExperiments() {
  const q = useApi(api.researchExperiments, []);
  const [tab, setTab] = useState("ablation_study");
  if (q.loading && !q.data) return (<><PageHeader title="Research Experiments" /><Loading /></>);
  if (q.error) return (<><PageHeader title="Research Experiments" /><ErrorBox error={q.error} code={q.code} onRetry={q.reload} /></>);
  const exps = q.data.experiments;
  const exp = exps.find((e) => e.name === tab) || exps[0];
  const View = VIEWS[exp.name];
  return (
    <>
      <PageHeader title="Research Experiments"
        description="Six research evaluations read from the saved experiment results (results/<experiment>/). Nothing is computed or entered on this page; quantum circuits are simulated and no quantum advantage is claimed."
        actions={<Button variant="secondary" icon={RefreshCw} onClick={q.reload} loading={q.loading}>Refresh</Button>} />
      <div className="mb-4 flex flex-wrap gap-2">
        {exps.map((e) => (
          <button key={e.name} onClick={() => setTab(e.name)}
            className={cx("flex items-center gap-2 rounded-lg border px-3 py-1.5 text-sm", tab === e.name ? "border-indigo-500 bg-indigo-50 text-indigo-800" : "border-slate-200 bg-white text-slate-700")}>
            {e.title}<Badge tone={STATUS_TONE[e.status]}>{e.status}</Badge>
          </button>))}
      </div>
      <Card title={exp.title} subtitle={exp.experiment_id ? `results/${exp.name}/${exp.experiment_id} · ${exp.script}` : exp.script} className="mb-4">
        {exp.progress && <div className="mb-3 max-w-md"><ProgressBar value={exp.progress.done / exp.progress.total} label={`${exp.progress.done} of ${exp.progress.total} training runs saved`} /></div>}
        {exp.status === "running" && <Notice>This experiment is running now; the page shows its saved results only after it finishes. Refresh to update the progress.</Notice>}
        {exp.status === "not run" && !exp.running && <Notice tone="warn">Not run yet — start it with <code>python {exp.script}</code>.</Notice>}
        {exp.status === "incomplete" && <Notice tone="warn">The latest report is incomplete (some runs are missing); re-run the script to finish it.</Notice>}
        {exp.interpretation?.length > 0 && (
          <ul className="mt-2 list-disc space-y-1 pl-5 text-sm text-slate-700">{exp.interpretation.map((l) => <li key={l}>{l}</li>)}</ul>)}
      </Card>
      {exp.data ? <View d={exp.data} limitations={exp.limitations || []} /> : <Empty>No saved results for this experiment yet.</Empty>}
      <Figures exp={exp} />
    </>
  );
}
