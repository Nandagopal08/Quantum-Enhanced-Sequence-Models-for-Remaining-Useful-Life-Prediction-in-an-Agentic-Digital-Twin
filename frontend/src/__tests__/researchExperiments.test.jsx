import { render, screen, fireEvent } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { vi } from "vitest";
import { AppRoutes } from "../App";

const exps = [
  { name: "parameter_sensitivity", title: "Parameter sensitivity", script: "scripts/run_parameter_sensitivity.py", status: "running",
    running: true, progress: { done: 43, total: 207 }, figures: [], interpretation: [], data: null },
  { name: "ablation_study", title: "Ablation: standard LSTM vs Quantum LSTM", script: "scripts/run_ablation_study.py", status: "complete",
    experiment_id: "20261114_170029", figures: ["loss_curves.png"], interpretation: ["Quantum LSTM vs the standard LSTM: no significant difference"],
    data: { rows: [{ description: "B  Quantum LSTM", rmse: [17.72, 0.33], mae: [12.14, 0.42], r2: [0.804, 0.007], params: 649, quantum_params: 96, train_s: [400.6, 0.8] }],
      comparisons: [{ a: "B_q_lstm", b: "A_lstm", rmse_diff: -0.32, bootstrap_ci95: [-1.28, 0.58], seed_t_ci95: [-0.98, 0.34], wilcoxon_p_holm: 1, verdict: "no significant difference" }],
      sweeps: [], accuracy_horizon: 30,
      accuracy: [{ variant: "B_q_lstm", description: "B  Quantum LSTM", accuracy: 0.912, accuracy_std: 0.027, precision: 0.907, precision_std: 0.028,
        recall: 0.72, recall_std: 0.094, f1: 0.801, f1_std: 0.068, roc_auc: 0.974, roc_auc_std: 0.003, false_alarm_rate: 0.024, false_alarm_rate_std: 0.006 }] } },
  { name: "statistical_analysis", title: "Ten-model statistical comparison", script: "s", status: "not run", figures: [], interpretation: [], data: null },
];

vi.mock("../services/api", async (orig) => {
  const real = await orig();
  return { ...real, api: { health: () => Promise.resolve({ storage: { mode: "local", available: true }, llm: { available: false } }), researchExperiments: () => Promise.resolve({ experiments: exps }),
    researchFigureUrl: (e, f) => `/api/research/figures/${e}/${f}` } };
});

test("research page shows saved values, statuses and never invents results", async () => {
  render(<MemoryRouter initialEntries={["/research-experiments"]}><AppRoutes /></MemoryRouter>);
  expect(await screen.findByRole("heading", { level: 1, name: "Research Experiments" })).toBeInTheDocument();
  expect(screen.getByText("17.72 ± 0.33")).toBeInTheDocument();                       // value exactly as saved
  expect(screen.getByText(/no significant difference/, { selector: "li" })).toBeInTheDocument();
  expect(screen.getByText(/Classification accuracy — engine fails within 30 cycles/)).toBeInTheDocument();   // ablation accuracy card
  expect(screen.getByText("0.912 ± 0.027")).toBeInTheDocument();
  expect(screen.getByAltText("loss_curves.png")).toHaveAttribute("src", "/api/research/figures/ablation_study/loss_curves.png");
  fireEvent.click(screen.getByRole("button", { name: /Parameter sensitivity/ }));
  expect(screen.getByText("43 of 207 training runs saved")).toBeInTheDocument();      // running: progress, no numbers
  expect(screen.getByText(/running now/)).toBeInTheDocument();
  expect(screen.getByText("No saved results for this experiment yet.")).toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: /Ten-model/ }));
  expect(screen.getByText(/Not run yet/)).toBeInTheDocument();
});

test("ten-model tab shows the saved classification accuracy table", async () => {
  exps[2] = { name: "statistical_analysis", title: "Ten-model statistical comparison", script: "s", status: "complete", experiment_id: "x",
    figures: [], interpretation: [], data: {
      table: [{ model: "q_lstm", category: "quantum", rmse: [17.72, 0.33], rmse_ci95: [14, 21], mae: [12.1, 0.4], r2: [0.804, 0.007], params: 649 }],
      friedman: { chi2: 93.9, p_value: 2.6e-16, average_rank: { q_lstm: 4.58 }, seed_blocks: { chi2: 38, p_value: 1.7e-5 } }, pairs: [],
      accuracy: [{ model: "q_lstm", accuracy: 0.912, accuracy_std: 0.027, precision: 0.907, precision_std: 0.028, recall: 0.72, recall_std: 0.094,
        f1: 0.801, f1_std: 0.068, roc_auc: 0.974, roc_auc_std: 0.003, false_alarm_rate: 0.024, false_alarm_rate_std: 0.006 }],
      accuracy_horizon: 30 } };
  render(<MemoryRouter initialEntries={["/research-experiments"]}><AppRoutes /></MemoryRouter>);
  await screen.findByRole("heading", { level: 1, name: "Research Experiments" });
  fireEvent.click(screen.getByRole("button", { name: /Ten-model/ }));
  expect(screen.getByText(/Classification accuracy — engine fails within 30 cycles/)).toBeInTheDocument();
  expect(screen.getByText("0.912 ± 0.027")).toBeInTheDocument();
  expect(screen.getByText("0.801 ± 0.068")).toBeInTheDocument();
});
