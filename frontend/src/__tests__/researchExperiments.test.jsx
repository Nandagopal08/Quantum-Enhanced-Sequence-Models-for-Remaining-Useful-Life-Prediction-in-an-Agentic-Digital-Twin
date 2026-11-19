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
      sweeps: [] } },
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
  expect(screen.getByAltText("loss_curves.png")).toHaveAttribute("src", "/api/research/figures/ablation_study/loss_curves.png");
  fireEvent.click(screen.getByRole("button", { name: /Parameter sensitivity/ }));
  expect(screen.getByText("43 of 207 training runs saved")).toBeInTheDocument();      // running: progress, no numbers
  expect(screen.getByText(/running now/)).toBeInTheDocument();
  expect(screen.getByText("No saved results for this experiment yet.")).toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: /Ten-model/ }));
  expect(screen.getByText(/Not run yet/)).toBeInTheDocument();
});
