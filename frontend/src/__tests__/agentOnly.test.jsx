import { render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { vi } from "vitest";
import { AppRoutes } from "../App";

vi.mock("../services/api", async (orig) => {
  const real = await orig();
  return {
    ...real,
    api: {
      health: () => Promise.resolve({ ui_mode: "agent", storage: { mode: "development" } }),
      qseqAgentStatus: () => Promise.resolve({ ready: false, benchmark_report: false, rul_models: [], imputers: ["mean", "locf", "linear"],
        hint: "train the models first: python scripts/run_quantum_seq.py FD001 --seeds 42" }),
      qseqRuns: () => Promise.resolve([]), qseqRunEventsUrl: () => null,
    },
  };
});

test("agent-only mode shows only the agent, whatever the URL", async () => {
  render(<MemoryRouter initialEntries={["/settings"]}><AppRoutes agentOnly /></MemoryRouter>);
  expect(await screen.findByRole("heading", { level: 1, name: "Missing-Data Maintenance Agent" })).toBeInTheDocument();
  expect(screen.getByRole("button", { name: /Run agent/ })).toBeInTheDocument();
  expect(await screen.findByText(/run_quantum_seq.py FD001 --seeds 42/)).toBeInTheDocument();   // not-ready hint
  expect(screen.queryByText("System Settings")).not.toBeInTheDocument();                         // no sidebar / pages
  expect(screen.queryByText("Dashboard Overview")).not.toBeInTheDocument();
});

test("the full dashboard also offers the agent page at /agent", async () => {
  render(<MemoryRouter initialEntries={["/agent"]}><AppRoutes /></MemoryRouter>);
  expect(await screen.findByRole("heading", { level: 1, name: "Missing-Data Maintenance Agent" })).toBeInTheDocument();
});
