// @vitest-environment jsdom
import React from "react";
import { describe, it, expect } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import App from "../src/App.jsx";

const click = (name) => fireEvent.click(screen.getByRole("button", { name }));
describe("dashboard smoke (needs API on :8000)", () => {
  it("shows sample banner and each non-map page loads real API data", async () => {
    render(<App />);
    await waitFor(() => expect(screen.getByRole("alert").textContent).toMatch(/SAMPLE MODE/), { timeout: 15000 });
    await waitFor(() => expect(screen.getByText(/Monitored cells/)).toBeTruthy(), { timeout: 60000 });
    click("Model performance");
    await waitFor(() => expect(screen.getByText(/All metrics \(test\)/)).toBeTruthy(), { timeout: 20000 });
    expect(screen.getByText(/Accuracy is shown because it was requested/)).toBeTruthy();
    click("Alerts");
    await waitFor(() => expect(screen.getByText(/Simulated alert thresholds/)).toBeTruthy());
    click("History");
    await waitFor(() => expect(screen.getByText(/Static snapshot by elevation band/)).toBeTruthy(), { timeout: 20000 });
  }, 120000);
});
