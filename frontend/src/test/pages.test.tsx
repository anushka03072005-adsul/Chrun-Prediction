import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router";
import { describe, expect, it, vi } from "vitest";

import AgentPage from "../pages/Agent";
import { DriftCheck } from "../pages/Batch";
import CustomerDetailPage from "../pages/CustomerDetail";
import CustomersPage from "../pages/Customers";

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });
}

const customer = {
  customer_id: "1400-MMYXY",
  risk: 0.946,
  at_risk: true,
  p_churn_6m: 0.054,
  clv: 2032.5,
  value_at_risk: 1922.43,
  top_driver: "Contract",
  contract: "Month-to-month",
  internet_service: "Fiber optic",
  payment_method: "Electronic check",
  tenure: 3,
  monthly_charges: 105.9,
  scored_at: "2026-12-14T06:00:00Z",
};

describe("At-risk customers page", () => {
  it("shows API data and sends filters and sorting to the API", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockImplementation(async () => json({ total: 1, limit: 25, offset: 0, items: [customer] }));
    render(
      <MemoryRouter initialEntries={["/customers?contract=One%20year"]}>
        <CustomersPage />
      </MemoryRouter>,
    );
    expect(await screen.findByText("1400-MMYXY")).toBeTruthy();
    expect(screen.getByText("1,922")).toBeTruthy();
    const url = String(fetchMock.mock.calls[0]![0]);
    expect(url).toContain("/api/customers?");
    expect(url).toContain("at_risk=true");
    expect(url).toContain("contract=One+year");
    expect(url).toContain("sort=value_at_risk");

    fireEvent.click(screen.getByRole("button", { name: /Churn risk/ }));
    await waitFor(() => expect(String(fetchMock.mock.calls.at(-1)![0])).toContain("sort=risk"));
  });

  it("shows an error with a retry when the API is down", async () => {
    vi.spyOn(globalThis, "fetch").mockRejectedValue(new TypeError("Failed to fetch"));
    render(
      <MemoryRouter>
        <CustomersPage />
      </MemoryRouter>,
    );
    expect((await screen.findByRole("alert")).textContent).toContain("Cannot reach the RetainIQ API");
    expect(screen.getByRole("button", { name: "Retry" })).toBeTruthy();
  });
});

describe("Customer detail page", () => {
  it("explains a 404 as a customer that has not been scored", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(json({ detail: "not scored" }, 404));
    render(
      <MemoryRouter initialEntries={["/customers/NOPE-0000"]}>
        <Routes>
          <Route path="/customers/:id" element={<CustomerDetailPage />} />
        </Routes>
      </MemoryRouter>,
    );
    expect(await screen.findByText(/has not been scored/)).toBeTruthy();
  });
});

describe("Ask RetainIQ page", () => {
  it("renders when scrollIntoView returns a Promise (recent Chromium)", async () => {
    Element.prototype.scrollIntoView = vi.fn(() => Promise.resolve()) as never;
    render(
      <MemoryRouter>
        <AgentPage />
      </MemoryRouter>,
    );
    expect(await screen.findByText("Try one of these:")).toBeTruthy();
    delete (Element.prototype as { scrollIntoView?: unknown }).scrollIntoView;
  });

  it("streams the answer without exposing raw tool data", async () => {
    const sse =
      'event: tool_call\ndata: {"type":"tool_call","name":"query_customers","arguments":"{}"}\n\n' +
      'event: answer\ndata: {"type":"answer","content":"**712** customers are at risk.",' +
      '"trace":[{"tool":"query_customers","arguments":{"at_risk":true},"result":{"total_matching":712}}]}\n\n';
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(sse, { headers: { "content-type": "text/event-stream" } }),
    );
    render(
      <MemoryRouter>
        <AgentPage />
      </MemoryRouter>,
    );
    fireEvent.change(screen.getByLabelText("Question"), { target: { value: "How many at risk?" } });
    fireEvent.click(screen.getByRole("button", { name: "Ask" }));
    expect(await screen.findByText("712")).toBeTruthy();
    expect(screen.queryByText(/Tool calls/)).toBeNull(); // no raw tool data for end users
    expect(screen.queryByText(/total_matching/)).toBeNull();
    const body = JSON.parse(String((fetchMock.mock.calls[0]![1] as RequestInit).body));
    expect(body).toEqual({ message: "How many at risk?", history: [] });
  });

  it("shows a stream error instead of an answer", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response('event: error\ndata: {"type":"error","message":"HTTPStatusError: 429"}\n\n'),
    );
    render(
      <MemoryRouter>
        <AgentPage />
      </MemoryRouter>,
    );
    fireEvent.click(screen.getByText(/How many customers are at risk/));
    expect((await screen.findByRole("alert")).textContent).toContain("429");
  });
});

describe("Batch drift check", () => {
  it("asks the API on click and explains the result in plain words", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockImplementation(async () =>
      json({
        n_current: 120,
        n_reference: 5634,
        n_columns: 19,
        n_drifted: 11,
        share_drifted: 11 / 19,
        dataset_drift: true,
        drift_share_threshold: 0.5,
        columns: [
          { column: "Contract", method: "Z-test p_value", threshold: 0.05, score: 0.001, drifted: true },
          { column: "gender", method: "Z-test p_value", threshold: 0.05, score: 0.6, drifted: false },
        ],
      }),
    );
    render(<DriftCheck batchId="b-1" />);
    expect(fetchMock).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Compare with training data" }));
    expect(await screen.findByText(/look different from the training data/)).toBeTruthy();
    expect(screen.getByText(/11 of 19 inputs differ: Contract\./)).toBeTruthy();
    expect(String(fetchMock.mock.calls[0]?.[0])).toBe("/api/monitoring/drift?batch_id=b-1");
    expect(screen.getByRole("link", { name: /Full report/ }).getAttribute("href")).toBe(
      "/api/monitoring/drift/report?batch_id=b-1",
    );
    fetchMock.mockRestore();
  });

  it("shows the API's reason when there are too few customers", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockImplementation(async () => json({ detail: "need at least 30 scored customers" }, 422));
    render(<DriftCheck batchId="b-2" />);
    fireEvent.click(screen.getByRole("button", { name: "Compare with training data" }));
    expect((await screen.findByRole("alert")).textContent).toContain("need at least 30");
    fetchMock.mockRestore();
  });
});
