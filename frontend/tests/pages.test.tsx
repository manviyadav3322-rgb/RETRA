import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import AnalysePage from "@/app/analyse/page";
import HistoryPage from "@/app/history/page";
import HomePage from "@/app/page";
import { ResultClient } from "@/app/result/[ref]/ResultClient";
import { HISTORY_STORAGE_KEY } from "@/lib/history";
import type { HistoryEntry } from "@/lib/types";
import {
  PREDICTION_FLAGGED,
  PREDICTION_NOT_FLAGGED,
  VALID_ORDER,
  makeEntry,
  mockJson,
} from "./fixtures";
import {
  RTO_EXPERIMENTAL_HEALTH_DISABLED,
  RTO_HEALTH_DISABLED,
} from "./rto-fixtures";

const { pushMock, navState } = vi.hoisted(() => ({
  pushMock: vi.fn(),
  navState: { ref: "" },
}));

vi.mock("next/navigation", () => ({
  useRouter: () => ({ push: pushMock }),
  usePathname: () => "/",
  useParams: () => ({ ref: navState.ref }),
}));

type RouteHandler = (init?: RequestInit) => Response | Promise<Response>;

function installFetch(handlers: { predict?: RouteHandler }) {
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    let handler: RouteHandler | undefined;
    if (url.includes("/predict")) handler = handlers.predict;
    if (!handler) throw new TypeError(`Unexpected fetch: ${url}`);
    return handler(init);
  });
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

function seedHistory(entries: HistoryEntry[]) {
  window.localStorage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(entries));
}

async function choose(
  user: ReturnType<typeof userEvent.setup>,
  label: RegExp,
  option: string,
) {
  await user.click(screen.getByLabelText(label));
  await user.click(screen.getByRole("option", { name: option }));
}

async function fillValidForm(user: ReturnType<typeof userEvent.setup>) {
  await user.type(screen.getByLabelText(/^Age/), "30");
  await user.type(screen.getByLabelText(/^Past purchases/), "8");
  await user.type(screen.getByLabelText(/^Past return rate/), "30");
  await user.type(screen.getByLabelText(/^Price/), "49.99");
  await user.type(screen.getByLabelText(/^Discount/), "20");
  await user.type(screen.getByLabelText(/^Rating/), "4.2");
  await user.type(screen.getByLabelText(/^Session length/), "60");
  await user.type(screen.getByLabelText(/^Products viewed/), "12");
  await choose(user, /^Device type/, "Mobile");
  await choose(user, /^Product category/, "Clothing");
  await choose(user, /^Shipping method/, "Express");
  await choose(user, /^Payment method/, "Credit card");
  await user.click(screen.getByLabelText(/^Used a coupon/));
}

beforeEach(() => {
  pushMock.mockReset();
  navState.ref = "";
});

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe("Landing page", () => {
  it("shows RETRA, the van CTA and history link without an experimental note", () => {
    render(<HomePage />);

    expect(screen.getByRole("heading", { name: "RETRA" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Analyse an order" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Past predictions" })).toHaveAttribute(
      "href",
      "/history",
    );
    expect(screen.queryByRole("note")).not.toBeInTheDocument();
    expect(screen.queryByText(/not COD RTO/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/not a verified probability/i)).not.toBeInTheDocument();
    expect(document.querySelector("canvas.trail")).toBeInTheDocument();
    expect(screen.queryByText(/Fill with a sample order/i)).not.toBeInTheDocument();
  });

  it("plays the van route and then opens the analyse page", () => {
    vi.useFakeTimers();
    render(<HomePage />);

    const cta = screen.getByRole("button", { name: "Analyse an order" });
    fireEvent.click(cta);
    expect(cta).toHaveAttribute("aria-busy", "true");
    expect(pushMock).not.toHaveBeenCalled();

    act(() => {
      vi.advanceTimersByTime(4000);
    });

    expect(pushMock).toHaveBeenCalledWith("/analyse");
    expect(cta).not.toHaveAttribute("aria-busy");
  });
});

describe("Analyse page", () => {
  it("renders all 13 inputs in the four groups and validates before calling the API", async () => {
    const fetchMock = installFetch({});
    const user = userEvent.setup();
    render(<AnalysePage />);

    for (const label of [
      /^Age/,
      /^Past purchases/,
      /^Past return rate/,
      /^Price/,
      /^Discount/,
      /^Rating/,
      /^Product category/,
      /^Device type/,
      /^Session length/,
      /^Products viewed/,
      /^Used a coupon/,
      /^Shipping method/,
      /^Payment method/,
    ]) {
      expect(screen.getByLabelText(label)).toBeInTheDocument();
    }
    expect(screen.getByText("Customer profile")).toBeInTheDocument();
    expect(screen.getByText("Product details")).toBeInTheDocument();
    expect(screen.getByText("Shopping behaviour")).toBeInTheDocument();
    expect(screen.getByText("Order fulfilment")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Analyse" })).toBeInTheDocument();
    expect(screen.queryByText(/sample order/i)).not.toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Analyse" }));

    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Check the marked fields and try again.",
    );
    expect(screen.getByText("Customer age is required.")).toBeInTheDocument();
    expect(screen.getByText("Customer age is required.")).toBeInTheDocument();
    expect(screen.getByText("Device type is required.")).toBeInTheDocument();
    expect(screen.getByText("Check the marked fields and try again.")).toBeInTheDocument();
    expect(fetchMock).not.toHaveBeenCalled();

    // Schema range: past purchases must be at least 1 (not the prototype's 0).
    await user.type(screen.getByLabelText(/^Past purchases/), "0");
    await user.click(screen.getByRole("button", { name: "Analyse" }));
    expect(
      await screen.findByText("Past purchase count must be at least 1."),
    ).toBeInTheDocument();
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("opens a dropdown in the page, picks an option with a click and closes on Escape", async () => {
    installFetch({});
    const user = userEvent.setup();
    render(<AnalysePage />);

    const toggle = screen.getByLabelText(/^Device type/);
    expect(toggle).toHaveAttribute("aria-expanded", "false");
    expect(screen.queryByRole("listbox")).not.toBeInTheDocument();

    await user.click(toggle);
    expect(toggle).toHaveAttribute("aria-expanded", "true");
    expect(screen.getByRole("listbox", { name: "Device type" })).toBeInTheDocument();
    expect(screen.getAllByRole("option").map((option) => option.textContent)).toEqual([
      "Desktop",
      "Mobile",
      "Tablet",
    ]);

    await user.click(screen.getByRole("option", { name: "Tablet" }));
    expect(toggle).toHaveTextContent("Tablet");
    expect(toggle).toHaveAttribute("aria-expanded", "false");
    expect(screen.queryByRole("listbox")).not.toBeInTheDocument();

    await user.click(toggle);
    expect(screen.getByRole("listbox")).toBeInTheDocument();
    await user.keyboard("{Escape}");
    expect(screen.queryByRole("listbox")).not.toBeInTheDocument();
  });

  it("submits the real API payload, saves history and opens /result/<id>", async () => {
    const fetchMock = installFetch({
      predict: () => mockJson(PREDICTION_FLAGGED),
    });
    const user = userEvent.setup();
    render(<AnalysePage />);

    await fillValidForm(user);
    await user.click(screen.getByRole("button", { name: "Analyse" }));

    await waitFor(() => expect(pushMock).toHaveBeenCalledTimes(1), { timeout: 4000 });
    const target = pushMock.mock.calls[0][0] as string;
    expect(target).toMatch(/^\/result\//);
    const savedId = decodeURIComponent(target.replace("/result/", ""));

    const predictCall = fetchMock.mock.calls.find(([input]) =>
      String(input).includes("/predict"),
    );
    expect(String(predictCall?.[0])).toBe("http://localhost:8000/predict");
    expect(predictCall?.[1]?.method).toBe("POST");
    expect(JSON.parse(String(predictCall?.[1]?.body))).toEqual(VALID_ORDER);

    const stored = JSON.parse(window.localStorage.getItem(HISTORY_STORAGE_KEY) ?? "[]");
    expect(stored).toHaveLength(1);
    expect(stored[0].id).toBe(savedId);
    expect(stored[0].input).toEqual(VALID_ORDER);
    expect(stored[0].input.past_return_rate).toBe(0.3);
    expect(stored[0].result).toEqual(PREDICTION_FLAGGED);
  });

  it("shows a network error and keeps history unchanged", async () => {
    installFetch({
      predict: () => {
        throw new TypeError("Failed to fetch");
      },
    });
    const user = userEvent.setup();
    render(<AnalysePage />);

    await fillValidForm(user);
    await user.click(screen.getByRole("button", { name: "Analyse" }));

    expect(await screen.findByRole("alert")).toHaveTextContent(/Cannot reach the backend API/);
    expect(window.localStorage.getItem(HISTORY_STORAGE_KEY)).toBeNull();
    expect(pushMock).not.toHaveBeenCalled();
    expect(screen.getByRole("button", { name: "Analyse" })).toBeEnabled();
  });

  it("shows backend field validation errors from a 422 response", async () => {
    installFetch({
      predict: () =>
        mockJson(
          {
            detail: [
              {
                loc: ["body", "product_price"],
                msg: "Input should be greater than or equal to 0",
              },
            ],
          },
          422,
        ),
    });
    const user = userEvent.setup();
    render(<AnalysePage />);

    await fillValidForm(user);
    await user.click(screen.getByRole("button", { name: "Analyse" }));

    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Input should be greater than or equal to 0",
    );
    expect(screen.getByText("Input should be greater than or equal to 0")).toBeInTheDocument();
    expect(screen.getByLabelText(/^Price/)).toHaveAttribute("aria-invalid", "true");
    expect(window.localStorage.getItem(HISTORY_STORAGE_KEY)).toBeNull();
    expect(pushMock).not.toHaveBeenCalled();
  });
});

describe("Result page", () => {
  it("shows the experimental score, outcome, road track and every input", async () => {
    seedHistory([makeEntry("entry-1", PREDICTION_FLAGGED)]);
    navState.ref = "entry-1";

    render(<ResultClient />);

    expect(await screen.findByText("Experimental return-risk score out of 100. It is not a verified probability.")).toBeInTheDocument();
    expect(screen.getByLabelText("Experimental return-risk score 62 out of 100")).toBeInTheDocument();
    expect(screen.getAllByText("Likely return").length).toBeGreaterThan(0);
    expect(screen.getByText("Predicts customer product returns, not COD RTO.")).toBeInTheDocument();
    expect(screen.getByRole("img", { name: "Score 62 of 100" })).toBeInTheDocument();
    expect(screen.getByText("0, lower risk")).toBeInTheDocument();
    expect(screen.getByText("100, higher risk")).toBeInTheDocument();
    expect(screen.getByText(/Order RT-ENTRY1/)).toBeInTheDocument();
    expect(screen.getAllByText("30%").length).toBeGreaterThan(0);
    expect(screen.getAllByText("20%").length).toBeGreaterThan(0);
    expect(screen.getAllByText("Credit card").length).toBeGreaterThan(0);
    expect(screen.getAllByText("Mobile").length).toBeGreaterThan(0);
    expect(screen.getAllByText("Yes").length).toBeGreaterThan(0);
    expect(screen.getByRole("link", { name: "Analyse another order" })).toHaveAttribute(
      "href",
      "/analyse",
    );
    expect(screen.getByRole("link", { name: "View history" })).toHaveAttribute("href", "/history");
  });

  it("shows a lower-risk result for a below-threshold score", async () => {
    seedHistory([makeEntry("entry-2", PREDICTION_NOT_FLAGGED)]);
    navState.ref = "entry-2";

    render(<ResultClient />);

    expect(await screen.findByLabelText("Experimental return-risk score 28 out of 100")).toBeInTheDocument();
    expect(screen.getAllByText("Likely kept").length).toBeGreaterThan(0);
    expect(screen.getByRole("img", { name: "Score 28 of 100" })).toBeInTheDocument();
  });

  it("shows a missing-result state for an unknown ref", async () => {
    navState.ref = "does-not-exist";

    render(<ResultClient />);

    expect(await screen.findByText("Result not found")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Open history" })).toHaveAttribute("href", "/history");
  });
});

describe("History page", () => {
  beforeEach(() => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.endsWith("/rto/health")) return mockJson(RTO_HEALTH_DISABLED);
        if (url.endsWith("/rto/experimental/health")) {
          return mockJson(RTO_EXPERIMENTAL_HEALTH_DISABLED);
        }
        if (url.endsWith("/rto/model-info")) {
          return mockJson(
            {
              detail: "RTO prediction is disabled. No approved RTO model is configured.",
              error_code: "RTO_DISABLED",
              request_id: "req_history_disabled",
            },
            503,
          );
        }
        throw new TypeError(`Unexpected fetch: ${url}`);
      }),
    );
  });

  it("shows the empty state with the van track", async () => {
    render(<HistoryPage />);

    expect(screen.getByText("No predictions yet")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Analyse an order" })).toHaveAttribute(
      "href",
      "/analyse",
    );
    expect(await screen.findByTestId("rto-history-service-state")).toHaveTextContent(
      "Disabled",
    );
  });

  it("lists saved predictions as clickable entries and clears after confirmation", async () => {
    seedHistory([
      makeEntry("one", PREDICTION_FLAGGED),
      makeEntry("two", PREDICTION_NOT_FLAGGED, VALID_ORDER, "2026-12-23T10:00:00.000Z"),
    ]);
    const user = userEvent.setup();
    render(<HistoryPage />);
    await screen.findByTestId("rto-history-service-state");

    const rows = screen.getAllByRole("link", { name: /score \d+ of 100/ });
    expect(rows).toHaveLength(2);
    expect(rows[0]).toHaveAttribute("href", "/result/one");
    expect(rows[0]).toHaveTextContent("62");
    expect(rows[0]).toHaveTextContent("Likely return");
    expect(rows[1]).toHaveAttribute("href", "/result/two");
    expect(rows[1]).toHaveTextContent("28");
    expect(rows[1]).toHaveTextContent("Likely kept");

    await user.click(screen.getByRole("button", { name: "Clear history" }));
    expect(screen.getByText("Clear all 2 saved predictions?")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Cancel" }));
    expect(screen.getAllByRole("link", { name: /score \d+ of 100/ })).toHaveLength(2);

    await user.click(screen.getByRole("button", { name: "Clear history" }));
    await user.click(screen.getByRole("button", { name: "Yes, clear all" }));

    expect(await screen.findByText("No predictions yet")).toBeInTheDocument();
    expect(window.localStorage.getItem(HISTORY_STORAGE_KEY)).toBeNull();
  });
});
