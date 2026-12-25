import { act, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import AnalysePage from "@/app/analyse/page";
import HistoryPage from "@/app/history/page";
import { HISTORY_STORAGE_KEY } from "@/lib/history";
import { mockJson } from "./fixtures";
import {
  RTO_EXPERIMENTAL_HEALTH_DISABLED,
  RTO_EXPERIMENTAL_HEALTH_OK,
  RTO_EXPERIMENTAL_PREDICTION,
  RTO_HEALTH_DISABLED,
  RTO_ORDER,
  RTO_ORDER_WITHOUT_DELIVERY,
  RTO_PREDICTION,
} from "./rto-fixtures";

vi.mock("next/navigation", () => ({
  usePathname: () => "/analyse",
  useRouter: () => ({ push: vi.fn() }),
  useParams: () => ({}),
}));

type RouteHandler = (init?: RequestInit) => Response | Promise<Response>;

function installFetch(handlers: {
  health?: RouteHandler;
  modelInfo?: RouteHandler;
  predictRto?: RouteHandler;
  experimentalHealth?: RouteHandler;
  predictRtoExperimental?: RouteHandler;
}) {
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    let handler: RouteHandler | undefined;
    if (url.endsWith("/rto/experimental/health")) {
      handler =
        handlers.experimentalHealth ??
        (() => mockJson(RTO_EXPERIMENTAL_HEALTH_DISABLED));
    } else if (url.endsWith("/predict/rto/experimental")) {
      handler = handlers.predictRtoExperimental;
    } else if (url.endsWith("/rto/health")) handler = handlers.health;
    else if (url.endsWith("/rto/model-info")) handler = handlers.modelInfo;
    else if (url.endsWith("/predict/rto")) handler = handlers.predictRto;
    if (!handler) throw new TypeError(`Unexpected fetch: ${url}`);
    return handler(init);
  });
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

function disabledModelInfo(): Response {
  return mockJson(
    {
      detail: "RTO prediction is disabled. No approved RTO model is configured.",
      error_code: "RTO_DISABLED",
      request_id: "req_disabled_model_info",
    },
    503,
  );
}

async function openRto(user: ReturnType<typeof userEvent.setup>) {
  render(<AnalysePage />);
  await user.click(screen.getByRole("button", { name: "COD RTO" }));
}

async function choose(
  user: ReturnType<typeof userEvent.setup>,
  label: RegExp,
  option: string,
) {
  await user.click(screen.getByLabelText(label));
  await user.click(screen.getByRole("option", { name: option }));
}

async function fillRtoForm(
  user: ReturnType<typeof userEvent.setup>,
  options: { includeDeliveryCharge?: boolean } = {},
) {
  await user.type(screen.getByLabelText(/^Order value/), "1299");
  if (options.includeDeliveryCharge) {
    await user.type(screen.getByLabelText(/^Delivery charge/), "65");
  }
  await user.type(screen.getByLabelText(/^District/), "Pune");
  await choose(user, /^Order type/, "Normal");
  await choose(user, /^Order source/, "Mobile site");
  await user.click(screen.getByLabelText(/^Cart order/));
}

function callsTo(fetchMock: ReturnType<typeof vi.fn>, endpoint: string): string[] {
  return fetchMock.mock.calls
    .map(([input]) => String(input))
    .filter((url) => url.endsWith(endpoint));
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("COD RTO integration on /analyse", () => {
  it("keeps product-return as the default mode and does not call RTO endpoints", async () => {
    const fetchMock = installFetch({});
    const user = userEvent.setup();
    render(<AnalysePage />);

    expect(screen.getByRole("button", { name: "Product return" })).toHaveAttribute(
      "aria-pressed",
      "true",
    );
    expect(screen.getByLabelText(/^Age/)).toBeInTheDocument();
    expect(screen.getByLabelText(/^Past purchases/)).toBeInTheDocument();
    expect(screen.queryByLabelText(/^Order value/)).not.toBeInTheDocument();
    expect(fetchMock).not.toHaveBeenCalled();

    await user.click(screen.getByRole("button", { name: "COD RTO" }));
    expect(screen.getByLabelText(/^Order value/)).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Product return" }));
    expect(screen.getByLabelText(/^Age/)).toBeInTheDocument();
    expect(screen.queryByLabelText(/^Order value/)).not.toBeInTheDocument();
  });

  it("does not show the production status card on /analyse or call status endpoints", async () => {
    const fetchMock = installFetch({
      health: () => mockJson(RTO_HEALTH_DISABLED),
      modelInfo: disabledModelInfo,
    });
    const user = userEvent.setup();
    await openRto(user);

    await waitFor(() =>
      expect(callsTo(fetchMock, "/rto/experimental/health")).toHaveLength(1),
    );
    expect(screen.queryByText(/Production RTO service status/)).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Refresh status" })).not.toBeInTheDocument();
    expect(screen.queryByTestId("rto-service-state")).not.toBeInTheDocument();
    expect(screen.queryByTestId("rto-model-readiness")).not.toBeInTheDocument();
    expect(screen.queryByTestId("rto-model-info")).not.toBeInTheDocument();
    expect(screen.queryByTestId("rto-result")).not.toBeInTheDocument();
    expect(screen.queryByTestId("rto-risk-score")).not.toBeInTheDocument();
    expect(screen.queryByText(/50%|72%/)).not.toBeInTheDocument();
    expect(callsTo(fetchMock, "/rto/health")).toHaveLength(0);
    expect(callsTo(fetchMock, "/rto/model-info")).toHaveLength(0);
  });

  it("submits canonical fields to /predict/rto and shows the disabled state on 503", async () => {
    const fetchMock = installFetch({
      health: () => mockJson(RTO_HEALTH_DISABLED),
      modelInfo: disabledModelInfo,
      predictRto: () =>
        mockJson(
          {
            detail: "RTO prediction is disabled. No approved RTO model is configured.",
            error_code: "RTO_DISABLED",
            request_id: "req_predict_disabled",
          },
          503,
        ),
    });
    const user = userEvent.setup();
    await openRto(user);
    await fillRtoForm(user, { includeDeliveryCharge: true });
    await user.click(screen.getByRole("button", { name: "Submit RTO order" }));

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveAttribute("data-state", "disabled");
    expect(alert).toHaveTextContent("Disabled.");
    expect(alert).toHaveTextContent("RTO prediction is disabled");
    expect(alert).toHaveTextContent("Request reference: req_predict_disabled");
    expect(screen.queryByTestId("rto-result")).not.toBeInTheDocument();
    expect(screen.queryByTestId("rto-risk-score")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Submit RTO order" })).toBeEnabled();
    expect(window.localStorage.getItem(HISTORY_STORAGE_KEY)).toBeNull();

    const predictCalls = callsTo(fetchMock, "/predict/rto");
    expect(predictCalls).toHaveLength(1);
    expect(predictCalls[0]).toBe("http://localhost:8000/predict/rto");
    const predictCall = fetchMock.mock.calls.find(([input]) =>
      String(input).endsWith("/predict/rto"),
    );
    expect(predictCall?.[1]?.method).toBe("POST");
    expect(JSON.parse(String(predictCall?.[1]?.body))).toEqual(RTO_ORDER);
    expect(callsTo(fetchMock, "/predict")).toHaveLength(0);
  });

  it("shows Model unavailable on RTO_MODEL_UNAVAILABLE", async () => {
    const fetchMock = installFetch({
      predictRto: () =>
        mockJson(
          {
            detail: "RTO model is not configured.",
            error_code: "RTO_MODEL_UNAVAILABLE",
            request_id: "req_predict_unavailable",
          },
          503,
        ),
    });
    const user = userEvent.setup();
    await openRto(user);

    await fillRtoForm(user);
    await user.click(screen.getByRole("button", { name: "Submit RTO order" }));

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveAttribute("data-state", "model_unavailable");
    expect(alert).toHaveTextContent("Model unavailable.");
    expect(alert).toHaveTextContent("RTO prediction is unavailable");
    expect(screen.queryByTestId("rto-result")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Submit RTO order" })).toBeEnabled();
    expect(callsTo(fetchMock, "/predict")).toHaveLength(0);
  });

  it("shows a backend 422 validation error on the field and does not show a result", async () => {
    const fetchMock = installFetch({
      health: () => mockJson(RTO_HEALTH_DISABLED),
      modelInfo: disabledModelInfo,
      predictRto: () =>
        mockJson(
          {
            detail: [
              {
                loc: ["body", "district"],
                msg: "district is not valid for this order.",
                type: "value_error",
              },
            ],
            error_code: "VALIDATION_ERROR",
            request_id: "req_422",
          },
          422,
        ),
    });
    const user = userEvent.setup();
    await openRto(user);
    await fillRtoForm(user);
    await user.click(screen.getByRole("button", { name: "Submit RTO order" }));

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveAttribute("data-state", "validation_error");
    expect(alert).toHaveTextContent("Validation error.");
    expect(alert).toHaveTextContent("Check the marked fields and try again.");
    expect(alert).toHaveTextContent("Request reference: req_422");
    expect(screen.getByText("district is not valid for this order.")).toBeInTheDocument();
    expect(screen.getByLabelText(/^District/)).toHaveAttribute("aria-invalid", "true");
    expect(screen.queryByTestId("rto-result")).not.toBeInTheDocument();
    expect(callsTo(fetchMock, "/predict")).toHaveLength(0);
  });

  it("shows frontend validation errors and does not submit invalid input", async () => {
    const fetchMock = installFetch({
      health: () => mockJson(RTO_HEALTH_DISABLED),
      modelInfo: disabledModelInfo,
    });
    const user = userEvent.setup();
    await openRto(user);
    await user.click(screen.getByRole("button", { name: "Submit RTO order" }));

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Validation error.");
    expect(screen.getByText("Order value is required.")).toBeInTheDocument();
    expect(screen.getByText("Order type is required.")).toBeInTheDocument();
    expect(screen.getByText("District is required.")).toBeInTheDocument();
    expect(callsTo(fetchMock, "/predict/rto")).toHaveLength(0);
  });

  it("shows a loading state while the prediction request is in progress", async () => {
    let resolvePrediction!: (response: Response) => void;
    const predictionPromise = new Promise<Response>((resolve) => {
      resolvePrediction = resolve;
    });
    installFetch({
      health: () => mockJson(RTO_HEALTH_DISABLED),
      modelInfo: disabledModelInfo,
      predictRto: () => predictionPromise,
    });
    const user = userEvent.setup();
    await openRto(user);
    await fillRtoForm(user);
    await user.click(screen.getByRole("button", { name: "Submit RTO order" }));

    expect(await screen.findByRole("button", { name: "Submitting…" })).toBeDisabled();
    expect(screen.getByText("Submitting the order to the RTO service…")).toBeInTheDocument();
    expect(document.querySelector(".trip")).toBeInTheDocument();
    expect(screen.queryByTestId("rto-result")).not.toBeInTheDocument();
    expect(screen.queryByTestId("rto-risk-score")).not.toBeInTheDocument();

    await act(async () => {
      resolvePrediction(
        mockJson(
          {
            detail: "RTO prediction is disabled. No approved RTO model is configured.",
            error_code: "RTO_DISABLED",
            request_id: "req_loading_test",
          },
          503,
        ),
      );
      await predictionPromise;
    });

    expect(await screen.findByRole("alert")).toHaveAttribute("data-state", "disabled");
    expect(screen.queryByTestId("rto-result")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Submit RTO order" })).toBeEnabled();
  });

  it("shows a network error when the backend cannot be reached", async () => {
    installFetch({
      health: () => {
        throw new TypeError("Failed to fetch");
      },
      modelInfo: () => {
        throw new TypeError("Failed to fetch");
      },
      predictRto: () => {
        throw new TypeError("Failed to fetch");
      },
    });
    const user = userEvent.setup();
    await openRto(user);

    await fillRtoForm(user);
    await user.click(screen.getByRole("button", { name: "Submit RTO order" }));

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveAttribute("data-state", "network_error");
    expect(alert).toHaveTextContent("Network error.");
    expect(alert).toHaveTextContent("Cannot reach the backend API");
    expect(screen.queryByTestId("rto-result")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Submit RTO order" })).toBeEnabled();
  });

  it("renders the score and metadata only from a genuine 200 prediction response", async () => {
    const fetchMock = installFetch({
      predictRto: () => mockJson(RTO_PREDICTION),
    });
    const user = userEvent.setup();
    await openRto(user);
    await fillRtoForm(user);
    await user.click(screen.getByRole("button", { name: "Submit RTO order" }));

    const result = await screen.findByTestId("rto-result");
    expect(screen.getByTestId("rto-risk-score")).toHaveTextContent("0.734");
    expect(result).toHaveTextContent("Flagged for review");
    expect(result).toHaveTextContent("Not a probability");
    expect(result).toHaveTextContent("Test fixture score. Not a probability.");
    expect(result).toHaveTextContent("test-fixture-v1");
    expect(result).toHaveTextContent("Test fixture only; not a real model.");
    expect(result).not.toHaveTextContent("%");
    expect(screen.queryByText(/confidence/i)).not.toBeInTheDocument();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(window.localStorage.getItem(HISTORY_STORAGE_KEY)).toBeNull();

    const predictCall = fetchMock.mock.calls.find(([input]) =>
      String(input).endsWith("/predict/rto"),
    );
    expect(String(predictCall?.[0])).toBe("http://localhost:8000/predict/rto");
    expect(JSON.parse(String(predictCall?.[1]?.body))).toEqual(RTO_ORDER_WITHOUT_DELIVERY);
    expect(callsTo(fetchMock, "/predict")).toHaveLength(0);
  });

  it("does not render a score when a 200 response has an invalid prediction shape", async () => {
    installFetch({
      predictRto: () => mockJson({ ...RTO_PREDICTION, risk_score: 1.5 }),
    });
    const user = userEvent.setup();
    await openRto(user);
    await fillRtoForm(user);
    await user.click(screen.getByRole("button", { name: "Submit RTO order" }));

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveAttribute("data-state", "error");
    expect(alert).toHaveTextContent("Request failed.");
    expect(alert).toHaveTextContent("The RTO service returned an invalid prediction response.");
    expect(screen.queryByTestId("rto-result")).not.toBeInTheDocument();
    expect(screen.queryByTestId("rto-risk-score")).not.toBeInTheDocument();
  });

  it("does not show any status or experimental notice on /analyse when experimental mode is disabled", async () => {
    const fetchMock = installFetch({});
    const user = userEvent.setup();
    await openRto(user);

    await waitFor(() =>
      expect(callsTo(fetchMock, "/rto/experimental/health")).toHaveLength(1),
    );
    expect(screen.queryByText(/Production RTO service status/)).not.toBeInTheDocument();
    expect(screen.queryByTestId("rto-experimental-notice")).not.toBeInTheDocument();
    expect(screen.queryByTestId("rto-experimental-mode")).not.toBeInTheDocument();
  });

  it("does not show the experimental banner on /analyse and renders only a genuine experimental prediction", async () => {
    const fetchMock = installFetch({
      health: () => mockJson(RTO_HEALTH_DISABLED),
      modelInfo: disabledModelInfo,
      experimentalHealth: () => mockJson(RTO_EXPERIMENTAL_HEALTH_OK),
      predictRtoExperimental: () => mockJson(RTO_EXPERIMENTAL_PREDICTION),
    });
    const user = userEvent.setup();
    await openRto(user);

    expect(
      await screen.findByText(
        "Experimental historical RTO scoring. Full model notices and details are in History.",
      ),
    ).toBeInTheDocument();
    expect(screen.queryByTestId("rto-experimental-notice")).not.toBeInTheDocument();
    expect(screen.queryByTestId("rto-experimental-model-info")).not.toBeInTheDocument();
    expect(screen.queryByText(/Production RTO service status/)).not.toBeInTheDocument();
    expect(screen.queryByTestId("rto-service-state")).not.toBeInTheDocument();
    expect(screen.queryByTestId("rto-experimental-result")).not.toBeInTheDocument();

    await fillRtoForm(user);
    await user.click(screen.getByRole("button", { name: "Submit RTO order" }));

    const result = await screen.findByTestId("rto-experimental-result");
    expect(screen.getByTestId("rto-experimental-risk-score")).toHaveTextContent("0.437");
    expect(result).toHaveTextContent("Experimental historical RTO risk score");
    expect(result).toHaveTextContent("Not a calibrated probability");
    expect(result).toHaveTextContent("historical_is_rto");
    expect(result).toHaveTextContent("test-experimental-fixture-v1");
    expect(result).toHaveTextContent("EXPERIMENTAL MODEL — NOT VALIDATED FOR PRODUCTION");
    expect(result).not.toHaveTextContent("Flagged for review");
    expect(result).not.toHaveTextContent("Threshold used");
    expect(result).not.toHaveTextContent("%");
    expect(screen.queryByText(/confidence/i)).not.toBeInTheDocument();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(window.localStorage.getItem(HISTORY_STORAGE_KEY)).toBeNull();

    const predictCall = fetchMock.mock.calls.find(([input]) =>
      String(input).endsWith("/predict/rto/experimental"),
    );
    expect(predictCall).toBeDefined();
    expect(String(predictCall?.[0])).toBe(
      "http://localhost:8000/predict/rto/experimental",
    );
    expect(JSON.parse(String(predictCall?.[1]?.body))).toEqual(RTO_ORDER_WITHOUT_DELIVERY);
    expect(callsTo(fetchMock, "/predict/rto")).toHaveLength(0);
  });

  it("rejects a non-genuine experimental 200 response without rendering a score", async () => {
    installFetch({
      health: () => mockJson(RTO_HEALTH_DISABLED),
      modelInfo: disabledModelInfo,
      experimentalHealth: () => mockJson(RTO_EXPERIMENTAL_HEALTH_OK),
      predictRtoExperimental: () =>
        mockJson({ ...RTO_EXPERIMENTAL_PREDICTION, target: "cod_rto" }),
    });
    const user = userEvent.setup();
    await openRto(user);
    await screen.findByText(
      "Experimental historical RTO scoring. Full model notices and details are in History.",
    );
    await fillRtoForm(user);
    await user.click(screen.getByRole("button", { name: "Submit RTO order" }));

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveAttribute("data-state", "error");
    expect(alert).toHaveTextContent(
      "The RTO service returned an invalid experimental prediction response.",
    );
    expect(screen.queryByTestId("rto-experimental-result")).not.toBeInTheDocument();
    expect(screen.queryByTestId("rto-experimental-risk-score")).not.toBeInTheDocument();
  });

  it("shows experimental unavailable details and never fabricates a score when the artifact is missing", async () => {
    const fetchMock = installFetch({
      health: () => mockJson(RTO_HEALTH_DISABLED),
      modelInfo: disabledModelInfo,
      experimentalHealth: () =>
        mockJson({
          ...RTO_EXPERIMENTAL_HEALTH_OK,
          status: "degraded",
          model_loaded: false,
          model_version: null,
          model_status: null,
          artifact_filename: null,
          artifact_sha256: null,
          detail: "Experimental RTO model artefact is not available.",
        }),
      predictRtoExperimental: () =>
        mockJson(
          {
            detail: "Experimental RTO model artefact is not available.",
            error_code: "RTO_EXPERIMENTAL_MODEL_UNAVAILABLE",
            request_id: "req_exp_unavailable",
          },
          503,
        ),
    });
    const user = userEvent.setup();
    await openRto(user);

    expect(
      await screen.findByText(
        "Experimental historical RTO scoring. Full model notices and details are in History.",
      ),
    ).toBeInTheDocument();
    expect(screen.queryByTestId("rto-experimental-notice")).not.toBeInTheDocument();
    expect(screen.queryByTestId("rto-experimental-unavailable")).not.toBeInTheDocument();
    expect(screen.queryByText(/Production RTO service status/)).not.toBeInTheDocument();

    await fillRtoForm(user);
    await user.click(screen.getByRole("button", { name: "Submit RTO order" }));

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveAttribute("data-state", "experimental_model_unavailable");
    expect(alert).toHaveTextContent("Experimental model unavailable.");
    expect(alert).toHaveTextContent("Request reference: req_exp_unavailable");
    expect(screen.queryByTestId("rto-experimental-result")).not.toBeInTheDocument();
    expect(callsTo(fetchMock, "/predict/rto/experimental")).toHaveLength(1);
    expect(callsTo(fetchMock, "/predict/rto")).toHaveLength(0);
  });
});

describe("RTO model details on /history", () => {
  it("shows the full experimental notice and model details on the History page", async () => {
    installFetch({
      health: () => mockJson(RTO_HEALTH_DISABLED),
      modelInfo: disabledModelInfo,
      experimentalHealth: () => mockJson(RTO_EXPERIMENTAL_HEALTH_OK),
    });

    render(<HistoryPage />);

    expect(await screen.findByTestId("rto-history-service-state")).toHaveTextContent(
      "Disabled",
    );
    expect(await screen.findByTestId("rto-history-model-info-unavailable")).toHaveTextContent(
      "Model information is unavailable because RTO prediction is disabled.",
    );

    const notice = await screen.findByTestId("rto-history-experimental");
    expect(notice).toHaveTextContent("EXPERIMENTAL MODEL — NOT VALIDATED FOR PRODUCTION");
    expect(notice).toHaveTextContent("historical isRTO label from a Bangladesh dataset");
    expect(notice).toHaveTextContent("not a calibrated probability");
    expect(notice).toHaveTextContent("experimentation and demonstration only");
    expect(await screen.findByTestId("rto-history-experimental-model-info")).toHaveTextContent(
      "test-experimental-fixture-v1",
    );
    expect(screen.getByTestId("rto-history-experimental-model-info")).toHaveTextContent(
      "a".repeat(64),
    );
  });
});
