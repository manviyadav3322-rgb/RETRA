import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError, getHealth, getModelInfo, predictOrder } from "@/lib/api";
import { HEALTH_OK, MODEL_INFO, PREDICTION_FLAGGED, VALID_ORDER, mockJson } from "./fixtures";

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("api client", () => {
  it("calls GET /health on the configured base URL", async () => {
    const fetchMock = vi.fn<
      (input: RequestInfo | URL, init?: RequestInit) => Promise<Response>
    >(async () => mockJson(HEALTH_OK));
    vi.stubGlobal("fetch", fetchMock);

    const health = await getHealth("http://example.test:9000");

    expect(health).toEqual(HEALTH_OK);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe("http://example.test:9000/health");
    expect(init.method).toBe("GET");
  });

  it("calls GET /model-info", async () => {
    const fetchMock = vi.fn<
      (input: RequestInfo | URL, init?: RequestInit) => Promise<Response>
    >(async () => mockJson(MODEL_INFO));
    vi.stubGlobal("fetch", fetchMock);

    const info = await getModelInfo("http://example.test:9000");

    expect(info.model_type).toBe("RandomForestClassifier");
    expect(fetchMock.mock.calls[0][0]).toBe("http://example.test:9000/model-info");
  });

  it("posts one order to /predict without a threshold query by default", async () => {
    const fetchMock = vi.fn<
      (input: RequestInfo | URL, init?: RequestInit) => Promise<Response>
    >(async () => mockJson(PREDICTION_FLAGGED));
    vi.stubGlobal("fetch", fetchMock);

    const result = await predictOrder(VALID_ORDER, { baseUrl: "http://example.test:9000" });

    expect(result).toEqual(PREDICTION_FLAGGED);
    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe("http://example.test:9000/predict");
    expect(init.method).toBe("POST");
    expect(JSON.parse(String(init.body))).toEqual(VALID_ORDER);
    expect((init.headers as Record<string, string>)["Content-Type"]).toBe("application/json");
  });

  it("adds the threshold query parameter when requested", async () => {
    const fetchMock = vi.fn<
      (input: RequestInfo | URL, init?: RequestInit) => Promise<Response>
    >(async () => mockJson(PREDICTION_FLAGGED));
    vi.stubGlobal("fetch", fetchMock);

    await predictOrder(VALID_ORDER, { threshold: 0.55, baseUrl: "http://example.test:9000" });

    expect(fetchMock.mock.calls[0][0]).toBe("http://example.test:9000/predict?threshold=0.55");
  });

  it("maps a 422 validation response to field errors", async () => {
    const fetchMock = vi.fn<
      (input: RequestInfo | URL, init?: RequestInit) => Promise<Response>
    >(async () =>
      mockJson(
        {
          detail: [
            {
              loc: ["body", "customer_age"],
              msg: "Input should be greater than or equal to 18",
              type: "greater_than_equal",
            },
          ],
        },
        422,
      ),
    );
    vi.stubGlobal("fetch", fetchMock);

    await expect(getHealth("http://example.test:9000")).rejects.toMatchObject({
      status: 422,
      fieldErrors: { customer_age: "Input should be greater than or equal to 18" },
    });
  });

  it("uses a string detail message from 503 responses", async () => {
    const fetchMock = vi.fn<
      (input: RequestInfo | URL, init?: RequestInit) => Promise<Response>
    >(async () => mockJson({ detail: "Model is not loaded." }, 503));
    vi.stubGlobal("fetch", fetchMock);

    try {
      await predictOrder(VALID_ORDER, { baseUrl: "http://example.test:9000" });
      throw new Error("Expected predictOrder to fail");
    } catch (error) {
      expect(error).toBeInstanceOf(ApiError);
      const apiError = error as ApiError;
      expect(apiError.status).toBe(503);
      expect(apiError.message).toBe("Model is not loaded.");
    }
  });

  it("reports a network failure with a helpful message", async () => {
    const fetchMock = vi.fn<
      (input: RequestInfo | URL, init?: RequestInit) => Promise<Response>
    >(async () => {
      throw new TypeError("Failed to fetch");
    });
    vi.stubGlobal("fetch", fetchMock);

    try {
      await getHealth("http://example.test:9000");
      throw new Error("Expected getHealth to fail");
    } catch (error) {
      expect(error).toBeInstanceOf(ApiError);
      const apiError = error as ApiError;
      expect(apiError.isNetworkError).toBe(true);
      expect(apiError.message).toContain("Cannot reach the backend API at http://example.test:9000");
    }
  });
});
