import { afterEach, describe, expect, it, vi } from "vitest";
import {
  ApiError,
  RtoApiError,
  getRtoExperimentalHealth,
  getRtoHealth,
  getRtoModelInfo,
  predictRto,
  predictRtoExperimental,
} from "@/lib/api";
import { mockJson } from "./fixtures";
import {
  RTO_EXPERIMENTAL_HEALTH_OK,
  RTO_EXPERIMENTAL_PREDICTION,
  RTO_HEALTH_DISABLED,
  RTO_HEALTH_OK,
  RTO_MODEL_INFO,
  RTO_ORDER,
  RTO_PREDICTION,
} from "./rto-fixtures";

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe("RTO API client", () => {
  it("calls GET /rto/health on the configured base URL", async () => {
    const fetchMock = vi.fn(async () => mockJson(RTO_HEALTH_DISABLED));
    vi.stubGlobal("fetch", fetchMock);

    const health = await getRtoHealth("http://example.test:9000");

    expect(health).toEqual(RTO_HEALTH_DISABLED);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe("http://example.test:9000/rto/health");
    expect(init.method).toBe("GET");
  });

  it("accepts a valid available health response", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => mockJson(RTO_HEALTH_OK)));

    const health = await getRtoHealth("http://example.test:9000");

    expect(health.status).toBe("ok");
    expect(health.model_loaded).toBe(true);
    expect(health.model_version).toBe("test-fixture-v1");
  });

  it("calls GET /rto/model-info and returns validated model information", async () => {
    const fetchMock = vi.fn<
      (input: RequestInfo | URL, init?: RequestInit) => Promise<Response>
    >(async () => mockJson(RTO_MODEL_INFO));
    vi.stubGlobal("fetch", fetchMock);

    const info = await getRtoModelInfo("http://example.test:9000");

    expect(info).toEqual(RTO_MODEL_INFO);
    expect(fetchMock.mock.calls[0][0]).toBe("http://example.test:9000/rto/model-info");
  });

  it("maps disabled model-info to RTO_DISABLED without exposing internal details", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        mockJson(
          {
            detail: "Traceback: /srv/private/model.joblib missing",
            error_code: "RTO_DISABLED",
            request_id: "req_disabled_1",
          },
          503,
        ),
      ),
    );

    try {
      await getRtoModelInfo("http://example.test:9000");
      throw new Error("Expected getRtoModelInfo to fail");
    } catch (error) {
      expect(error).toBeInstanceOf(RtoApiError);
      const apiError = error as RtoApiError;
      expect(apiError.status).toBe(503);
      expect(apiError.errorCode).toBe("RTO_DISABLED");
      expect(apiError.requestId).toBe("req_disabled_1");
      expect(apiError.message).toBe(
        "RTO prediction is disabled. No approved RTO model is configured.",
      );
      expect(apiError.message).not.toContain("Traceback");
      expect(apiError.message).not.toContain("/srv/private");
    }
  });

  it("posts the canonical order to /predict/rto and returns a genuine success response", async () => {
    const fetchMock = vi.fn(async () => mockJson(RTO_PREDICTION));
    vi.stubGlobal("fetch", fetchMock);

    const result = await predictRto(RTO_ORDER, { baseUrl: "http://example.test:9000" });

    expect(result).toEqual(RTO_PREDICTION);
    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe("http://example.test:9000/predict/rto");
    expect(init.method).toBe("POST");
    expect(JSON.parse(String(init.body))).toEqual(RTO_ORDER);
    expect((init.headers as Record<string, string>)["Content-Type"]).toBe("application/json");
    expect(url).not.toBe("http://example.test:9000/predict");
  });

  it("maps RTO_MODEL_UNAVAILABLE to a safe error with no score", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        mockJson(
          {
            detail: "internal filesystem message",
            error_code: "RTO_MODEL_UNAVAILABLE",
            request_id: "req_unavailable_1",
          },
          503,
        ),
      ),
    );

    try {
      await predictRto(RTO_ORDER, { baseUrl: "http://example.test:9000" });
      throw new Error("Expected predictRto to fail");
    } catch (error) {
      expect(error).toBeInstanceOf(RtoApiError);
      const apiError = error as RtoApiError;
      expect(apiError.status).toBe(503);
      expect(apiError.errorCode).toBe("RTO_MODEL_UNAVAILABLE");
      expect(apiError.message).toBe(
        "RTO prediction is unavailable. No approved RTO model is loaded.",
      );
      expect(apiError.message).not.toContain("internal");
      expect(apiError.message).not.toContain("risk_score");
    }
  });

  it("maps an RTO 422 response to field errors", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        mockJson(
          {
            detail: [
              {
                loc: ["body", "district"],
                msg: "district must be at most 64 characters.",
                type: "value_error",
              },
            ],
            error_code: "VALIDATION_ERROR",
            request_id: "req_validation_1",
          },
          422,
        ),
      ),
    );

    await expect(
      predictRto(RTO_ORDER, { baseUrl: "http://example.test:9000" }),
    ).rejects.toMatchObject({
      status: 422,
      errorCode: "VALIDATION_ERROR",
      requestId: "req_validation_1",
      message: "Check the marked fields and try again.",
      fieldErrors: { district: "district must be at most 64 characters." },
    });
  });

  it("reports a network failure when the RTO backend cannot be reached", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => {
        throw new TypeError("Failed to fetch");
      }),
    );

    try {
      await predictRto(RTO_ORDER, { baseUrl: "http://example.test:9000" });
      throw new Error("Expected predictRto to fail");
    } catch (error) {
      expect(error).toBeInstanceOf(ApiError);
      const apiError = error as ApiError;
      expect(apiError.isNetworkError).toBe(true);
      expect(apiError.message).toContain(
        "Cannot reach the backend API at http://example.test:9000",
      );
    }
  });

  it("reports a timeout as a network error", async () => {
    vi.useFakeTimers();
    const fetchMock = vi.fn(
      (_input: RequestInfo | URL, init?: RequestInit) =>
        new Promise<Response>((_resolve, reject) => {
          init?.signal?.addEventListener("abort", () =>
            reject(new DOMException("The operation was aborted.", "AbortError")),
          );
        }),
    );
    vi.stubGlobal("fetch", fetchMock);

    const pending = getRtoHealth("http://example.test:9000");
    const expectation = expect(pending).rejects.toMatchObject({
      isNetworkError: true,
      message: "The backend at http://example.test:9000 did not respond in time.",
    });
    await vi.advanceTimersByTimeAsync(12000);
    await expectation;
  });

  it.each([
    ["missing risk score", { ...RTO_PREDICTION, risk_score: undefined }],
    ["out-of-range risk score", { ...RTO_PREDICTION, risk_score: 1.2 }],
    ["product-return response", { predicted_label: "returned", return_risk_score: 0.6 }],
  ])("rejects an invalid 200 response (%s) instead of returning a score", async (_name, body) => {
    vi.stubGlobal("fetch", vi.fn(async () => mockJson(body)));

    await expect(
      predictRto(RTO_ORDER, { baseUrl: "http://example.test:9000" }),
    ).rejects.toMatchObject({
      status: 200,
      errorCode: "INVALID_RESPONSE",
      message: "The RTO service returned an invalid prediction response.",
    });
  });

  it("calls GET /rto/experimental/health and validates the response", async () => {
    const fetchMock = vi.fn<
      (input: RequestInfo | URL, init?: RequestInit) => Promise<Response>
    >(async () => mockJson(RTO_EXPERIMENTAL_HEALTH_OK));
    vi.stubGlobal("fetch", fetchMock);

    const health = await getRtoExperimentalHealth("http://example.test:9000");

    expect(health).toEqual(RTO_EXPERIMENTAL_HEALTH_OK);
    expect(fetchMock.mock.calls[0][0]).toBe(
      "http://example.test:9000/rto/experimental/health",
    );
  });

  it("rejects an invalid experimental health 200 response", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => mockJson(RTO_HEALTH_DISABLED)));
    await expect(
      getRtoExperimentalHealth("http://example.test:9000"),
    ).rejects.toMatchObject({ status: 200, errorCode: "INVALID_RESPONSE" });
  });

  it("posts the canonical order to /predict/rto/experimental", async () => {
    const fetchMock = vi.fn(async () => mockJson(RTO_EXPERIMENTAL_PREDICTION));
    vi.stubGlobal("fetch", fetchMock);

    const result = await predictRtoExperimental(RTO_ORDER, {
      baseUrl: "http://example.test:9000",
    });

    expect(result).toEqual(RTO_EXPERIMENTAL_PREDICTION);
    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe("http://example.test:9000/predict/rto/experimental");
    expect(init.method).toBe("POST");
    expect(JSON.parse(String(init.body))).toEqual(RTO_ORDER);
  });

  it("maps experimental disabled errors without exposing backend details", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        mockJson(
          {
            detail: "Traceback /private/experimental.joblib",
            error_code: "RTO_EXPERIMENTAL_DISABLED",
            request_id: "req_exp_disabled",
          },
          503,
        ),
      ),
    );

    try {
      await predictRtoExperimental(RTO_ORDER, { baseUrl: "http://example.test:9000" });
      throw new Error("Expected predictRtoExperimental to fail");
    } catch (error) {
      expect(error).toBeInstanceOf(RtoApiError);
      const apiError = error as RtoApiError;
      expect(apiError.status).toBe(503);
      expect(apiError.errorCode).toBe("RTO_EXPERIMENTAL_DISABLED");
      expect(apiError.requestId).toBe("req_exp_disabled");
      expect(apiError.message).toBe("Experimental RTO prediction is disabled.");
      expect(apiError.message).not.toContain("private");
    }
  });

  it.each([
    ["production RTO response", RTO_PREDICTION],
    ["wrong target", { ...RTO_EXPERIMENTAL_PREDICTION, target: "cod_rto" }],
    ["not marked experimental", { ...RTO_EXPERIMENTAL_PREDICTION, experimental: false }],
    ["out-of-range score", { ...RTO_EXPERIMENTAL_PREDICTION, risk_score: 1.5 }],
    ["wrong score label", { ...RTO_EXPERIMENTAL_PREDICTION, score_label: "Probability of RTO" }],
  ])(
    "rejects a non-genuine experimental 200 response (%s) instead of showing a score",
    async (_name, body) => {
      vi.stubGlobal("fetch", vi.fn(async () => mockJson(body)));
      await expect(
        predictRtoExperimental(RTO_ORDER, { baseUrl: "http://example.test:9000" }),
      ).rejects.toMatchObject({
        status: 200,
        errorCode: "INVALID_RESPONSE",
        message: "The RTO service returned an invalid experimental prediction response.",
      });
    },
  );
});
