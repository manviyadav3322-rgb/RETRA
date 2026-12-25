// @vitest-environment node
import { describe, expect, it } from "vitest";
import {
  ApiError,
  getHealth,
  getModelInfo,
  getRtoExperimentalHealth,
  getRtoHealth,
  getRtoModelInfo,
  predictOrder,
  predictRto,
  predictRtoExperimental,
} from "@/lib/api";
import type { PredictionRequest } from "@/lib/types";
import { MODEL_INFO, PREDICTION_FLAGGED, VALID_ORDER } from "./fixtures";
import { RTO_ORDER } from "./rto-fixtures";

const LIVE_API_URL = process.env.LIVE_API_URL;

/**
 * Optional end-to-end check against a running FastAPI backend.
 * Run with: LIVE_API_URL=http://127.0.0.1:8000 npm test
 * Skipped when LIVE_API_URL is not set.
 */
describe.skipIf(!LIVE_API_URL)("live backend integration", () => {
  const baseUrl = LIVE_API_URL as string;

  it("reads /health and /model-info from the real API", async () => {
    const health = await getHealth(baseUrl);
    expect(health.status).toBe("ok");
    expect(health.api).toBe("ok");
    expect(health.model_loaded).toBe(true);
    expect(health.model_file).toBe("best_model.joblib");

    const info = await getModelInfo(baseUrl);
    expect(info.model_type).toBe("RandomForestClassifier");
    expect(info.approved_features).toEqual(MODEL_INFO.approved_features);
    expect(info.prediction_threshold).toBe(0.4);
    expect(info.limitations.join(" ").toLowerCase()).toContain("not production-validated");
    expect(info.target.description.toLowerCase()).toContain("not a cod rto");
  });

  it("sends a valid order to /predict and gets the expected result", async () => {
    const result = await predictOrder(VALID_ORDER, { baseUrl });

    expect(result.predicted_class).toBe(1);
    expect(result.predicted_label).toBe("returned");
    expect(result.threshold_used).toBe(0.4);
    expect(result.return_risk_score).toBeCloseTo(PREDICTION_FLAGGED.return_risk_score, 6);
    expect(result.score_note.toLowerCase()).toContain("not verified as a calibrated probability");
    expect(result.limitation_notice.toLowerCase()).toContain("not cod rto");

    const strict = await predictOrder(VALID_ORDER, { threshold: 0.9, baseUrl });
    expect(strict.predicted_class).toBe(0);
    expect(strict.threshold_used).toBe(0.9);
    expect(strict.return_risk_score).toBeCloseTo(result.return_risk_score, 6);
  });

  it("surfaces a real 422 validation error from /predict", async () => {
    const invalid = { ...VALID_ORDER, customer_age: 12 } as unknown as PredictionRequest;
    try {
      await predictOrder(invalid, { baseUrl });
      throw new Error("Expected the real backend to reject age 12");
    } catch (error) {
      expect(error).toBeInstanceOf(ApiError);
      const apiError = error as ApiError;
      expect(apiError.status).toBe(422);
      expect(apiError.fieldErrors.customer_age).toContain("greater than or equal to 18");
    }
  });

  it("rejects an unknown category value from the real backend", async () => {
    const invalid = {
      ...VALID_ORDER,
      device_type: "watch",
    } as unknown as PredictionRequest;
    await expect(predictOrder(invalid, { baseUrl })).rejects.toMatchObject({
      status: 422,
    });
  });

  it("reads the disabled RTO health and handles disabled model-info and prediction", async () => {
    const health = await getRtoHealth(baseUrl);
    expect(health.service).toBe("retra-rto");
    expect(health.contract_version).toBe("rto-contract-v1");
    expect(health.status).toBe("disabled");
    expect(health.model_loaded).toBe(false);
    expect(health.model_version).toBeNull();

    await expect(getRtoModelInfo(baseUrl)).rejects.toMatchObject({
      status: 503,
      errorCode: "RTO_DISABLED",
    });
    await expect(predictRto(RTO_ORDER, { baseUrl })).rejects.toMatchObject({
      status: 503,
      errorCode: "RTO_DISABLED",
    });
  });

  it("handles the separate experimental RTO path honestly (disabled or real prediction)", async () => {
    const health = await getRtoExperimentalHealth(baseUrl);
    expect(health.service).toBe("retra-rto-experimental");
    expect(health.experimental_notice).toBe(
      "EXPERIMENTAL MODEL — NOT VALIDATED FOR PRODUCTION",
    );

    if (!health.enabled) {
      expect(health.status).toBe("disabled");
      expect(health.model_loaded).toBe(false);
      await expect(
        predictRtoExperimental(RTO_ORDER, { baseUrl }),
      ).rejects.toMatchObject({
        status: 503,
        errorCode: "RTO_EXPERIMENTAL_DISABLED",
      });
      return;
    }

    expect(health.status).toBe("ok");
    expect(health.model_loaded).toBe(true);
    expect(health.model_status).toBe("exploratory");
    expect(health.artifact_filename).toBe("logistic_regression.joblib");
    expect(health.artifact_sha256).toMatch(/^[0-9a-f]{64}$/);

    const prediction = await predictRtoExperimental(RTO_ORDER, { baseUrl });
    expect(prediction.experimental).toBe(true);
    expect(prediction.model_status).toBe("exploratory");
    expect(prediction.target).toBe("historical_is_rto");
    expect(prediction.score_label).toBe("Experimental historical RTO risk score");
    expect(prediction.experimental_notice).toBe(
      "EXPERIMENTAL MODEL — NOT VALIDATED FOR PRODUCTION",
    );
    expect(prediction.risk_score).toBeGreaterThanOrEqual(0);
    expect(prediction.risk_score).toBeLessThanOrEqual(1);
    expect(prediction.score_semantics.toLowerCase()).toContain(
      "not a calibrated probability",
    );
    expect(prediction.limitations.join(" ").toLowerCase()).toContain("experimental");

    // The production RTO route stays protected even while experimental mode is on.
    await expect(predictRto(RTO_ORDER, { baseUrl })).rejects.toMatchObject({
      status: 503,
      errorCode: "RTO_DISABLED",
    });
  });
});
