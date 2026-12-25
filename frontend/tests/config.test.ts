import { afterEach, describe, expect, it, vi } from "vitest";
import { normalizeApiBaseUrl } from "@/lib/config";

afterEach(() => {
  vi.unstubAllEnvs();
  vi.resetModules();
});

describe("API base URL configuration", () => {
  it("defaults to http://localhost:8000", () => {
    expect(normalizeApiBaseUrl(undefined)).toBe("http://localhost:8000");
    expect(normalizeApiBaseUrl("")).toBe("http://localhost:8000");
  });

  it("trims spaces and trailing slashes", () => {
    expect(normalizeApiBaseUrl(" http://example.test:9000/// ")).toBe(
      "http://example.test:9000",
    );
  });

  it("reads NEXT_PUBLIC_API_BASE_URL", async () => {
    vi.resetModules();
    vi.stubEnv("NEXT_PUBLIC_API_BASE_URL", "https://api.example.test:9000/");
    const config = await import("@/lib/config");
    expect(config.API_BASE_URL).toBe("https://api.example.test:9000");
  });
});
