import test from "node:test";
import assert from "node:assert/strict";
import { ApiError, getApiBaseUrl, predictMessage } from "./api.js";

test("getApiBaseUrl strips trailing slashes and falls back cleanly", () => {
  assert.equal(getApiBaseUrl(), "http://127.0.0.1:8000");
  assert.equal(getApiBaseUrl("https://scamlens.hf.space///"), "https://scamlens.hf.space");
});

test("predictMessage returns parsed prediction JSON on 200 OK", async () => {
  const mockPayload = {
    label: "Scam",
    is_scam: true,
    confidence: 0.92,
    suspicious_words: [{ word: "KYC", weight: 0.3, start: 7, end: 10 }],
    processing_time_ms: 4.5,
  };

  let capturedUrl = null;
  const mockFetch = async (url, init) => {
    capturedUrl = url;
    assert.equal(init.method, "POST");
    assert.equal(JSON.parse(init.body).text, "Update KYC");
    return new Response(JSON.stringify(mockPayload), {
      status: 200,
      headers: { "Content-Type": "application/json" },
    });
  };

  const result = await predictMessage("Update KYC", {
    baseUrl: "http://localhost:8000/",
    fetchImpl: mockFetch,
  });

  assert.equal(capturedUrl, "http://localhost:8000/api/predict");
  assert.deepEqual(result, mockPayload);
});

test("predictMessage extracts clean message from FastAPI 422 array and 503 string", async () => {
  const mock422 = async () =>
    new Response(
      JSON.stringify({
        detail: [
          {
            loc: ["body", "text"],
            msg: "Value error, Text message cannot be empty or whitespace only.",
            type: "value_error",
          },
        ],
      }),
      { status: 422 }
    );

  await assert.rejects(
    () => predictMessage("   ", { fetchImpl: mock422 }),
    (err) => err instanceof ApiError && err.status === 422 && err.message.includes("cannot be empty")
  );

  const mock503 = async () =>
    new Response(JSON.stringify({ detail: "Prediction model is currently unavailable." }), {
      status: 503,
    });

  await assert.rejects(
    () => predictMessage("Hello", { fetchImpl: mock503 }),
    (err) => err instanceof ApiError && err.status === 503 && err.message.includes("unavailable")
  );
});

test("predictMessage handles network failure and timeout aborts gracefully", async () => {
  const failingFetch = async () => {
    throw new TypeError("Failed to fetch");
  };

  await assert.rejects(
    () => predictMessage("Hello", { fetchImpl: failingFetch }),
    (err) => err instanceof ApiError && err.status === 0 && err.message.includes("Unable to connect")
  );

  const slowFetch = async (_url, { signal }) =>
    new Promise((_resolve, reject) => {
      signal.addEventListener("abort", () => {
        const abortErr = new Error("Aborted");
        abortErr.name = "AbortError";
        reject(abortErr);
      });
    });

  await assert.rejects(
    () => predictMessage("Hello", { timeoutMs: 20, fetchImpl: slowFetch }),
    (err) => err instanceof ApiError && err.status === 408 && err.message.includes("timed out")
  );
});
