const DEFAULT_API_BASE_URL = "http://127.0.0.1:8000";

export class ApiError extends Error {
  constructor(message, status = 0) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

/**
 * Resolve backend base URL from Vite environment variable or local default.
 */
export function getApiBaseUrl(overrideUrl) {
  const envUrl =
    typeof import.meta !== "undefined" && import.meta.env
      ? import.meta.env.VITE_API_URL
      : undefined;
  const raw = overrideUrl || envUrl || DEFAULT_API_BASE_URL;
  return String(raw).replace(/\/+$/, "");
}

function extractErrorMessage(payload, fallbackStatus) {
  if (!payload || typeof payload !== "object") {
    return `Server returned HTTP ${fallbackStatus}.`;
  }
  if (typeof payload.detail === "string" && payload.detail.trim()) {
    return payload.detail;
  }
  if (Array.isArray(payload.detail) && payload.detail.length > 0) {
    const firstMsg = payload.detail[0]?.msg;
    if (typeof firstMsg === "string" && firstMsg.trim()) {
      return firstMsg.replace(/^Value error,\s*/i, "");
    }
  }
  return `Server returned HTTP ${fallbackStatus}.`;
}

/**
 * Call POST /api/predict with timeout and structured error handling.
 */
export async function predictMessage(
  text,
  { baseUrl, timeoutMs = 10000, fetchImpl = globalThis.fetch } = {}
) {
  if (typeof fetchImpl !== "function") {
    throw new ApiError("Fetch API is unavailable in this environment.");
  }

  const endpoint = `${getApiBaseUrl(baseUrl)}/api/predict`;
  const controller = new AbortController();
  const timerId = setTimeout(() => controller.abort(), timeoutMs);

  let response;
  try {
    response = await fetchImpl(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
      signal: controller.signal,
    });
  } catch (err) {
    if (err && err.name === "AbortError") {
      throw new ApiError("Request timed out while waiting for ScamLens API.", 408);
    }
    throw new ApiError(
      "Unable to connect to the ScamLens API. Please verify the backend is running.",
      0
    );
  } finally {
    clearTimeout(timerId);
  }

  let data = null;
  try {
    data = await response.json();
  } catch {
    data = null;
  }

  if (!response.ok) {
    throw new ApiError(extractErrorMessage(data, response.status), response.status);
  }

  return data;
}
