import { getApiBaseUrl, getApiKey } from "../config";
import type { FullPlantReport, HealthResponse, PredictResponse } from "../types";

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

function getAuthHeaders(): Record<string, string> {
  const headers: Record<string, string> = {};
  const key = getApiKey();
  if (key) {
    headers["X-API-Key"] = key;
    headers["Authorization"] = `Bearer ${key}`;
  }
  return headers;
}

export async function checkHealth(): Promise<HealthResponse> {
  const baseUrl = getApiBaseUrl();
  const response = await fetch(`${baseUrl}/health`, {
    headers: getAuthHeaders(),
  });
  if (!response.ok) {
    throw new ApiError(response.status, `Server returned HTTP ${response.status}`);
  }
  return response.json();
}

async function appendFileToFormData(formData: FormData, imageUri: string) {
  if (
    typeof window !== "undefined" &&
    (imageUri.startsWith("data:") || imageUri.startsWith("blob:") || imageUri.startsWith("http"))
  ) {
    const res = await fetch(imageUri);
    const blob = await res.blob();
    formData.append("file", blob, "leaf.jpg");
  } else {
    formData.append("file", {
      uri: imageUri,
      name: "leaf.jpg",
      type: "image/jpeg",
    } as unknown as Blob);
  }
}

export async function predict(imageUri: string, useRag = true): Promise<PredictResponse> {
  const baseUrl = getApiBaseUrl();
  const formData = new FormData();
  await appendFileToFormData(formData, imageUri);

  const response = await fetch(`${baseUrl}/predict?use_rag=${useRag}`, {
    method: "POST",
    body: formData,
    headers: getAuthHeaders(),
  });

  if (!response.ok) {
    const detail = await response.json().catch(() => ({}));
    throw new ApiError(response.status, detail.detail ?? "Prediction request failed.");
  }

  return response.json();
}

export async function getDetailedReport(
  imageUri: string,
  sessionId = "mobile_client_session",
  useRag = true
): Promise<FullPlantReport> {
  const baseUrl = getApiBaseUrl();
  const formData = new FormData();
  await appendFileToFormData(formData, imageUri);

  const headers = getAuthHeaders();
  headers["X-Session-ID"] = sessionId;

  const response = await fetch(`${baseUrl}/diagnose/report?use_rag=${useRag}`, {
    method: "POST",
    body: formData,
    headers,
  });

  if (!response.ok) {
    const detail = await response.json().catch(() => ({}));
    throw new ApiError(
      response.status,
      detail.detail ?? `Diagnostic analysis failed with status ${response.status}`
    );
  }

  return response.json();
}
