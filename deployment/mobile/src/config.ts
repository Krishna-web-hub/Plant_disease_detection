/**
 * Dynamic Mobile API Configuration
 * Supports Local Development (LAN IP, Android 10.0.2.2, iOS localhost)
 * and Production Cloud Endpoints.
 */

// Auto-detect current browser host when running as Web/PWA, or fallback to LAN/tunnel for native
export const DEFAULT_API_URL =
  typeof window !== "undefined" && window.location && window.location.origin && window.location.origin.startsWith("http")
    ? window.location.origin
    : // Set EXPO_PUBLIC_API_URL at build time (eas.json env) to point at the hosted API.
      // @ts-ignore -- Expo inlines EXPO_PUBLIC_* vars; RN's env typing doesn't declare them.
      process.env.EXPO_PUBLIC_API_URL || "http://192.168.0.102:8000";

let currentApiUrl = DEFAULT_API_URL;
// Default API key, inlined at build time from the EXPO_PUBLIC_API_KEY EAS env var.
// Anything inlined here can be extracted from the APK, so it only gates casual use.
// @ts-ignore -- Expo inlines EXPO_PUBLIC_* vars; RN's env typing doesn't declare them.
let currentApiKey: string = (process.env.EXPO_PUBLIC_API_KEY || "").trim();

export function setApiBaseUrl(url: string) {
  currentApiUrl = url.replace(/\/+$/, "");
}

export function getApiBaseUrl(): string {
  return currentApiUrl;
}

export function setApiKey(key: string) {
  currentApiKey = key.trim();
}

export function getApiKey(): string {
  return currentApiKey;
}

export const API_BASE_URL = currentApiUrl;
