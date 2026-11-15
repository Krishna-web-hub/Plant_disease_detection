import React, { useState } from "react";
import {
  ActivityIndicator,
  Alert,
  ScrollView,
  StyleSheet,
  Text,
  TextInput,
  TouchableOpacity,
  View,
} from "react-native";
import { getApiBaseUrl, getApiKey, setApiBaseUrl, setApiKey } from "../config";

export function SettingsScreen() {
  const [url, setUrl] = useState<string>(getApiBaseUrl());
  const [apiKey, setToken] = useState<string>(getApiKey());
  const [testing, setTesting] = useState<boolean>(false);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [isSuccess, setIsSuccess] = useState<boolean>(false);

  function handleSave() {
    setApiBaseUrl(url);
    setApiKey(apiKey);
    Alert.alert("Settings Saved", "API endpoint and authentication credentials updated.");
  }

  async function testConnection() {
    setTesting(true);
    setStatusMessage(null);
    const start = Date.now();
    try {
      const sanitizedUrl = url.replace(/\/+$/, "");
      const res = await fetch(`${sanitizedUrl}/health`, {
        method: "GET",
        headers: {
          Accept: "application/json",
          ...(apiKey ? { Authorization: `Bearer ${apiKey}` } : {}),
        },
      });
      const latency = Date.now() - start;
      if (res.ok) {
        const data = await res.json();
        setIsSuccess(true);
        setStatusMessage(
          `Connected! Status: ${data.status || "healthy"} (${latency}ms latency)`
        );
      } else {
        setIsSuccess(false);
        setStatusMessage(`Server returned HTTP ${res.status}: ${res.statusText}`);
      }
    } catch (e: any) {
      setIsSuccess(false);
      setStatusMessage(`Connection failed: ${e.message || "Network request timed out"}`);
    } finally {
      setTesting(false);
    }
  }

  return (
    <ScrollView contentContainerStyle={styles.container}>
      <View style={styles.header}>
        <Text style={styles.title}>⚙️ System Configuration</Text>
        <Text style={styles.subTitle}>Backend Endpoint & Security Credentials</Text>
      </View>

      {/* Network Configuration Card */}
      <View style={styles.card}>
        <Text style={styles.cardHeader}>🌐 Backend Diagnostics Server</Text>

        <Text style={styles.fieldLabel}>API Base URL:</Text>
        <TextInput
          style={styles.input}
          value={url}
          onChangeText={setUrl}
          placeholder="http://192.168.1.100:8000"
          autoCapitalize="none"
          autoCorrect={false}
          keyboardType="url"
        />
        <Text style={styles.hint}>
          Android Emulator: http://10.0.2.2:8000 • iOS Simulator: http://localhost:8000 • Physical Device: Your LAN IP
        </Text>

        <Text style={[styles.fieldLabel, { marginTop: 14 }]}>Auth Token / API Key (Pillar 1 & 5):</Text>
        <TextInput
          style={styles.input}
          value={apiKey}
          onChangeText={setToken}
          placeholder="Bearer token or leave blank for local dev"
          secureTextEntry
          autoCapitalize="none"
        />

        <View style={styles.btnRow}>
          <TouchableOpacity style={styles.saveBtn} onPress={handleSave}>
            <Text style={styles.saveBtnText}>Save Settings</Text>
          </TouchableOpacity>

          <TouchableOpacity
            style={[styles.testBtn, testing && styles.btnDisabled]}
            disabled={testing}
            onPress={testConnection}
          >
            {testing ? (
              <ActivityIndicator size="small" color="#ffffff" />
            ) : (
              <Text style={styles.testBtnText}>Ping Server</Text>
            )}
          </TouchableOpacity>
        </View>

        {statusMessage && (
          <View
            style={[
              styles.statusBanner,
              isSuccess ? styles.statusBannerSuccess : styles.statusBannerError,
            ]}
          >
            <Text
              style={[
                styles.statusText,
                isSuccess ? styles.statusSuccessText : styles.statusErrorText,
              ]}
            >
              {statusMessage}
            </Text>
          </View>
        )}
      </View>

      {/* 80/20 Vibe Coding Security Architecture Card */}
      <View style={styles.card}>
        <Text style={styles.cardHeader}>🛡️ 80/20 Vibe Coding Security Audit</Text>

        <View style={styles.securityRow}>
          <Text style={styles.secIcon}>🔒</Text>
          <View style={styles.secInfo}>
            <Text style={styles.secTitle}>Pillar 1: Zero Key Exposure</Text>
            <Text style={styles.secDesc}>All API secrets loaded via runtime config & env; never bundled into APK/IPA assets.</Text>
          </View>
        </View>

        <View style={styles.securityRow}>
          <Text style={styles.secIcon}>🛡️</Text>
          <View style={styles.secInfo}>
            <Text style={styles.secTitle}>Pillar 2: Supabase RLS Tenant Isolation</Text>
            <Text style={styles.secDesc}>Row Level Security enforces auth.uid() = user_id on all diagnostic records.</Text>
          </View>
        </View>

        <View style={styles.securityRow}>
          <Text style={styles.secIcon}>⚡</Text>
          <View style={styles.secInfo}>
            <Text style={styles.secTitle}>Pillar 3: Strict Server Validation</Text>
            <Text style={styles.secDesc}>File magic bytes, 10MB limit, and decompression bomb pixel explosion guards.</Text>
          </View>
        </View>

        <View style={styles.securityRow}>
          <Text style={styles.secIcon}>📦</Text>
          <View style={styles.secInfo}>
            <Text style={styles.secTitle}>Pillar 4: Verified Checksums</Text>
            <Text style={styles.secDesc}>Weights verified with SHA-256 hashes and PyTorch weights_only=True deserialization.</Text>
          </View>
        </View>

        <View style={styles.securityRow}>
          <Text style={styles.secIcon}>🛂</Text>
          <View style={styles.secInfo}>
            <Text style={styles.secTitle}>Pillar 5: Auth & Authorization Guard</Text>
            <Text style={styles.secDesc}>FastAPI authentication middleware with rate-limiting and audit logging.</Text>
          </View>
        </View>
      </View>

      {/* Taxonomic Domain Coverage Card */}
      <View style={styles.card}>
        <Text style={styles.cardHeader}>🌱 Supported Botanical Domain (14 Crops)</Text>
        <Text style={styles.cropList}>
          Apple • Blueberry • Cherry • Corn (Maize) • Grape • Orange (Citrus) • Peach • Pepper (Bell) • Potato • Raspberry • Soybean • Squash • Strawberry • Tomato
        </Text>
        <View style={styles.versionFooter}>
          <Text style={styles.versionText}>Plant Pathology Mobile v1.0.0 • Multi-Agent Consensus</Text>
        </View>
      </View>
    </ScrollView>
  );
}

const styles = StyleSheet.create({
  container: {
    padding: 16,
    paddingBottom: 40,
    backgroundColor: "#f8fafc",
  },
  header: {
    marginBottom: 16,
  },
  title: {
    fontSize: 22,
    fontWeight: "800",
    color: "#0f172a",
  },
  subTitle: {
    fontSize: 12,
    color: "#64748b",
    marginTop: 2,
  },
  card: {
    backgroundColor: "#ffffff",
    borderRadius: 16,
    padding: 16,
    marginBottom: 16,
    borderWidth: 1,
    borderColor: "#e2e8f0",
    shadowColor: "#000",
    shadowOpacity: 0.04,
    shadowRadius: 6,
    elevation: 2,
  },
  cardHeader: {
    fontSize: 16,
    fontWeight: "700",
    color: "#0f172a",
    marginBottom: 12,
  },
  fieldLabel: {
    fontSize: 13,
    fontWeight: "600",
    color: "#334155",
    marginBottom: 6,
  },
  input: {
    borderWidth: 1,
    borderColor: "#cbd5e1",
    borderRadius: 10,
    paddingHorizontal: 12,
    paddingVertical: 10,
    fontSize: 14,
    color: "#0f172a",
    backgroundColor: "#f8fafc",
  },
  hint: {
    fontSize: 11,
    color: "#94a3b8",
    marginTop: 4,
  },
  btnRow: {
    flexDirection: "row",
    gap: 10,
    marginTop: 14,
  },
  saveBtn: {
    flex: 1,
    backgroundColor: "#059669",
    paddingVertical: 12,
    borderRadius: 10,
    alignItems: "center",
  },
  saveBtnText: {
    color: "#ffffff",
    fontWeight: "700",
    fontSize: 13,
  },
  testBtn: {
    flex: 1,
    backgroundColor: "#1e293b",
    paddingVertical: 12,
    borderRadius: 10,
    alignItems: "center",
  },
  btnDisabled: {
    opacity: 0.6,
  },
  testBtnText: {
    color: "#ffffff",
    fontWeight: "700",
    fontSize: 13,
  },
  statusBanner: {
    marginTop: 12,
    padding: 10,
    borderRadius: 8,
  },
  statusBannerSuccess: {
    backgroundColor: "#dcfce7",
  },
  statusBannerError: {
    backgroundColor: "#fee2e2",
  },
  statusText: {
    fontSize: 12,
    fontWeight: "600",
  },
  statusSuccessText: {
    color: "#166534",
  },
  statusErrorText: {
    color: "#991b1b",
  },
  securityRow: {
    flexDirection: "row",
    marginBottom: 12,
    alignItems: "flex-start",
  },
  secIcon: {
    fontSize: 18,
    marginRight: 10,
    marginTop: 2,
  },
  secInfo: {
    flex: 1,
  },
  secTitle: {
    fontSize: 13,
    fontWeight: "700",
    color: "#0f172a",
  },
  secDesc: {
    fontSize: 12,
    color: "#64748b",
    marginTop: 2,
    lineHeight: 16,
  },
  cropList: {
    fontSize: 12,
    color: "#475569",
    lineHeight: 18,
  },
  versionFooter: {
    marginTop: 12,
    paddingTop: 8,
    borderTopWidth: 1,
    borderTopColor: "#f1f5f9",
    alignItems: "center",
  },
  versionText: {
    fontSize: 11,
    color: "#94a3b8",
    fontWeight: "600",
  },
});
