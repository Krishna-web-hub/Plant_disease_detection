import * as ImagePicker from "expo-image-picker";
import React, { useState } from "react";
import {
  ActivityIndicator,
  Image,
  ScrollView,
  StyleSheet,
  Text,
  TouchableOpacity,
  View,
} from "react-native";
import { ApiError, getDetailedReport } from "../api/client";
import { ScreeningCard } from "../components/ScreeningCard";
import { DiagnosisCard } from "../components/DiagnosisCard";
import { CureCard } from "../components/CureCard";
import { FarmerResultCard } from "../components/FarmerResultCard";
import { historyStore } from "../storage/historyStore";
import type { FullPlantReport } from "../types";

type Status = "idle" | "loading" | "done" | "error";
type ActiveTab = "diagnosis" | "cure" | "screening";

interface ScanScreenProps {
  initialEntry?: { imageUri: string; report: FullPlantReport } | null;
  onClearInitial?: () => void;
}

export function ScanScreen({ initialEntry, onClearInitial }: ScanScreenProps) {
  const [imageUri, setImageUri] = useState<string | null>(initialEntry?.imageUri || null);
  const [status, setStatus] = useState<Status>(initialEntry ? "done" : "idle");
  const [report, setReport] = useState<FullPlantReport | null>(initialEntry?.report || null);
  const [error, setError] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<ActiveTab>("diagnosis");
  const [showDetails, setShowDetails] = useState<boolean>(false);

  React.useEffect(() => {
    if (initialEntry) {
      setImageUri(initialEntry.imageUri);
      setReport(initialEntry.report);
      setStatus("done");
      setActiveTab("diagnosis");
    }
  }, [initialEntry]);

  function handleReset() {
    setImageUri(null);
    setReport(null);
    setStatus("idle");
    setError(null);
    if (onClearInitial) {
      onClearInitial();
    }
  }

  async function runDiagnosis(uri: string) {
    setImageUri(uri);
    setStatus("loading");
    setError(null);
    try {
      const detailedReport = await getDetailedReport(uri, "mobile_farmer_session_01");
      setReport(detailedReport);
      setStatus("done");
      setActiveTab("diagnosis");
      setShowDetails(false);
      historyStore.add({ imageUri: uri, report: detailedReport });
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Could not reach diagnostics server.");
      setStatus("error");
    }
  }

  async function takePhoto() {
    const { status: permission } = await ImagePicker.requestCameraPermissionsAsync();
    if (permission !== "granted") {
      setError("Camera permission is required to capture plant leaves.");
      return;
    }
    const captured = await ImagePicker.launchCameraAsync({
      quality: 0.9,
      allowsEditing: true,
      aspect: [1, 1],
    });
    if (!captured.canceled) {
      await runDiagnosis(captured.assets[0].uri);
    }
  }

  async function pickFromLibrary() {
    const { status: permission } = await ImagePicker.requestMediaLibraryPermissionsAsync();
    if (permission !== "granted") {
      setError("Photo library permission is required to select plant images.");
      return;
    }
    const picked = await ImagePicker.launchImageLibraryAsync({
      quality: 0.9,
      allowsEditing: true,
      aspect: [1, 1],
    });
    if (!picked.canceled) {
      await runDiagnosis(picked.assets[0].uri);
    }
  }

  return (
    <ScrollView contentContainerStyle={styles.container}>
      <View style={styles.header}>
        <Text style={styles.appTitle}>🌿 Plant Pathology AI</Text>
        <Text style={styles.subTitle}>Recognises 14 crops • Diagnoses Tomato, Potato & Pepper</Text>
      </View>

      {/* Action Buttons */}
      <View style={styles.buttonRow}>
        <TouchableOpacity style={[styles.actionBtn, styles.cameraBtn]} onPress={takePhoto}>
          <Text style={styles.btnIcon}>📸</Text>
          <Text style={styles.btnTextPrimary}>Take Photo</Text>
        </TouchableOpacity>

        <TouchableOpacity style={[styles.actionBtn, styles.galleryBtn]} onPress={pickFromLibrary}>
          <Text style={styles.btnIcon}>🖼️</Text>
          <Text style={styles.btnTextSecondary}>Gallery</Text>
        </TouchableOpacity>
      </View>

      {/* Selected Image Preview */}
      {imageUri && (
        <View style={styles.previewContainer}>
          <Image source={{ uri: imageUri }} style={styles.preview} />
        </View>
      )}

      {status === "done" && (
        <TouchableOpacity style={styles.resetBtn} onPress={handleReset}>
          <Text style={styles.resetBtnText}>🔄 Clear & Scan Another Plant</Text>
        </TouchableOpacity>
      )}

      {/* Loading Indicator */}
      {status === "loading" && (
        <View style={styles.loadingBox}>
          <ActivityIndicator size="large" color="#059669" />
          <Text style={styles.loadingTitle}>Multi-Agent Diagnosis in Progress...</Text>
          <Text style={styles.loadingStep}>1. SecuritySentinel inspecting magic bytes & payload</Text>
          <Text style={styles.loadingStep}>2. ViT-Base evaluating 14-crop taxonomy</Text>
          <Text style={styles.loadingStep}>3. OOD Sentinel calculating Helmholtz free energy</Text>
          <Text style={styles.loadingStep}>4. Botanical Critic verifying host-pathogen compatibility</Text>
          <Text style={styles.loadingStep}>5. Grounding verified literature treatments</Text>
        </View>
      )}

      {/* Error Display */}
      {status === "error" && (
        <View style={styles.errorBox}>
          <Text style={styles.errorTitle}>⚠️ Diagnostic Notice</Text>
          <Text style={styles.errorBody}>{error}</Text>
        </View>
      )}

      {/* Farmer-friendly result */}
      {status === "done" && report && <FarmerResultCard report={report} />}

      {status === "done" && report && (
        <TouchableOpacity style={styles.detailsToggle} onPress={() => setShowDetails((v) => !v)}>
          <Text style={styles.detailsToggleText}>
            {showDetails ? "▾ Hide technical details" : "▸ Show technical details"}
          </Text>
        </TouchableOpacity>
      )}

      {/* Detailed Clinical Report Tabs (technical details) */}
      {status === "done" && report && showDetails && (
        <View style={styles.reportContainer}>
          {/* Navigation Tabs */}
          <View style={styles.tabBar}>
            <TouchableOpacity
              style={[styles.tabItem, activeTab === "diagnosis" && styles.tabItemActive]}
              onPress={() => setActiveTab("diagnosis")}
            >
              <Text style={[styles.tabText, activeTab === "diagnosis" && styles.tabTextActive]}>
                🩺 Diagnosis
              </Text>
            </TouchableOpacity>

            <TouchableOpacity
              style={[styles.tabItem, activeTab === "cure" && styles.tabItemActive]}
              onPress={() => setActiveTab("cure")}
            >
              <Text style={[styles.tabText, activeTab === "cure" && styles.tabTextActive]}>
                💊 Cure & Care
              </Text>
            </TouchableOpacity>

            <TouchableOpacity
              style={[styles.tabItem, activeTab === "screening" && styles.tabItemActive]}
              onPress={() => setActiveTab("screening")}
            >
              <Text style={[styles.tabText, activeTab === "screening" && styles.tabTextActive]}>
                🔬 Screening
              </Text>
            </TouchableOpacity>
          </View>

          {/* Active Tab View */}
          {activeTab === "diagnosis" && <DiagnosisCard diagnosis={report.diagnosis} />}
          {activeTab === "cure" && <CureCard cure={report.cure} />}
          {activeTab === "screening" && <ScreeningCard screening={report.screening} />}
        </View>
      )}
    </ScrollView>
  );
}

const styles = StyleSheet.create({
  detailsToggle: {
    marginTop: 12,
    paddingVertical: 12,
    alignItems: "center",
    borderRadius: 12,
    backgroundColor: "#f3f4f6",
  },
  detailsToggleText: { fontSize: 15, fontWeight: "600", color: "#374151" },
  container: {
    padding: 16,
    paddingBottom: 40,
    backgroundColor: "#f8fafc",
  },
  header: {
    alignItems: "center",
    marginBottom: 16,
  },
  appTitle: {
    fontSize: 24,
    fontWeight: "800",
    color: "#0f172a",
  },
  subTitle: {
    fontSize: 12,
    color: "#64748b",
    marginTop: 2,
  },
  buttonRow: {
    flexDirection: "row",
    gap: 12,
    marginBottom: 16,
  },
  actionBtn: {
    flex: 1,
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "center",
    paddingVertical: 14,
    borderRadius: 14,
    gap: 8,
  },
  cameraBtn: {
    backgroundColor: "#059669",
    shadowColor: "#059669",
    shadowOpacity: 0.25,
    shadowRadius: 8,
    elevation: 4,
  },
  galleryBtn: {
    backgroundColor: "#ffffff",
    borderWidth: 1.5,
    borderColor: "#cbd5e1",
  },
  btnIcon: {
    fontSize: 18,
  },
  btnTextPrimary: {
    color: "#ffffff",
    fontSize: 15,
    fontWeight: "700",
  },
  btnTextSecondary: {
    color: "#1e293b",
    fontSize: 15,
    fontWeight: "700",
  },
  previewContainer: {
    position: "relative",
    borderRadius: 16,
    overflow: "hidden",
    marginBottom: 16,
    borderWidth: 1,
    borderColor: "#e2e8f0",
  },
  preview: {
    width: "100%",
    height: 260,
    backgroundColor: "#e2e8f0",
  },
  summaryBar: {
    position: "absolute",
    bottom: 0,
    left: 0,
    right: 0,
    backgroundColor: "rgba(15, 23, 42, 0.85)",
    paddingVertical: 10,
    paddingHorizontal: 14,
  },
  summaryText: {
    color: "#ffffff",
    fontSize: 13,
    fontWeight: "700",
  },
  loadingBox: {
    backgroundColor: "#ffffff",
    padding: 20,
    borderRadius: 16,
    alignItems: "center",
    borderWidth: 1,
    borderColor: "#e2e8f0",
    marginBottom: 16,
  },
  loadingTitle: {
    fontSize: 15,
    fontWeight: "700",
    color: "#0f172a",
    marginTop: 12,
    marginBottom: 8,
  },
  loadingStep: {
    fontSize: 12,
    color: "#64748b",
    marginVertical: 2,
  },
  errorBox: {
    backgroundColor: "#fef2f2",
    borderWidth: 1,
    borderColor: "#fecaca",
    padding: 14,
    borderRadius: 12,
    marginBottom: 16,
  },
  errorTitle: {
    fontSize: 14,
    fontWeight: "700",
    color: "#b91c1c",
    marginBottom: 4,
  },
  errorBody: {
    fontSize: 13,
    color: "#991b1b",
  },
  reportContainer: {
    marginTop: 4,
  },
  tabBar: {
    flexDirection: "row",
    backgroundColor: "#e2e8f0",
    borderRadius: 12,
    padding: 4,
    marginBottom: 14,
  },
  tabItem: {
    flex: 1,
    paddingVertical: 8,
    alignItems: "center",
    borderRadius: 8,
  },
  tabItemActive: {
    backgroundColor: "#ffffff",
    shadowColor: "#000",
    shadowOpacity: 0.08,
    shadowRadius: 4,
    elevation: 2,
  },
  tabText: {
    fontSize: 13,
    fontWeight: "600",
    color: "#64748b",
  },
  tabTextActive: {
    color: "#0f172a",
    fontWeight: "700",
  },
  resetBtn: {
    backgroundColor: "#e2e8f0",
    borderRadius: 10,
    paddingVertical: 10,
    alignItems: "center",
    marginBottom: 16,
  },
  resetBtnText: {
    color: "#334155",
    fontSize: 13,
    fontWeight: "700",
  },
});

