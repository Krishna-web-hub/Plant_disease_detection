import React from "react";
import { StyleSheet, Text, View } from "react-native";
import type { DiagnosisReport, Severity } from "../types";

const SEVERITY_THEMES: Record<Severity, { bg: string; text: string; label: string }> = {
  none: { bg: "#dcfce7", text: "#166534", label: "Healthy Specimen" },
  moderate: { bg: "#fef3c7", text: "#92400e", label: "Moderate Severity" },
  moderate_to_high: { bg: "#ffedd5", text: "#9a3412", label: "Moderate–High" },
  high: { bg: "#fee2e2", text: "#991b1b", label: "Critical Severity" },
};

export function DiagnosisCard({ diagnosis }: { diagnosis: DiagnosisReport }) {
  const sev = SEVERITY_THEMES[diagnosis.disease_identification.severity_level] || SEVERITY_THEMES.moderate;
  const isHealthy = diagnosis.disease_identification.primary_disease.toLowerCase().includes("healthy");

  return (
    <View style={styles.card}>
      <View style={styles.headerRow}>
        <Text style={styles.cardTitle}>🩺 Clinical Pathology Diagnosis</Text>
        <View style={[styles.badge, { backgroundColor: sev.bg }]}>
          <Text style={[styles.badgeText, { color: sev.text }]}>{sev.label}</Text>
        </View>
      </View>

      {/* Main Target Condition */}
      <View style={styles.mainDiagnosisBox}>
        <Text style={styles.cropName}>{diagnosis.crop_taxonomy.crop_name}</Text>
        <Text style={styles.diseaseName}>{diagnosis.disease_identification.primary_disease}</Text>
        <Text style={styles.botanicalFamily}>{diagnosis.crop_taxonomy.botanical_family}</Text>
      </View>

      {/* Confidence & Calibration */}
      <View style={styles.statsContainer}>
        <View style={styles.statBox}>
          <Text style={styles.statNum}>{diagnosis.calibration.calibrated_confidence}%</Text>
          <Text style={styles.statLabel}>Calibrated Confidence</Text>
        </View>
        <View style={styles.statBox}>
          <Text style={styles.statNum}>{diagnosis.disease_identification.pathogen_classification}</Text>
          <Text style={styles.statLabel}>Pathogen Vector</Text>
        </View>
      </View>

      <View style={styles.divider} />

      {/* Multi-Agent Botanical Validation */}
      <Text style={styles.sectionHeader}>Botanical Critic & Taxonomy Guard</Text>
      <View style={styles.checkRow}>
        <Text style={styles.checkIcon}>✅</Text>
        <Text style={styles.checkText}>{diagnosis.agent_validation.botanical_critic_verdict}</Text>
      </View>
      <View style={styles.checkRow}>
        <Text style={styles.checkIcon}>🌿</Text>
        <Text style={styles.checkText}>{diagnosis.agent_validation.taxonomy_compatibility}</Text>
      </View>

      <View style={styles.divider} />

      {/* Differential Alternatives */}
      <Text style={styles.sectionHeader}>Differential Diagnosis (Alternative Possibilities)</Text>
      {diagnosis.differential_diagnoses.map((alt, idx) => (
        <View key={idx} style={styles.diffRow}>
          <View style={styles.diffInfo}>
            <Text style={styles.diffCondition}>• {alt.condition}</Text>
            <Text style={styles.diffStatus}>{alt.status}</Text>
          </View>
          <Text style={styles.diffProb}>{alt.probability}%</Text>
        </View>
      ))}
    </View>
  );
}

const styles = StyleSheet.create({
  card: {
    backgroundColor: "#ffffff",
    borderRadius: 16,
    padding: 16,
    marginBottom: 16,
    shadowColor: "#000",
    shadowOpacity: 0.06,
    shadowRadius: 10,
    elevation: 3,
    borderWidth: 1,
    borderColor: "#e5e7eb",
  },
  headerRow: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
    marginBottom: 12,
  },
  cardTitle: {
    fontSize: 18,
    fontWeight: "700",
    color: "#111827",
    flexShrink: 1,
    marginRight: 8,
  },
  badge: {
    paddingHorizontal: 10,
    paddingVertical: 4,
    borderRadius: 8,
    flexShrink: 0,
  },
  badgeText: {
    fontSize: 12,
    fontWeight: "700",
  },
  mainDiagnosisBox: {
    backgroundColor: "#f9fafb",
    padding: 14,
    borderRadius: 12,
    marginBottom: 12,
  },
  cropName: {
    fontSize: 14,
    fontWeight: "600",
    color: "#4b5563",
    textTransform: "uppercase",
    letterSpacing: 0.5,
  },
  diseaseName: {
    fontSize: 22,
    fontWeight: "800",
    color: "#1f2937",
    marginVertical: 4,
  },
  botanicalFamily: {
    fontSize: 13,
    color: "#059669",
    fontWeight: "500",
  },
  statsContainer: {
    flexDirection: "row",
    gap: 12,
    marginBottom: 10,
  },
  statBox: {
    flex: 1,
    backgroundColor: "#f0fdf4",
    padding: 12,
    borderRadius: 10,
    alignItems: "center",
  },
  statNum: {
    fontSize: 18,
    fontWeight: "700",
    color: "#166534",
  },
  statLabel: {
    fontSize: 11,
    color: "#4b5563",
    marginTop: 2,
  },
  divider: {
    height: 1,
    backgroundColor: "#f3f4f6",
    marginVertical: 12,
  },
  sectionHeader: {
    fontSize: 14,
    fontWeight: "600",
    color: "#374151",
    marginBottom: 8,
  },
  checkRow: {
    flexDirection: "row",
    alignItems: "center",
    marginBottom: 6,
  },
  checkIcon: {
    fontSize: 14,
    marginRight: 8,
  },
  checkText: {
    fontSize: 13,
    color: "#374151",
    flex: 1,
  },
  diffRow: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
    paddingVertical: 5,
  },
  diffInfo: {
    flex: 1,
  },
  diffCondition: {
    fontSize: 13,
    fontWeight: "600",
    color: "#374151",
  },
  diffStatus: {
    fontSize: 11,
    color: "#6b7280",
    marginLeft: 10,
  },
  diffProb: {
    fontSize: 13,
    fontWeight: "700",
    color: "#4b5563",
  },
});
