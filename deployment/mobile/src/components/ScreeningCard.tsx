import React from "react";
import { StyleSheet, Text, View } from "react-native";
import type { ScreeningReport } from "../types";

export function ScreeningCard({ screening }: { screening: ScreeningReport }) {
  const isPassed = screening.status === "PASSED";

  return (
    <View style={styles.card}>
      <View style={styles.headerRow}>
        <Text style={styles.cardTitle}>🔬 Intake & Foliar Screening</Text>
        <View style={[styles.badge, isPassed ? styles.badgeSuccess : styles.badgeWarn]}>
          <Text style={[styles.badgeText, isPassed ? styles.badgeSuccessText : styles.badgeWarnText]}>
            {screening.status}
          </Text>
        </View>
      </View>

      <Text style={styles.sectionHeader}>Security & Payload Integrity (Pillar 3)</Text>
      <View style={styles.metricRow}>
        <Text style={styles.metricLabel}>Magic Bytes Signature:</Text>
        <Text style={styles.metricValue}>
          {screening.security_checks.magic_bytes_verified ? "Verified (JPEG/PNG)" : "Rejected"}
        </Text>
      </View>
      <View style={styles.metricRow}>
        <Text style={styles.metricLabel}>Payload Size:</Text>
        <Text style={styles.metricValue}>{screening.security_checks.payload_size_mb} MB</Text>
      </View>
      <View style={styles.metricRow}>
        <Text style={styles.metricLabel}>Decompression Guard:</Text>
        <Text style={styles.metricValue}>{screening.security_checks.decompression_bomb_guard}</Text>
      </View>
      <View style={styles.metricRow}>
        <Text style={styles.metricLabel}>EXIF Metadata:</Text>
        <Text style={styles.metricValue}>Stripped & Sanitized</Text>
      </View>

      <View style={styles.divider} />

      <Text style={styles.sectionHeader}>Foliar Clarity & Resolution</Text>
      <View style={styles.metricRow}>
        <Text style={styles.metricLabel}>Image Resolution:</Text>
        <Text style={styles.metricValue}>{screening.image_quality.dimensions}</Text>
      </View>
      <View style={styles.metricRow}>
        <Text style={styles.metricLabel}>Clarity Index:</Text>
        <Text style={styles.metricValue}>{screening.image_quality.foliar_clarity_index} / 100</Text>
      </View>
      <Text style={styles.verdictText}>{screening.image_quality.verdict}</Text>

      <View style={styles.divider} />

      <Text style={styles.sectionHeader}>Multi-Agent Out-of-Distribution Sentinel</Text>
      <View style={styles.metricRow}>
        <Text style={styles.metricLabel}>Domain Status:</Text>
        <Text style={[styles.metricValue, { color: screening.domain_screening.is_in_domain ? "#166534" : "#991b1b" }]}>
          {screening.domain_screening.is_in_domain ? "In-Distribution Crop" : "OOD / Non-Target Flora"}
        </Text>
      </View>
      <View style={styles.metricRow}>
        <Text style={styles.metricLabel}>Free Energy E(x):</Text>
        <Text style={styles.metricValue}>{screening.domain_screening.free_energy_score}</Text>
      </View>
      <Text style={styles.noteText}>{screening.domain_screening.entropy_status}</Text>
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
  badgeSuccess: { backgroundColor: "#dcfce7" },
  badgeWarn: { backgroundColor: "#fef3c7" },
  badgeText: { fontSize: 12, fontWeight: "700" },
  badgeSuccessText: { color: "#166534" },
  badgeWarnText: { color: "#92400e" },
  sectionHeader: {
    fontSize: 14,
    fontWeight: "600",
    color: "#374151",
    marginTop: 8,
    marginBottom: 6,
  },
  metricRow: {
    flexDirection: "row",
    justifyContent: "space-between",
    paddingVertical: 3,
  },
  metricLabel: {
    fontSize: 13,
    color: "#6b7280",
    flexShrink: 0,
    marginRight: 8,
  },
  metricValue: {
    fontSize: 13,
    fontWeight: "600",
    color: "#1f2937",
    flexShrink: 1,
    textAlign: "right",
  },
  divider: {
    height: 1,
    backgroundColor: "#f3f4f6",
    marginVertical: 10,
  },
  verdictText: {
    fontSize: 12,
    color: "#059669",
    fontStyle: "italic",
    marginTop: 4,
  },
  noteText: {
    fontSize: 12,
    color: "#4b5563",
    marginTop: 2,
  },
});
