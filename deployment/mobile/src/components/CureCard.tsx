import React from "react";
import { Linking, StyleSheet, Text, TouchableOpacity, View } from "react-native";
import type { CureReport } from "../types";

export function CureCard({ cure }: { cure: CureReport }) {
  return (
    <View style={styles.card}>
      <View style={styles.headerRow}>
        <Text style={styles.cardTitle}>💊 Cure, Treatment & Recovery Plan</Text>
        <View style={styles.urgencyBadge}>
          <Text style={styles.urgencyText}>{cure.action_urgency}</Text>
        </View>
      </View>

      {/* Safety & PPE Alert */}
      <View style={styles.safetyBox}>
        <Text style={styles.safetyTitle}>⚠️ Safety & PPE Advisory (Pillar 5)</Text>
        <Text style={styles.safetyText}>{cure.safety_and_ppe.ppe_advisory}</Text>
        <Text style={styles.envText}>🌱 {cure.safety_and_ppe.environmental_precaution}</Text>
      </View>

      {/* Organic & Biological Remedies */}
      <Text style={styles.sectionHeader}>🌿 Organic & Biological Remedies</Text>
      {cure.organic_remedies.map((step, idx) => (
        <View key={idx} style={styles.bulletRow}>
          <Text style={styles.bulletDot}>•</Text>
          <Text style={styles.bulletText}>{step}</Text>
        </View>
      ))}

      <View style={styles.divider} />

      {/* Chemical Interventions */}
      <Text style={styles.sectionHeader}>🔬 Targeted Chemical Interventions</Text>
      {cure.chemical_treatments.map((step, idx) => (
        <View key={idx} style={styles.bulletRow}>
          <Text style={styles.bulletDot}>•</Text>
          <Text style={styles.bulletText}>{step}</Text>
        </View>
      ))}

      <View style={styles.divider} />

      {/* Prevention Roadmap */}
      <Text style={styles.sectionHeader}>🛡️ Long-Term Prevention Roadmap</Text>
      {cure.prevention_roadmap.map((step, idx) => (
        <View key={idx} style={styles.bulletRow}>
          <Text style={styles.bulletDot}>•</Text>
          <Text style={styles.bulletText}>{step}</Text>
        </View>
      ))}

      <View style={styles.divider} />

      {/* Literature & Extension Sources */}
      <Text style={styles.sectionHeader}>📚 Verified Research & Extension Sources</Text>
      {cure.verified_literature_sources.map((s, idx) => (
        <TouchableOpacity
          key={idx}
          disabled={!s.url}
          onPress={() => s.url && Linking.openURL(s.url)}
          style={styles.sourceRow}
        >
          <Text style={[styles.sourceText, s.url ? styles.sourceLink : null]}>
            • {s.source} {s.url ? "↗" : "✓"}
          </Text>
        </TouchableOpacity>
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
    flex: 1,
  },
  urgencyBadge: {
    backgroundColor: "#fef2f2",
    paddingHorizontal: 8,
    paddingVertical: 4,
    borderRadius: 6,
    borderWidth: 1,
    borderColor: "#fecaca",
  },
  urgencyText: {
    color: "#b91c1c",
    fontSize: 11,
    fontWeight: "700",
  },
  safetyBox: {
    backgroundColor: "#fffbeb",
    borderWidth: 1,
    borderColor: "#fde68a",
    padding: 12,
    borderRadius: 10,
    marginBottom: 14,
  },
  safetyTitle: {
    fontSize: 13,
    fontWeight: "700",
    color: "#92400e",
    marginBottom: 4,
  },
  safetyText: {
    fontSize: 12,
    color: "#78350f",
    lineHeight: 18,
  },
  envText: {
    fontSize: 11,
    color: "#065f46",
    marginTop: 6,
    fontStyle: "italic",
  },
  sectionHeader: {
    fontSize: 14,
    fontWeight: "700",
    color: "#1f2937",
    marginTop: 6,
    marginBottom: 8,
  },
  bulletRow: {
    flexDirection: "row",
    alignItems: "flex-start",
    marginBottom: 6,
  },
  bulletDot: {
    fontSize: 14,
    color: "#059669",
    marginRight: 8,
    lineHeight: 18,
  },
  bulletText: {
    fontSize: 13,
    color: "#374151",
    lineHeight: 18,
    flex: 1,
  },
  divider: {
    height: 1,
    backgroundColor: "#f3f4f6",
    marginVertical: 12,
  },
  sourceRow: {
    paddingVertical: 4,
  },
  sourceText: {
    fontSize: 12,
    color: "#4b5563",
  },
  sourceLink: {
    color: "#2563eb",
    textDecorationLine: "underline",
  },
});
