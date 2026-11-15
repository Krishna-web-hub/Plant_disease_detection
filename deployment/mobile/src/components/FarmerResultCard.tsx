import React from "react";
import { StyleSheet, Text, View } from "react-native";
import type { FullPlantReport, Severity } from "../types";

const CROP_EMOJI: Record<string, string> = {
  Apple: "🍎", Blueberry: "🫐", Cherry: "🍒", Corn: "🌽", Grape: "🍇", Orange: "🍊",
  Peach: "🍑", Pepper: "🫑", Potato: "🥔", Raspberry: "🍓", Soybean: "🫘", Squash: "🎃",
  Strawberry: "🍓", Tomato: "🍅",
};

const SEVERITY: Record<Severity, { label: string; color: string; bg: string }> = {
  none: { label: "HEALTHY", color: "#065f46", bg: "#d1fae5" },
  moderate: { label: "MODERATE", color: "#92400e", bg: "#fef3c7" },
  moderate_to_high: { label: "SERIOUS", color: "#9a3412", bg: "#ffedd5" },
  high: { label: "SEVERE", color: "#991b1b", bg: "#fee2e2" },
};

const UNRECOGNISED = "Unrecognised plant";

function ConfidenceDots({ percent }: { percent: number }) {
  const filled = Math.max(0, Math.min(5, Math.round(percent / 20)));
  return (
    <Text style={styles.dots}>
      {"●".repeat(filled)}
      <Text style={styles.dotsEmpty}>{"○".repeat(5 - filled)}</Text>
    </Text>
  );
}

function Steps({ title, items, icon }: { title: string; items: string[]; icon: string }) {
  if (!items.length) return null;
  return (
    <View style={styles.stepGroup}>
      <Text style={styles.stepTitle}>{icon} {title}</Text>
      {items.map((s, i) => (
        <Text key={i} style={styles.stepItem}>
          {i + 1}. {s}
        </Text>
      ))}
    </View>
  );
}

export function FarmerResultCard({ report }: { report: FullPlantReport }) {
  const { diagnosis, cure, screening } = report;
  const crop = diagnosis.crop_taxonomy.crop_name;
  const disease = diagnosis.disease_identification.primary_disease;
  const severity = diagnosis.disease_identification.severity_level;
  const confidence = diagnosis.calibration.raw_model_confidence;
  const unrecognised = crop === UNRECOGNISED || !screening.domain_screening.is_in_domain;

  if (unrecognised) {
    return (
      <View style={[styles.card, styles.cardWarn]}>
        <Text style={styles.cropLine}>🔍 Couldn't identify this leaf</Text>
        <Text style={styles.warnBody}>
          The photo doesn't look like a leaf from a supported crop, so no diagnosis is given.
        </Text>
        <Text style={styles.stepTitle}>📷 For a better photo</Text>
        <Text style={styles.stepItem}>1. Photograph one leaf, filling most of the frame</Text>
        <Text style={styles.stepItem}>2. Use daylight; avoid shadows and blur</Text>
        <Text style={styles.stepItem}>3. Put the leaf on a plain background if you can</Text>
      </View>
    );
  }

  const healthy = severity === "none";
  const sev = SEVERITY[severity] ?? SEVERITY.moderate;
  const chemical = cure.chemical_treatments.filter((s) => !/^no chemical/i.test(s));

  return (
    <View style={styles.card}>
      <Text style={styles.cropLine}>
        {CROP_EMOJI[crop] ?? "🌿"} {crop}
      </Text>
      <Text style={styles.diseaseLine}>{healthy ? "No disease detected" : disease}</Text>
      <View style={styles.metaRow}>
        <ConfidenceDots percent={confidence} />
        <Text style={styles.metaText}> {Math.round(confidence)}% sure</Text>
        <View style={[styles.badge, { backgroundColor: sev.bg }]}>
          <Text style={[styles.badgeText, { color: sev.color }]}>{sev.label}</Text>
        </View>
      </View>

      <View style={styles.divider} />

      {healthy ? (
        <Steps title="Keep it healthy" icon="✅" items={cure.prevention_roadmap.slice(0, 3)} />
      ) : (
        <>
          <Text style={styles.sectionTitle}>What to do</Text>
          <Steps title="Do now" icon="🌱" items={cure.organic_remedies} />
          <Steps title="Spray (if needed)" icon="🧴" items={chemical} />
          <Steps title="Prevent it next time" icon="🛡️" items={cure.prevention_roadmap.slice(0, 3)} />
          {chemical.length > 0 && (
            <Text style={styles.safety}>⚠️ {cure.safety_and_ppe.ppe_advisory}</Text>
          )}
        </>
      )}
    </View>
  );
}

const styles = StyleSheet.create({
  card: {
    backgroundColor: "#ffffff",
    borderRadius: 16,
    padding: 18,
    marginTop: 12,
    borderWidth: 1,
    borderColor: "#e5e7eb",
  },
  cardWarn: { backgroundColor: "#fffbeb", borderColor: "#fcd34d" },
  cropLine: { fontSize: 22, fontWeight: "800", color: "#111827" },
  diseaseLine: { fontSize: 19, fontWeight: "600", color: "#047857", marginTop: 4 },
  metaRow: { flexDirection: "row", alignItems: "center", marginTop: 10, flexWrap: "wrap" },
  dots: { fontSize: 16, color: "#059669", letterSpacing: 1 },
  dotsEmpty: { color: "#d1d5db" },
  metaText: { fontSize: 15, color: "#374151", marginRight: 10 },
  badge: { paddingHorizontal: 10, paddingVertical: 4, borderRadius: 999 },
  badgeText: { fontSize: 12, fontWeight: "800", letterSpacing: 0.5 },
  divider: { height: 1, backgroundColor: "#e5e7eb", marginVertical: 14 },
  sectionTitle: { fontSize: 18, fontWeight: "800", color: "#111827", marginBottom: 6 },
  stepGroup: { marginTop: 8 },
  stepTitle: { fontSize: 15, fontWeight: "700", color: "#1f2937", marginBottom: 4, marginTop: 6 },
  stepItem: { fontSize: 15, color: "#374151", lineHeight: 22, marginLeft: 4 },
  safety: {
    marginTop: 12,
    fontSize: 14,
    color: "#92400e",
    backgroundColor: "#fef3c7",
    padding: 10,
    borderRadius: 10,
    lineHeight: 20,
  },
  warnBody: { fontSize: 15, color: "#374151", lineHeight: 22, marginTop: 6, marginBottom: 8 },
});
