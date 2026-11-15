import React, { useEffect, useState } from "react";
import {
  Alert,
  FlatList,
  Image,
  StyleSheet,
  Text,
  TouchableOpacity,
  View,
} from "react-native";
import { HistoryItem, historyStore } from "../storage/historyStore";
import type { Severity } from "../types";

const SEVERITY_COLORS: Record<Severity, { bg: string; text: string }> = {
  none: { bg: "#dcfce7", text: "#166534" },
  moderate: { bg: "#fef3c7", text: "#92400e" },
  moderate_to_high: { bg: "#ffedd5", text: "#9a3412" },
  high: { bg: "#fee2e2", text: "#991b1b" },
};

interface HistoryScreenProps {
  onSelectEntry: (item: HistoryItem) => void;
  onGoToScan: () => void;
}

export function HistoryScreen({ onSelectEntry, onGoToScan }: HistoryScreenProps) {
  const [items, setItems] = useState<HistoryItem[]>([]);

  useEffect(() => {
    const unsubscribe = historyStore.subscribe(setItems);
    return () => unsubscribe();
  }, []);

  function handleClear() {
    Alert.alert(
      "Clear History",
      "Are you sure you want to delete all diagnostic history records?",
      [
        { text: "Cancel", style: "cancel" },
        { text: "Clear All", style: "destructive", onPress: () => historyStore.clear() },
      ]
    );
  }

  function renderItem({ item }: { item: HistoryItem }) {
    const sev = SEVERITY_COLORS[item.severity] || SEVERITY_COLORS.moderate;

    return (
      <TouchableOpacity
        style={styles.card}
        activeOpacity={0.8}
        onPress={() => onSelectEntry(item)}
      >
        <Image source={{ uri: item.imageUri }} style={styles.thumbnail} />

        <View style={styles.cardContent}>
          <View style={styles.headerRow}>
            <Text style={styles.cropName}>{item.cropName}</Text>
            <View style={[styles.badge, { backgroundColor: sev.bg }]}>
              <Text style={[styles.badgeText, { color: sev.text }]}>{item.severity}</Text>
            </View>
          </View>

          <Text style={styles.diseaseName}>{item.diseaseName}</Text>
          <Text style={styles.timestamp}>🕒 {item.timestamp}</Text>

          <View style={styles.cardFooter}>
            <Text style={styles.viewLink}>View Full Report →</Text>
            <TouchableOpacity
              onPress={() => historyStore.delete(item.id)}
              hitSlop={{ top: 8, bottom: 8, left: 8, right: 8 }}
            >
              <Text style={styles.deleteText}>Delete</Text>
            </TouchableOpacity>
          </View>
        </View>
      </TouchableOpacity>
    );
  }

  return (
    <View style={styles.container}>
      <View style={styles.header}>
        <View>
          <Text style={styles.title}>📋 Plant Records</Text>
          <Text style={styles.subTitle}>{items.length} Diagnostic Records</Text>
        </View>

        {items.length > 0 && (
          <TouchableOpacity onPress={handleClear} style={styles.clearBtn}>
            <Text style={styles.clearBtnText}>Clear All</Text>
          </TouchableOpacity>
        )}
      </View>

      {items.length === 0 ? (
        <View style={styles.emptyState}>
          <Text style={styles.emptyIcon}>🌿</Text>
          <Text style={styles.emptyTitle}>No Scans Recorded Yet</Text>
          <Text style={styles.emptyText}>
            Take a photo or upload a leaf image to generate a detailed screening, diagnosis, and cure report.
          </Text>
          <TouchableOpacity style={styles.scanNowBtn} onPress={onGoToScan}>
            <Text style={styles.scanNowText}>📸 Scan Plant Now</Text>
          </TouchableOpacity>
        </View>
      ) : (
        <FlatList
          data={items}
          keyExtractor={(item) => item.id}
          renderItem={renderItem}
          contentContainerStyle={styles.list}
        />
      )}
    </View>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: "#f8fafc",
  },
  header: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
    paddingHorizontal: 16,
    paddingVertical: 14,
    backgroundColor: "#ffffff",
    borderBottomWidth: 1,
    borderBottomColor: "#e2e8f0",
  },
  title: {
    fontSize: 20,
    fontWeight: "800",
    color: "#0f172a",
  },
  subTitle: {
    fontSize: 12,
    color: "#64748b",
    marginTop: 2,
  },
  clearBtn: {
    paddingVertical: 6,
    paddingHorizontal: 10,
    backgroundColor: "#fee2e2",
    borderRadius: 8,
  },
  clearBtnText: {
    fontSize: 12,
    color: "#b91c1c",
    fontWeight: "600",
  },
  list: {
    padding: 16,
    paddingBottom: 32,
  },
  card: {
    flexDirection: "row",
    backgroundColor: "#ffffff",
    borderRadius: 14,
    padding: 12,
    marginBottom: 12,
    borderWidth: 1,
    borderColor: "#e2e8f0",
    shadowColor: "#000",
    shadowOpacity: 0.04,
    shadowRadius: 6,
    elevation: 2,
  },
  thumbnail: {
    width: 80,
    height: 80,
    borderRadius: 10,
    backgroundColor: "#e2e8f0",
  },
  cardContent: {
    flex: 1,
    marginLeft: 12,
    justifyContent: "space-between",
  },
  headerRow: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
  },
  cropName: {
    fontSize: 15,
    fontWeight: "700",
    color: "#0f172a",
  },
  badge: {
    paddingHorizontal: 8,
    paddingVertical: 2,
    borderRadius: 6,
  },
  badgeText: {
    fontSize: 11,
    fontWeight: "700",
    textTransform: "capitalize",
  },
  diseaseName: {
    fontSize: 13,
    color: "#334155",
    marginTop: 2,
  },
  timestamp: {
    fontSize: 11,
    color: "#94a3b8",
    marginTop: 4,
  },
  cardFooter: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
    marginTop: 6,
    paddingTop: 6,
    borderTopWidth: 1,
    borderTopColor: "#f1f5f9",
  },
  viewLink: {
    fontSize: 12,
    fontWeight: "700",
    color: "#059669",
  },
  deleteText: {
    fontSize: 11,
    color: "#94a3b8",
  },
  emptyState: {
    flex: 1,
    alignItems: "center",
    justifyContent: "center",
    padding: 32,
  },
  emptyIcon: {
    fontSize: 56,
    marginBottom: 12,
  },
  emptyTitle: {
    fontSize: 18,
    fontWeight: "700",
    color: "#0f172a",
    marginBottom: 6,
  },
  emptyText: {
    fontSize: 13,
    color: "#64748b",
    textAlign: "center",
    lineHeight: 19,
    marginBottom: 20,
  },
  scanNowBtn: {
    backgroundColor: "#059669",
    paddingHorizontal: 20,
    paddingVertical: 12,
    borderRadius: 12,
  },
  scanNowText: {
    color: "#ffffff",
    fontWeight: "700",
    fontSize: 14,
  },
});
