import React, { useState } from "react";
import {
  SafeAreaView,
  StatusBar,
  StyleSheet,
  Text,
  TouchableOpacity,
  View,
} from "react-native";
import { ScanScreen } from "./src/screens/ScanScreen";
import { HistoryScreen } from "./src/screens/HistoryScreen";
import { SettingsScreen } from "./src/screens/SettingsScreen";
import type { HistoryItem } from "./src/storage/historyStore";
import type { FullPlantReport } from "./src/types";

type ScreenTab = "scan" | "history" | "settings";

export default function App() {
  const [currentTab, setCurrentTab] = useState<ScreenTab>("scan");
  const [selectedEntry, setSelectedEntry] = useState<{
    imageUri: string;
    report: FullPlantReport;
  } | null>(null);

  function handleSelectHistoryItem(item: HistoryItem) {
    setSelectedEntry({
      imageUri: item.imageUri,
      report: item.report,
    });
    setCurrentTab("scan");
  }

  return (
    <SafeAreaView style={styles.safeArea}>
      <StatusBar barStyle="dark-content" backgroundColor="#ffffff" />

      {/* Screen Content */}
      <View style={styles.screenContainer}>
        {currentTab === "scan" && (
          <ScanScreen
            initialEntry={selectedEntry}
            onClearInitial={() => setSelectedEntry(null)}
          />
        )}
        {currentTab === "history" && (
          <HistoryScreen
            onSelectEntry={handleSelectHistoryItem}
            onGoToScan={() => setCurrentTab("scan")}
          />
        )}
        {currentTab === "settings" && <SettingsScreen />}
      </View>

      {/* Bottom Navigation Bar */}
      <View style={styles.bottomNav}>
        <TouchableOpacity
          style={[styles.navTab, currentTab === "scan" && styles.navTabActive]}
          onPress={() => setCurrentTab("scan")}
        >
          <Text style={styles.navIcon}>🌿</Text>
          <Text style={[styles.navText, currentTab === "scan" && styles.navTextActive]}>
            Diagnose
          </Text>
        </TouchableOpacity>

        <TouchableOpacity
          style={[styles.navTab, currentTab === "history" && styles.navTabActive]}
          onPress={() => setCurrentTab("history")}
        >
          <Text style={styles.navIcon}>📋</Text>
          <Text style={[styles.navText, currentTab === "history" && styles.navTextActive]}>
            Records
          </Text>
        </TouchableOpacity>

        <TouchableOpacity
          style={[styles.navTab, currentTab === "settings" && styles.navTabActive]}
          onPress={() => setCurrentTab("settings")}
        >
          <Text style={styles.navIcon}>⚙️</Text>
          <Text style={[styles.navText, currentTab === "settings" && styles.navTextActive]}>
            Settings
          </Text>
        </TouchableOpacity>
      </View>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  safeArea: {
    flex: 1,
    backgroundColor: "#ffffff",
  },
  screenContainer: {
    flex: 1,
  },
  bottomNav: {
    flexDirection: "row",
    height: 64,
    backgroundColor: "#ffffff",
    borderTopWidth: 1,
    borderTopColor: "#e2e8f0",
    paddingBottom: 6,
    paddingTop: 6,
  },
  navTab: {
    flex: 1,
    alignItems: "center",
    justifyContent: "center",
  },
  navTabActive: {
    borderTopWidth: 2,
    borderTopColor: "#059669",
  },
  navIcon: {
    fontSize: 20,
    marginBottom: 2,
  },
  navText: {
    fontSize: 11,
    fontWeight: "600",
    color: "#94a3b8",
  },
  navTextActive: {
    color: "#059669",
    fontWeight: "700",
  },
});
