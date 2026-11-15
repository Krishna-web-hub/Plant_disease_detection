import type { FullPlantReport, Severity } from "../types";

export interface HistoryItem {
  id: string;
  timestamp: string;
  imageUri: string;
  cropName: string;
  diseaseName: string;
  severity: Severity;
  report: FullPlantReport;
}

let historyItems: HistoryItem[] = [];
const listeners: Set<(items: HistoryItem[]) => void> = new Set();

function notify() {
  const current = [...historyItems];
  listeners.forEach((listener) => listener(current));
}

export const historyStore = {
  getAll(): HistoryItem[] {
    return [...historyItems];
  },

  add(entry: { imageUri: string; report: FullPlantReport }): HistoryItem {
    const item: HistoryItem = {
      id: "scan_" + Date.now() + "_" + Math.random().toString(36).substring(2, 7),
      timestamp: new Date().toLocaleString(),
      imageUri: entry.imageUri,
      cropName: entry.report.diagnosis.crop_taxonomy.crop_name,
      diseaseName: entry.report.diagnosis.disease_identification.primary_disease,
      severity: entry.report.diagnosis.disease_identification.severity_level,
      report: entry.report,
    };
    historyItems = [item, ...historyItems];
    notify();
    return item;
  },

  delete(id: string) {
    historyItems = historyItems.filter((i) => i.id !== id);
    notify();
  },

  clear() {
    historyItems = [];
    notify();
  },

  subscribe(callback: (items: HistoryItem[]) => void): () => void {
    listeners.add(callback);
    callback([...historyItems]);
    return () => {
      listeners.delete(callback);
    };
  },
};
