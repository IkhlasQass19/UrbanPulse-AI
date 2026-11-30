import { useEffect, useRef, useState } from "react";

export type Reading = Record<string, number> & {
  cycle: number;
  timestamp?: string;
  imputed_sensors?: string;
};
export function isImputed(row: Reading | undefined, sensor: string) {
  return Boolean(
    row?.imputed_sensors?.split(",").some((name) => name.trim() === sensor),
  );
}
export interface Equipment {
  id: string;
  name: string;
  cycle: number;
  health: number | null;
  risk_level: string | null;
  failure_probability: number | null;
  rul: number | null;
  anomaly: boolean | null;
  collective_score: number | null;
}
export interface Dataset {
  id: string;
  name: string;
  kind: string;
  rows: number;
  units: number;
  sensors: string[];
  trained: boolean;
  version: string | null;
  quality: Record<string, unknown>;
  preview: Record<string, unknown>[];
  description: string;
}
export interface Notice {
  id: string;
  unit_id: string;
  cycle: number;
  severity: string;
  kind: string;
  message: string;
  acknowledged: boolean;
}
export interface Fleet {
  equipment: Equipment[];
  version: string | null;
  failure_window: number;
  decision_threshold?: number;
}
export interface ForecastPoint {
  sensor: string;
  horizon: number;
  cycle: number;
  value: number;
  lower?: number;
  upper?: number;
}
export interface ForecastHistory {
  cycle: number;
  actual: number;
  predicted: number;
  lower?: number;
  upper?: number;
}
export interface TimelinePoint {
  cycle: number;
  collective_score: number;
  individual_score: number;
  collective_alert: boolean;
  individual_alert: boolean;
  severity: string;
  kind: string;
}
export interface Pair {
  sensor_a: string;
  sensor_b: string;
  baseline_correlation: number;
  recent_correlation: number;
  contribution: number;
}
export interface Anomalies {
  timeline: TimelinePoint[];
  scores: Record<string, number>;
  thresholds: Record<string, number>;
  pairs: Pair[];
  heatmap: { sensors: string[]; baseline: number[][]; current: number[][] };
  drift: Record<string, unknown>;
  comparison?: Record<string, unknown>;
}
export interface Explain {
  model: string;
  scale: string;
  base_value: number;
  output_value: number;
  calibrated_probability: number;
  local: { feature: string; value: number; contribution: number }[];
  global: { feature: string; importance: number }[];
  summary: { feature: string; value: number; contribution: number }[];
  interactions: { first: string; second: string; strength: number }[];
  insight: string;
}
export interface Model {
  model: string;
  metrics: Record<string, unknown>;
  validation_metrics: Record<string, unknown>;
  train_seconds: number;
}
export interface Performance {
  version: string;
  failure_window: number;
  tasks: Record<string, Model[]>;
  selected: Record<string, unknown>;
  split: Record<string, unknown>;
}
export interface Job {
  id: string;
  status: string;
  dataset_id: string;
  error?: string;
}
export const path = (endpoint: string, ds: string) =>
  `${endpoint}${endpoint.includes("?") ? "&" : "?"}dataset_id=${encodeURIComponent(ds)}`;
export async function request<T>(
  url: string,
  init: RequestInit = {},
): Promise<T> {
  const res = await fetch("/api" + url, init);
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      const err = body.detail ?? body.error;
      detail = typeof err === "string" ? err : (err?.message ?? detail);
    } catch {
      /* Preserve HTTP status if a gateway returns text. */
    }
    throw new Error(detail);
  }
  return res.json();
}
export function useResource<T>(
  url: string | null,
  revision: number,
  body?: Record<string, unknown>,
) {
  const [state, set] = useState<{ key: string; data?: T; error?: string }>({
    key: "",
  });
  const json = body ? JSON.stringify(body) : "";
  const key = JSON.stringify([url, json, revision]);
  useEffect(() => {
    if (!url) return;
    const abort = new AbortController();
    request<T>(url, {
      signal: abort.signal,
      ...(json
        ? {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: json,
          }
        : {}),
    })
      .then((data) => {
        if (!abort.signal.aborted) set({ key, data });
      })
      .catch((e) => {
        if (!abort.signal.aborted) set({ key, error: e.message });
      });
    return () => abort.abort();
  }, [url, revision, json, key]);
  return state.key === key ? state : { key, data: undefined, error: undefined };
}
export const number = (value: unknown, digits = 0): string =>
  typeof value === "number" && Number.isFinite(value)
    ? value.toLocaleString("en-US", { maximumFractionDigits: digits })
    : "—";
export const percent = (v: unknown) =>
  typeof v === "number" ? number(v * 100, 1) + "%" : "—";
export const mean = (arr: (number | null | undefined)[]) => {
  const good = arr.filter(
    (x): x is number => typeof x === "number" && Number.isFinite(x),
  );
  return good.length ? good.reduce((a, b) => a + b, 0) / good.length : null;
};
export const human = (s: string) =>
  s.replaceAll("_", " ").replace(/\b\w/g, (c) => c.toUpperCase());
export const useLatest = <T>(value: T) => {
  const ref = useRef(value);
  ref.current = value;
  return ref;
};
