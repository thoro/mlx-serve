import { t } from "./i18n/i18n";

export const fmt = (n: number | null | undefined) => (n == null || !Number.isFinite(n) ? "—" : n.toLocaleString(undefined, { maximumFractionDigits: 2 }));

export const bytes = (n: number | null | undefined) =>
  n == null ? "—" : n >= 1073741824 ? t("%@ GiB", [fmt(n / 1073741824)]) : t("%@ MiB", [fmt(n / 1048576)]);

/** A time in ms to read at a glance: 0.3 s, 14 s, 2m 05s, 1h 02m. */
export const duration = (ms: number | null | undefined) => {
  if (ms == null) return "—";
  const s = ms / 1000, two = (n: number) => String(n).padStart(2, "0");
  if (s < 0.05) return "0 s";
  if (s < 9.95) return s.toLocaleString(undefined, { minimumFractionDigits: 1, maximumFractionDigits: 1 }) + " s";
  const whole = Math.round(s), m = Math.floor(whole / 60);
  return whole < 60 ? `${whole} s` : m < 60 ? `${m}m ${two(whole % 60)}s` : `${Math.floor(m / 60)}h ${two(m % 60)}m`;
};

/** How alarming a percentage is: the meters color themselves by it. */
export const level = (n: number | null | undefined) => (n != null && n >= 90 ? "critical" : n != null && n >= 70 ? "warning" : "normal");
