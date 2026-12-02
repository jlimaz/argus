// What the live radio reports (GET /api/pipeline/live), and plain words for it.

export type Signal = {
  frequency_hz: number;
  bandwidth_hz: number | null;
  snr_db: number;
  class: string;
  confidence: number;
  guess: string;
  rule_class: string;
  triage: string;
  site_title: string;
};

export type Seen = {
  name: string;
  passes: number;
  of: number;
  confidence: number;
  steady: boolean;
};

export type StopView = {
  name: string;
  frequency_hz: number;
  band: string;
  /** Width of the recorded slice, Hz (20 MHz on the HackRF). */
  span_hz: number;
  /** Power per column, dB above this stop's noise floor, low to high frequency. */
  spectrum_db: number[];
  peak_db: number;
  hidden: number;
  updated_at: string;
  signals: Signal[];
  seen: Seen[];
};

export type Severity = "critical" | "warning";

export type Alert = {
  id: string;
  kind: "site" | "jamming" | "unknown" | "example";
  severity: Severity;
  title: string;
  reason: string;
  check_next: string;
  stop: string;
  frequency_hz: number;
  first_seen: string;
  last_seen: string;
  active: boolean;
  cleared?: string;
};

export type PlannedStop = { name: string; frequency_hz: number };

/** What listens: the HackRF (GET /live/device) or the saved recordings. */
export type Device = {
  kind: "radio" | "replay";
  name: string;
  connected: boolean;
  error?: string | null;
  serial?: string;
  firmware?: string;
  link?: string;
  sample_rate_hz?: number;
  lna_db?: number;
  vga_db?: number;
  folder?: string;
  recordings?: number;
  stops?: number;
  span_hz?: number;
};

export type Snapshot = {
  listening: boolean;
  source: "radio" | "replay" | null;
  describe: string;
  passes: number;
  started_at: string | null;
  error: string | null;
  stops: StopView[];
  pending: string[];
  plan: PlannedStop[];
  /** The stop being recorded right now, while listening. */
  current: string | null;
  device: Device | null;
  alerts: Alert[];
};

export const EMPTY_SNAPSHOT: Snapshot = {
  listening: false,
  source: null,
  describe: "",
  passes: 0,
  started_at: null,
  error: null,
  stops: [],
  pending: [],
  plan: [],
  current: null,
  device: null,
  alerts: [],
};

const NAMES: Record<string, string> = {
  fm_broadcast: "FM radio",
  wifi: "Wi-Fi",
  bluetooth: "Bluetooth",
  cellular: "Cellular",
  keyfob_ook: "Key fob or sensor",
  carrier: "Steady tone",
  psk: "Digital signal",
  qam: "Digital signal",
  unknown: "Unknown",
};

/** One everyday line per class, for people who are not radio experts. */
export const DESCRIPTIONS: Record<string, string> = {
  fm_broadcast: "Radio stations playing music and talk.",
  wifi: "Wireless internet from routers, phones and laptops.",
  bluetooth: "Short-range links: headphones, watches, phones.",
  cellular: "Mobile phone towers.",
  keyfob_ook: "Car keys, doorbells and weather sensors.",
  carrier: "A steady tone with no data.",
  psk: "A digital data link.",
  qam: "A digital data link.",
};

/** Plain name for a classifier label ("wifi" -> "Wi-Fi"). */
export function signalName(label: string): string {
  return NAMES[label] ?? (label ? label : "Unknown");
}

/** "98.0 MHz", "433.92 MHz", "2.437 GHz". */
export function formatFrequency(hertz: number): string {
  if (hertz >= 1e9) return `${(hertz / 1e9).toFixed(3)} GHz`;
  const mhz = hertz / 1e6;
  return `${Number.isInteger(Math.round(mhz * 100) / 100) ? mhz.toFixed(1) : mhz.toFixed(2)} MHz`;
}

/** Local clock time of an ISO timestamp, "14:02:31". */
export function formatTime(iso: string | undefined | null): string {
  if (!iso) return "";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return "";
  return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false });
}

/** The label to show for a stop: its most-heard class over recent passes, or null if nothing was named. */
export function headline(stop: StopView): Seen | null {
  return stop.seen[0] ?? null;
}

const SEVERITY_RANK: Record<Severity, number> = { critical: 0, warning: 1 };

/** Active alerts first, then critical before warning, then newest first. */
export function sortAlerts(alerts: Alert[]): Alert[] {
  return [...alerts].sort((a, b) => {
    if (a.active !== b.active) return a.active ? -1 : 1;
    if (a.severity !== b.severity) return SEVERITY_RANK[a.severity] - SEVERITY_RANK[b.severity];
    return b.first_seen.localeCompare(a.first_seen);
  });
}

/** "00:01:12". */
export function formatDuration(ms: number): string {
  const s = Math.max(0, Math.floor(ms / 1000));
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${pad(Math.floor(s / 3600))}:${pad(Math.floor((s % 3600) / 60))}:${pad(s % 60)}`;
}

/** "now", "24 s ago", "3 min ago". */
export function formatAgo(ms: number): string {
  const s = Math.max(0, Math.round(ms / 1000));
  if (s < 5) return "now";
  if (s < 60) return `${s} s ago`;
  return `${Math.floor(s / 60)} min ago`;
}
