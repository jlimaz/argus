"use client";

import { create } from "zustand";

import { EXAMPLE_ALERT_ID, exampleAlert } from "@/lib/example-alert";
import { type Alert, type Device, EMPTY_SNAPSHOT, type Snapshot } from "@/lib/signals";

export const LISTENING_POLL_MS = 750;
export const IDLE_POLL_MS = 3000;
/** Rows of waterfall history kept per stop (one row per pass, about 3.5 s). */
export const HISTORY_ROWS = 80;

type Source = "radio" | "replay";

type LiveState = {
  snapshot: Snapshot;
  source: Source;
  /** What would listen, before Listen is pressed (GET /live/device). While listening, `snapshot.device`. */
  device: Device | null;
  /** A request that failed (service down, radio refused to start). */
  requestError: string | null;
  starting: boolean;
  /** The made-up alert for the demo, shown only in this browser. */
  example: Alert | null;
  /** Alert ids the operator acknowledged: they stay listed but leave the banner. */
  acknowledged: string[];
  /** Max hold per stop since listening started (or the hold was reset). */
  hold: Record<string, number[]>;
  /** Recent spectra per stop, newest first: the waterfall rows. */
  history: Record<string, number[][]>;
  /** When each stop was last added to `history`. */
  seenAt: Record<string, string>;
  /** Whether this page has loaded the session's earlier rows (GET /live/history). */
  historyLoaded: boolean;
  /** The stop the spectrum is zoomed into, or null for all stops. */
  zoom: string | null;
  setSource: (source: Source) => void;
  refresh: () => Promise<void>;
  refreshDevice: () => Promise<void>;
  start: () => Promise<void>;
  stop: () => Promise<void>;
  toggleExample: () => void;
  acknowledge: (id: string) => void;
  resetHold: () => void;
  setZoom: (stop: string | null) => void;
};

async function call<T>(path: string, method = "GET", body?: unknown): Promise<T> {
  let res: Response;
  try {
    const init: RequestInit = { method, cache: "no-store" };
    if (body !== undefined) {
      init.headers = { "Content-Type": "application/json" };
      init.body = JSON.stringify(body);
    }
    res = await fetch(`/api/pipeline/${path}`, init);
  } catch {
    throw new Error("The Argus service is not running.");
  }
  const payload = await res.json().catch(() => null);
  if (!res.ok) throw new Error(payload?.error || `The Argus service answered ${res.status}.`);
  return payload as T;
}

export const useLive = create<LiveState>((set, get) => {
  /** Fold a new snapshot into the hold and the waterfall history. */
  const absorb = (snapshot: Snapshot) => {
    const { hold, history, seenAt } = get();
    let nextHold = hold;
    let nextHistory = history;
    let nextSeen = seenAt;
    for (const stop of snapshot.stops) {
      if (seenAt[stop.name] === stop.updated_at || !stop.spectrum_db.length) continue;
      const levels = stop.spectrum_db;
      const old = hold[stop.name];
      nextHold = {
        ...nextHold,
        [stop.name]: old && old.length === levels.length ? levels.map((v, i) => Math.max(v, old[i])) : levels,
      };
      nextHistory = { ...nextHistory, [stop.name]: [levels, ...(history[stop.name] ?? [])].slice(0, HISTORY_ROWS) };
      nextSeen = { ...nextSeen, [stop.name]: stop.updated_at };
    }
    set({ snapshot, hold: nextHold, history: nextHistory, seenAt: nextSeen });
  };

  return {
    snapshot: EMPTY_SNAPSHOT,
    source: "radio",
    device: null,
    requestError: null,
    starting: false,
    example: null,
    acknowledged: [],
    hold: {},
    history: {},
    seenAt: {},
    historyLoaded: false,
    zoom: null,
    setSource: (source) => {
      set({ source, device: null });
      void get().refreshDevice();
    },
    refresh: async () => {
      try {
        const snapshot = await call<Snapshot>("live");
        if (snapshot.listening && !get().historyLoaded) {
          // A page opened mid-session starts its waterfall from the rows the server kept.
          const history = await call<Record<string, number[][]>>("live/history");
          const hold: Record<string, number[]> = {};
          for (const [name, rows] of Object.entries(history)) {
            hold[name] = rows.reduce((max, row) => row.map((v, i) => Math.max(v, max[i] ?? v)), [] as number[]);
          }
          set({
            history,
            hold,
            seenAt: Object.fromEntries(snapshot.stops.map((stop) => [stop.name, stop.updated_at])),
            historyLoaded: true,
          });
        }
        absorb(snapshot);
        set({ requestError: null, source: snapshot.listening && snapshot.source ? snapshot.source : get().source });
      } catch (error) {
        set({ requestError: (error as Error).message });
      }
    },
    refreshDevice: async () => {
      try {
        set({ device: await call<Device>(`live/device?source=${get().source}`) });
      } catch {
        set({ device: null });
      }
    },
    start: async () => {
      set({ starting: true, requestError: null, hold: {}, history: {}, seenAt: {}, acknowledged: [], historyLoaded: true });
      try {
        absorb(await call<Snapshot>("live/start", "POST", { source: get().source }));
      } catch (error) {
        set({ requestError: (error as Error).message });
      } finally {
        set({ starting: false });
      }
    },
    stop: async () => {
      try {
        absorb(await call<Snapshot>("live/stop", "POST"));
      } catch (error) {
        set({ requestError: (error as Error).message });
      }
    },
    toggleExample: () => set({ example: get().example ? null : exampleAlert() }),
    acknowledge: (id) => set({ acknowledged: [...new Set([...get().acknowledged, id])] }),
    resetHold: () => set({ hold: {} }),
    setZoom: (zoom) => set({ zoom }),
  };
});

/** Server alerts plus the example one, if shown. The example never leaves the browser. */
export function useAlerts(): Alert[] {
  const alerts = useLive((s) => s.snapshot.alerts);
  const example = useLive((s) => s.example);
  return example ? [example, ...alerts.filter((alert) => alert.id !== EXAMPLE_ALERT_ID)] : alerts;
}

/** The device to show: the one listening, else the one that would. */
export function useDevice(): Device | null {
  const listening = useLive((s) => s.snapshot.listening ? s.snapshot.device : null);
  const idle = useLive((s) => s.device);
  return listening ?? idle;
}
