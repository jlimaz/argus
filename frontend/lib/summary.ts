// The page in one glance, in plain words: how things are, and what is around.
// Pure, so it is tested (lib/signals.test.ts).

import { type Alert, DESCRIPTIONS, signalName, type Snapshot } from "./signals";

export type Tone = "idle" | "clear" | "warning" | "critical";

export type Kind = {
  /** Display name ("Wi-Fi"); classes with the same name (psk, qam) are merged. */
  name: string;
  description: string;
  /** "on 3 of 12 frequencies", or the one stop's name. */
  where: string;
  sureness: "sure" | "fairly sure" | "unsure";
  /** Stops it was heard steadily on. */
  stops: number;
};

export type Summary = {
  tone: Tone;
  title: string;
  sentence: string;
  kinds: Kind[];
  /** Stops where only signals the model could not name were heard. */
  unsure: number;
};

const TITLES: Record<Tone, string> = {
  idle: "Not listening",
  clear: "All clear",
  warning: "Worth a look",
  critical: "Needs a look",
};

function sureness(confidence: number): Kind["sureness"] {
  if (confidence >= 0.8) return "sure";
  if (confidence >= 0.6) return "fairly sure";
  return "unsure";
}

/** "Wi-Fi", "Wi-Fi and Bluetooth", "Wi-Fi, Bluetooth and FM radio". */
export function listWords(words: string[]): string {
  if (words.length <= 1) return words[0] ?? "";
  return `${words.slice(0, -1).join(", ")} and ${words.at(-1)}`;
}

export function summarize(snapshot: Snapshot, alerts: Alert[]): Summary {
  const active = alerts.filter((alert) => alert.active);
  const critical = active.filter((alert) => alert.severity === "critical");
  const total = snapshot.plan.length || 12;

  const merged = new Map<string, { stops: Set<string>; confidences: number[]; label: string }>();
  let unsure = 0;
  for (const stop of snapshot.stops) {
    const steady = stop.seen.filter((row) => row.steady);
    for (const row of steady) {
      const name = signalName(row.name);
      const entry = merged.get(name) ?? { stops: new Set<string>(), confidences: [], label: row.name };
      entry.stops.add(stop.name);
      entry.confidences.push(row.confidence);
      merged.set(name, entry);
    }
    if (!steady.length && stop.signals.length && stop.signals.every((signal) => signal.class === "unknown")) unsure++;
  }
  const kinds: Kind[] = [...merged.entries()]
    .map(([name, entry]) => {
      const mean = entry.confidences.reduce((a, b) => a + b, 0) / entry.confidences.length;
      return {
        name,
        description: DESCRIPTIONS[entry.label] ?? "",
        where: entry.stops.size === 1 ? [...entry.stops][0] : `on ${entry.stops.size} of ${total} frequencies`,
        sureness: sureness(mean),
        stops: entry.stops.size,
      };
    })
    .sort((a, b) => b.stops - a.stops || a.name.localeCompare(b.name));

  const heardAnything = snapshot.stops.length > 0;
  let tone: Tone;
  if (critical.length) tone = "critical";
  else if (active.length) tone = "warning";
  else if (!snapshot.listening && !heardAnything) tone = "idle";
  else tone = "clear";

  const names = listWords(kinds.map((kind) => kind.name));
  let sentence: string;
  if (tone === "critical" || tone === "warning") {
    const top = (critical[0] ?? active[0]).title;
    const more = active.length > 1 ? ` and ${active.length - 1} more` : "";
    sentence = `${top}${more}. See below for what it means and what to do.`;
  } else if (tone === "idle") {
    sentence = "Press Listen to hear what is on the air around you.";
  } else if (snapshot.listening && snapshot.passes === 0) {
    sentence = `Listening to the first frequencies… ${snapshot.stops.length} of ${total} so far.`;
  } else if (kinds.length) {
    sentence = `Argus hears ${names} around you. Nothing unusual.`;
  } else {
    sentence = "Nothing Argus can name yet. Nothing unusual.";
  }

  return { tone, title: TITLES[tone], sentence, kinds, unsure };
}
