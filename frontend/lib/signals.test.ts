import assert from "node:assert/strict";
import { test } from "node:test";

import { exampleAlert } from "./example-alert";
import { at, binOf, slice, xOf } from "./panorama";
import { listWords, summarize } from "./summary";
import { type Alert, EMPTY_SNAPSHOT, type Snapshot, type StopView, formatAgo, formatDuration, formatFrequency, signalName, sortAlerts } from "./signals";

test("plain names for classifier labels", () => {
  assert.equal(signalName("wifi"), "Wi-Fi");
  assert.equal(signalName("fm_broadcast"), "FM radio");
  assert.equal(signalName("unknown"), "Unknown");
  assert.equal(signalName(""), "Unknown");
  assert.equal(signalName("something_new"), "something_new");
});

test("frequencies in MHz or GHz", () => {
  assert.equal(formatFrequency(98e6), "98.0 MHz");
  assert.equal(formatFrequency(433.92e6), "433.92 MHz");
  assert.equal(formatFrequency(2437e6), "2.437 GHz");
});

test("active alerts first, newest first", () => {
  const base = exampleAlert(new Date("2026-12-05T10:00:00Z"));
  // Same severity throughout, so only activity and time decide the order.
  const alerts: Alert[] = [
    { ...base, id: "a", first_seen: "2026-12-05T10:00:00Z", active: false },
    { ...base, id: "b", first_seen: "2026-12-05T10:01:00Z", active: true },
    { ...base, id: "c", first_seen: "2026-12-05T10:02:00Z", active: true },
  ];
  assert.deepEqual(
    sortAlerts(alerts).map((alert) => alert.id),
    ["c", "b", "a"],
  );
});

test("the example alert says what it is", () => {
  const alert = exampleAlert();
  assert.equal(alert.kind, "example");
  assert.equal(alert.active, true);
});

const layout = {
  left: 40,
  width: 1204, // 3 slices and two 4 px gaps
  span_hz: 20e6,
  stops: [
    { name: "FM radio", frequency_hz: 98e6 },
    { name: "433 MHz", frequency_hz: 433.92e6 },
    { name: "Wi-Fi ch 6", frequency_hz: 2437e6 },
  ],
};

test("slices sit side by side with a gap", () => {
  assert.deepEqual(slice(layout, 0), { x: 40, w: 398.6666666666667 });
  assert.equal(Math.round(slice(layout, 1).x), Math.round(40 + 398.67 + 4));
});

test("a frequency maps into its slice and back", () => {
  const px = xOf(layout, 2, 2440e6);
  const hit = at(layout, px);
  assert.equal(hit?.index, 2);
  assert.ok(Math.abs((hit?.hertz ?? 0) - 2440e6) < 1);
  assert.equal(at(layout, 10), null);
});

test("the column holding a frequency", () => {
  assert.equal(binOf(98e6, 98e6, 20e6, 256), 128);
  assert.equal(binOf(80e6, 98e6, 20e6, 256), 0);
  assert.equal(binOf(120e6, 98e6, 20e6, 256), 255);
});

test("durations and ages", () => {
  assert.equal(formatDuration(72_000), "00:01:12");
  assert.equal(formatAgo(2_000), "now");
  assert.equal(formatAgo(24_000), "24 s ago");
});

function stopView(name: string, seen: StopView["seen"], classes: string[] = []): StopView {
  return {
    name,
    frequency_hz: 2437e6,
    band: "ism_2400",
    span_hz: 20e6,
    spectrum_db: [],
    peak_db: 0,
    hidden: 0,
    updated_at: "t",
    seen,
    signals: classes.map((cls) => ({
      frequency_hz: 2437e6,
      bandwidth_hz: 1e6,
      snr_db: 10,
      class: cls,
      confidence: 0.5,
      guess: "",
      rule_class: "",
      triage: "",
      site_title: "",
    })),
  };
}

const steady = (name: string, confidence: number) => ({ name, passes: 4, of: 5, confidence, steady: true });

const listening: Snapshot = {
  ...EMPTY_SNAPSHOT,
  listening: true,
  passes: 2,
  plan: Array.from({ length: 12 }, (_, i) => ({ name: `s${i}`, frequency_hz: i })),
  stops: [
    stopView("Wi-Fi ch 1", [steady("wifi", 0.9)]),
    stopView("Wi-Fi ch 6", [steady("wifi", 0.8), steady("bluetooth", 0.5)]),
    stopView("FM radio", [steady("psk", 0.7)]),
    stopView("433 MHz", [steady("qam", 0.7)]),
    stopView("915 MHz", [], ["unknown", "unknown"]),
  ],
};

test("idle before listening", () => {
  assert.equal(summarize(EMPTY_SNAPSHOT, []).tone, "idle");
});

test("all clear names what is heard, merged and ranked", () => {
  const summary = summarize(listening, []);
  assert.equal(summary.tone, "clear");
  assert.deepEqual(
    summary.kinds.map((kind) => [kind.name, kind.where, kind.sureness]),
    [
      ["Digital signal", "on 2 of 12 frequencies", "fairly sure"],
      ["Wi-Fi", "on 2 of 12 frequencies", "sure"],
      ["Bluetooth", "Wi-Fi ch 6", "unsure"],
    ],
  );
  assert.equal(summary.unsure, 1);
  assert.match(summary.sentence, /Argus hears Digital signal, Wi-Fi and Bluetooth around you/);
});

test("critical beats warning, and the sentence names the alert", () => {
  const base = exampleAlert();
  const warning = { ...base, id: "w", severity: "warning" as const, title: "Unknown signal" };
  assert.equal(summarize(listening, [warning]).tone, "warning");
  const both = summarize(listening, [warning, base]);
  assert.equal(both.tone, "critical");
  assert.equal(both.sentence, "Something on GPS and 1 more. See below for what it means and what to do.");
});

test("a list of words in plain English", () => {
  assert.equal(listWords(["Wi-Fi"]), "Wi-Fi");
  assert.equal(listWords(["Wi-Fi", "Bluetooth", "FM radio"]), "Wi-Fi, Bluetooth and FM radio");
});
