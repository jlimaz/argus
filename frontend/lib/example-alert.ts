import type { Alert } from "./signals";

// A made-up alert for the demo: nobody transmits in the room, so this shows what an alert
// looks like. It lives only in the browser; it is never sent to the server or the chat.
export const EXAMPLE_ALERT_ID = "example:gps";

export function exampleAlert(now: Date = new Date()): Alert {
  const iso = now.toISOString();
  return {
    id: EXAMPLE_ALERT_ID,
    kind: "example",
    severity: "critical",
    title: "Something on GPS",
    reason: "The GPS band should be silent here; any signal strong enough to see can disturb navigation receivers.",
    check_next: "Check whether GPS devices nearby lose their position, and note the time.",
    stop: "GPS L1",
    frequency_hz: 1575.42e6,
    first_seen: iso,
    last_seen: iso,
    active: true,
  };
}
