"use client";

import { useAuiState } from "@assistant-ui/react";
import { useEffect, useRef } from "react";

import { useAsk } from "@/components/chat-panel";
import { alertQuestion } from "@/components/monitor/alerts";
import { useLive } from "@/hooks/use-live";

export const FIRST_QUESTION = "What is happening with the signals around me?";

/**
 * The chat speaks up by itself: once per listening session after the first full round
 * ("what is happening?"), and once for each new critical alert. Questions wait in a queue
 * and go out one at a time, never while a reply is still being written.
 * The example alert is never sent: the chat cannot see it.
 */
export function AutoExplain() {
  const ask = useAsk();
  const running = useAuiState((s) => s.thread.isRunning);
  const listening = useLive((s) => s.snapshot.listening);
  const passes = useLive((s) => s.snapshot.passes);
  const startedAt = useLive((s) => s.snapshot.started_at);
  const alerts = useLive((s) => s.snapshot.alerts);
  const queue = useRef<string[]>([]);
  const explainedSession = useRef<string | null>(null);
  const explainedAlerts = useRef(new Set<string>());
  // Alerts already there when the page opens are not "new".
  const seeded = useRef(false);
  const lastSent = useRef(0);

  useEffect(() => {
    if (!listening || !startedAt) return;
    if (!seeded.current) {
      seeded.current = true;
      for (const alert of alerts) explainedAlerts.current.add(alert.id);
      // A page opened after the first round of a session does not ask again.
      if (passes >= 1) explainedSession.current = startedAt;
    }
    if (passes >= 1 && explainedSession.current !== startedAt) {
      explainedSession.current = startedAt;
      queue.current.push(FIRST_QUESTION);
    }
    for (const alert of alerts) {
      if (alert.active && alert.severity === "critical" && !explainedAlerts.current.has(alert.id)) {
        explainedAlerts.current.add(alert.id);
        queue.current.push(alertQuestion(alert));
      }
    }
  }, [listening, passes, startedAt, alerts]);

  useEffect(() => {
    // The thread takes a moment to report it is running after a send: leave a gap.
    if (running || !queue.current.length || Date.now() - lastSent.current < 2000) return;
    lastSent.current = Date.now();
    const next = queue.current.shift()!;
    // On a phone the panel would cover the page: send quietly and mark the Chat button.
    const wide = typeof window !== "undefined" && window.matchMedia("(min-width: 640px)").matches;
    ask(next, wide);
  });

  return null;
}
