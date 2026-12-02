"use client";

import { CheckIcon, MessageSquareIcon, ShieldAlertIcon, TriangleAlertIcon } from "lucide-react";
import { useEffect } from "react";

import { useAsk } from "@/components/chat-panel";
import { Button } from "@/components/ui/button";
import { useAlerts, useLive } from "@/hooks/use-live";
import { type Alert, formatFrequency, formatTime, sortAlerts } from "@/lib/signals";
import { cn } from "@/lib/utils";

export function alertQuestion(alert: Alert) {
  return `Explain the alert "${alert.title}" at ${formatFrequency(alert.frequency_hz)}: what it is, why it matters and what to do.`;
}

function ExampleChip() {
  return (
    <span className="border-selection bg-selection/15 text-foreground rounded-sm border px-1.5 font-mono text-[10px] font-normal tracking-wider uppercase">
      Example · simulated
    </span>
  );
}

/** Shift+A shows or hides the example alert, so the presenter can show what one looks like. */
export function ExampleAlertShortcut() {
  const toggleExample = useLive((s) => s.toggleExample);
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const target = event.target;
      if (target instanceof Element && target.closest("input, textarea, [contenteditable=true]")) return;
      if (event.shiftKey && event.key.toLowerCase() === "a") toggleExample();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [toggleExample]);
  return null;
}

export function ExampleAlertToggle() {
  const toggleExample = useLive((s) => s.toggleExample);
  const showing = useLive((s) => s.example !== null);
  return (
    <button type="button" onClick={toggleExample} className="text-muted-foreground hover:text-foreground text-xs underline-offset-4 hover:underline">
      {showing ? "Hide example alert" : "Show example alert (Shift+A)"}
    </button>
  );
}

function AlertCard({ alert }: { alert: Alert }) {
  const ask = useAsk();
  const acknowledge = useLive((s) => s.acknowledge);
  const acknowledged = useLive((s) => s.acknowledged.includes(alert.id));
  const critical = alert.severity === "critical";
  const Icon = critical ? ShieldAlertIcon : TriangleAlertIcon;
  const example = alert.kind === "example";

  if (acknowledged) {
    return (
      <li className="border-border bg-card flex items-center gap-2 rounded-xl border px-4 py-2.5 text-sm">
        <Icon className={cn("size-4 shrink-0", critical ? "text-error-text" : "text-chart-3")} />
        <span className="font-medium">{alert.title}</span>
        <span className="text-muted-foreground font-mono text-xs">
          {formatFrequency(alert.frequency_hz)} · seen
        </span>
        {example && <ExampleChip />}
      </li>
    );
  }

  return (
    <li
      className={cn(
        "rounded-2xl border px-5 py-4",
        critical ? "border-destructive/70 bg-destructive/10" : "border-mark-json/60 bg-mark-json/10",
      )}
    >
      <div className="flex items-start gap-3">
        <span
          className={cn(
            "flex size-9 shrink-0 items-center justify-center rounded-lg",
            critical ? "bg-destructive text-white" : "bg-mark-json/25 text-chart-3",
          )}
        >
          <Icon className="size-5" />
        </span>
        <div className="min-w-0 flex-1">
          <p className="flex flex-wrap items-center gap-x-2 gap-y-1">
            <span className="text-lg font-semibold">{alert.title}</span>
            {example && <ExampleChip />}
          </p>
          <p className="text-muted-foreground font-mono text-xs">
            since {formatTime(alert.first_seen)} · {formatFrequency(alert.frequency_hz)}
          </p>
          <dl className="mt-3 grid gap-2 text-sm sm:grid-cols-[7rem_1fr]">
            <dt className="text-muted-foreground">What it means</dt>
            <dd>{alert.reason}</dd>
            <dt className="text-muted-foreground">What to do</dt>
            <dd>{alert.check_next}</dd>
          </dl>
          <div className="mt-3 flex flex-wrap gap-2">
            {!example && (
              <Button size="sm" onClick={() => ask(alertQuestion(alert))}>
                <MessageSquareIcon data-icon="inline-start" />
                Explain
              </Button>
            )}
            <Button variant="outline" size="sm" onClick={() => acknowledge(alert.id)}>
              <CheckIcon data-icon="inline-start" />
              Got it
            </Button>
          </div>
        </div>
      </div>
    </li>
  );
}

/** Active alerts as large cards right under the status; cleared ones as one quiet line. */
export function AlertCards() {
  const alerts = sortAlerts(useAlerts());
  const active = alerts.filter((alert) => alert.active);
  const cleared = alerts.filter((alert) => !alert.active);
  if (!alerts.length) return null;

  return (
    <section aria-label="Alerts" className="flex flex-col gap-3">
      {active.length > 0 && (
        <ul className="flex flex-col gap-3">
          {active.map((alert) => (
            <AlertCard key={alert.id} alert={alert} />
          ))}
        </ul>
      )}
      {cleared.length > 0 && (
        <p className="text-muted-foreground px-1 text-xs">
          Earlier, now gone: {cleared.map((alert) => `${alert.title} (${formatFrequency(alert.frequency_hz)})`).join(", ")}
        </p>
      )}
    </section>
  );
}
