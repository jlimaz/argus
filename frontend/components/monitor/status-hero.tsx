"use client";

import { RadioIcon, ShieldAlertIcon, ShieldCheckIcon, TriangleAlertIcon } from "lucide-react";

import { useAlerts, useLive } from "@/hooks/use-live";
import { summarize, type Tone } from "@/lib/summary";
import { cn } from "@/lib/utils";

const STYLE: Record<Tone, { box: string; icon: string; Icon: typeof RadioIcon }> = {
  idle: { box: "border-border bg-card", icon: "bg-muted text-muted-foreground", Icon: RadioIcon },
  clear: { box: "border-status-live/50 bg-status-live/10", icon: "bg-status-live/20 text-status-live", Icon: ShieldCheckIcon },
  warning: { box: "border-mark-json/60 bg-mark-json/10", icon: "bg-mark-json/20 text-chart-3", Icon: TriangleAlertIcon },
  critical: { box: "border-destructive/70 bg-destructive/10", icon: "bg-destructive text-white", Icon: ShieldAlertIcon },
};

/** How things are, in one glance: a big status word and one plain sentence. */
export function StatusHero() {
  const snapshot = useLive((s) => s.snapshot);
  const starting = useLive((s) => s.starting);
  const summary = summarize(snapshot, useAlerts());
  const { box, icon, Icon } = STYLE[summary.tone];
  const total = snapshot.plan.length || 12;
  const firstRound = snapshot.listening && snapshot.passes === 0;

  return (
    <section aria-live="polite" className={cn("flex items-center gap-4 rounded-2xl border px-5 py-5 sm:px-6", box)}>
      <span className={cn("flex size-12 shrink-0 items-center justify-center rounded-xl", icon)}>
        <Icon className="size-6" />
      </span>
      <div className="min-w-0 flex-1">
        <p className="text-2xl font-semibold tracking-tight">{starting ? "Starting…" : summary.title}</p>
        <p className="text-muted-foreground mt-1 text-base">{summary.sentence}</p>
        {firstRound && (
          <div className="bg-muted mt-3 h-1 w-full max-w-sm overflow-hidden rounded-full" aria-hidden>
            <div
              className="bg-status-live h-full rounded-full transition-[width] duration-500"
              style={{ width: `${(snapshot.stops.length / total) * 100}%` }}
            />
          </div>
        )}
      </div>
    </section>
  );
}
