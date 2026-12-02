"use client";

import { CircleHelpIcon } from "lucide-react";

import { useAlerts, useLive } from "@/hooks/use-live";
import { summarize } from "@/lib/summary";
import { cn } from "@/lib/utils";

/** What is on the air around you: one card per kind of signal heard steadily. */
export function AroundYou() {
  const snapshot = useLive((s) => s.snapshot);
  const { kinds, unsure } = summarize(snapshot, useAlerts());
  if (snapshot.passes === 0 || (!kinds.length && !unsure)) return null;

  return (
    <section aria-label="Around you">
      <h2 className="text-muted-foreground mb-2 px-1 font-mono text-[11px] font-medium tracking-wider uppercase">Around you</h2>
      <ul className="grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
        {kinds.map((kind) => (
          <li key={kind.name} className="bg-card border-border rounded-xl border px-4 py-3">
            <p className="flex items-center gap-2 text-base font-semibold">
              <span aria-hidden className="bg-status-live size-2 rounded-full" />
              {kind.name}
            </p>
            <p className="text-muted-foreground mt-1 text-sm">{kind.description}</p>
            <p className="text-muted-foreground mt-2 font-mono text-xs">
              {kind.where} · <span className={cn(kind.sureness === "unsure" && "text-chart-3")}>{kind.sureness}</span>
            </p>
          </li>
        ))}
        {unsure > 0 && (
          <li className="border-border rounded-xl border border-dashed px-4 py-3">
            <p className="text-muted-foreground flex items-center gap-2 text-base font-semibold">
              <CircleHelpIcon aria-hidden className="size-4" />
              {unsure === 1 ? "1 signal" : `${unsure} signals`} Argus couldn't name
            </p>
            <p className="text-muted-foreground mt-1 text-sm">Too unsure to give a name. That is normal for a busy room.</p>
          </li>
        )}
      </ul>
    </section>
  );
}
