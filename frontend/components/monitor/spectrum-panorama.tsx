"use client";

import { useMemo, useRef, useState } from "react";

import { useAlerts, useLive } from "@/hooks/use-live";
import { useElementSize } from "@/hooks/use-element-size";
import { at, binOf, type Layout, slice, xOf, xOfBin } from "@/lib/panorama";
import { formatFrequency, type PlannedStop } from "@/lib/signals";
import { cn } from "@/lib/utils";

/** dB above the noise floor at the bottom and top of the chart. */
const DB_MIN = -3;
const DB_MAX = 45;
const DB_TICKS = [0, 10, 20, 30, 40];
const SPAN_HZ = 20e6;
/** Plot insets; the waterfall uses the same left and right so both share one axis. */
export const PAD = { top: 18, right: 12, bottom: 34, left: 36 };

/** The stops on the axis: every planned stop, or just the zoomed one. */
export function useLayoutStops(): PlannedStop[] {
  const plan = useLive((s) => s.snapshot.plan);
  const zoom = useLive((s) => s.zoom);
  return useMemo(() => {
    const zoomed = zoom ? plan.filter((stop) => stop.name === zoom) : [];
    return zoomed.length ? zoomed : plan;
  }, [plan, zoom]);
}

function shortName(name: string) {
  return name.replace("BLE adv ch ", "BLE ").replace("Wi-Fi 5G ch ", "5G ").replace("Wi-Fi ch ", "Wi-Fi ").replace(" sensors", "").replace(" ISM", "");
}

/**
 * Every stop's 20 MHz slice side by side: the latest spectrum, a dashed max hold, the noise
 * floor, a tick for each signal heard and a shade over slices with an active alert. Hover
 * reads out the frequency and level; click a slice to zoom into it.
 */
export function SpectrumPanorama({ className }: { className?: string }) {
  const stops = useLive((s) => s.snapshot.stops);
  const current = useLive((s) => s.snapshot.current);
  const hold = useLive((s) => s.hold);
  const zoom = useLive((s) => s.zoom);
  const setZoom = useLive((s) => s.setZoom);
  const alerts = useAlerts();
  const shown = useLayoutStops();
  const ref = useRef<HTMLDivElement>(null);
  const { width, height } = useElementSize(ref);
  const [hover, setHover] = useState<number | null>(null);

  const plotW = Math.max(0, width - PAD.left - PAD.right);
  const plotH = Math.max(0, height - PAD.top - PAD.bottom);
  const layout: Layout = { left: PAD.left, width: plotW, stops: shown, span_hz: SPAN_HZ };
  const y = (db: number) => PAD.top + (1 - (Math.min(DB_MAX, Math.max(DB_MIN, db)) - DB_MIN) / (DB_MAX - DB_MIN)) * plotH;
  const byName = new Map(stops.map((stop) => [stop.name, stop]));

  const path = (index: number, levels: number[] | undefined) => {
    if (!levels?.length) return "";
    let d = "";
    for (let i = 0; i < levels.length; i++)
      d += `${i ? "L" : "M"}${xOfBin(layout, index, i, levels.length).toFixed(1)} ${y(levels[i]).toFixed(1)}`;
    return d;
  };

  const hit = hover === null ? null : at(layout, hover);
  const hitStop = hit ? byName.get(shown[hit.index].name) : undefined;
  const hitDb =
    hit && hitStop?.spectrum_db.length
      ? hitStop.spectrum_db[binOf(hit.hertz, hitStop.frequency_hz, SPAN_HZ, hitStop.spectrum_db.length)]
      : null;
  const alerted = new Set(alerts.filter((alert) => alert.active && alert.kind !== "example").map((alert) => alert.stop));

  return (
    <div ref={ref} className={cn("relative h-full min-h-0 w-full select-none", className)}>
      {width > 0 && plotW > 0 && (
        <svg
          width={width}
          height={height}
          className={cn("block", !zoom && "cursor-zoom-in")}
          role="img"
          aria-label={zoom ? `Spectrum of ${zoom}` : `Spectrum of ${shown.length} stops, side by side`}
          onPointerMove={(e) => setHover(e.nativeEvent.offsetX)}
          onPointerLeave={() => setHover(null)}
          onClick={() => {
            if (!zoom && hit) setZoom(shown[hit.index].name);
          }}
        >
          {DB_TICKS.map((db) => (
            <g key={db}>
              <line x1={PAD.left} x2={PAD.left + plotW} y1={y(db)} y2={y(db)} className="stroke-border" strokeDasharray="2 4" />
              <text x={PAD.left - 6} y={y(db)} dy="0.32em" textAnchor="end" className="fill-muted-foreground font-mono text-[10px]">
                {db}
              </text>
            </g>
          ))}
          <text x={PAD.left - 6} y={PAD.top - 8} textAnchor="end" className="fill-muted-foreground font-mono text-[10px]">
            dB
          </text>

          {shown.map((planned, index) => {
            const { x, w } = slice(layout, index);
            const stop = byName.get(planned.name);
            const live = path(index, stop?.spectrum_db);
            const bottom = PAD.top + plotH;
            const area = live
              ? `${live}L${xOfBin(layout, index, (stop?.spectrum_db.length ?? 1) - 1, stop?.spectrum_db.length ?? 1).toFixed(1)} ${bottom}L${xOfBin(layout, index, 0, stop?.spectrum_db.length ?? 1).toFixed(1)} ${bottom}Z`
              : "";
            const isCurrent = planned.name === current;
            return (
              <g key={planned.name}>
                <rect
                  x={x}
                  y={PAD.top}
                  width={w}
                  height={plotH}
                  className={cn(
                    alerted.has(planned.name) ? "fill-destructive/10" : "fill-foreground/[0.015]",
                    isCurrent ? "stroke-selection" : "stroke-transparent",
                  )}
                  strokeWidth={1}
                />
                <path d={area} className="fill-selection/15" />
                <path d={path(index, hold[planned.name])} className="stroke-muted-foreground/50 fill-none" strokeWidth={1} strokeDasharray="2 2" />
                <path d={live} className="stroke-foreground/85 fill-none" strokeWidth={1.1} strokeLinejoin="round" />
                {stop?.signals.map((signal) => (
                  <line
                    key={`${signal.frequency_hz}`}
                    x1={xOf(layout, index, signal.frequency_hz)}
                    x2={xOf(layout, index, signal.frequency_hz)}
                    y1={PAD.top}
                    y2={PAD.top + 5}
                    className={signal.class === "unknown" ? "stroke-muted-foreground" : "stroke-selection"}
                    strokeWidth={2}
                  />
                ))}
                {shown.length > 1 ? (
                  <>
                    <text x={x + w / 2} y={bottom + 14} textAnchor="middle" className="fill-foreground font-mono text-[10px]">
                      {w > 56 ? shortName(planned.name) : ""}
                    </text>
                    <text x={x + w / 2} y={bottom + 27} textAnchor="middle" className="fill-muted-foreground font-mono text-[9px]">
                      {w > 56 ? formatFrequency(planned.frequency_hz).replace(" ", "") : ""}
                    </text>
                  </>
                ) : (
                  [-10e6, -5e6, 0, 5e6, 10e6].map((offset) => {
                    const hertz = planned.frequency_hz + offset;
                    const px = xOf(layout, index, hertz);
                    return (
                      <g key={offset}>
                        <line x1={px} x2={px} y1={PAD.top} y2={bottom} className="stroke-border/60" />
                        <text
                          x={px}
                          y={bottom + 16}
                          textAnchor={offset < -5e6 ? "start" : offset > 5e6 ? "end" : "middle"}
                          className="fill-muted-foreground font-mono text-[10px]"
                        >
                          {formatFrequency(hertz)}
                        </text>
                      </g>
                    );
                  })
                )}
              </g>
            );
          })}

          <line x1={PAD.left} x2={PAD.left + plotW} y1={y(0)} y2={y(0)} className="stroke-status-live/60" strokeDasharray="6 4" />

          {hit && hover !== null && (
            <g pointerEvents="none">
              <line x1={hover} x2={hover} y1={PAD.top} y2={PAD.top + plotH} className="stroke-foreground/40" />
              <rect
                x={Math.min(hover + 8, PAD.left + plotW - 140)}
                y={PAD.top + 6}
                width={132}
                height={50}
                rx={6}
                className="fill-popover stroke-border"
              />
              {[shown[hit.index].name, formatFrequency(hit.hertz), hitDb === null ? "not heard yet" : `${hitDb.toFixed(1)} dB above noise`].map(
                (line, i) => (
                  <text
                    key={i}
                    x={Math.min(hover + 16, PAD.left + plotW - 132)}
                    y={PAD.top + 21 + i * 14}
                    className={cn("font-mono text-[11px]", i === 1 ? "fill-foreground" : "fill-muted-foreground")}
                  >
                    {line}
                  </text>
                ),
              )}
            </g>
          )}
        </svg>
      )}
    </div>
  );
}
