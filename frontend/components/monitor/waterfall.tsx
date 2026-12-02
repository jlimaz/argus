"use client";

import { useEffect, useRef } from "react";

import { useLive } from "@/hooks/use-live";
import { type Layout, slice } from "@/lib/panorama";
import { cn } from "@/lib/utils";
import { useLayoutStops } from "./spectrum-panorama";

/** dB above the noise floor at the dark and bright ends of the colour ramp. */
const DB_MIN = 2;
const DB_MAX = 35;
/** Pixel rows per pass (one pass is about 3.5 s). */
const ROW_PX = 4;

/**
 * A 256-step colour ramp from the design tokens (ground → steel → sand → ink), so the
 * waterfall follows the theme. Canvas resolves the oklch values; reading pixels back gives RGB.
 */
function rampFromTokens(el: HTMLElement): Uint8ClampedArray {
  const css = getComputedStyle(el);
  const stops = ["--background", "--selection", "--chart-3", "--foreground"].map((v) => css.getPropertyValue(v).trim());
  const c = document.createElement("canvas");
  c.width = 256;
  c.height = 1;
  const g = c.getContext("2d", { willReadFrequently: true })!;
  const grad = g.createLinearGradient(0, 0, 256, 0);
  grad.addColorStop(0, stops[0] || "#0b0f14");
  grad.addColorStop(0.45, stops[1] || "#3b5a7f");
  grad.addColorStop(0.8, stops[2] || "#c7b07a");
  grad.addColorStop(1, stops[3] || "#e8ecf0");
  g.fillStyle = grad;
  g.fillRect(0, 0, 256, 1);
  return g.getImageData(0, 0, 256, 1).data;
}

/**
 * One row per pass, newest on top, each stop's slice under its slice of the spectrum.
 * Redrawn from the per-stop history whenever a stop is heard (a few times a second).
 */
export function Waterfall({ className }: { className?: string }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const rampRef = useRef<Uint8ClampedArray | null>(null);
  const history = useLive((s) => s.history);
  const shown = useLayoutStops();

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const draw = () => {
      const { width, height } = canvas.getBoundingClientRect();
      const w = Math.max(1, Math.round(width));
      const h = Math.max(1, Math.round(height));
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }
      const ramp = (rampRef.current ??= rampFromTokens(canvas));
      const ctx = canvas.getContext("2d")!;
      const image = ctx.createImageData(w, h);
      const data = image.data;
      // Ground everywhere first (the gaps between slices too).
      for (let i = 0; i < data.length; i += 4) {
        data[i] = ramp[0];
        data[i + 1] = ramp[1];
        data[i + 2] = ramp[2];
        data[i + 3] = 255;
      }
      const layout: Layout = { left: 0, width: w, stops: shown, span_hz: 20e6 };
      shown.forEach((stop, index) => {
        const rows = history[stop.name];
        if (!rows?.length) return;
        const { x, w: sw } = slice(layout, index);
        const x0 = Math.round(x);
        const x1 = Math.round(x + sw);
        for (let r = 0; r < rows.length && r * ROW_PX < h; r++) {
          const levels = rows[r];
          const n = levels.length;
          for (let px = x0; px < x1; px++) {
            // Strongest column under this pixel keeps narrow signals visible.
            const a = Math.floor(((px - x0) / (x1 - x0)) * n);
            const b = Math.max(a + 1, Math.floor(((px - x0 + 1) / (x1 - x0)) * n));
            let v = -Infinity;
            for (let i = a; i < b && i < n; i++) v = Math.max(v, levels[i]);
            const k = Math.round(Math.min(1, Math.max(0, (v - DB_MIN) / (DB_MAX - DB_MIN))) * 255) * 4;
            for (let dy = 0; dy < ROW_PX && r * ROW_PX + dy < h; dy++) {
              const o = ((r * ROW_PX + dy) * w + px) * 4;
              data[o] = ramp[k];
              data[o + 1] = ramp[k + 1];
              data[o + 2] = ramp[k + 2];
            }
          }
        }
      });
      ctx.putImageData(image, 0, 0);
    };
    draw();
    const ro = new ResizeObserver(draw);
    ro.observe(canvas);
    return () => ro.disconnect();
  }, [history, shown]);

  return (
    <canvas
      ref={canvasRef}
      className={cn("block h-full w-full", className)}
      role="img"
      aria-label="Waterfall: signal strength over time, newest pass on top"
    />
  );
}
