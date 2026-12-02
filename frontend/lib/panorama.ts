// The panorama: every stop's 20 MHz slice side by side on one axis. Pure functions,
// shared by the spectrum chart and the waterfall so both line up, and tested.

import type { PlannedStop } from "./signals";

/** Gap between slices, px. */
export const SLICE_GAP = 4;

export type Layout = {
  left: number;
  width: number;
  /** Stops shown, in order. One when zoomed. */
  stops: PlannedStop[];
  span_hz: number;
};

/** Where slice `index` starts and how wide it is, px. */
export function slice(layout: Layout, index: number): { x: number; w: number } {
  const n = Math.max(1, layout.stops.length);
  const gap = n > 1 ? SLICE_GAP : 0;
  const w = (layout.width - gap * (n - 1)) / n;
  return { x: layout.left + index * (w + gap), w: Math.max(0, w) };
}

/** Pixel x of a frequency inside slice `index`. */
export function xOf(layout: Layout, index: number, hertz: number): number {
  const { x, w } = slice(layout, index);
  const low = layout.stops[index].frequency_hz - layout.span_hz / 2;
  return x + ((hertz - low) / layout.span_hz) * w;
}

/** Pixel x of column `bin` of `bins` inside slice `index` (column centres). */
export function xOfBin(layout: Layout, index: number, bin: number, bins: number): number {
  const { x, w } = slice(layout, index);
  return x + ((bin + 0.5) / bins) * w;
}

/** The slice and frequency under pixel `px`, or null between slices or outside the plot. */
export function at(layout: Layout, px: number): { index: number; hertz: number } | null {
  for (let index = 0; index < layout.stops.length; index++) {
    const { x, w } = slice(layout, index);
    if (px >= x && px <= x + w && w > 0) {
      const low = layout.stops[index].frequency_hz - layout.span_hz / 2;
      return { index, hertz: low + ((px - x) / w) * layout.span_hz };
    }
  }
  return null;
}

/** The column of `bins` that holds `hertz` within a slice centred on `center_hz`. */
export function binOf(hertz: number, center_hz: number, span_hz: number, bins: number): number {
  const fraction = (hertz - (center_hz - span_hz / 2)) / span_hz;
  return Math.min(bins - 1, Math.max(0, Math.floor(fraction * bins)));
}
