"use client";

import { useLive } from "@/hooks/use-live";
import { formatFrequency, headline, signalName, type StopView } from "@/lib/signals";
import { cn } from "@/lib/utils";

/** dB above the noise floor that fills a column. */
const FULL_SCALE_DB = 40;
const COLUMNS = 64;

/** The strongest level in each of COLUMNS groups, so narrow signals stay visible. */
function columns(levels: number[]): number[] {
  if (levels.length <= COLUMNS) return levels;
  const out: number[] = [];
  for (let c = 0; c < COLUMNS; c++) {
    const a = Math.floor((c / COLUMNS) * levels.length);
    const b = Math.floor(((c + 1) / COLUMNS) * levels.length);
    out.push(Math.max(...levels.slice(a, Math.max(b, a + 1))));
  }
  return out;
}

function Spectrum({ levels }: { levels: number[] }) {
  if (!levels.length) return <div className="bg-muted/40 h-6 w-full rounded-sm" />;
  const cols = columns(levels);
  return (
    <svg viewBox={`0 0 ${cols.length} 24`} preserveAspectRatio="none" className="text-foreground/60 h-6 w-full" aria-hidden>
      {cols.map((level, i) => {
        const h = Math.max(0.5, Math.min(1, level / FULL_SCALE_DB) * 24);
        return <rect key={i} x={i + 0.1} y={24 - h} width={0.8} height={h} fill="currentColor" />;
      })}
    </svg>
  );
}

function StopRow({ stop, current, zoomed, onPick }: { stop: StopView; current: boolean; zoomed: boolean; onPick: () => void }) {
  const top = headline(stop);
  const strongest = stop.signals[0];
  return (
    <li>
      <button
        type="button"
        onClick={onPick}
        aria-pressed={zoomed}
        className={cn(
          "border-border hover:bg-foreground/[0.03] grid w-full grid-cols-[minmax(6.5rem,8.5rem)_1fr_minmax(7.5rem,10rem)] items-center gap-4 border-b px-4 py-2.5 text-left",
          zoomed && "bg-selection/10",
        )}
      >
        <div className="min-w-0">
          <p className="flex items-center gap-1.5 truncate text-sm font-medium">
            {current && <span aria-label="recording now" className="bg-selection size-1.5 shrink-0 rounded-full" />}
            {stop.name}
          </p>
          <p className="text-muted-foreground font-mono text-xs">{formatFrequency(stop.frequency_hz)}</p>
        </div>
        <Spectrum levels={stop.spectrum_db} />
        <div className="min-w-0 text-right">
          {top ? (
            <p className={cn("truncate text-sm", top.steady ? "text-foreground" : "text-muted-foreground")}>
              {top.steady && <span aria-hidden className="bg-status-live me-1.5 inline-block size-1.5 rounded-full align-middle" />}
              {signalName(top.name)}{" "}
              <span className="text-muted-foreground font-mono text-xs">
                {top.passes}/{top.of}
              </span>
            </p>
          ) : (
            <p className="text-muted-foreground text-sm">{strongest ? "Unknown" : "Nothing heard"}</p>
          )}
          {strongest ? (
            <p className="text-muted-foreground truncate font-mono text-xs">
              {strongest.class === "unknown" ? "unsure" : `${Math.round(strongest.confidence * 100)}%`}
              {strongest.rule_class && ` · rule: ${signalName(strongest.rule_class)}`}
            </p>
          ) : null}
        </div>
      </button>
    </li>
  );
}

/** One row per frequency: its spectrum and the label heard most over recent rounds. Click to zoom. */
export function StopList() {
  const stops = useLive((s) => s.snapshot.stops);
  const pending = useLive((s) => s.snapshot.pending);
  const listening = useLive((s) => s.snapshot.listening);
  const current = useLive((s) => s.snapshot.current);
  const zoom = useLive((s) => s.zoom);
  const setZoom = useLive((s) => s.setZoom);

  if (!stops.length) {
    return (
      <p className="text-muted-foreground px-4 py-6 text-sm">
        {listening ? "Listening to the first frequency…" : "Press Listen to start."}
      </p>
    );
  }

  return (
    <ul>
      {stops.map((stop) => (
        <StopRow
          key={stop.name}
          stop={stop}
          current={stop.name === current}
          zoomed={stop.name === zoom}
          onPick={() => setZoom(zoom === stop.name ? null : stop.name)}
        />
      ))}
      {pending.map((name) => (
        <li key={name} className="text-muted-foreground border-border border-b px-4 py-2.5 text-sm last:border-b-0">
          {name} <span className="text-xs">· waiting</span>
        </li>
      ))}
    </ul>
  );
}
