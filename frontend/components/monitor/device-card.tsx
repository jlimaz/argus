"use client";

import { CpuIcon, FolderOpenIcon, RadioTowerIcon } from "lucide-react";

import { useDevice, useLive } from "@/hooks/use-live";
import { formatFrequency } from "@/lib/signals";
import { cn } from "@/lib/utils";

function Row({ label, value }: { label: string; value: React.ReactNode }) {
  return (
    <div className="flex items-baseline justify-between gap-4 py-1.5">
      <dt className="text-muted-foreground text-xs">{label}</dt>
      <dd className="truncate text-right font-mono text-xs">{value}</dd>
    </div>
  );
}

/** What is listening: the HackRF (or the saved recordings), whether it is ready, how it is set. */
export function DeviceCard() {
  const device = useDevice();
  const listening = useLive((s) => s.snapshot.listening);
  const plan = useLive((s) => s.snapshot.plan);

  if (!device) {
    return (
      <div className="flex items-center gap-3 px-4 py-5">
        <span className="bg-muted text-muted-foreground flex size-10 items-center justify-center rounded-lg">
          <RadioTowerIcon className="size-5" />
        </span>
        <p className="text-muted-foreground text-sm">Looking for the receiver…</p>
      </div>
    );
  }

  const replay = device.kind === "replay";
  const status = !device.connected ? "Not found" : listening ? (replay ? "Playing" : "Listening") : "Ready";
  const range = plan.length
    ? `${formatFrequency(plan[0].frequency_hz)} – ${formatFrequency(plan[plan.length - 1].frequency_hz)}`
    : "98.0 MHz – 5.785 GHz";

  return (
    <div className="px-4 py-3">
      <div className="flex items-center gap-3">
        <span className="bg-muted flex size-10 shrink-0 items-center justify-center rounded-lg">
          {replay ? <FolderOpenIcon className="size-5" /> : <CpuIcon className="size-5" />}
        </span>
        <div className="min-w-0 flex-1">
          <p className="truncate text-sm font-semibold tracking-tight">{device.name}</p>
          <p className="text-muted-foreground flex items-center gap-1.5 text-xs">
            <span
              aria-hidden
              className={cn(
                "size-1.5 rounded-full",
                !device.connected ? "bg-destructive" : listening ? "bg-status-live animate-pulse" : "bg-status-live",
              )}
            />
            {status}
            {device.link && ` · ${device.link}`}
          </p>
        </div>
        <span className="border-border text-muted-foreground rounded-sm border px-1.5 py-0.5 font-mono text-[10px] tracking-wider uppercase">
          {replay ? "Replay" : "Receive only"}
        </span>
      </div>
      {device.error && !device.connected ? (
        <p className="text-error-text mt-3 text-xs">{device.error}</p>
      ) : (
        <dl className="divide-border mt-3 divide-y">
          {replay ? (
            <>
              <Row label="Folder" value={device.folder} />
              <Row label="Recordings" value={device.recordings?.toLocaleString("en-US")} />
            </>
          ) : (
            <>
              <Row label="Serial" value={device.serial ? `…${device.serial.slice(-8)}` : "—"} />
              <Row label="Firmware" value={device.firmware?.split(" ")[0] ?? "—"} />
              <Row label="Sample rate" value={device.sample_rate_hz ? `${device.sample_rate_hz / 1e6} MS/s` : "—"} />
              <Row label="Gain" value={`LNA ${device.lna_db ?? "—"} · VGA ${device.vga_db ?? "—"} dB`} />
            </>
          )}
          <Row label="Stops" value={`${plan.length || device.stops || 12} · ${range}`} />
        </dl>
      )}
    </div>
  );
}
