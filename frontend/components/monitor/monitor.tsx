"use client";

import { ArrowLeftIcon, ChevronRightIcon, Loader2Icon, MessageSquareIcon, PlayIcon, RotateCcwIcon, SquareIcon } from "lucide-react";
import { useEffect, useState } from "react";

import eagleIcon from "@/app/eagle_icon.png";
import { ChatPanel, ChatProvider } from "@/components/chat-panel";
import { AlertCards, ExampleAlertShortcut, ExampleAlertToggle } from "@/components/monitor/alerts";
import { AroundYou } from "@/components/monitor/around-you";
import { AutoExplain } from "@/components/monitor/auto-explain";
import { DeviceCard } from "@/components/monitor/device-card";
import { StatusHero } from "@/components/monitor/status-hero";
import { PAD, SpectrumPanorama } from "@/components/monitor/spectrum-panorama";
import { Waterfall } from "@/components/monitor/waterfall";
import { StopList } from "@/components/stop-list";
import { Button } from "@/components/ui/button";
import { useChatPanel } from "@/hooks/use-chat-panel";
import { IDLE_POLL_MS, LISTENING_POLL_MS, useDevice, useLive } from "@/hooks/use-live";
import { formatDuration, formatFrequency } from "@/lib/signals";
import { cn } from "@/lib/utils";

function Panel({
  title,
  aside,
  className,
  children,
}: {
  title: React.ReactNode;
  aside?: React.ReactNode;
  className?: string;
  children: React.ReactNode;
}) {
  return (
    <section className={cn("bg-card border-border flex min-h-0 flex-col rounded-xl border", className)}>
      <header className="border-border flex h-10 shrink-0 items-center justify-between gap-3 border-b px-4">
        <h2 className="text-muted-foreground flex min-w-0 items-center gap-2 font-mono text-[11px] font-medium tracking-wider uppercase">
          {title}
        </h2>
        {aside}
      </header>
      {children}
    </section>
  );
}

/** Keep the snapshot fresh (fast while listening) and the device card current while idle. */
function Poll() {
  const listening = useLive((s) => s.snapshot.listening);
  const refresh = useLive((s) => s.refresh);
  const refreshDevice = useLive((s) => s.refreshDevice);

  useEffect(() => {
    void refresh();
    const id = setInterval(() => void refresh(), listening ? LISTENING_POLL_MS : IDLE_POLL_MS);
    return () => clearInterval(id);
  }, [listening, refresh]);

  useEffect(() => {
    if (listening) return;
    void refreshDevice();
    const id = setInterval(() => void refreshDevice(), 5000);
    return () => clearInterval(id);
  }, [listening, refreshDevice]);

  return null;
}

function Status() {
  const listening = useLive((s) => s.snapshot.listening);
  const source = useLive((s) => s.snapshot.source);
  const startedAt = useLive((s) => s.snapshot.started_at);
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    const id = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(id);
  }, []);
  return (
    <span className="border-border hidden h-8 items-center gap-2 rounded-lg border px-3 font-mono text-xs sm:flex" role="status">
      <span aria-hidden className={cn("size-2 rounded-full", listening ? "bg-status-live animate-pulse" : "bg-muted-foreground")} />
      <span className="hidden tracking-wider uppercase sm:inline">
        {listening ? (source === "replay" ? "Replaying" : "Listening") : "Stopped"}
      </span>
      {listening && startedAt && <span className="text-muted-foreground tabular-nums">{formatDuration(now - Date.parse(startedAt))}</span>}
    </span>
  );
}

function SourceSwitch() {
  const source = useLive((s) => s.source);
  const setSource = useLive((s) => s.setSource);
  const listening = useLive((s) => s.snapshot.listening);
  const starting = useLive((s) => s.starting);
  return (
    <div role="radiogroup" aria-label="What to listen with" className="border-input flex h-8 items-center rounded-lg border p-0.5">
      {(["radio", "replay"] as const).map((id) => (
        <button
          key={id}
          type="button"
          role="radio"
          aria-checked={source === id}
          disabled={listening || starting}
          onClick={() => setSource(id)}
          className={cn(
            "h-full rounded-md px-2 text-xs capitalize disabled:opacity-50",
            source === id ? "bg-secondary text-foreground" : "text-muted-foreground hover:text-foreground",
          )}
        >
          {id}
        </button>
      ))}
    </div>
  );
}

/** The receiver in one line: what it is and whether it is ready. Details are under Technical details. */
function ReceiverPill() {
  const device = useDevice();
  const listening = useLive((s) => s.snapshot.listening);
  if (!device) return null;
  const ok = device.connected;
  const state = !ok ? (device.kind === "radio" ? "not found" : "no recordings") : listening ? "listening" : "ready";
  return (
    <span
      title={device.error ?? undefined}
      className="border-border text-muted-foreground hidden h-8 items-center gap-2 rounded-lg border px-3 text-xs lg:flex"
    >
      <span aria-hidden className={cn("size-2 rounded-full", ok ? "bg-status-live" : "bg-destructive")} />
      <span className="text-foreground">{device.kind === "replay" ? "Replay" : device.name}</span>· {state}
    </span>
  );
}

function Header() {
  const listening = useLive((s) => s.snapshot.listening);
  const starting = useLive((s) => s.starting);
  const start = useLive((s) => s.start);
  const stop = useLive((s) => s.stop);
  const showChat = useChatPanel((s) => s.show);
  const unread = useChatPanel((s) => s.unread);

  return (
    <header className="border-border bg-background/95 sticky top-0 z-20 border-b backdrop-blur">
      <div className="mx-auto flex h-14 max-w-[1600px] items-center gap-3 px-4 sm:px-6">
        <img src={eagleIcon.src} alt="" width={24} height={24} className="h-6 w-auto select-none" draggable={false} />
        <span className="text-base font-semibold tracking-tight">Argus</span>
        <ReceiverPill />
        <div className="ml-auto flex items-center gap-2">
          <Status />
          <SourceSwitch />
          {listening ? (
            <Button variant="outline" size="sm" onClick={() => void stop()}>
              <SquareIcon data-icon="inline-start" className="fill-current" />
              <span className="max-sm:sr-only">Stop</span>
            </Button>
          ) : (
            <Button size="sm" onClick={() => void start()} disabled={starting}>
              {starting ? <Loader2Icon data-icon="inline-start" className="animate-spin" /> : <PlayIcon data-icon="inline-start" />}
              <span className="max-sm:sr-only">Listen</span>
            </Button>
          )}
          <Button variant="outline" size="sm" onClick={showChat} className="relative">
            <MessageSquareIcon data-icon="inline-start" />
            <span className="max-sm:sr-only">Chat</span>
            {unread && <span aria-label="new message" className="bg-status-live absolute -top-1 -right-1 size-2.5 rounded-full" />}
          </Button>
        </div>
      </div>
    </header>
  );
}

function Problems() {
  const requestError = useLive((s) => s.requestError);
  const radioError = useLive((s) => s.snapshot.error);
  const message = requestError ?? radioError;
  if (!message) return null;
  return <p role="alert" className="border-destructive bg-destructive/10 text-error-text rounded-xl border px-4 py-3 text-sm">{message}</p>;
}

function SpectrumPanel() {
  const zoom = useLive((s) => s.zoom);
  const setZoom = useLive((s) => s.setZoom);
  const resetHold = useLive((s) => s.resetHold);
  const plan = useLive((s) => s.snapshot.plan);
  const zoomed = plan.find((stop) => stop.name === zoom);

  return (
    <Panel
      title={
        zoomed ? (
          <>
            <button type="button" onClick={() => setZoom(null)} className="hover:text-foreground flex items-center gap-1 uppercase">
              <ArrowLeftIcon className="size-3" /> All
            </button>
            <span>· {zoomed.name} · {formatFrequency(zoomed.frequency_hz)}</span>
          </>
        ) : (
          `Live spectrum · ${plan.length || 12} frequencies`
        )
      }
      aside={
        zoomed ? (
          <Button variant="ghost" size="xs" onClick={resetHold}>
            <RotateCcwIcon data-icon="inline-start" />
            Reset hold
          </Button>
        ) : (
          <span className="text-muted-foreground hidden text-xs sm:inline">Click a frequency to zoom</span>
        )
      }
    >
      <div className="h-[210px] px-1 pt-1">
        <SpectrumPanorama />
      </div>
    </Panel>
  );
}

/** Everything a radio person wants, folded away by default. */
function TechnicalDetails() {
  return (
    <details className="group bg-card border-border rounded-xl border">
      <summary className="text-muted-foreground hover:text-foreground flex cursor-pointer list-none items-center gap-2 px-4 py-3 font-mono text-[11px] font-medium tracking-wider uppercase">
        <ChevronRightIcon className="size-3.5 transition-transform group-open:rotate-90" />
        Technical details
        <span className="normal-case tracking-normal">· waterfall, every frequency, the receiver</span>
      </summary>
      <div className="border-border flex flex-col gap-4 border-t p-4">
        <div>
          <div className="flex items-center justify-between pb-2">
            <span className="text-muted-foreground font-mono text-[10px] tracking-wider uppercase">Waterfall</span>
            <span className="text-muted-foreground font-mono text-[10px]">newest on top · one row per round</span>
          </div>
          <div className="h-[180px]" style={{ marginLeft: PAD.left - 12, marginRight: PAD.right - 12 }}>
            <Waterfall className="rounded-sm" />
          </div>
        </div>
        <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_320px]">
          <Panel title="Every frequency">
            <StopList />
          </Panel>
          <div className="flex flex-col gap-4">
            <Panel title="Receiver">
              <DeviceCard />
            </Panel>
            <div className="px-1">
              <ExampleAlertToggle />
            </div>
          </div>
        </div>
      </div>
    </details>
  );
}

function Body() {
  const chatOpen = useChatPanel((s) => s.open);
  return (
    // With the chat open on a wide screen, the page makes room for it instead of hiding under it.
    <div className={cn(chatOpen && "lg:pr-[420px]")}>
      <main className="mx-auto flex max-w-[1200px] flex-col gap-4 px-4 py-5 sm:px-6">
        <Problems />
        <StatusHero />
        <AlertCards />
        <AroundYou />
        <SpectrumPanel />
        <TechnicalDetails />
      </main>
    </div>
  );
}

/**
 * The main page, for people who are not radio experts: how things are (one status), what
 * needs a look (alert cards), what is around (plain cards), a live spectrum, and the chat,
 * which explains by itself after the first round. The technical views are folded away.
 */
export function Monitor() {
  return (
    <ChatProvider>
      <Poll />
      <ExampleAlertShortcut />
      <AutoExplain />
      <div className="bg-background text-foreground min-h-dvh">
        <Header />
        <Body />
      </div>
      <ChatPanel />
    </ChatProvider>
  );
}
