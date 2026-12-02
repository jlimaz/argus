"use client";

import { AssistantRuntimeProvider, useAui } from "@assistant-ui/react";
import { useStreamRuntime } from "@assistant-ui/react-langchain";
import { Maximize2Icon, Minimize2Icon, XIcon } from "lucide-react";
import { type ReactNode, useCallback, useEffect } from "react";

import { Thread } from "@/components/assistant-ui/elements/thread.aui";
import { Button } from "@/components/ui/button";
import { useChatPanel } from "@/hooks/use-chat-panel";
import { cn } from "@/lib/utils";

/** The chat runtime, around the whole page so "Ask Argus" buttons can send to it. */
export function ChatProvider({ children }: { children: ReactNode }) {
  const runtime = useStreamRuntime({
    assistantId: process.env.NEXT_PUBLIC_LANGGRAPH_ASSISTANT_ID || "agent",
    apiUrl: process.env.NEXT_PUBLIC_LANGGRAPH_API_URL || "http://localhost:2024",
    // Over SSE the SDK waits for a fetch that Firefox only settles once the
    // stream has data, and an idle subscription never sends any, so replies
    // never arrive there.
    transport: "websocket",
  });
  return <AssistantRuntimeProvider runtime={runtime}>{children}</AssistantRuntimeProvider>;
}

/** Send the chat a question, opening the panel (unless `open` is false: then a dot marks it unread). */
export function useAsk() {
  const aui = useAui();
  const show = useChatPanel((s) => s.show);
  const markUnread = useChatPanel((s) => s.markUnread);
  return useCallback(
    (question: string, open = true) => {
      if (open) show();
      else markUnread();
      aui.thread().append(question);
    },
    [aui, show, markUnread],
  );
}

/**
 * The chat, on the right over the monitor (the capture keeps running). It expands to the
 * whole screen and back; Esc closes it. Mounted once, so the conversation survives closing.
 */
export function ChatPanel() {
  const open = useChatPanel((s) => s.open);
  const expanded = useChatPanel((s) => s.expanded);
  const close = useChatPanel((s) => s.close);
  const toggleExpanded = useChatPanel((s) => s.toggleExpanded);

  useEffect(() => {
    if (!open) return;
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") close();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, close]);

  return (
    <aside
      aria-label="Chat"
      hidden={!open}
      className={cn(
        "bg-background border-border fixed right-0 bottom-0 z-30 flex flex-col border-l",
        expanded ? "top-0 left-0 border-l-0" : "top-14 w-full sm:w-[420px]",
      )}
    >
      <header className="border-border flex h-10 shrink-0 items-center gap-2 border-b px-3">
        <h2 className="text-muted-foreground font-mono text-[11px] font-medium tracking-wider uppercase">Chat</h2>
        <div className="ms-auto flex items-center gap-1">
          <Button
            variant="ghost"
            size="icon-sm"
            onClick={toggleExpanded}
            aria-label={expanded ? "Back to the side" : "Expand to full screen"}
            title={expanded ? "Back to the side" : "Expand"}
          >
            {expanded ? <Minimize2Icon /> : <Maximize2Icon />}
          </Button>
          <Button variant="ghost" size="icon-sm" onClick={close} aria-label="Close chat" title="Close (Esc)">
            <XIcon />
          </Button>
        </div>
      </header>
      <div className="min-h-0 flex-1">
        <Thread />
      </div>
    </aside>
  );
}
