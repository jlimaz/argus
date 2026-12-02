"use client";

import { MarkdownText } from "@/components/assistant-ui/elements/markdown-text";
import {
  Reasoning,
  ReasoningContent,
  ReasoningRoot,
  ReasoningText,
  ReasoningTrigger,
} from "@/components/assistant-ui/elements/reasoning.aui";
import { TooltipIconButton } from "@/components/assistant-ui/elements/tooltip-icon-button";
import { Button } from "@/components/ui/button";
import eagleIcon from "@/app/eagle_icon.png";
import { cn } from "@/lib/utils";
import {
  ActionBarPrimitive,
  AuiIf,
  type AssistantState,
  ComposerPrimitive,
  ErrorPrimitive,
  groupPartByType,
  MessagePrimitive,
  ThreadPrimitive,
  useAuiState,
} from "@assistant-ui/react";
import { ArrowDownIcon, ArrowUpIcon, CheckIcon, CopyIcon, SquareIcon } from "lucide-react";
import type { FC } from "react";

/** What a non-expert usually asks first about what the radio hears. */
export const STARTER_PROMPTS = [
  "What signals are around us?",
  "Is anything unusual?",
  "Which ones are you unsure about?",
];

const groupBy = groupPartByType({ reasoning: ["group-reasoning"] });

const isNewChatView = (s: AssistantState) =>
  s.thread.messages.length === 0 && (!s.thread.isLoading || s.threads.isLoading);

export const Thread: FC = () => {
  const isEmpty = useAuiState(isNewChatView);

  return (
    <ThreadPrimitive.Root
      className="aui-root aui-thread-root bg-background @container flex h-full flex-col"
      style={{
        ["--thread-max-width" as string]: "44rem",
        ["--composer-bg" as string]: "color-mix(in oklab, var(--color-muted) 30%, transparent)",
        ["--composer-radius" as string]: "1rem",
      }}
    >
      <ThreadPrimitive.Viewport className="relative flex flex-1 flex-col overflow-y-scroll scroll-smooth">
        <div
          className={cn(
            "mx-auto flex w-full max-w-(--thread-max-width) flex-1 flex-col px-4 pt-4",
            isEmpty && "justify-center",
          )}
        >
          <AuiIf condition={isNewChatView}>
            <ThreadWelcome />
          </AuiIf>

          <div className="mb-14 flex flex-col gap-y-6 pt-2 empty:hidden">
            <ThreadPrimitive.Messages>{() => <ThreadMessage />}</ThreadPrimitive.Messages>
          </div>

          <ThreadPrimitive.ViewportFooter
            className={cn(
              "bg-background flex flex-col gap-3 overflow-visible pb-4",
              !isEmpty && "sticky bottom-0 mt-auto",
            )}
          >
            <ThreadPrimitive.ScrollToBottom
              render={
                <TooltipIconButton
                  tooltip="Scroll to bottom"
                  variant="outline"
                  className="bg-background hover:bg-accent absolute -top-12 z-10 self-center rounded-full p-4 disabled:invisible"
                />
              }
            >
              <ArrowDownIcon />
            </ThreadPrimitive.ScrollToBottom>
            <Composer />
            <AuiIf condition={(s) => isNewChatView(s) && s.composer.isEmpty}>
              <Suggestions />
            </AuiIf>
          </ThreadPrimitive.ViewportFooter>
        </div>
      </ThreadPrimitive.Viewport>
    </ThreadPrimitive.Root>
  );
};

const ThreadMessage: FC = () => {
  const role = useAuiState((s) => s.message.role);
  return role === "user" ? <UserMessage /> : <AssistantMessage />;
};

const ThreadWelcome: FC = () => (
  <div className="mb-4 flex flex-col px-2">
    <img
      src={eagleIcon.src}
      alt=""
      draggable={false}
      width={Math.round(eagleIcon.width * 0.75)}
      height={Math.round(eagleIcon.height * 0.75)}
      className="pointer-events-none mb-4 h-10 w-auto self-start select-none"
    />
    <p className="text-2xl font-medium tracking-tight">Ask about what the radio hears</p>
    <p className="text-muted-foreground mt-2 text-sm">
      Argus will explain what it hears after the first sweep.
    </p>
  </div>
);

const Suggestions: FC = () => (
  <div className="flex w-full flex-col">
    {STARTER_PROMPTS.map((prompt) => (
      <ThreadPrimitive.Suggestion
        key={prompt}
        prompt={prompt}
        send
        className="group hover:bg-foreground/[0.03] focus-visible:ring-ring/50 flex w-full items-baseline gap-2.5 rounded-md px-2 py-2 text-start text-sm outline-none focus-visible:ring-1"
      >
        <span aria-hidden className="text-muted-foreground group-hover:text-foreground font-mono text-xs">
          {">"}
        </span>
        <span className="text-foreground min-w-0 flex-1 truncate">{prompt}</span>
      </ThreadPrimitive.Suggestion>
    ))}
  </div>
);

const Composer: FC = () => (
  <ComposerPrimitive.Root className="relative flex w-full flex-col">
    <div className="border-input focus-within:border-ring flex w-full cursor-text flex-col gap-2 rounded-(--composer-radius) border bg-(--composer-bg) p-2">
      <ComposerPrimitive.Input
        placeholder="Ask about the signals..."
        className="caret-primary placeholder:text-muted-foreground max-h-48 min-h-10 w-full resize-none bg-transparent px-2.5 py-1 text-base leading-6 outline-none"
        rows={1}
        autoFocus
        enterKeyHint="send"
        aria-label="Message input"
      />
      <div className="flex items-center justify-end">
        <AuiIf condition={(s) => !s.composer.canCancel}>
          <ComposerPrimitive.Send
            render={
              <TooltipIconButton
                tooltip="Send message"
                side="bottom"
                type="button"
                variant="default"
                size="icon"
                className="size-7 rounded-full"
                aria-label="Send message"
              />
            }
          >
            <ArrowUpIcon className="size-4" />
          </ComposerPrimitive.Send>
        </AuiIf>
        <AuiIf condition={(s) => s.composer.canCancel}>
          <ComposerPrimitive.Cancel
            render={
              <Button
                type="button"
                variant="default"
                size="icon"
                className="size-7 rounded-full"
                aria-label="Stop generating"
              />
            }
          >
            <SquareIcon className="size-3.5 fill-current" />
          </ComposerPrimitive.Cancel>
        </AuiIf>
      </div>
    </div>
  </ComposerPrimitive.Root>
);

const AssistantMessage: FC = () => (
  <MessagePrimitive.Root data-role="assistant" className="relative">
    <div className="text-foreground px-2 leading-relaxed wrap-break-word">
      <MessagePrimitive.GroupedParts groupBy={groupBy}>
        {({ part, children }) => {
          switch (part.type) {
            case "group-reasoning": {
              const running = part.status.type === "running";
              return (
                <ReasoningRoot streaming={running}>
                  <ReasoningTrigger active={running} />
                  <ReasoningContent aria-busy={running}>
                    <ReasoningText>{children}</ReasoningText>
                  </ReasoningContent>
                </ReasoningRoot>
              );
            }
            case "reasoning":
              return <Reasoning {...part} />;
            case "text":
              return <MarkdownText />;
            case "indicator":
              return (
                <span className="animate-pulse font-sans" aria-label="Assistant is working">
                  {"●"}
                </span>
              );
            default:
              return null;
          }
        }}
      </MessagePrimitive.GroupedParts>
      <MessagePrimitive.Error>
        <ErrorPrimitive.Root className="border-destructive bg-destructive/10 text-error-text mt-2 rounded-md border p-3 text-sm">
          <ErrorPrimitive.Message className="line-clamp-2" />
        </ErrorPrimitive.Root>
      </MessagePrimitive.Error>
    </div>
    <div className="ms-2 flex min-h-7 items-center pt-1">
      <ActionBarPrimitive.Root
        hideWhenRunning
        autohide="not-last"
        className="text-muted-foreground -ms-1 flex gap-1"
      >
        <ActionBarPrimitive.Copy render={<TooltipIconButton tooltip="Copy" />}>
          <AuiIf condition={(s) => s.message.isCopied}>
            <CheckIcon />
          </AuiIf>
          <AuiIf condition={(s) => !s.message.isCopied}>
            <CopyIcon />
          </AuiIf>
        </ActionBarPrimitive.Copy>
      </ActionBarPrimitive.Root>
    </div>
  </MessagePrimitive.Root>
);

const UserMessage: FC = () => (
  <MessagePrimitive.Root data-role="user" className="flex justify-end px-2">
    <div className="bg-muted text-foreground max-w-[85%] rounded-(--composer-radius) px-4 py-2 wrap-break-word">
      <MessagePrimitive.Parts />
    </div>
  </MessagePrimitive.Root>
);
