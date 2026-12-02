"use client";

import { create } from "zustand";

/** The chat side panel: closed, open on the right, or expanded to the whole screen. */
type ChatPanelState = {
  open: boolean;
  expanded: boolean;
  /** Argus said something while the panel was closed (a dot on the Chat button). */
  unread: boolean;
  show: () => void;
  close: () => void;
  toggleExpanded: () => void;
  markUnread: () => void;
};

export const useChatPanel = create<ChatPanelState>((set, get) => ({
  open: false,
  expanded: false,
  unread: false,
  show: () => set({ open: true, unread: false }),
  close: () => set({ open: false, expanded: false }),
  toggleExpanded: () => set({ expanded: !get().expanded, open: true, unread: false }),
  markUnread: () => set({ unread: !get().open }),
}));
