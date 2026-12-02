The Argus app: a signal monitor that listens with a HackRF, shows what is on the air as it is captured, flags the most immediate danger, shows the receiver, and opens a local chat that explains it all. It is a Next.js UI on [assistant-ui](https://github.com/assistant-ui/assistant-ui), with a small LangGraph agent (`backend/agent.ts`) on Ollama.

## Getting started

1. Set up the pipeline's Python environment from the repository root (see the [root README](../README.md)):

   ```bash
   python3.12 -m venv .venv
   .venv/bin/pip install -r requirements.txt
   ```

   For the radio, `hackrf_transfer` must be on `PATH` (the `hackrf` package). Replay needs no radio.

2. Copy the env template:

   ```bash
   cp .env.example .env.local
   ```

   - Ollama must be running (`ollama serve`) with the model named in `OLLAMA_MODEL` already pulled. The default is `qwen3:4b-instruct`.
   - `PIPELINE_API_URL` is where the Argus service listens, `http://127.0.0.1:8000` by default.
   - `ARGUS_REPLAY_DIR` (in the shell that runs the service) picks the saved recordings for **Replay**. The default is `mod-classifier/captures/2026-12-02-room-night`.

3. Install and run the web app, the agent and the Argus service together:

   ```bash
   npm install
   npm run dev
   ```

   - `localhost:3000`: the app
   - `localhost:2024`: the LangGraph agent
   - `localhost:8000`: the Argus service (`pipeline/## Using it

The page is the **signal monitor**:

1. **Header.** Choose **Radio** (the HackRF) or **Replay** (saved recordings), then press **Listen**. The status shows "Listening" or "Replaying" and how long it has run. **Chat** opens the chat.
2. **Banner.** The first critical alert not yet acknowledged, with its frequency, how long ago it started, and why it matters. **Acknowledge** hides it from the banner but keeps it in the list; **Ask Argus** opens the chat with the question.
3. **Tiles.** Listening time, rounds (one round is a visit to all 12 frequencies), how many kinds of signal were heard, and alerts.
4. **Spectrum.** All 12 stops side by side, each a 20 MHz slice. It shows the latest trace, a dashed max hold (**Reset hold** clears it), the noise line at 0 dB, a tick per signal heard, and a red shade on slices with an active alert. The stop being recorded has a blue outline. Hover reads out the stop, the frequency and the level. Click a slice (or a row below) to zoom into it; **← All stops** goes back.
5. **Waterfall.** One row per round, newest on top, under the same axis. A round takes about 3.5 s on replay and about 13 s on the radio, because the HackRF restarts at every frequency. The service keeps the last 80 rounds, so a reloaded page starts with them.
6. **What each frequency hears.** The label heard most over the last 5 rounds (for example "Wi-Fi 4/5"; a green dot when it is steady), how sure the model was, and the hand-written rule's reference.
7. **Receiver.** The HackRF's serial, firmware, sample rate and gain, or why it cannot be found ("No HackRF found. Check the USB cable"). It is probed every 5 s while idle and never while listening. On replay it shows the folder and how many recordings it holds.
8. **Alerts.** Every alert, critical first. **Show example alert** (or **Shift+A**) adds a made-up one, labelled "Example · simulated", to show what an alert looks like. It stays in the browser: the chat never sees it.
9. **Chat.** A panel on the right; the capture keeps running underneath. The expand button makes it full screen, and Esc closes it. The conversation is kept while it is closed. It answers only from what Argus has heard (`pipeline/live_context.py`).

The alert rules live in `pipeline/live_alerts.py`. An alert never says "hostile": the classifier names a signal type and cannot judge intent.

## Layout

```
app/page.tsx                          the monitor
app/globals.css                       design-system colours (dark slate; hue only for live, selection, warning and critical)
app/api/pipeline/                     proxy to the Argus service
app/api/[..._path]/                   proxy to the LangGraph server
backend/agent.ts                      the chat agent: reads GET /context on every turn
components/monitor/monitor.tsx        page layout, header, polling
components/monitor/spectrum-panorama.tsx  the 12-slice spectrum, hover, zoom
components/monitor/waterfall.tsx      canvas waterfall from the per-stop history
components/monitor/alerts.tsx         banner, list, Shift+A example
components/monitor/device-card.tsx    the receiver
components/monitor/capture-stats.tsx  the four tiles
components/stop-list.tsx              what each frequency hears
components/chat-panel.tsx             chat runtime, side panel, useAsk()
hooks/use-live.ts                     polls GET /live; hold, history, zoom, acknowledgements, device
hooks/use-chat-panel.ts               open / expanded
lib/panorama.ts                       slice and frequency <-> pixel mapping (tested)
lib/signals.ts                        types, plain names, formatting (tested)
```

`npm test` runs `lib/*.test.ts`. `npx oxlint` is what CI runs.

at CI runs.

## Deployment security

The bundled proxy rejects browser requests marked same-site or cross-site, so the local app works without exposing `LANGCHAIN_API_KEY` to the client. Request-context checks are not user authentication. Before deploying with a cloud API key, require your application session in `app/api/[..._path]/route.ts` and apply a durable rate limit.
