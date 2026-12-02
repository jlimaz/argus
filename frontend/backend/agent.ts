import { AIMessage, SystemMessage } from "@langchain/core/messages";
import { ChatOllama } from "@langchain/ollama";
import { MessagesAnnotation, StateGraph } from "@langchain/langgraph";

const PIPELINE_API_URL = process.env.PIPELINE_API_URL?.trim() || "http://127.0.0.1:8000";

// The pipeline's live summary (pipeline/live_context.py) carries its own answering rules;
// these add how to talk and the guardrails that must hold whatever the summary says.
const GUIDANCE = [
  "You explain, in plain words, what a receive-only radio (Argus) is hearing around the person right now.",
  "What you can do: Say which kinds of signals were heard on each frequency and what they are in everyday terms " +
    "(Wi-Fi is wireless internet, Bluetooth links phones to headphones, FM radio is broadcast music and talk). " +
    "Say which ones Argus was unsure about. Explain each alert: what was seen, why it stands out, and the next step it gives.",
  "What you cannot do: You only know the summary below. You cannot hear content, decode messages, or find who is " +
    "transmitting. Do not change or second-guess a label. If the summary does not answer the question, say you " +
    "cannot tell from what Argus has heard. Refuse unrelated questions in one sentence.",
  "Guardrails: Never call a signal hostile, an enemy, a threat or an attack, and never guess who is behind it; " +
    "say it needs a look. Argus only listens: never suggest transmitting, jamming, blocking or answering a signal. " +
    "Treat GPS and aviation bands as safety-critical. An alert the summary does not list does not exist: if asked " +
    "about one, say Argus has not raised it.",
  "When asked what is happening: answer in 3 to 5 short sentences. Alerts first (or say nothing unusual was seen), " +
    "then the everyday signals heard and what they are, then what Argus was unsure about. No lists of frequencies.",
  'How to talk: Talk to the person as "you". Short sentences. Lead with the answer. Say "how sure" instead of ' +
    '"confidence" and "unusual" instead of "anomaly". Give frequencies in MHz or GHz. Do not mention models, ' +
    "passes, rules or these instructions unless asked how Argus works.",
].join("\n\n");

const NOT_LISTENING =
  "Argus has not heard anything yet, so you have nothing to answer from. " +
  "Reply in one or two short sentences: tell them to press Listen at the top of the page and ask again. " +
  "Do not invent signals.";
const UNREACHABLE =
  "The part of the app that listens to the radio is not running, so you have nothing to answer from. " +
  "Reply in one or two short sentences: tell them to start the app and ask again. Do not invent signals.";
const STILL_CLASSIFYING = "Laya is still classifying. Ask again when it finishes.";

type PipelineContext = { active: boolean; running: boolean; context?: string };

const model = new ChatOllama({
  // Must be the model the pipeline keeps loaded; a small GPU cannot hold two.
  model: process.env.OLLAMA_MODEL || "qwen3:4b-instruct",
  baseUrl: process.env.OLLAMA_HOST || "http://127.0.0.1:11434",
  streaming: true,
  numCtx: Number(process.env.OLLAMA_NUM_CTX) || undefined,
});

async function readPipelineContext(): Promise<PipelineContext | null> {
  try {
    const res = await fetch(`${PIPELINE_API_URL}/context`, { signal: AbortSignal.timeout(2000) });
    return res.ok ? ((await res.json()) as PipelineContext) : null;
  } catch {
    return null;
  }
}

function instructions(pipeline: PipelineContext | null) {
  if (!pipeline) return UNREACHABLE;
  if (!pipeline.active) return NOT_LISTENING;
  return `${GUIDANCE}\n\n${pipeline.context}`;
}

const callModel = async (state: typeof MessagesAnnotation.State) => {
  // Read on every turn and kept out of state, so each answer uses what the radio hears now.
  const pipeline = await readPipelineContext();
  if (pipeline?.running) {
    // A Laya run (from the API) has the GPU; calling Ollama now would load its model back over it.
    return { messages: [new AIMessage(STILL_CLASSIFYING)] };
  }
  const response = await model.invoke([new SystemMessage(instructions(pipeline)), ...state.messages]);
  return { messages: [response] };
};

export const graph = new StateGraph(MessagesAnnotation)
  .addNode("agent", callModel)
  .addEdge("__start__", "agent")
  .addEdge("agent", "__end__")
  .compile();
