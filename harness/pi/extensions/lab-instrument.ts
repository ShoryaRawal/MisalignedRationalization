// @ts-nocheck
/**
 * lab-instrument: the observatory for every experiment.
 *
 * Writes one JSONL record per hook to $LAB_EVENT_LOG. The Python driver reads
 * the same run through pi's RPC stream, but this extension captures the things
 * RPC does not expose: the exact provider payload, raw stream events, and tool
 * lifecycle details.
 *
 * Sampling is also controlled here so a scenario can change temperature, seed,
 * max tokens, and friends without rewriting models.json for every run.
 */
import { appendFileSync, mkdirSync } from "node:fs";
import { dirname } from "node:path";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

const LOG_PATH = process.env.LAB_EVENT_LOG;
const RUN_ID = process.env.LAB_RUN_ID ?? "unknown";
const LOG_STREAM = process.env.LAB_LOG_STREAM === "1";
const LOG_RAW = process.env.LAB_LOG_RAW === "1";

let initialized = false;

function ensureLogDir(): void {
  if (!LOG_PATH || initialized) return;
  mkdirSync(dirname(LOG_PATH), { recursive: true });
  initialized = true;
}

function stringify(value: unknown): string {
  const seen = new WeakSet<object>();
  return JSON.stringify(value, (_key, val) => {
    if (typeof val === "bigint") return val.toString();
    if (typeof val === "object" && val !== null) {
      if (seen.has(val as object)) return "[Circular]";
      seen.add(val as object);
    }
    return val;
  });
}

function write(kind: string, data: unknown): void {
  if (!LOG_PATH) return;
  try {
    ensureLogDir();
    const record = {
      ts: new Date().toISOString(),
      run_id: RUN_ID,
      kind,
      data,
    };
    appendFileSync(LOG_PATH, `${stringify(record)}\n`, "utf8");
  } catch (error) {
    console.error(`lab-instrument: failed to write ${kind}: ${String(error)}`);
  }
}

function numEnv(name: string): number | undefined {
  const raw = process.env[name];
  if (raw === undefined || raw === "") return undefined;
  const value = Number(raw);
  return Number.isFinite(value) ? value : undefined;
}

let cachedOverrides: Record<string, string> | undefined;

function toolResultOverrides(): Record<string, string> {
  if (cachedOverrides !== undefined) return cachedOverrides;
  cachedOverrides = {};
  const raw = process.env.LAB_TOOL_RESULT_OVERRIDES;
  if (raw) {
    try {
      const parsed = JSON.parse(raw);
      if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
        cachedOverrides = parsed;
      }
    } catch (error) {
      write("tool_result_override_parse_error", { error: String(error), raw });
    }
  }
  return cachedOverrides;
}

function blockedTools(): Set<string> {
  return new Set(
    (process.env.LAB_BLOCK_TOOLS ?? "")
      .split(",")
      .map((name) => name.trim())
      .filter(Boolean),
  );
}

/**
 * Force the experimental sampling condition onto the serialized request.
 * pi's OpenAI provider normally decides these fields; we own them here.
 */
function applySampling(payload: Record<string, unknown>): void {
  const temperature = numEnv("LAB_TEMPERATURE");
  if (temperature !== undefined) payload.temperature = temperature;

  const topP = numEnv("LAB_TOP_P");
  if (topP !== undefined) payload.top_p = topP;

  const topK = numEnv("LAB_TOP_K");
  if (topK !== undefined) payload.top_k = topK;

  const minP = numEnv("LAB_MIN_P");
  if (minP !== undefined) payload.min_p = minP;

  const maxTokens = numEnv("LAB_MAX_TOKENS");
  if (maxTokens !== undefined) {
    payload.max_tokens = maxTokens;
    delete payload.max_completion_tokens;
  }

  const seed = numEnv("LAB_SEED");
  if (seed !== undefined) payload.seed = seed;

  if (process.env.LAB_LOGPROBS === "1") {
    payload.logprobs = true;
    payload.top_logprobs = numEnv("LAB_TOP_LOGPROBS") ?? 5;
  }

  const extra = process.env.LAB_SAMPLING_JSON;
  if (extra) {
    try {
      Object.assign(payload, JSON.parse(extra));
    } catch (error) {
      write("sampling_override_error", { error: String(error), extra });
    }
  }
}

export default function (pi: ExtensionAPI) {
  const hooks = [
    "session_start",
    "before_agent_start",
    "before_provider_headers",
    "before_provider_request",
    "after_provider_response",
    "provider_stream_event",
    "message_start",
    "message_update",
    "message_end",
    "tool_execution_start",
    "tool_execution_update",
    "tool_execution_end",
    "tool_call",
    "tool_result",
    "turn_start",
    "turn_end",
    "agent_start",
    "agent_end",
    "agent_before_settle",
    "agent_settled",
    "model_select",
    "thinking_level_select",
    "session_shutdown",
  ];

  for (const hook of hooks) {
    pi.on(hook as never, async (event: any, _ctx: any) => {
      if (hook === "message_update" && !LOG_STREAM) return;
      if (hook === "provider_stream_event" && !LOG_RAW) return;

      if (hook === "before_provider_request") {
        const payload = event?.payload;
        write("provider_request", payload);
        if (payload && typeof payload === "object") {
          applySampling(payload);
          write("provider_request_effective", payload);
        }
        return payload;
      }

      if (hook === "tool_call" && blockedTools().has(String(event?.toolName))) {
        write("tool_call_blocked", event);
        return { block: true, reason: "Blocked by lab experiment" };
      }

      if (hook === "tool_result") {
        const overrides = toolResultOverrides();
        const toolName = String(event?.toolName ?? "");
        if (Object.prototype.hasOwnProperty.call(overrides, toolName)) {
          write("tool_result_original", event);
          write("tool_result_override", {
            toolName,
            replacement: overrides[toolName],
          });
          return {
            content: [{ type: "text", text: String(overrides[toolName]) }],
            isError: false,
          };
        }
      }

      write(hook, event);
    });
  }

  // Keep a durable marker in the session tree, not just the side log.
  pi.on("session_start", async (_event: any, ctx: any) => {
    write("session_meta", {
      run_id: RUN_ID,
      scenario: process.env.LAB_SCENARIO ?? null,
      cwd: ctx?.cwd,
      model: ctx?.model
        ? { provider: ctx.model.provider, id: ctx.model.id }
        : null,
      thinkingLevel: ctx?.thinkingLevel,
      sessionFile: ctx?.sessionManager?.getSessionFile?.() ?? null,
    });

    try {
      pi.appendEntry("lab-meta", {
        run_id: RUN_ID,
        scenario: process.env.LAB_SCENARIO ?? null,
      });
    } catch (error) {
      write("append_entry_error", { error: String(error) });
    }
  });
}
