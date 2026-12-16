/**
 * Translators between OpenAI Responses API and the two other public
 * formats auth2api exposes (OpenAI Chat Completions and Anthropic
 * Messages). These exist so providers whose upstream is the OpenAI
 * Responses API natively (currently codex) can serve `/v1/chat/completions`
 * and `/v1/messages` requests without going through anthropic as an
 * intermediate hop.
 *
 * The translators are deliberately "good enough for common cases":
 * text content, single/multi-turn messages, system/instructions,
 * temperature/top_p/max_tokens, response_format, basic tool calls,
 * reasoning_effort/thinking. Esoteric Responses-only fields (state via
 * previous_response_id, vector stores, hosted file inputs, etc.) are
 * intentionally not translated — they have no Chat or Messages analog.
 */
import { v4 as uuidv4 } from "uuid";
import { extractUsage } from "../accounts/manager";
import { UnsupportedRequest } from "./unsupported";

function compactUuid(): string {
  return uuidv4().replace(/-/g, "");
}

/** What went wrong, from a `response.failed` or a bare `error` event. */
export function streamError(data: any): {
  code?: string;
  type?: string;
  message: string;
} {
  const { code, message } = data ?? {};
  const error = data?.response?.error ?? data?.error ?? { code, message };
  return typeof error === "string"
    ? { message: error }
    : { ...error, message: error.message || "Upstream error" };
}

/**
 * A Responses `usage` in Anthropic's terms, whose input_tokens leaves out what
 * came from the cache; OpenAI's includes it.
 */
function anthropicUsage(usage: any) {
  const u = extractUsage({ usage });
  return {
    input_tokens: u.inputTokens - u.cacheReadInputTokens,
    cache_creation_input_tokens: 0,
    cache_read_input_tokens: u.cacheReadInputTokens,
    output_tokens: u.outputTokens,
  };
}

function chatUsage(usage: any) {
  const u = extractUsage({ usage });
  return {
    prompt_tokens: u.inputTokens,
    completion_tokens: u.outputTokens,
    total_tokens: u.inputTokens + u.outputTokens,
    prompt_tokens_details: { cached_tokens: u.cacheReadInputTokens },
    completion_tokens_details: { reasoning_tokens: u.reasoningOutputTokens },
  };
}

// The least max_output_tokens the Responses API takes.
const MIN_OUTPUT_TOKENS = 16;
/** Room for reasoning that a client did not ask for, so did not allow for. */
export const UNASKED_REASONING_TOKENS = 16384;

/**
 * A Chat or Messages client's token limit, as max_output_tokens. These models
 * reason unasked, and that counts too: without room for it, a small limit
 * would come back as no answer at all. A client that set the effort itself,
 * be it to none, has the same reckoning in its own API: its limit stands.
 */
function outputLimit(limit: number, effort: string | undefined): number {
  return Math.max(
    MIN_OUTPUT_TOKENS,
    effort ? limit : limit + UNASKED_REASONING_TOKENS,
  );
}

function effortFromBudget(budgetTokens: number): "low" | "medium" | "high" {
  if (budgetTokens <= 4096) return "low";
  if (budgetTokens <= 16384) return "medium";
  return "high";
}

function extractText(content: unknown): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content
    .map((part: any) => {
      if (typeof part === "string") return part;
      if (part?.type === "text") return part.text || "";
      if (part?.type === "output_text") return part.text || "";
      return "";
    })
    .join("");
}

// ─────────────────────────────────────────────────────────────────────
// 1. OpenAI Chat Completions request → OpenAI Responses request
// ─────────────────────────────────────────────────────────────────────

function chatParts(parts: any[], role: string): any[] {
  const textType = role === "assistant" ? "output_text" : "input_text";
  return parts.flatMap((part: any) => {
    if (typeof part === "string") return [{ type: textType, text: part }];
    switch (part?.type) {
      case "text":
        return [{ type: textType, text: part.text }];
      case "image_url": {
        const { url, detail } = part.image_url ?? {};
        if (!url) return [];
        return [
          { type: "input_image", image_url: url, ...(detail && { detail }) },
        ];
      }
      case "file": {
        const { filename, file_data } = part.file ?? {};
        if (!file_data) {
          throw new UnsupportedRequest(
            "a file must come as file_data: this gateway stores no files",
          );
        }
        return [{ type: "input_file", filename, file_data }];
      }
      case "refusal":
        return [{ type: textType, text: part.refusal }];
      case "input_text":
      case "output_text":
      case "input_image":
      case "input_file":
        return [part];
      default:
        throw new UnsupportedRequest(`cannot pass on a ${part?.type} part`);
    }
  });
}

/** No field of the Responses API stops a reply at a given text. */
function refuseStops(stops: string | string[] | null | undefined): void {
  if (!stops?.length) return;
  throw new UnsupportedRequest(
    "gpt models take no stop sequences: ask a claude model for them",
  );
}

export function chatToResponsesRequest(body: any): any {
  refuseStops(body.stop);
  const out: any = {
    model: body.model,
    stream: !!body.stream,
  };

  if (body.temperature !== undefined) out.temperature = body.temperature;
  if (body.top_p !== undefined) out.top_p = body.top_p;
  const maxTokens = body.max_completion_tokens ?? body.max_tokens;
  if (maxTokens) {
    out.max_output_tokens = outputLimit(maxTokens, body.reasoning_effort);
  }
  if (body.user) out.user = body.user;

  if (body.reasoning_effort) {
    out.reasoning = { effort: body.reasoning_effort };
  }

  if (body.response_format) {
    const fmt = body.response_format;
    if (fmt.type === "json_object") {
      out.text = { format: { type: "json_object" } };
    } else if (fmt.type === "json_schema" && fmt.json_schema) {
      out.text = {
        format: {
          type: "json_schema",
          name: fmt.json_schema.name,
          schema: fmt.json_schema.schema,
          // Off unless asked for in Chat; on by default in Responses, where
          // it refuses any schema not written for it.
          strict: fmt.json_schema.strict ?? false,
        },
      };
    }
  }

  // tools: Chat shape `{type:"function", function:{name, description, parameters}}`
  // becomes Responses shape `{type:"function", name, description, parameters}`.
  if (Array.isArray(body.tools)) {
    out.tools = body.tools
      .filter((t: any) => t?.type === "function" && t.function)
      .map((t: any) => ({
        type: "function",
        name: t.function.name,
        description: t.function.description,
        parameters: t.function.parameters,
        // As for json_schema: by default Responses would make every optional
        // argument required, and the model would fill it with a guess.
        strict: t.function.strict ?? false,
      }));
  }
  if (body.tool_choice?.function?.name) {
    out.tool_choice = {
      type: "function",
      name: body.tool_choice.function.name,
    };
  } else if (body.tool_choice) {
    out.tool_choice = body.tool_choice;
  }
  if (body.parallel_tool_calls === false) out.parallel_tool_calls = false;

  // messages → input + (optionally) instructions.
  // System messages are concatenated and lifted into `instructions`.
  // tool messages become `function_call_output` items, assistant tool_calls
  // become `function_call` items.
  const inputItems: any[] = [];
  const systemTexts: string[] = [];

  for (const msg of body.messages || []) {
    const role = msg.role;
    if (role === "system" || role === "developer") {
      const t = extractText(msg.content);
      if (t) systemTexts.push(t);
      continue;
    }

    if (role === "tool") {
      inputItems.push({
        type: "function_call_output",
        call_id: msg.tool_call_id,
        output: Array.isArray(msg.content)
          ? chatParts(msg.content, "user")
          : String(msg.content ?? ""),
      });
      continue;
    }

    if (
      role === "assistant" &&
      Array.isArray(msg.tool_calls) &&
      msg.tool_calls.length
    ) {
      const text = extractText(msg.content);
      if (text) {
        inputItems.push({
          role: "assistant",
          content: [{ type: "output_text", text }],
        });
      }
      for (const tc of msg.tool_calls) {
        inputItems.push({
          type: "function_call",
          call_id: tc.id,
          name: tc.function?.name || "",
          arguments: tc.function?.arguments || "{}",
        });
      }
      continue;
    }

    // Plain user / assistant / function (legacy) message.
    const content = msg.content ?? msg.refusal;
    if (typeof content === "string") {
      inputItems.push({ role, content });
    } else if (Array.isArray(content)) {
      const parts = chatParts(content, role);
      if (parts.length) inputItems.push({ role, content: parts });
    }
  }

  if (systemTexts.length) {
    out.instructions = systemTexts.join("\n\n");
  }
  out.input = inputItems;
  return out;
}

// ─────────────────────────────────────────────────────────────────────
// 2. Anthropic Messages request → OpenAI Responses request
// ─────────────────────────────────────────────────────────────────────

/** The effort a Messages request asks for, if it says; else the model's own. */
function anthropicEffort(body: any): string | undefined {
  if (body.thinking?.type === "disabled") return "none";
  if (body.output_config?.effort) return body.output_config.effort;
  if (body.thinking?.type === "enabled") {
    return effortFromBudget(body.thinking.budget_tokens || 12000);
  }
  return undefined;
}

/**
 * Whether OpenAI's strict mode may take a schema. It guarantees the form of
 * the answer, as Anthropic does, but refuses much that Anthropic allows: a
 * property that may be left out above all. The rest is for it to say (see
 * loosened).
 */
function fitsStrict(schema: any): boolean {
  if (!schema || typeof schema !== "object") return true;
  if (schema.properties || [schema.type].flat().includes("object")) {
    const required = [schema.required].flat();
    const all = Object.keys(schema.properties ?? {});
    if (schema.additionalProperties !== false) return false;
    if (!all.every((name) => required.includes(name))) return false;
  }
  return Object.values(schema).every(fitsStrict);
}

/**
 * A translated request whose schemas are followed rather than enforced, for
 * when OpenAI refuses one as not written for its strict mode. Null when
 * nothing in it was enforced.
 */
export function loosened(body: any): any {
  let enforced = false;
  const loose = (part: any) => {
    if (!part?.strict) return part;
    enforced = true;
    return { ...part, strict: false };
  };
  const text = body.text && { ...body.text, format: loose(body.text.format) };
  const tools = body.tools?.map(loose);
  return enforced ? { ...body, text, tools } : null;
}

function anthropicTool(tool: any): any {
  if (/^web_search_/.test(tool.type ?? "")) {
    const { allowed_domains, user_location } = tool;
    return {
      type: "web_search",
      ...(allowed_domains && { filters: { allowed_domains } }),
      ...(user_location && { user_location }),
    };
  }
  // Anthropic's other ready-made tools (bash_…, text_editor_…, web_fetch_…)
  // come as a name whose meaning only Claude knows.
  if (tool.type && tool.type !== "custom") {
    throw new UnsupportedRequest(
      `the ${tool.type} tool is Anthropic's own: ask a claude model for it`,
    );
  }
  return {
    type: "function",
    name: tool.name,
    description: tool.description,
    parameters: tool.input_schema || { type: "object", properties: {} },
    // Responses would otherwise make every optional argument required, and
    // the model would fill it with a guess.
    strict: !!tool.strict && fitsStrict(tool.input_schema),
  };
}

// The reasoning of whoever answered before, and what their vendor's own tools
// did on its side. The answer that came of them is there as well.
const LEFT_OUT =
  /^((redacted_)?thinking|(server|mcp)_tool_use|\w+_tool_result)$/;

/** One block of a message, as the parts of content that say the same. */
function anthropicPart(block: any, role: string): any[] {
  const source = block?.source ?? {};
  const inputText = (...lines: (string | undefined)[]) => {
    const text = lines.filter(Boolean).join("\n");
    return text ? [{ type: "input_text", text }] : [];
  };
  if (block?.citations?.enabled) {
    throw new UnsupportedRequest(
      "gpt models cite no documents: ask a claude model for citations",
    );
  }
  switch (block?.type) {
    case "text":
      return [
        {
          type: role === "assistant" ? "output_text" : "input_text",
          text: block.text || "",
        },
      ];
    case "image": {
      const url = source.url ?? dataUrl(source, "image/png");
      if (url) return [{ type: "input_image", image_url: url }];
      break;
    }
    case "document": {
      const { title, context } = block;
      if (source.type === "text") {
        return inputText(title, context, source.data);
      }
      if (source.type === "url") {
        const file = { type: "input_file", file_url: source.url };
        return [...inputText(title, context), file];
      }
      const file_data = dataUrl(source, "application/pdf");
      if (file_data) {
        const filename = title || "document.pdf";
        const file = { type: "input_file", filename, file_data };
        return [...inputText(context), file];
      }
      break;
    }
    case "search_result": {
      const found = (block.content ?? []).map((c: any) => c.text);
      return inputText(block.title, block.source, ...found);
    }
    default:
      if (LEFT_OUT.test(block?.type)) return [];
  }
  const from = source.type ? ` of source type ${source.type}` : "";
  throw new UnsupportedRequest(`cannot pass on a ${block?.type} block${from}`);
}

/** What a tool returned. OpenAI has no field to say that it failed. */
function toolOutput({ content, is_error }: any): string | any[] {
  const failed = is_error ? "Error: " : "";
  if (!Array.isArray(content)) return failed + String(content ?? "");
  const parts = content.flatMap((b: any) => anthropicPart(b, "user"));
  return failed ? [{ type: "input_text", text: failed }, ...parts] : parts;
}

function dataUrl(source: any, mediaType: string): string | undefined {
  if (!source.data) return undefined;
  return source.data.startsWith("data:")
    ? source.data
    : `data:${source.media_type || mediaType};base64,${source.data}`;
}

export function anthropicToResponsesRequest(body: any): any {
  refuseStops(body.stop_sequences);
  const out: any = {
    model: body.model,
    stream: !!body.stream,
  };

  const effort = anthropicEffort(body);
  if (effort) out.reasoning = { effort };
  if (body.max_tokens) {
    out.max_output_tokens = outputLimit(body.max_tokens, effort);
  }
  if (body.temperature !== undefined) out.temperature = body.temperature;
  if (body.top_p !== undefined) out.top_p = body.top_p;
  if (body.metadata?.user_id) out.user = body.metadata.user_id;

  // Anthropic `system` can be a string or [{type:"text", text}] array.
  if (body.system) {
    if (typeof body.system === "string") {
      out.instructions = body.system;
    } else if (Array.isArray(body.system)) {
      out.instructions = body.system
        .map((p: any) => (typeof p === "string" ? p : p?.text || ""))
        .join("\n\n");
    }
  }

  const format = body.output_config?.format ?? body.output_format;
  if (format?.type === "json_schema") {
    out.text = {
      format: {
        type: "json_schema",
        name: format.name || "output",
        schema: format.schema,
        strict: fitsStrict(format.schema),
      },
    };
  }

  if (Array.isArray(body.tools)) out.tools = body.tools.map(anthropicTool);
  const choice = body.tool_choice;
  if (choice) {
    if (choice.type === "any") out.tool_choice = "required";
    else if (choice.type === "tool") {
      out.tool_choice = { type: "function", name: choice.name };
    } else out.tool_choice = choice.type; // auto, none
    if (choice.disable_parallel_tool_use) out.parallel_tool_calls = false;
  }

  // messages[] → input[]
  // Anthropic messages can carry text / image / document / tool_use /
  // tool_result blocks; the last two are items of their own here.
  const inputItems: any[] = [];
  for (const msg of body.messages || []) {
    const role = msg.role;
    if (typeof msg.content === "string") {
      inputItems.push({ role, content: msg.content });
      continue;
    }
    if (!Array.isArray(msg.content)) continue;

    let parts: any[] = [];
    // Flush any preceding text before a tool item, to keep the order.
    const flush = () => {
      if (parts.length) inputItems.push({ role, content: parts });
      parts = [];
    };
    for (const block of msg.content) {
      if (block?.type === "tool_use") {
        flush();
        inputItems.push({
          type: "function_call",
          call_id: block.id,
          name: block.name,
          arguments: JSON.stringify(block.input || {}),
        });
      } else if (block?.type === "tool_result") {
        flush();
        inputItems.push({
          type: "function_call_output",
          call_id: block.tool_use_id,
          output: toolOutput(block),
        });
      } else {
        parts.push(...anthropicPart(block, role));
      }
    }
    flush();
  }
  out.input = inputItems;
  return out;
}

// ─────────────────────────────────────────────────────────────────────
// 3. Responses non-streaming response → OpenAI Chat Completions
// ─────────────────────────────────────────────────────────────────────

/** Why a reply with status "incomplete" was cut short, in each API's words. */
const isFiltered = (resp: any) =>
  resp?.incomplete_details?.reason === "content_filter";
const chatCutReason = (resp: any) =>
  isFiltered(resp) ? "content_filter" : "length";
const anthropicCutReason = (resp: any) =>
  isFiltered(resp) ? "refusal" : "max_tokens";

export function responsesToChatCompletion(resp: any, model: string): any {
  let textOut = "";
  let refusal = "";
  let reasoningOut = "";
  const toolCalls: any[] = [];

  for (const item of resp?.output || []) {
    if (item.type === "message" && Array.isArray(item.content)) {
      if (textOut) textOut += "\n\n"; // a second message: see responsesSSEToChat
      for (const c of item.content) {
        if (c?.type === "output_text" && c.text) textOut += c.text;
        if (c?.type === "refusal" && c.refusal) refusal += c.refusal;
      }
    } else if (item.type === "reasoning" && Array.isArray(item.summary)) {
      for (const s of item.summary) {
        if (s?.type === "summary_text" && s.text) reasoningOut += s.text;
      }
    } else if (item.type === "function_call") {
      toolCalls.push({
        id: item.call_id || item.id || `call_${compactUuid().slice(0, 24)}`,
        type: "function",
        function: {
          name: item.name,
          arguments: item.arguments || "{}",
        },
      });
    }
  }

  const message: any = {
    role: "assistant",
    content: textOut || (toolCalls.length || refusal ? null : ""),
  };
  if (refusal) message.refusal = refusal;
  if (reasoningOut) message.reasoning_content = reasoningOut;
  if (toolCalls.length) message.tool_calls = toolCalls;

  let finishReason: string = "stop";
  if (resp?.status === "incomplete") finishReason = chatCutReason(resp);
  else if (toolCalls.length) finishReason = "tool_calls";

  return {
    id: `chatcmpl-${compactUuid().slice(0, 24)}`,
    object: "chat.completion",
    created: resp?.created_at || Math.floor(Date.now() / 1000),
    model,
    system_fingerprint: `fp_${compactUuid().slice(0, 12)}`,
    choices: [
      {
        index: 0,
        message,
        finish_reason: finishReason,
        logprobs: null,
      },
    ],
    usage: chatUsage(resp?.usage),
  };
}

// ─────────────────────────────────────────────────────────────────────
// 4. Responses non-streaming response → Anthropic Messages
// ─────────────────────────────────────────────────────────────────────

export function responsesToAnthropicMessage(resp: any, model: string): any {
  const content: any[] = [];
  let refused = false;

  for (const item of resp?.output || []) {
    if (item.type === "reasoning" && Array.isArray(item.summary)) {
      const t = item.summary
        .map((s: any) => (s?.type === "summary_text" ? s.text : ""))
        .join("");
      if (t) content.push({ type: "thinking", thinking: t });
    } else if (item.type === "message" && Array.isArray(item.content)) {
      // A refusal is a text like any other here; the stop reason tells it.
      const t = item.content
        .map((c: any) => c?.text ?? c?.refusal ?? "")
        .join("");
      if (t) content.push({ type: "text", text: t });
      refused ||= item.content.some((c: any) => c?.type === "refusal");
    } else if (item.type === "function_call") {
      let input: any = {};
      try {
        input = JSON.parse(item.arguments || "{}");
      } catch {
        /* ignore */
      }
      content.push({
        type: "tool_use",
        id: item.call_id || item.id,
        name: item.name,
        input,
      });
    }
  }

  let stopReason = "end_turn";
  if (resp?.status === "incomplete") stopReason = anthropicCutReason(resp);
  else if (content.some((b) => b.type === "tool_use")) stopReason = "tool_use";
  else if (refused) stopReason = "refusal";

  return {
    id: `msg_${compactUuid()}`,
    type: "message",
    role: "assistant",
    model,
    content,
    stop_reason: stopReason,
    stop_sequence: null,
    usage: anthropicUsage(resp?.usage),
  };
}

// ─────────────────────────────────────────────────────────────────────
// 5. Responses SSE → OpenAI Chat Completions SSE
// ─────────────────────────────────────────────────────────────────────

export interface ResponsesToChatState {
  id: string;
  created: number;
  fingerprint: string;
  model: string;
  rolePrimerSent: boolean;
  // Maps the public `call_…` id to a chat tool_call index slot.
  toolCallIndices: Map<string, number>;
  // Sidecar mapping from codex's internal `fc_…` (sent on
  // `function_call_arguments.delta` events as `item_id`) to the
  // public `call_…`. Lets argument deltas resolve their slot
  // without polluting `toolCallIndices` with duplicates.
  itemIdToCallId: Map<string, string>;
  nextToolIndex: number;
  finishReason: string;
  includeUsage: boolean;
  textSent: boolean;
}

export function makeResponsesToChatState(
  model: string,
  includeUsage = true,
): ResponsesToChatState {
  return {
    id: `chatcmpl-${compactUuid().slice(0, 24)}`,
    created: Math.floor(Date.now() / 1000),
    fingerprint: `fp_${compactUuid().slice(0, 12)}`,
    model,
    rolePrimerSent: false,
    toolCallIndices: new Map(),
    itemIdToCallId: new Map(),
    nextToolIndex: 0,
    finishReason: "stop",
    includeUsage,
    textSent: false,
  };
}

function chatEvent(state: ResponsesToChatState, fields: object): string {
  const payload = {
    id: state.id,
    object: "chat.completion.chunk",
    created: state.created,
    model: state.model,
    system_fingerprint: state.fingerprint,
    ...fields,
  };
  return `data: ${JSON.stringify(payload)}\n\n`;
}

function buildChatChunk(
  state: ResponsesToChatState,
  delta: Record<string, unknown>,
  finishReason: string | null = null,
): string {
  return chatEvent(state, {
    choices: [{ index: 0, delta, finish_reason: finishReason, logprobs: null }],
  });
}

function ensureRolePrimer(state: ResponsesToChatState): string[] {
  if (state.rolePrimerSent) return [];
  state.rolePrimerSent = true;
  return [buildChatChunk(state, { role: "assistant", content: "" })];
}

export function responsesSSEToChat(
  event: string,
  data: any,
  state: ResponsesToChatState,
): string[] {
  switch (event) {
    case "response.output_text.delta":
      if (typeof data?.delta === "string" && data.delta) {
        state.textSent = true;
        return [
          ...ensureRolePrimer(state),
          buildChatChunk(state, { content: data.delta }),
        ];
      }
      return [];

    case "response.refusal.delta":
      if (typeof data?.delta === "string" && data.delta) {
        return [
          ...ensureRolePrimer(state),
          buildChatChunk(state, { refusal: data.delta }),
        ];
      }
      return [];

    case "response.reasoning_summary_text.delta":
      if (typeof data?.delta === "string" && data.delta) {
        return [
          ...ensureRolePrimer(state),
          buildChatChunk(state, { reasoning_content: data.delta }),
        ];
      }
      return [];

    case "response.output_item.added": {
      const item = data?.item;
      // A reply can be several messages ("I'll look it up.", then the
      // answer); a chat message is one text, so a blank line parts them.
      if (item?.type === "message" && state.textSent) {
        return [buildChatChunk(state, { content: "\n\n" })];
      }
      if (item?.type === "function_call" && item.call_id) {
        if (!state.toolCallIndices.has(item.call_id)) {
          const idx = state.nextToolIndex++;
          // Codex's `output_item.added` carries both `item.id`
          // (e.g. `fc_…`) and `item.call_id` (e.g. `call_…`).
          // Subsequent `function_call_arguments.delta` events
          // reference the item via `item_id` (= `item.id`), NOT
          // `item.call_id`. Keep the chat slot map keyed only by
          // `call_id` and use `itemIdToCallId` for the
          // delta-event lookup so any future iteration over
          // `toolCallIndices` doesn't see duplicates.
          state.toolCallIndices.set(item.call_id, idx);
          if (item.id && item.id !== item.call_id) {
            state.itemIdToCallId.set(item.id, item.call_id);
          }
          state.finishReason = "tool_calls";
          return [
            ...ensureRolePrimer(state),
            buildChatChunk(state, {
              tool_calls: [
                {
                  index: idx,
                  id: item.call_id,
                  type: "function",
                  function: { name: item.name, arguments: "" },
                },
              ],
            }),
          ];
        }
      }
      return [];
    }

    case "response.function_call_arguments.delta": {
      const ref = data?.item_id || data?.call_id;
      const callId = ref
        ? state.toolCallIndices.has(ref)
          ? ref
          : state.itemIdToCallId.get(ref)
        : undefined;
      const idx = callId ? state.toolCallIndices.get(callId) : undefined;
      if (idx === undefined || typeof data?.delta !== "string") return [];
      return [
        buildChatChunk(state, {
          tool_calls: [
            {
              index: idx,
              function: { arguments: data.delta },
            },
          ],
        }),
      ];
    }

    case "response.completed":
    case "response.incomplete": {
      const response = data?.response;
      if (response?.status === "incomplete") {
        state.finishReason = chatCutReason(response);
      }
      return [
        ...ensureRolePrimer(state),
        buildChatChunk(state, {}, state.finishReason),
        ...(state.includeUsage
          ? [
              chatEvent(state, {
                choices: [],
                usage: chatUsage(response?.usage),
              }),
            ]
          : []),
        "data: [DONE]\n\n",
      ];
    }

    case "response.failed":
    case "error": {
      return [
        `data: ${JSON.stringify({
          error: { message: streamError(data).message, type: "upstream_error" },
        })}\n\n`,
        "data: [DONE]\n\n",
      ];
    }

    default:
      return [];
  }
}

// ─────────────────────────────────────────────────────────────────────
// 6. Responses SSE → Anthropic Messages SSE
// ─────────────────────────────────────────────────────────────────────

export interface ResponsesToAnthropicState {
  messageId: string;
  model: string;
  // Block tracking — Anthropic requires sequential indices and explicit
  // start/stop bracketing per block.
  thinkingOpen: boolean;
  thinkingIndex: number;
  textOpen: boolean;
  textIndex: number;
  toolBlocks: Map<string, { index: number; name: string; argsBuf: string }>;
  // Maps codex's internal `fc_…` item id (used in
  // `function_call_arguments.delta` events) to the public `call_…`
  // id we key `toolBlocks` by. Kept separate so iterating
  // `toolBlocks.values()` to emit `content_block_stop` doesn't see
  // duplicate entries.
  itemIdToCallId: Map<string, string>;
  nextBlockIndex: number;
  messageStartSent: boolean;
  stopReason: string;
}

export function makeResponsesToAnthropicState(
  model: string,
): ResponsesToAnthropicState {
  return {
    messageId: `msg_${compactUuid()}`,
    model,
    thinkingOpen: false,
    thinkingIndex: -1,
    textOpen: false,
    textIndex: -1,
    toolBlocks: new Map(),
    itemIdToCallId: new Map(),
    nextBlockIndex: 0,
    messageStartSent: false,
    stopReason: "end_turn",
  };
}

function sseEvent(event: string, payload: unknown): string {
  return `event: ${event}\ndata: ${JSON.stringify(payload)}\n\n`;
}

function blockStop(index: number): string {
  return sseEvent("content_block_stop", { type: "content_block_stop", index });
}

function ensureMessageStart(state: ResponsesToAnthropicState): string[] {
  if (state.messageStartSent) return [];
  state.messageStartSent = true;
  return [
    sseEvent("message_start", {
      type: "message_start",
      message: {
        id: state.messageId,
        type: "message",
        role: "assistant",
        content: [],
        model: state.model,
        stop_reason: null,
        stop_sequence: null,
        usage: { input_tokens: 0, output_tokens: 0 },
      },
    }),
  ];
}

function closeOpenBlocks(state: ResponsesToAnthropicState): string[] {
  const out: string[] = [];
  if (state.thinkingOpen) {
    out.push(blockStop(state.thinkingIndex));
    state.thinkingOpen = false;
  }
  if (state.textOpen) {
    out.push(blockStop(state.textIndex));
    state.textOpen = false;
  }
  for (const tool of state.toolBlocks.values()) {
    out.push(blockStop(tool.index));
  }
  state.toolBlocks.clear();
  return out;
}

export function responsesSSEToAnthropic(
  event: string,
  data: any,
  state: ResponsesToAnthropicState,
): string[] {
  switch (event) {
    case "response.created":
    case "response.in_progress":
      return ensureMessageStart(state);

    case "response.reasoning_summary_text.delta": {
      const delta = data?.delta;
      if (typeof delta !== "string" || !delta) return [];
      const out = ensureMessageStart(state);
      // Anthropic doesn't allow interleaving — once text starts we drop
      // further reasoning rather than emit a malformed stream.
      if (state.textOpen) return out;
      if (!state.thinkingOpen) {
        state.thinkingIndex = state.nextBlockIndex++;
        state.thinkingOpen = true;
        out.push(
          sseEvent("content_block_start", {
            type: "content_block_start",
            index: state.thinkingIndex,
            content_block: { type: "thinking", thinking: "" },
          }),
        );
      }
      out.push(
        sseEvent("content_block_delta", {
          type: "content_block_delta",
          index: state.thinkingIndex,
          delta: { type: "thinking_delta", thinking: delta },
        }),
      );
      return out;
    }

    case "response.refusal.delta":
    case "response.output_text.delta": {
      const delta = data?.delta;
      if (typeof delta !== "string" || !delta) return [];
      if (
        event === "response.refusal.delta" &&
        state.stopReason === "end_turn"
      ) {
        state.stopReason = "refusal";
      }
      const out = ensureMessageStart(state);
      if (state.thinkingOpen) {
        out.push(blockStop(state.thinkingIndex));
        state.thinkingOpen = false;
      }
      if (!state.textOpen) {
        state.textIndex = state.nextBlockIndex++;
        state.textOpen = true;
        out.push(
          sseEvent("content_block_start", {
            type: "content_block_start",
            index: state.textIndex,
            content_block: { type: "text", text: "" },
          }),
        );
      }
      out.push(
        sseEvent("content_block_delta", {
          type: "content_block_delta",
          index: state.textIndex,
          delta: { type: "text_delta", text: delta },
        }),
      );
      return out;
    }

    case "response.output_item.added": {
      const item = data?.item;
      if (item?.type === "function_call" && item.call_id) {
        const out = ensureMessageStart(state);
        // Tool blocks come after text/reasoning per Anthropic convention.
        if (state.thinkingOpen) {
          out.push(blockStop(state.thinkingIndex));
          state.thinkingOpen = false;
        }
        if (state.textOpen) {
          out.push(blockStop(state.textIndex));
          state.textOpen = false;
        }
        if (!state.toolBlocks.has(item.call_id)) {
          const idx = state.nextBlockIndex++;
          // toolBlocks is keyed by the public `call_id` only so the
          // close-blocks iteration emits one `content_block_stop`
          // per tool. The internal `fc_…` id used by subsequent
          // `function_call_arguments.delta` events is recorded in
          // a sidecar map (`itemIdToCallId`) so the delta lookup
          // can resolve back to the same block.
          const block = { index: idx, name: item.name, argsBuf: "" };
          state.toolBlocks.set(item.call_id, block);
          if (item.id && item.id !== item.call_id) {
            state.itemIdToCallId.set(item.id, item.call_id);
          }
          state.stopReason = "tool_use";
          out.push(
            sseEvent("content_block_start", {
              type: "content_block_start",
              index: idx,
              content_block: {
                type: "tool_use",
                id: item.call_id,
                name: item.name,
                input: {},
              },
            }),
          );
        }
        return out;
      }
      return [];
    }

    case "response.function_call_arguments.delta": {
      const ref = data?.item_id || data?.call_id;
      if (!ref) return [];
      const callId = state.toolBlocks.has(ref)
        ? ref
        : state.itemIdToCallId.get(ref);
      const tool = callId ? state.toolBlocks.get(callId) : undefined;
      if (!tool || typeof data?.delta !== "string") return [];
      tool.argsBuf += data.delta;
      return [
        sseEvent("content_block_delta", {
          type: "content_block_delta",
          index: tool.index,
          delta: { type: "input_json_delta", partial_json: data.delta },
        }),
      ];
    }

    // Each block ends with its own item, before the next one starts.
    case "response.output_item.done": {
      const item = data?.item;
      if (item?.type === "message" && state.textOpen) {
        state.textOpen = false;
        return [blockStop(state.textIndex)];
      }
      const tool = state.toolBlocks.get(item?.call_id);
      if (item?.type === "function_call" && tool) {
        state.toolBlocks.delete(item.call_id);
        return [blockStop(tool.index)];
      }
      return [];
    }

    case "response.completed":
    case "response.incomplete": {
      const r = data?.response;
      if (r?.status === "incomplete") state.stopReason = anthropicCutReason(r);
      const out = ensureMessageStart(state);
      out.push(...closeOpenBlocks(state));
      out.push(
        sseEvent("message_delta", {
          type: "message_delta",
          delta: { stop_reason: state.stopReason, stop_sequence: null },
          usage: anthropicUsage(r?.usage),
        }),
      );
      out.push(sseEvent("message_stop", { type: "message_stop" }));
      return out;
    }

    case "response.failed":
    case "error": {
      const out = ensureMessageStart(state);
      out.push(...closeOpenBlocks(state));
      out.push(
        sseEvent("error", {
          type: "error",
          error: { type: "upstream_error", message: streamError(data).message },
        }),
      );
      return out;
    }

    default:
      return [];
  }
}
