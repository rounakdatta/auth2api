import { v4 as uuidv4 } from "uuid";
import { UsageData } from "../accounts/manager";
import { UnsupportedRequest } from "./unsupported";

function compactUuid(): string {
  return uuidv4().replace(/-/g, "");
}

function formatChatUsage(
  inputTokens: number,
  outputTokens: number,
  cachedTokens: number,
): any {
  return {
    prompt_tokens: inputTokens,
    completion_tokens: outputTokens,
    total_tokens: inputTokens + outputTokens,
    prompt_tokens_details: { cached_tokens: cachedTokens },
    completion_tokens_details: { reasoning_tokens: 0 },
  };
}

function formatResponsesUsage(
  inputTokens: number,
  outputTokens: number,
  cachedTokens: number,
): any {
  return {
    input_tokens: inputTokens,
    output_tokens: outputTokens,
    total_tokens: inputTokens + outputTokens,
    input_tokens_details: { cached_tokens: cachedTokens },
    output_tokens_details: { reasoning_tokens: 0 },
  };
}

// ── Model alias resolution ──

const MODEL_ALIASES: Record<string, string> = {
  opus: "claude-opus-4-7",
  sonnet: "claude-sonnet-5",
  haiku: "claude-haiku-4-5-20251001",
  fable: "claude-fable-5",
  mythos: "claude-mythos-preview",
  "claude-sonnet-5": "claude-sonnet-5",
  "claude-fable-5": "claude-fable-5",
  "claude-mythos-preview": "claude-mythos-preview",
  "anthropic.claude-mythos-preview": "claude-mythos-preview",
  "bedrock/anthropic.claude-mythos-preview": "claude-mythos-preview",
  "claude-opus-4-7": "claude-opus-4-7",
  "claude-opus-4-8": "claude-opus-4-8",
  "claude-opus-4-6": "claude-opus-4-6",
  "claude-sonnet-4-6": "claude-sonnet-4-6",
  "claude-haiku-4-5": "claude-haiku-4-5-20251001",
};

export function resolveModel(model: string): string {
  return MODEL_ALIASES[model] ?? model;
}

// ── Shared: reasoning effort → Anthropic thinking ──

const EFFORT_TO_BUDGET: Record<string, number> = {
  minimal: 1024, // the least Anthropic takes
  low: 1024,
  medium: 8192,
  high: 24576,
  xhigh: 32768,
  max: 32768,
};

const JSON_ONLY = {
  type: "text",
  text: "Respond with valid JSON only. Do not include any text outside the JSON object.",
};

// Claude 5 and later think unasked, and take how hard to as an effort; a
// budget hardly moves them. The models before know only the budget.
const TAKES_EFFORT = /^claude-[a-z]+-([5-9]|\d{2,})(-|$)/;

function applyThinking(
  anthropicBody: any,
  effort: string,
  summary?: string,
): void {
  if (effort === "none") {
    anthropicBody.thinking = { type: "disabled" };
    return;
  }
  // max_tokens covers the thinking as well as the answer.
  const budget = EFFORT_TO_BUDGET[effort] ?? EFFORT_TO_BUDGET.medium;
  if (anthropicBody.max_tokens <= budget) {
    anthropicBody.max_tokens = budget + 4096;
  }
  const display =
    summary && summary !== "auto" ? { display: "summarized" } : null;
  if (TAKES_EFFORT.test(anthropicBody.model)) {
    anthropicBody.output_config = {
      effort: effort === "minimal" ? "low" : effort,
    };
    if (display) anthropicBody.thinking = { type: "adaptive", ...display };
  } else {
    anthropicBody.thinking = {
      type: "enabled",
      budget_tokens: budget,
      ...display,
    };
  }
}

function disableThinkingIfToolChoiceForced(anthropicBody: any): void {
  const tcType = anthropicBody.tool_choice?.type;
  if (tcType === "any" || tcType === "tool") {
    delete anthropicBody.thinking;
  }
}

// ── Shared: image conversion ──

function convertImage(url: string): any {
  if (url.startsWith("data:")) {
    const match = url.match(/^data:([^;]+);base64,(.+)$/);
    if (match) {
      return {
        type: "image",
        source: { type: "base64", media_type: match[1], data: match[2] },
      };
    }
  }
  return { type: "image", source: { type: "url", url } };
}

// ── Shared: file conversion ──

/** A file as both OpenAI APIs take it: a data URL, or in Responses a link. */
function convertFile(file: any): any {
  const { file_data, file_url, filename } = file ?? {};
  const title = filename ? { title: filename } : {};
  if (file_url) {
    return {
      type: "document",
      ...title,
      source: { type: "url", url: file_url },
    };
  }
  if (!file_data) {
    throw new UnsupportedRequest(
      "a file must come as its data: this gateway stores no files",
    );
  }
  const [, media_type = "application/pdf", data = file_data] =
    /^data:([^;,]+)[^,]*,(.+)$/s.exec(file_data) ?? [];
  return {
    type: "document",
    ...title,
    source: media_type.startsWith("text/")
      ? {
          type: "text",
          media_type: "text/plain",
          data: Buffer.from(data, "base64").toString("utf-8"),
        }
      : { type: "base64", media_type, data },
  };
}

// ── Shared: tool_choice conversion ──

function convertToolChoice(tc: any): any {
  if (tc === "auto" || tc?.type === "auto") return { type: "auto" };
  if (tc === "required" || tc?.type === "required") return { type: "any" };
  if (tc === "none" || tc?.type === "none") return { type: "none" };
  if (tc?.type === "function") {
    // Nested in Chat, flat in Responses.
    return { type: "tool", name: tc.function?.name ?? tc.name };
  }
  return tc;
}

function parseToolArguments(args: unknown): any {
  if (args && typeof args === "object") return args;
  if (typeof args !== "string" || !args.trim()) return {};
  try {
    return JSON.parse(args);
  } catch {
    return {};
  }
}

// ══════════════════════════════════════════════════════════════════
// OpenAI Chat Completions ↔ Anthropic Messages
// ══════════════════════════════════════════════════════════════════

// ── OpenAI image_url → Anthropic image ──

function convertContentParts(parts: any[]): any[] {
  return parts.map((part: any) => {
    if (part.type === "image_url" && part.image_url?.url) {
      return convertImage(part.image_url.url);
    }
    if (part.type === "file") return convertFile(part.file);
    if (part.type === "refusal") return { type: "text", text: part.refusal };
    return part;
  });
}

// ── OpenAI tools → Anthropic tools ──

function convertChatTools(tools: any[]): any[] {
  return tools.map((t: any) => {
    if (t.type === "function" && t.function) {
      return {
        name: t.function.name,
        description: t.function.description || "",
        input_schema: t.function.parameters || {
          type: "object",
          properties: {},
        },
      };
    }
    return t;
  });
}

// ── OpenAI chat completion request → Anthropic messages request ──

export function openaiToAnthropic(body: any): any {
  const anthropicBody: any = {
    model: resolveModel(body.model || "claude-sonnet-4-6"),
    max_tokens: body.max_completion_tokens || body.max_tokens || 8192,
    stream: !!body.stream,
  };

  if (body.temperature !== undefined)
    anthropicBody.temperature = body.temperature;
  if (body.top_p !== undefined) anthropicBody.top_p = body.top_p;
  if (body.stop)
    anthropicBody.stop_sequences = Array.isArray(body.stop)
      ? body.stop
      : [body.stop];

  // Thinking / reasoning
  if (body.reasoning_effort) {
    applyThinking(anthropicBody, body.reasoning_effort);
  }

  const messages: any[] = [];
  const systemParts: any[] = [];

  // response_format → output_config or system hint
  if (body.response_format) {
    const fmt = body.response_format;
    if (fmt.type === "json_schema" && fmt.json_schema) {
      anthropicBody.output_config = {
        ...anthropicBody.output_config,
        format: { type: "json_schema", schema: fmt.json_schema.schema },
      };
    } else if (fmt.type === "json_object") {
      // Anthropic has no native json_object mode; inject a system hint
      systemParts.push(JSON_ONLY);
    }
  }

  for (const msg of body.messages || []) {
    if (msg.role === "system" || msg.role === "developer") {
      const text =
        typeof msg.content === "string"
          ? msg.content
          : msg.content?.map((c: any) => c.text).join("\n");
      systemParts.push({ type: "text", text });
    } else if (msg.role === "tool") {
      messages.push({
        role: "user",
        content: [
          {
            type: "tool_result",
            tool_use_id: msg.tool_call_id,
            content: Array.isArray(msg.content)
              ? convertContentParts(msg.content)
              : typeof msg.content === "string"
                ? msg.content
                : JSON.stringify(msg.content),
          },
        ],
      });
    } else if (msg.role === "assistant" && msg.tool_calls) {
      const content: any[] = [];
      if (msg.content) {
        const text =
          typeof msg.content === "string"
            ? msg.content
            : msg.content
                .filter((c: any) => c.type === "text")
                .map((c: any) => c.text)
                .join("");
        if (text) content.push({ type: "text", text });
      }
      for (const tc of msg.tool_calls) {
        content.push({
          type: "tool_use",
          id: tc.id,
          name: tc.function?.name || "",
          input: parseToolArguments(tc.function?.arguments),
        });
      }
      messages.push({ role: "assistant", content });
    } else {
      let content = msg.content ?? msg.refusal;
      if (Array.isArray(content)) {
        content = convertContentParts(content);
      }
      messages.push({
        role: msg.role === "user" ? "user" : "assistant",
        content,
      });
    }
  }

  if (systemParts.length) anthropicBody.system = systemParts;
  anthropicBody.messages = messages;

  if (body.tools) anthropicBody.tools = convertChatTools(body.tools);
  if (body.tool_choice)
    anthropicBody.tool_choice = convertToolChoice(body.tool_choice);

  // parallel_tool_calls
  if (body.parallel_tool_calls === false && anthropicBody.tool_choice) {
    anthropicBody.tool_choice.disable_parallel_tool_use = true;
  }

  if (anthropicBody.thinking && anthropicBody.tool_choice) {
    disableThinkingIfToolChoiceForced(anthropicBody);
  }

  return anthropicBody;
}

// ── Anthropic response → OpenAI chat completion (non-streaming) ──

function mapStopReason(reason: string): string {
  if (reason === "end_turn") return "stop";
  if (reason === "max_tokens") return "length";
  if (reason === "tool_use") return "tool_calls";
  if (reason === "refusal") return "content_filter";
  return "stop";
}

export function anthropicToOpenai(anthropicResp: any, model: string): any {
  let textContent = "";
  const toolCalls: any[] = [];

  if (Array.isArray(anthropicResp.content)) {
    for (const block of anthropicResp.content) {
      if (block.type === "text") {
        textContent += block.text;
      } else if (block.type === "thinking" && block.thinking) {
        // thinking blocks not exposed in chat completions response
      } else if (block.type === "tool_use") {
        toolCalls.push({
          id: block.id,
          type: "function",
          function: {
            name: block.name,
            arguments: JSON.stringify(block.input || {}),
          },
        });
      }
    }
  }

  const message: any = { role: "assistant", content: textContent || null };
  if (toolCalls.length) message.tool_calls = toolCalls;

  const inputTokens = anthropicResp.usage?.input_tokens || 0;
  const outputTokens = anthropicResp.usage?.output_tokens || 0;

  return {
    id: `chatcmpl-${uuidv4()}`,
    object: "chat.completion",
    created: Math.floor(Date.now() / 1000),
    model,
    choices: [
      {
        index: 0,
        message,
        finish_reason: mapStopReason(anthropicResp.stop_reason),
      },
    ],
    system_fingerprint: null,
    usage: formatChatUsage(
      inputTokens,
      outputTokens,
      anthropicResp.usage?.cache_read_input_tokens || 0,
    ),
  };
}

// ── Streaming: Chat Completions ──

export interface StreamState {
  chatId: string;
  model: string;
  toolCalls: Map<
    number,
    { id: string; name: string; args: string; openaiIndex: number }
  >;
  nextToolIndex: number;
  includeUsage: boolean;
}

export function createStreamState(
  model: string,
  includeUsage: boolean,
): StreamState {
  return {
    chatId: `chatcmpl-${uuidv4()}`,
    model,
    toolCalls: new Map(),
    nextToolIndex: 0,
    includeUsage,
  };
}

function makeChunk(
  state: StreamState,
  delta: any,
  finishReason: string | null,
): string {
  return `data: ${JSON.stringify({
    id: state.chatId,
    object: "chat.completion.chunk",
    created: Math.floor(Date.now() / 1000),
    model: state.model,
    choices: [{ index: 0, delta, finish_reason: finishReason }],
  })}\n\n`;
}

type ChatSSEHandler = (
  data: any,
  state: StreamState,
  usage?: UsageData,
) => string[];

const chatSSEHandlers: Record<string, ChatSSEHandler> = {
  message_start: (_data, state) => [
    makeChunk(state, { role: "assistant", content: "" }, null),
  ],

  content_block_start: (data, state) => {
    const block = data.content_block;
    if (block?.type !== "tool_use") return [];
    const idx = state.nextToolIndex++;
    state.toolCalls.set(data.index, {
      id: block.id,
      name: block.name,
      args: "",
      openaiIndex: idx,
    });
    return [
      makeChunk(
        state,
        {
          tool_calls: [
            {
              index: idx,
              id: block.id,
              type: "function",
              function: { name: block.name, arguments: "" },
            },
          ],
        },
        null,
      ),
    ];
  },

  content_block_delta: (data, state) => {
    const deltaType = data.delta?.type;
    if (deltaType === "text_delta") {
      return [makeChunk(state, { content: data.delta.text }, null)];
    }
    if (deltaType === "thinking_delta") {
      return [
        makeChunk(state, { reasoning_content: data.delta.thinking }, null),
      ];
    }
    if (deltaType === "input_json_delta") {
      const tc = state.toolCalls.get(data.index);
      if (!tc) return [];
      tc.args += data.delta.partial_json;
      return [
        makeChunk(
          state,
          {
            tool_calls: [
              {
                index: tc.openaiIndex,
                function: { arguments: data.delta.partial_json },
              },
            ],
          },
          null,
        ),
      ];
    }
    return [];
  },

  message_delta: (data, state) => [
    makeChunk(state, {}, mapStopReason(data.delta?.stop_reason || "end_turn")),
  ],

  message_stop: (_data, state, usage) => {
    const chunks: string[] = [];
    if (state.includeUsage && usage) {
      chunks.push(
        `data: ${JSON.stringify({
          id: state.chatId,
          object: "chat.completion.chunk",
          created: Math.floor(Date.now() / 1000),
          model: state.model,
          choices: [],
          usage: formatChatUsage(
            usage.inputTokens,
            usage.outputTokens,
            usage.cacheReadInputTokens,
          ),
        })}\n\n`,
      );
    }
    chunks.push("data: [DONE]\n\n");
    return chunks;
  },

  error: (data) => [
    `data: ${JSON.stringify({ error: data.error })}\n\n`,
    "data: [DONE]\n\n",
  ],
};

export function anthropicSSEToChat(
  event: string,
  data: any,
  state: StreamState,
  usage?: UsageData,
): string[] {
  const handler = chatSSEHandlers[event];
  return handler ? handler(data, state, usage) : [];
}

// ══════════════════════════════════════════════════════════════════
// OpenAI Responses API ↔ Anthropic Messages
// ══════════════════════════════════════════════════════════════════

// ── Responses API content part → Anthropic content block ──

function extractText(content: any): string {
  if (typeof content === "string") return content;
  if (Array.isArray(content)) {
    return content.map((p: any) => p.text || "").join("\n");
  }
  return "";
}

function convertResponsesPart(part: any, role: string): any[] {
  if (!part || !part.type) return [];

  switch (part.type) {
    case "input_text":
    case "output_text":
    case "text":
      return [{ type: "text", text: part.text || "" }];

    case "refusal":
      return [{ type: "text", text: part.refusal }];

    case "image":
    case "input_image": {
      const url = part.image_url?.url ?? part.image_url ?? part.url;
      if (!url) {
        throw new UnsupportedRequest(
          "an image must come as image_url: this gateway stores no files",
        );
      }
      return [convertImage(url)];
    }

    case "input_file":
      return [convertFile(part)];

    case "tool_use":
    case "function_call": {
      if (role !== "assistant") return [];
      let input: any = {};
      try {
        input = JSON.parse(part.arguments || "{}");
      } catch {
        /* ignore */
      }
      return [
        {
          type: "tool_use",
          id: part.call_id || part.id,
          name: part.name,
          input,
        },
      ];
    }

    case "tool_result":
    case "function_call_output":
      return []; // handled separately in input loop

    default:
      throw new UnsupportedRequest(`cannot pass on a ${part.type} part`);
  }
}

function convertResponsesTool(t: any): any {
  if (t.type?.startsWith("web_search")) {
    const allowed_domains = t.filters?.allowed_domains;
    return {
      type: "web_search_20250305",
      name: "web_search",
      ...(allowed_domains && { allowed_domains }),
      ...(t.user_location && { user_location: t.user_location }),
    };
  }
  // OpenAI's other ready-made tools run on its side, or are known to its
  // models alone.
  if (t.type && t.type !== "function") {
    throw new UnsupportedRequest(
      `the ${t.type} tool is OpenAI's own: ask a gpt model for it`,
    );
  }
  return {
    name: t.name,
    description: t.description || "",
    input_schema: t.parameters ||
      t.input_schema || { type: "object", properties: {} },
  };
}

// ── OpenAI Responses API request → Anthropic messages request ──

const nothingKept = () =>
  new UnsupportedRequest(
    "this gateway keeps no conversations: send the whole input each time",
  );

export function responsesToAnthropic(body: any): any {
  if (body.previous_response_id || body.conversation) throw nothingKept();
  const model = resolveModel(body.model || "claude-sonnet-4-6");
  const anthropicBody: any = {
    model,
    max_tokens: body.max_output_tokens || 8192,
    stream: !!body.stream,
  };

  if (body.temperature !== undefined)
    anthropicBody.temperature = body.temperature;
  if (body.top_p !== undefined) anthropicBody.top_p = body.top_p;

  // reasoning.effort → Anthropic thinking
  const effort = body.reasoning?.effort;
  const summary = body.reasoning?.summary;
  if (effort && effort !== "none") {
    applyThinking(anthropicBody, effort, summary);
  }

  // instructions, then any system and developer messages → system
  const system: any[] = [];
  if (body.instructions) system.push({ type: "text", text: body.instructions });

  // text.format → output_config or system hint
  if (body.text?.format) {
    const fmt = body.text.format;
    if (fmt.type === "json_schema" && fmt.schema) {
      anthropicBody.output_config = {
        ...anthropicBody.output_config,
        format: { type: "json_schema", schema: fmt.schema },
      };
    } else if (fmt.type === "json_object") {
      system.push(JSON_ONLY);
    }
  }

  // tools
  if (Array.isArray(body.tools)) {
    anthropicBody.tools = body.tools.map(convertResponsesTool);
  }

  if (body.tool_choice) {
    anthropicBody.tool_choice = convertToolChoice(body.tool_choice);
  }

  // parallel_tool_calls
  if (body.parallel_tool_calls === false && anthropicBody.tool_choice) {
    anthropicBody.tool_choice.disable_parallel_tool_use = true;
  }

  if (anthropicBody.thinking && anthropicBody.tool_choice) {
    disableThinkingIfToolChoiceForced(anthropicBody);
  }

  // input, a text or items → messages[]
  const messages: any[] = [];
  const input =
    typeof body.input === "string"
      ? [{ role: "user", content: body.input }]
      : body.input || [];

  for (const item of input) {
    const role = item.role;
    if (item.type === "item_reference") throw nothingKept();

    if (role === "system" || role === "developer") {
      const text = extractText(item.content);
      if (text) system.push({ type: "text", text });
      continue;
    }

    if (role === "user" || role === "assistant") {
      if (typeof item.content === "string") {
        messages.push({ role, content: item.content });
      } else if (Array.isArray(item.content)) {
        const content = item.content.flatMap((part: any) =>
          convertResponsesPart(part, role),
        );
        if (content.length) messages.push({ role, content });
      }
    }

    if (item.type === "function_call_output") {
      messages.push({
        role: "user",
        content: [
          {
            type: "tool_result",
            tool_use_id: item.call_id,
            content: Array.isArray(item.output)
              ? item.output.flatMap((p: any) => convertResponsesPart(p, "user"))
              : typeof item.output === "string"
                ? item.output
                : JSON.stringify(item.output),
          },
        ],
      });
    }

    if (item.type === "function_call") {
      messages.push({
        role: "assistant",
        content: [
          {
            type: "tool_use",
            id: item.call_id || item.id,
            name: item.name,
            input: parseToolArguments(item.arguments),
          },
        ],
      });
    }
  }

  if (system.length) anthropicBody.system = system;
  anthropicBody.messages = messages;
  return anthropicBody;
}

// ── Anthropic response → OpenAI Responses API ──

/** An output item with nothing in it yet; null for a block with no analog. */
function emptyItem(block: any): any {
  switch (block?.type) {
    case "text":
      return {
        id: `msg_${compactUuid()}`,
        type: "message",
        status: "in_progress",
        role: "assistant",
        content: [],
      };
    case "thinking":
      return {
        id: `rs_${compactUuid()}`,
        type: "reasoning",
        status: "in_progress",
        summary: [],
      };
    case "tool_use":
      return {
        id: `fc_${block.id}`,
        type: "function_call",
        status: "in_progress",
        call_id: block.id,
        name: block.name,
        arguments: "",
      };
    default:
      return null;
  }
}

const textPart = (text: string) => ({
  type: "output_text",
  text,
  annotations: [],
});
const summaryPart = (text: string) => ({ type: "summary_text", text });

/** The same item finished, `text` being all that was written into it. */
function finishedItem(item: any, text: string): any {
  const done = { ...item, status: "completed" };
  if (item.type === "message") done.content = [textPart(text)];
  else if (item.type === "reasoning") done.summary = [summaryPart(text)];
  else done.arguments = text || "{}";
  return done;
}

const CUT_SHORT: Record<string, string> = {
  max_tokens: "max_output_tokens",
  refusal: "content_filter",
};

/** How a reply ended, in the fields of a response. */
function responseStatus(stopReason: string | null | undefined): any {
  const reason = CUT_SHORT[stopReason ?? ""];
  return reason
    ? { status: "incomplete", incomplete_details: { reason } }
    : { status: "completed" };
}

export function anthropicToResponses(anthropicResp: any, model: string): any {
  const output: any[] = [];
  let outputText = "";

  for (const block of anthropicResp.content || []) {
    const item = emptyItem(block);
    if (!item) continue;
    const last = output[output.length - 1];
    if (block.type === "text") {
      outputText += block.text;
      // One text, in several blocks when it quotes its sources.
      if (last?.type === "message") {
        last.content.push(textPart(block.text));
        continue;
      }
    }
    const written =
      block.type === "tool_use"
        ? JSON.stringify(block.input || {})
        : (block.text ?? block.thinking);
    if (written) output.push(finishedItem(item, written));
  }

  return {
    id: `resp_${compactUuid()}`,
    object: "response",
    created_at: Math.floor(Date.now() / 1000),
    ...responseStatus(anthropicResp.stop_reason),
    model,
    output,
    output_text: outputText || null,
    usage: formatResponsesUsage(
      anthropicResp.usage?.input_tokens || 0,
      anthropicResp.usage?.output_tokens || 0,
      anthropicResp.usage?.cache_read_input_tokens || 0,
    ),
  };
}

// ── Streaming: Responses API ──

export interface ResponsesStreamState {
  respId: string;
  createdAt: number;
  seq: number;
  /** The items finished so far. */
  output: any[];
  /** The one being written, and what has been written into it. */
  item: any;
  text: string;
  stopReason: string | null;
}

export function makeResponsesState(): ResponsesStreamState {
  return {
    respId: `resp_${compactUuid()}`,
    createdAt: Math.floor(Date.now() / 1000),
    seq: 0,
    output: [],
    item: null,
    text: "",
    stopReason: null,
  };
}

function formatSSE(
  state: ResponsesStreamState,
  type: string,
  fields: object = {},
): string {
  const data = { type, sequence_number: ++state.seq, ...fields };
  return `event: ${type}\ndata: ${JSON.stringify(data)}\n\n`;
}

type ResponsesSSEHandler = (
  data: any,
  state: ResponsesStreamState,
  model: string,
  usage: UsageData,
) => string[];

/** The response as it stands, in the events that carry it whole. */
function responseSoFar(
  state: ResponsesStreamState,
  model: string,
  fields: object,
): any {
  return {
    id: state.respId,
    object: "response",
    created_at: state.createdAt,
    model,
    output: state.output,
    ...fields,
  };
}

const responsesSSEHandlers: Record<string, ResponsesSSEHandler> = {
  message_start: (_data, state, model) => {
    const response = responseSoFar(state, model, { status: "in_progress" });
    return [
      formatSSE(state, "response.created", { response }),
      formatSSE(state, "response.in_progress", { response }),
    ];
  },

  content_block_start: (data, state) => {
    const item = (state.item = emptyItem(data.content_block));
    state.text = "";
    if (!item) return [];
    const output_index = state.output.length;
    const at = { item_id: item.id, output_index };
    const out = [
      formatSSE(state, "response.output_item.added", { output_index, item }),
    ];
    if (item.type === "message") {
      out.push(
        formatSSE(state, "response.content_part.added", {
          ...at,
          content_index: 0,
          part: textPart(""),
        }),
      );
    } else if (item.type === "reasoning") {
      out.push(
        formatSSE(state, "response.reasoning_summary_part.added", {
          ...at,
          summary_index: 0,
          part: summaryPart(""),
        }),
      );
    }
    return out;
  },

  content_block_delta: (data, state) => {
    if (!state.item) return [];
    const { type, text, thinking, partial_json } = data.delta ?? {};
    const at = { item_id: state.item.id, output_index: state.output.length };
    switch (type) {
      case "text_delta":
        state.text += text;
        return [
          formatSSE(state, "response.output_text.delta", {
            ...at,
            content_index: 0,
            delta: text,
          }),
        ];
      case "thinking_delta":
        state.text += thinking;
        return [
          formatSSE(state, "response.reasoning_summary_text.delta", {
            ...at,
            summary_index: 0,
            delta: thinking,
          }),
        ];
      case "input_json_delta":
        state.text += partial_json;
        return [
          formatSSE(state, "response.function_call_arguments.delta", {
            ...at,
            delta: partial_json,
          }),
        ];
      default:
        return [];
    }
  },

  content_block_stop: (_data, state) => {
    if (!state.item) return [];
    const item = finishedItem(state.item, state.text);
    const output_index = state.output.length;
    const at = { item_id: item.id, output_index };
    const out: string[] = [];
    if (item.type === "message") {
      const part = item.content[0];
      out.push(
        formatSSE(state, "response.output_text.done", {
          ...at,
          content_index: 0,
          text: part.text,
        }),
        formatSSE(state, "response.content_part.done", {
          ...at,
          content_index: 0,
          part,
        }),
      );
    } else if (item.type === "reasoning") {
      const part = item.summary[0];
      out.push(
        formatSSE(state, "response.reasoning_summary_text.done", {
          ...at,
          summary_index: 0,
          text: part.text,
        }),
        formatSSE(state, "response.reasoning_summary_part.done", {
          ...at,
          summary_index: 0,
          part,
        }),
      );
    } else {
      out.push(
        formatSSE(state, "response.function_call_arguments.done", {
          ...at,
          arguments: item.arguments,
        }),
      );
    }
    out.push(
      formatSSE(state, "response.output_item.done", { output_index, item }),
    );
    state.output.push(item);
    state.item = null;
    return out;
  },

  message_delta: (data, state) => {
    state.stopReason = data.delta?.stop_reason ?? state.stopReason;
    return [];
  },

  message_stop: (_data, state, model, usage) => {
    const ending = responseStatus(state.stopReason);
    const response = responseSoFar(state, model, {
      ...ending,
      usage: formatResponsesUsage(
        usage.inputTokens,
        usage.outputTokens,
        usage.cacheReadInputTokens,
      ),
    });
    return [formatSSE(state, `response.${ending.status}`, { response })];
  },

  error: (data, state, model) => {
    const { type: code, message } = data.error ?? {};
    const response = responseSoFar(state, model, {
      status: "failed",
      error: { code, message },
    });
    return [formatSSE(state, "response.failed", { response })];
  },
};

export function anthropicSSEToResponses(
  event: string,
  data: any,
  state: ResponsesStreamState,
  model: string,
  usage: UsageData,
): string[] {
  const handler = responsesSSEHandlers[event];
  return handler ? handler(data, state, model, usage) : [];
}
