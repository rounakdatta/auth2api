import { Request } from "express";
import { v4 as uuidv4 } from "uuid";
import { Config } from "../config";
import { AvailableAccount } from "../accounts/manager";
import { withTimeoutSignal } from "../utils/abort";
import { begunReply, wholeReply } from "./codex-reply";
import { UNASKED_REASONING_TOKENS } from "./responses-translator";

const BASE_URL = "https://chatgpt.com/backend-api";
const RESPONSES_PATH = "/codex/responses";
const RESPONSES_COMPACT_PATH = "/codex/responses/compact";

const DEFAULT_ORIGINATOR = "codex_cli_rs";
// The backend serves a model only to a Codex new enough for it ("requires a
// newer version of Codex"), and lists only those: at 0.125.0 it serves no
// current model at all. Matches @openai/codex on npm at the time of writing;
// keep `cloaking.codex.cli-version` at a current release.
export const DEFAULT_CLI_VERSION = "0.178.0";

function buildUserAgent(config: Config): string {
  const codex = config.cloaking.codex || {};
  if (codex["user-agent"]) return codex["user-agent"];
  const originator = codex.originator || DEFAULT_ORIGINATOR;
  const version = codex["cli-version"] || DEFAULT_CLI_VERSION;
  const platform =
    process.platform === "darwin"
      ? "macos"
      : process.platform === "win32"
        ? "windows"
        : "linux";
  const arch = process.arch === "arm64" ? "arm64" : "x86_64";
  return `${originator}/${version} (${platform}; ${arch})`;
}

export function buildCodexHeaders(
  account: AvailableAccount,
  stream: boolean,
  config: Config,
): Record<string, string> {
  const codex = config.cloaking.codex || {};
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
    Authorization: `Bearer ${account.token.accessToken}`,
    Accept: stream ? "text/event-stream" : "application/json",
    "User-Agent": buildUserAgent(config),
    originator: codex.originator || DEFAULT_ORIGINATOR,
    // Provider-level header sent by the official codex CLI on every request:
    // codex-rs/model-provider-info/src/lib.rs:324-328 sets
    //   http_headers = { "version": env!("CARGO_PKG_VERSION") }
    // The current ChatGPT backend doesn't enforce it, but matching the
    // official client makes us less brittle to future Cloudflare/upstream
    // rules. Reuses cli-version so it stays in sync with the User-Agent.
    version: codex["cli-version"] || DEFAULT_CLI_VERSION,
  };
  if (account.chatgptAccountId) {
    headers["ChatGPT-Account-ID"] = account.chatgptAccountId;
  }
  if (codex["openai-beta"]) {
    headers["OpenAI-Beta"] = codex["openai-beta"];
  }
  return headers;
}

/**
 * Fields OpenAI's public API takes, and its clients send, that this backend
 * refuses outright ("Unsupported parameter: temperature"). Leaving them out
 * does not change what is asked: sampling is fixed on these models, and the
 * rest is bookkeeping. A field that does change it (previous_response_id: the
 * backend keeps nothing between requests) goes through, so that the client
 * hears the refusal instead of getting an answer to another question.
 */
const REFUSED_FIELDS = [
  "temperature",
  "top_p",
  "user",
  "metadata",
  "safety_identifier",
  "prompt_cache_retention",
  "truncation",
];

/**
 * Codex's `/codex/responses` endpoint rejects requests that omit any of:
 *   - stream: true        (must be SSE)
 *   - store: false        (CLI requests don't persist)
 *   - instructions: <any> (system prompt placeholder; empty string is fine)
 * and those that carry a REFUSED_FIELDS entry, a service tier it does not
 * have, or `input` as a bare string.
 *
 * These are protocol requirements, not identity faking — same category as the
 * `Authorization` and `ChatGPT-Account-ID` headers. Most off-the-shelf OpenAI
 * Responses clients won't send all three by default, so we fill the missing
 * ones. Explicitly-set values are preserved: a client that wants its reply
 * stored hears that it cannot be, and `stream: false` gets the whole reply at
 * once (see callCodexResponses).
 */
export function normalizeCodexResponsesBody(body: any): any {
  if (!body || typeof body !== "object") return body;
  const next: any = { ...body };
  for (const field of REFUSED_FIELDS) delete next[field];
  if (next.service_tier === "auto" || next.service_tier === "flex") {
    delete next.service_tier;
  }
  if (typeof next.input === "string") {
    next.input = [{ role: "user", content: next.input }];
  } else if (Array.isArray(next.input)) {
    // Earlier reasoning counts only when its item carries it, encrypted, as
    // this backend's own do: it keeps none to look up. Another vendor's, from
    // a turn it took in a model group, would be refused as "not found".
    next.input = next.input.filter(
      (item: any) => item?.type !== "reasoning" || item.encrypted_content,
    );
  }
  if (next.stream === undefined) next.stream = true;
  if (next.store === undefined) next.store = false;
  if (next.instructions === undefined) next.instructions = "";
  return next;
}

/**
 * Codex compact uses a JSON-only subresource with a narrower request envelope
 * than regular `/codex/responses`. Mirror the current Codex CLI/sub2api shape:
 * keep model/input plus compact-relevant Responses fields, and drop
 * request-scoped fields such as `stream`, `store`, and `prompt_cache_key`.
 */
export function normalizeCodexCompactBody(body: any): any {
  if (!body || typeof body !== "object" || Array.isArray(body)) return body;
  const allowed = [
    "model",
    "input",
    "instructions",
    "tools",
    "parallel_tool_calls",
    "reasoning",
    "text",
    "previous_response_id",
  ];
  const next: any = {};
  for (const key of allowed) {
    if (body[key] !== undefined) next[key] = body[key];
  }
  return next;
}

function firstHeader(req: Request, name: string): string {
  const value = req.headers[name.toLowerCase()];
  if (Array.isArray(value)) return value[0] || "";
  return typeof value === "string" ? value : "";
}

function compactSessionSeed(body: any, request: Request): string {
  const sessionId = firstHeader(request, "session_id").trim();
  if (sessionId) return sessionId;
  const conversationId = firstHeader(request, "conversation_id").trim();
  if (conversationId) return conversationId;
  const promptCacheKey =
    body && typeof body.prompt_cache_key === "string"
      ? body.prompt_cache_key.trim()
      : "";
  return promptCacheKey || uuidv4();
}

// Models that will not answer without reasoning; their least is "low". Which
// ones follows no pattern (gpt-6-sol can, gpt-6.2-sol cannot), so each is
// learnt from its own refusal, once.
const alwaysReason = new Set<string>();

/**
 * "none" and "minimal" mean as little reasoning as the model allows. Where
 * that is more than was asked for, the token limit makes room for it.
 */
function leastReasoning(body: any): any {
  const effort = body?.reasoning?.effort;
  const allowed = effort === "none" && !alwaysReason.has(body.model);
  if (allowed || (effort !== "none" && effort !== "minimal")) return body;
  const limit = body.max_output_tokens;
  return {
    ...body,
    reasoning: { ...body.reasoning, effort: "low" },
    ...(limit && { max_output_tokens: limit + UNASKED_REASONING_TOKENS }),
  };
}

export interface CallCodexResponsesOptions {
  body?: any;
  request: Request;
  account: AvailableAccount;
  config: Config;
  signal?: AbortSignal;
  path?: typeof RESPONSES_PATH | typeof RESPONSES_COMPACT_PATH;
}

/**
 * Asks for a reply. `body.stream` says how the caller wants it: as a stream,
 * or whole, as one JSON body. The backend itself only ever streams.
 */
export async function callCodexResponses(
  options: CallCodexResponsesOptions,
): Promise<Response> {
  const asked = options.body ?? options.request.body;
  if (options.path === RESPONSES_COMPACT_PATH) {
    return postCodex({ ...options, body: asked });
  }

  const body = leastReasoning({ ...asked, stream: true });
  let resp = await postCodex({ ...options, body });
  if (resp.status === 400 && body.reasoning?.effort === "none") {
    const refusal = await resp.text();
    if (refusal.includes("reasoning.effort")) {
      alwaysReason.add(body.model);
      resp = await postCodex({ ...options, body: leastReasoning(body) });
    } else {
      resp = new Response(refusal, { status: 400, headers: resp.headers });
    }
  }
  if (!resp.ok) return resp;
  return asked.stream ? begunReply(resp) : wholeReply(resp);
}

async function postCodex(
  options: CallCodexResponsesOptions,
): Promise<Response> {
  const { request, account, config, body } = options;
  const path = options.path ?? RESPONSES_PATH;
  const isCompact = path === RESPONSES_COMPACT_PATH;
  const url = `${BASE_URL}${path}`;
  const timeoutMs = isCompact
    ? config.timeouts["messages-ms"]
    : config.timeouts["stream-messages-ms"];
  const headers = buildCodexHeaders(account, !isCompact, config);

  if (isCompact) {
    const seed = compactSessionSeed(request.body ?? body, request);
    headers.session_id = firstHeader(request, "session_id").trim() || seed;
    headers.conversation_id =
      firstHeader(request, "conversation_id").trim() || seed;
  }

  try {
    return await fetch(url, {
      method: "POST",
      headers,
      body: JSON.stringify(body),
      signal: withTimeoutSignal(timeoutMs, options.signal),
    });
  } catch (err: any) {
    // undici's "fetch failed" hides the real cause — surface it.
    const cause = err?.cause;
    const detail = cause
      ? `${cause.code || cause.name || "error"}: ${cause.message || String(cause)}`
      : err?.message || String(err);
    throw new Error(`codex upstream fetch failed: ${detail}`);
  }
}
