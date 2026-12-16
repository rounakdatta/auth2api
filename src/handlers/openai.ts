import { Request, Response as ExpressResponse } from "express";
import { Config, isDebugLevel } from "../config";
import { extractUsage } from "../accounts/manager";
import { ProviderRegistry } from "../providers/registry";
import { Provider } from "../providers/types";
import { proxyWithRetry, Route } from "../utils/http";
import { tagStatsModel, tagStatsUsage } from "../stats/recorder";
import { buildRoutes } from "./routes";
import {
  resolveModel,
  openaiToAnthropic,
  anthropicToOpenai,
  createStreamState,
  anthropicSSEToChat,
  responsesToAnthropic,
  anthropicToResponses,
  makeResponsesState,
  anthropicSSEToResponses,
} from "../upstream/translator";
import { handleStreamingResponse, readSseEvents } from "../upstream/streaming";
import {
  callCodexResponses,
  normalizeCodexCompactBody,
  normalizeCodexResponsesBody,
} from "../upstream/codex-api";
import { normalizeCursorResponsesBody } from "../upstream/cursor-api";
import {
  chatToResponsesRequest,
  responsesToChatCompletion,
  responsesSSEToChat,
  makeResponsesToChatState,
} from "../upstream/responses-translator";
import { passOnReply } from "../upstream/codex-reply";
import { UnsupportedRequest } from "../upstream/unsupported";

function openaiErrorBody(status: number, body: string): any {
  try {
    const parsed = JSON.parse(body);
    // Codex backend uses { detail: "..." }; Anthropic uses { error: {...} };
    // OpenAI itself uses { error: { message, type, code } }.
    const msg =
      parsed?.error?.message ||
      (typeof parsed?.detail === "string" ? parsed.detail : null) ||
      parsed?.error?.error?.message ||
      "Upstream request failed";
    const type = parsed?.error?.type || "upstream_error";
    return { error: { message: msg, type } };
  } catch {
    return {
      error: { message: "Upstream request failed", type: "upstream_error" },
    };
  }
}

function handlerError(tag: string, resp: ExpressResponse, err: any): void {
  if (err instanceof UnsupportedRequest && !resp.headersSent) {
    resp.status(400).json({
      error: { message: err.message, type: "invalid_request_error" },
    });
    return;
  }
  console.error(`${tag} error:`, err.message);
  if (!resp.headersSent) {
    resp.status(500).json({ error: { message: "Internal server error" } });
  } else if (!resp.writableEnded) {
    resp.end();
  }
}

interface RouteArgs {
  req: Request;
  resp: ExpressResponse;
  config: Config;
  provider: Provider;
  /** The client's request, asking for `model`. */
  body: any;
  model: string;
  stream: boolean;
}

/** Codex's path for /v1/chat/completions: Chat → Responses, and back. */
function codexChatRoute(args: RouteArgs): Route {
  const { req, resp, config, provider, body, model, stream } = args;
  const responsesBody = normalizeCodexResponsesBody(
    chatToResponsesRequest(body),
  );

  if (isDebugLevel(config.debug, "verbose")) {
    console.log("[DEBUG] Translated Chat->Responses body for codex:");
    console.log(JSON.stringify(responsesBody, null, 2));
  }

  return {
    manager: provider.manager,
    model,
    upstream: (account, signal) =>
      provider.callMessages({
        body: responsesBody,
        request: req,
        account,
        config,
        signal,
      }),
    success: async (upstream, account) => {
      if (stream) {
        const includeUsage = body.stream_options?.include_usage !== false;
        const state = makeResponsesToChatState(model, includeUsage);
        const result = await handleStreamingResponse(upstream, resp, {
          onEvent: (event, data) => responsesSSEToChat(event, data, state),
        });
        if (result.completed) {
          provider.manager.recordSuccess(account.token.email, result.usage);
        } else if (!result.clientDisconnected) {
          provider.manager.recordFailure(
            account.token.email,
            "network",
            "stream terminated before completion",
          );
        }
      } else {
        const reply = await upstream.json();
        const usage = extractUsage(reply);
        provider.manager.recordSuccess(account.token.email, usage);
        tagStatsUsage(resp, usage);
        resp.json(responsesToChatCompletion(reply, model));
      }
    },
    errorAdapter: openaiErrorBody,
  };
}

/**
 * Codex's path for /v1/responses, the format its backend speaks itself, less
 * what it refuses of the public API (see normalizeCodexResponsesBody).
 */
function codexResponsesRoute(args: RouteArgs): Route {
  const { req, resp, config, provider, body, model, stream } = args;
  const responsesBody = { ...normalizeCodexResponsesBody(body), stream };

  if (isDebugLevel(config.debug, "verbose")) {
    console.log("[DEBUG] Sanitised /v1/responses body for codex:");
    console.log(JSON.stringify(responsesBody, null, 2));
  }

  return {
    manager: provider.manager,
    model,
    upstream: (account, signal) =>
      provider.callMessages({
        body: responsesBody,
        request: req,
        account,
        config,
        signal,
      }),
    success: async (upstream, account) => {
      if (stream) {
        const result = await handleStreamingResponse(upstream, resp, {
          onEvent: passOnReply(),
        });
        if (result.completed) {
          provider.manager.recordSuccess(account.token.email, result.usage);
        } else if (!result.clientDisconnected) {
          provider.manager.recordFailure(
            account.token.email,
            "network",
            "stream terminated before completion",
          );
        }
      } else {
        const reply = await upstream.json();
        const usage = extractUsage(reply);
        provider.manager.recordSuccess(account.token.email, usage);
        tagStatsUsage(resp, usage);
        resp.json(reply);
      }
    },
    errorAdapter: openaiErrorBody,
  };
}

/**
 * Cursor-specific path for /v1/chat/completions. Cursor's upstream is
 * stream-only, so for `stream:false` we drive the same streaming SSE
 * the provider emits, then collect the deltas into a single
 * `chat.completion` JSON. For `stream:true` we forward the SSE
 * verbatim.
 */
function cursorChatRoute(args: RouteArgs): Route {
  const { req, resp, config, provider, body, model, stream } = args;
  // Always ask the upstream for a stream — Cursor only supports streaming.
  // For non-streaming clients we re-aggregate below before responding.
  const upstreamBody = { ...body, stream: true };

  return {
    manager: provider.manager,
    model,
    upstream: (account, signal) => {
      const cloaked =
        provider.applyCloaking?.({
          body: upstreamBody,
          request: req,
          account,
          config,
        }) ?? upstreamBody;
      return provider.callMessages({
        body: cloaked,
        request: req,
        account,
        config,
        signal,
      });
    },
    success: async (upstream, account) => {
      if (stream) {
        // Pass-through: cursor provider already emits Chat Completions SSE
        // (responseFormat=openai-chat-completions, selected via req.path).
        const result = await handleStreamingResponse(upstream, resp);
        if (result.completed) {
          provider.manager.recordSuccess(account.token.email, result.usage);
        } else if (!result.clientDisconnected) {
          provider.manager.recordFailure(
            account.token.email,
            "network",
            "stream terminated before completion",
          );
        }
        return;
      }

      // Non-streaming: drain the SSE chunks the provider produced and
      // build a single chat.completion JSON. Uses readSseEvents so the
      // trailing-buffer flush bug stays fixed in lockstep with the
      // codex aggregation paths.
      let aggregatedText = "";
      let aggregatedReasoning = "";
      let upstreamError: { message: string; type?: string } | null = null;
      for await (const { data } of readSseEvents(upstream)) {
        if (!data) continue;
        if (data.error) {
          upstreamError = data.error;
          continue;
        }
        const delta = data.choices?.[0]?.delta;
        if (delta) {
          if (typeof delta.content === "string")
            aggregatedText += delta.content;
          if (typeof delta.reasoning_content === "string")
            aggregatedReasoning += delta.reasoning_content;
        }
      }

      if (upstreamError && !aggregatedText && !aggregatedReasoning) {
        if (!resp.headersSent) {
          resp.status(502).json({
            error: {
              message: upstreamError.message,
              type: upstreamError.type || "upstream_error",
            },
          });
        }
        provider.manager.recordFailure(
          account.token.email,
          "server",
          upstreamError.message,
        );
        return;
      }

      const message: Record<string, unknown> = {
        role: "assistant",
        content: aggregatedText,
      };
      if (aggregatedReasoning) message.reasoning_content = aggregatedReasoning;
      const completion = {
        id: `chatcmpl-${Date.now().toString(36)}${Math.random().toString(36).slice(2, 10)}`,
        object: "chat.completion",
        created: Math.floor(Date.now() / 1000),
        model,
        choices: [{ index: 0, message, finish_reason: "stop", logprobs: null }],
        usage: {
          prompt_tokens: 0,
          completion_tokens: 0,
          total_tokens: 0,
        },
      };
      const cursorChatUsage = {
        inputTokens: 0,
        outputTokens: 0,
        cacheCreationInputTokens: 0,
        cacheReadInputTokens: 0,
        reasoningOutputTokens: 0,
      };
      provider.manager.recordSuccess(account.token.email, cursorChatUsage);
      tagStatsUsage(resp, cursorChatUsage);
      resp.json(completion);
    },
    errorAdapter: openaiErrorBody,
  };
}

/** Claude's path for /v1/chat/completions: Chat → Messages, and back. */
function anthropicChatRoute(args: RouteArgs): Route {
  const { req, resp, config, provider, body, model, stream } = args;
  const structured =
    body.response_format?.type === "json_object" ||
    body.response_format?.type === "json_schema";
  const translatedBody = openaiToAnthropic(body);

  if (isDebugLevel(config.debug, "verbose")) {
    console.log("[DEBUG] Translated OpenAI->Anthropic body (before cloaking):");
    console.log(JSON.stringify(translatedBody, null, 2));
  }

  return {
    manager: provider.manager,
    model,
    upstream: (account, signal) => {
      const cloaked =
        provider.applyCloaking?.({
          body: translatedBody,
          request: req,
          account,
          config,
        }) ?? translatedBody;
      return provider.callMessages({
        body: cloaked,
        request: req,
        account,
        config,
        signal,
        structured,
      });
    },
    success: async (upstream, account) => {
      if (stream) {
        const includeUsage = body.stream_options?.include_usage !== false;
        const state = createStreamState(model, includeUsage);
        const result = await handleStreamingResponse(upstream, resp, {
          onEvent: (event, data, usage) =>
            anthropicSSEToChat(event, data, state, usage),
        });
        if (result.completed) {
          provider.manager.recordSuccess(account.token.email, result.usage);
        } else if (!result.clientDisconnected) {
          provider.manager.recordFailure(
            account.token.email,
            "network",
            "stream terminated before completion",
          );
        }
      } else {
        const anthropicResp = await upstream.json();
        const usage = extractUsage(anthropicResp);
        provider.manager.recordSuccess(account.token.email, usage);
        tagStatsUsage(resp, usage);
        resp.json(anthropicToOpenai(anthropicResp, model));
      }
    },
    errorAdapter: openaiErrorBody,
  };
}

function cursorResponsesRoute(args: RouteArgs): Route {
  const { req, resp, config, provider, body, model } = args;
  // Cursor: normalizeCursorResponsesBody forces stream:true and
  // cursor's transport only emits SSE. We deliberately keep the
  // legacy "always stream the response back to the client"
  // behaviour here — converting cursor's openai-responses SSE
  // into a single Responses JSON for non-stream clients would
  // need a dedicated aggregator and isn't required by any caller
  // today (Cursor accounts in the wild call /v1/messages or
  // /v1/chat/completions).
  const normalizedBody = normalizeCursorResponsesBody(body);
  return {
    manager: provider.manager,
    model,
    upstream: (account, signal) =>
      provider.callMessages({
        body: normalizedBody,
        request: req,
        account,
        config,
        signal,
      }),
    success: async (upstream, account) => {
      const result = await handleStreamingResponse(upstream, resp);
      if (result.completed) {
        provider.manager.recordSuccess(account.token.email, result.usage);
      } else if (!result.clientDisconnected) {
        provider.manager.recordFailure(
          account.token.email,
          "network",
          "stream terminated before completion",
        );
      }
    },
    errorAdapter: openaiErrorBody,
  };
}

/** Claude's path for /v1/responses: Responses → Messages, and back. */
function anthropicResponsesRoute(args: RouteArgs): Route {
  const { req, resp, config, provider, body, model, stream } = args;
  const structured =
    body.text?.format?.type === "json_object" ||
    body.text?.format?.type === "json_schema";
  const translatedBody = responsesToAnthropic(body);

  return {
    manager: provider.manager,
    model,
    upstream: (account, signal) => {
      const cloaked =
        provider.applyCloaking?.({
          body: translatedBody,
          request: req,
          account,
          config,
        }) ?? translatedBody;
      return provider.callMessages({
        body: cloaked,
        request: req,
        account,
        config,
        signal,
        structured,
      });
    },
    success: async (upstream, account) => {
      if (stream) {
        const state = makeResponsesState();
        const streamResp = await handleStreamingResponse(upstream, resp, {
          onEvent: (event, data, usage) =>
            anthropicSSEToResponses(event, data, state, model, usage),
        });
        if (streamResp.completed) {
          provider.manager.recordSuccess(account.token.email, streamResp.usage);
        } else if (!streamResp.clientDisconnected) {
          provider.manager.recordFailure(
            account.token.email,
            "network",
            "stream terminated before completion",
          );
        }
      } else {
        const anthropicResp = await upstream.json();
        const usage = extractUsage(anthropicResp);
        provider.manager.recordSuccess(account.token.email, usage);
        tagStatsUsage(resp, usage);
        resp.json(anthropicToResponses(anthropicResp, model));
      }
    },
    errorAdapter: openaiErrorBody,
  };
}

// POST /v1/chat/completions — OpenAI Chat Completions format
export function createChatCompletionsHandler(
  config: Config,
  registry: ProviderRegistry,
) {
  return async (req: Request, resp: ExpressResponse): Promise<void> => {
    try {
      const body = req.body;
      if (
        !body.messages ||
        !Array.isArray(body.messages) ||
        body.messages.length === 0
      ) {
        resp.status(400).json({
          error: {
            message: "messages is required and must be a non-empty array",
          },
        });
        return;
      }

      const stream = !!body.stream;
      const { candidates, accounts } = registry.target(
        body.model || "claude-sonnet-4-6",
      );
      tagStatsModel(resp, candidates[0].model, candidates[0].provider.id);

      // Cursor's wire protocol is closer to the OpenAI Responses API than to
      // Anthropic Messages, so for Cursor we skip the OpenAI->Anthropic
      // translation and ask the Cursor provider to emit Chat Completions
      // SSE / JSON natively (responseFormat is selected by `req.path`).
      // Cursor's chat upstream is also stream-only, so for non-streaming
      // requests we let the provider stream internally and aggregate the
      // pieces before responding with a single chat.completion JSON.
      //
      // Codex's upstream is the OpenAI Responses API. Translate the
      // incoming Chat Completions request into a Responses request, hit
      // the codex backend, then translate the Responses response (stream
      // or non-stream) back into Chat Completions wire format.
      const routes = buildRoutes(candidates, body, (candidate, asked) => {
        const { provider, model } = candidate;
        const args = {
          req,
          resp,
          config,
          provider,
          model,
          stream,
          body: asked,
        };
        if (provider.id === "cursor") return cursorChatRoute(args);
        if (provider.id === "codex") return codexChatRoute(args);
        return anthropicChatRoute(args);
      });
      await proxyWithRetry("ChatCompletions", resp, config, {
        routes,
        accounts,
      });
    } catch (err: any) {
      handlerError("Chat completions", resp, err);
    }
  };
}

// POST /v1/responses — OpenAI Responses API format
export function createResponsesHandler(
  config: Config,
  registry: ProviderRegistry,
) {
  return async (req: Request, resp: ExpressResponse): Promise<void> => {
    try {
      const body = req.body;
      if (!body.input && !body.messages) {
        resp.status(400).json({ error: { message: "input is required" } });
        return;
      }

      const { candidates, accounts } = registry.target(
        body.model || "claude-sonnet-4-6",
      );
      tagStatsModel(resp, candidates[0].model, candidates[0].provider.id);

      // The client-requested streaming intent is captured BEFORE we
      // normalize the upstream body — codex/cursor each force
      // `stream:true` upstream regardless, but the client's original
      // intent decides whether we forward SSE or aggregate locally.
      const stream = !!body.stream;

      const routes = buildRoutes(candidates, body, (candidate, asked) => {
        const { provider, model } = candidate;
        const args = {
          req,
          resp,
          config,
          provider,
          model,
          stream,
          body: asked,
        };
        if (provider.id === "cursor") return cursorResponsesRoute(args);
        if (provider.id === "codex") return codexResponsesRoute(args);
        return anthropicResponsesRoute(args);
      });
      await proxyWithRetry("Responses", resp, config, { routes, accounts });
    } catch (err: any) {
      handlerError("Responses", resp, err);
    }
  };
}

// POST /v1/responses/compact — OpenAI Responses standalone compaction.
// Codex's ChatGPT-account backend exposes the same operation at
// /backend-api/codex/responses/compact, so this handler is also used by
// backend-compatible aliases in server.ts.
export function createResponsesCompactHandler(
  config: Config,
  registry: ProviderRegistry,
) {
  return async (req: Request, resp: ExpressResponse): Promise<void> => {
    try {
      const body = req.body || {};
      const model = resolveModel(body.model || "gpt-5-codex");
      const provider = registry.forModel(model);
      tagStatsModel(resp, model, provider.id);

      if (provider.id !== "codex") {
        resp.status(400).json({
          error: {
            message: `responses/compact is only supported for the codex provider, got ${provider.id}`,
            type: "unsupported_endpoint",
          },
        });
        return;
      }

      const compactBody = normalizeCodexCompactBody(body);

      if (isDebugLevel(config.debug, "verbose")) {
        console.log("[DEBUG] Forwarding /responses/compact body for codex:");
        console.log(JSON.stringify(compactBody, null, 2));
      }

      await proxyWithRetry("ResponsesCompact(codex)", resp, config, {
        manager: provider.manager,
        upstream: (account, signal) =>
          callCodexResponses({
            body: compactBody,
            request: req,
            account,
            config,
            signal,
            path: "/codex/responses/compact",
          }),
        success: async (upstream, account) => {
          let usage: any = null;
          let streamUsage: any = null;
          const contentType = upstream.headers.get("content-type") || "";

          if (contentType.includes("text/event-stream")) {
            const result = await handleStreamingResponse(upstream, resp);
            streamUsage = result.usage;
          } else {
            const text = await upstream.text();
            try {
              usage = JSON.parse(text)?.usage ?? null;
            } catch {
              /* best-effort stats only */
            }
            if (contentType) resp.setHeader("Content-Type", contentType);
            resp.status(upstream.status).send(text);
          }

          const codexCompactUsage = {
            inputTokens: usage?.input_tokens || streamUsage?.inputTokens || 0,
            outputTokens:
              usage?.output_tokens || streamUsage?.outputTokens || 0,
            cacheCreationInputTokens: 0,
            cacheReadInputTokens:
              usage?.input_tokens_details?.cached_tokens ||
              streamUsage?.cacheReadInputTokens ||
              0,
            reasoningOutputTokens:
              usage?.output_tokens_details?.reasoning_tokens ||
              streamUsage?.reasoningOutputTokens ||
              0,
          };
          provider.manager.recordSuccess(
            account.token.email,
            codexCompactUsage,
          );
          tagStatsUsage(resp, codexCompactUsage);
        },
        errorAdapter: openaiErrorBody,
      });
    } catch (err: any) {
      handlerError("Responses compact", resp, err);
    }
  };
}
