import { Request, Response as ExpressResponse } from "express";
import { Config, isDebugLevel } from "../config";
import { extractUsage } from "../accounts/manager";
import { ProviderRegistry } from "../providers/registry";
import { Provider } from "../providers/types";
import { proxyWithRetry, Route } from "../utils/http";
import { buildRoutes } from "./routes";
import { handleStreamingResponse } from "../upstream/streaming";
import { normalizeCodexResponsesBody } from "../upstream/codex-api";
import { tagStatsModel, tagStatsUsage } from "../stats/recorder";
import {
  anthropicToResponsesRequest,
  loosened,
  responsesToAnthropicMessage,
  responsesSSEToAnthropic,
  makeResponsesToAnthropicState,
} from "../upstream/responses-translator";
import { UnsupportedRequest } from "../upstream/unsupported";

const ERROR_TYPES: Record<number, string> = {
  400: "invalid_request_error",
  401: "authentication_error",
  403: "permission_error",
  404: "not_found_error",
  413: "request_too_large",
  429: "rate_limit_error",
};

/** An error of Codex's, {error: {message}} or {detail}, in Anthropic's shape. */
function anthropicErrorBody(status: number, body: string): any {
  let message = body;
  try {
    const parsed = JSON.parse(body);
    message = parsed.error?.message ?? parsed.detail ?? body;
  } catch {
    /* not JSON: as it came */
  }
  return {
    type: "error",
    error: { type: ERROR_TYPES[status] ?? "api_error", message },
  };
}

function handlerError(tag: string, resp: ExpressResponse, err: any): void {
  if (err instanceof UnsupportedRequest && !resp.headersSent) {
    resp
      .status(400)
      .json(anthropicErrorBody(400, JSON.stringify({ detail: err.message })));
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
}

/** Codex's path for /v1/messages: Messages → Responses, and back. */
function codexMessagesRoute(args: RouteArgs): Route {
  const { req, resp, config, provider, body, model } = args;
  const responsesBody = normalizeCodexResponsesBody(
    anthropicToResponsesRequest(body),
  );

  if (isDebugLevel(config.debug, "verbose")) {
    console.log("[DEBUG] Translated Anthropic->Responses body for codex:");
    console.log(JSON.stringify(responsesBody, null, 2));
  }

  return {
    manager: provider.manager,
    model,
    upstream: async (account, signal) => {
      const ask = (asked: any) =>
        provider.callMessages({
          body: asked,
          request: req,
          account,
          config,
          signal,
        });
      const reply = await ask(responsesBody);
      const loose = reply.status === 400 && loosened(responsesBody);
      if (!loose) return reply;
      const refusal = await reply.clone().text();
      return refusal.includes("Invalid schema") ? ask(loose) : reply;
    },
    success: async (upstream, account) => {
      if (body.stream) {
        const state = makeResponsesToAnthropicState(model);
        const result = await handleStreamingResponse(upstream, resp, {
          onEvent: (event, data) => responsesSSEToAnthropic(event, data, state),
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
        resp.json(responsesToAnthropicMessage(reply, model));
      }
    },
    errorAdapter: anthropicErrorBody,
  };
}

/** Claude's own format, so it goes through as it came; Cursor's adapter too. */
function nativeMessagesRoute(args: RouteArgs): Route {
  const { req, resp, config, provider, body, model } = args;
  // Cursor only ever streams; force `stream:true` so the upstream call is
  // routed through our SSE adapter even when the client asked for a
  // non-streaming response. We still respond with SSE in that case
  // because converting Cursor's protobuf reply to Anthropic non-stream
  // JSON is a separate adapter we haven't written yet.
  const stream = provider.id === "cursor" ? true : !!body.stream;

  return {
    manager: provider.manager,
    model,
    upstream: (account, signal) => {
      const cloaked =
        provider.applyCloaking?.({
          body,
          request: req,
          account,
          config,
        }) ?? body;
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
      } else {
        const anthropicResp = await upstream.json();
        const usage = extractUsage(anthropicResp);
        provider.manager.recordSuccess(account.token.email, usage);
        tagStatsUsage(resp, usage);
        resp.json(anthropicResp);
      }
    },
  };
}

// POST /v1/messages — Anthropic native format passthrough
export function createMessagesHandler(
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

      if (isDebugLevel(config.debug, "verbose")) {
        console.log("[DEBUG] Incoming /v1/messages body:");
        console.log(JSON.stringify(body, null, 2));
      }

      const { candidates, accounts } = registry.target(
        body.model || "claude-sonnet-4-6",
      );
      tagStatsModel(resp, candidates[0].model, candidates[0].provider.id);

      const routes = buildRoutes(candidates, body, (candidate, asked) => {
        const { provider, model } = candidate;
        const args = { req, resp, config, provider, model, body: asked };
        // Codex's upstream is the OpenAI Responses API: a dedicated path
        // translates Anthropic Messages requests into Responses requests and
        // the replies back. Cursor speaks Responses too, but its callMessages
        // re-encodes the stream itself when invoked through /v1/messages.
        return provider.id === "codex"
          ? codexMessagesRoute(args)
          : nativeMessagesRoute(args);
      });
      await proxyWithRetry("Messages", resp, config, { routes, accounts });
    } catch (err: any) {
      handlerError("Messages", resp, err);
    }
  };
}

// POST /v1/messages/count_tokens — passthrough
export function createCountTokensHandler(
  config: Config,
  registry: ProviderRegistry,
) {
  return async (req: Request, resp: ExpressResponse): Promise<void> => {
    try {
      const body = req.body;
      const { candidates } = registry.target(
        body?.model || "claude-sonnet-4-6",
      );
      // In a group, whichever provider can count answers for all.
      const { provider, model } =
        candidates.find((c) => c.provider.callCountTokens) ?? candidates[0];
      tagStatsModel(resp, model, provider.id);

      if (!provider.callCountTokens) {
        resp.status(501).json({
          error: {
            message: `count_tokens is not supported for the ${provider.id} provider.`,
            type: "unsupported_endpoint_for_provider",
            provider: provider.id,
          },
        });
        return;
      }

      const callCountTokens = provider.callCountTokens.bind(provider);
      await proxyWithRetry("CountTokens", resp, config, {
        manager: provider.manager,
        upstream: (account, signal) =>
          callCountTokens({
            body: body?.model ? { ...body, model } : body,
            request: req,
            account,
            config,
            signal,
          }),
        success: async (upstream, account) => {
          provider.manager.recordSuccess(account.token.email);
          const data = await upstream.json();
          resp.json(data);
        },
      });
    } catch (err: any) {
      handlerError("Count tokens", resp, err);
    }
  };
}
