import { Response as ExpressResponse } from "express";
import {
  AccountFailureKind,
  AccountManager,
  AccountResult,
  AvailableAccount,
} from "../accounts/manager";
import { rateLimitedUntil } from "../accounts/allowance";
import type { Rotation } from "../accounts/rotation";
import { ProviderId } from "../auth/types";
import { Config, isDebugLevel } from "../config";

export const MAX_RETRIES = 3;
// What another account of the same vendor may well answer. The rest is not
// about the account: a 4xx turns down the request, and Anthropic's 529 says
// that the whole of it is overloaded.
export const RETRYABLE_STATUSES = new Set([429, 500, 502, 503, 504]);

export function classifyFailure(status: number): AccountFailureKind {
  if (status === 429) return "rate_limit";
  if (status === 401) return "auth";
  if (status === 403) return "forbidden";
  return "server";
}

const FAILURE_RESPONSES: Record<
  AccountFailureKind,
  { status: number; message: string }
> = {
  rate_limit: {
    status: 429,
    message: "Rate limited on the configured account",
  },
  auth: {
    status: 503,
    message: "Configured account requires re-authentication",
  },
  forbidden: { status: 503, message: "Configured account is forbidden" },
  server: { status: 503, message: "Upstream server temporarily unavailable" },
  network: { status: 503, message: "Upstream network temporarily unavailable" },
};

function statsContext(resp: ExpressResponse): any {
  return (resp.locals as any)?.stats;
}

function tagStatsFailure(
  resp: ExpressResponse,
  failureKind: string | null,
  provider?: ProviderId,
): void {
  const ctx = statsContext(resp);
  if (!ctx) return;
  ctx.failureKind = failureKind;
  if (provider) ctx.provider = provider;
}

export function accountUnavailable(
  resp: ExpressResponse,
  result: Extract<AccountResult, { account: null }>,
  provider: ProviderId,
): void {
  const { failureKind, retryAfterMs } = result;
  tagStatsFailure(resp, failureKind || "no_account", provider);

  // No accounts at all for this provider.
  if (!failureKind) {
    resp.status(503).json({
      error: {
        message: `No ${provider} accounts loaded. Run: auth2api --login --provider=${provider}`,
        type: "no_account_for_provider",
        provider,
      },
    });
    return;
  }

  const { status, message } = FAILURE_RESPONSES[failureKind];
  if (retryAfterMs && retryAfterMs > 0) {
    resp.setHeader(
      "Retry-After",
      Math.max(1, Math.ceil(retryAfterMs / 1000)).toString(),
    );
  }
  resp.status(status).json({ error: { message } });
}

/** One way to answer a request: a provider's accounts, and how to ask them. */
export interface Route {
  manager: AccountManager;
  /** The model this route asks for; recorded in the stats. */
  model?: string;
  upstream: (
    account: AvailableAccount,
    signal: AbortSignal,
  ) => Promise<Response>;
  success: (upstream: Response, account: AvailableAccount) => Promise<void>;
  /**
   * Optional translator from upstream error body to client-format error body.
   * Required when the inbound and outbound formats differ (e.g. OpenAI Chat
   * client hitting Anthropic upstream) so we don't leak provider-shaped errors.
   */
  errorAdapter?: (status: number, body: string) => any;
}

/**
 * A request that several providers can answer: one route each, and the
 * rotation that says which account's turn it is.
 */
export interface RouteChoice {
  routes: Route[];
  accounts: Pick<Rotation, "getNextAccount">;
}

export type ProxyOptions = (Route | RouteChoice) & { maxRetries?: number };

function waitForRetry(ms: number, signal: AbortSignal): Promise<boolean> {
  if (signal.aborted) return Promise.resolve(false);

  return new Promise((resolve) => {
    const timer = setTimeout(() => {
      cleanup();
      resolve(true);
    }, ms);
    const onAbort = () => {
      cleanup();
      resolve(false);
    };
    const cleanup = () => {
      clearTimeout(timer);
      signal.removeEventListener("abort", onAbort);
    };

    signal.addEventListener("abort", onAbort, { once: true });
  });
}

export async function proxyWithRetry(
  tag: string,
  resp: ExpressResponse,
  config: Config,
  options: ProxyOptions,
): Promise<void> {
  const { routes, accounts } =
    "routes" in options
      ? options
      : { routes: [options], accounts: options.manager };
  const maxRetries = options.maxRetries ?? MAX_RETRIES;
  // The providers that may still answer this request.
  const open = new Set(routes.map((r) => r.manager.provider));
  let route = routes[0];
  let lastStatus = 500;
  let lastErrBody = "";
  let lastRetryAfter: string | null = null;
  const refreshedAccounts = new Set<string>();

  const requestController = new AbortController();
  const abortRequest = () => {
    if (!requestController.signal.aborted) {
      requestController.abort(new Error("client disconnected"));
    }
  };
  resp.on("close", abortRequest);

  try {
    for (let attempt = 0; attempt < maxRetries; attempt++) {
      const result = accounts.getNextAccount(open);
      if (!result.account) {
        // Turned down by those who could be asked: the client hears their own
        // words, not that nobody else is free.
        if (attempt > 0 && !RETRYABLE_STATUSES.has(lastStatus)) break;
        return accountUnavailable(resp, result, route.manager.provider);
      }
      const account = result.account;
      route =
        routes.find((r) => r.manager.provider === account.provider) ?? route;
      const { manager } = route;
      manager.recordAttempt(account.token.email);
      // Surface upstream account attribution to the per-request stats slot
      // (set by server.ts requireApiKey middleware). Done here so failure
      // paths and abandoned requests still get an account label, not just
      // success calls.
      const statsCtx = (resp.locals as any)?.stats;
      if (statsCtx) {
        statsCtx.accountEmail = account.token.email;
        statsCtx.provider = manager.provider;
        if (route.model) statsCtx.model = route.model;
      }

      let upstream: Response;
      try {
        upstream = await route.upstream(account, requestController.signal);
      } catch (err: any) {
        if (requestController.signal.aborted) return;
        lastStatus = 502;
        tagStatsFailure(resp, "network", manager.provider);
        manager.recordFailure(account.token.email, "network", err.message);
        if (isDebugLevel(config.debug, "errors")) {
          console.error(
            `${tag} attempt ${attempt + 1} network failure: ${err.message}`,
          );
        }
        if (attempt < maxRetries - 1) {
          const shouldContinue = await waitForRetry(
            (attempt + 1) * 1000,
            requestController.signal,
          );
          if (!shouldContinue) return;
          continue;
        }
        resp.status(502).json({ error: { message: "Upstream network error" } });
        return;
      }

      // Anthropic and ChatGPT report the account's allowance on every
      // response, success or not; the account choice works from it (Rotation).
      manager.recordAllowance(account.token.email, upstream.headers);

      if (upstream.ok) {
        tagStatsFailure(resp, null, manager.provider);
        try {
          await route.success(upstream, account);
        } catch (err: any) {
          if (requestController.signal.aborted || resp.destroyed) return;
          tagStatsFailure(resp, "handler_error", manager.provider);
          const message = err?.message || String(err);
          if (isDebugLevel(config.debug, "errors")) {
            console.error(`${tag} success handler failed: ${message}`);
          }
          if (!resp.headersSent) {
            resp
              .status(500)
              .json({ error: { message: "Internal server error" } });
          } else if (!resp.writableEnded) {
            resp.end();
          }
        }
        return;
      }

      lastStatus = upstream.status;
      tagStatsFailure(
        resp,
        lastStatus >= 400 && lastStatus < 500
          ? lastStatus === 401 || lastStatus === 403 || lastStatus === 429
            ? classifyFailure(lastStatus)
            : "client_error"
          : classifyFailure(lastStatus),
        manager.provider,
      );
      lastRetryAfter = upstream.headers.get("retry-after");
      try {
        lastErrBody = await upstream.text();
        if (isDebugLevel(config.debug, "errors")) {
          console.error(
            `${tag} attempt ${attempt + 1} failed (${lastStatus}): ${lastErrBody}`,
          );
        }
      } catch {
        /* ignore */
      }

      if (lastStatus === 401) {
        // Only refresh once per account per proxy attempt. A second 401 after a
        // successful refresh usually means the cause isn't the access token (bad
        // header, account state, server-side issue) — refreshing again would
        // burn a freshly rotated refresh token for nothing, and on Codex this
        // races with the documented refresh_token_reused failure mode
        // (openai/codex#10332).
        const id = `${manager.provider} ${account.token.email}`;
        if (!refreshedAccounts.has(id)) {
          refreshedAccounts.add(id);
          const refreshed = await manager.refreshAccount(account.token.email);
          if (refreshed) {
            attempt--;
            continue;
          }
        } else {
          // Rested for a while, rather than renewed again at each request.
          const detail = "refused right after its renewal";
          manager.recordFailure(account.token.email, "auth", detail);
        }
        // It is out (a failed refresh records that itself); another account
        // need not wait.
        continue;
      } else if (
        lastStatus === 403 ||
        lastStatus === 429 ||
        lastStatus >= 500
      ) {
        // Account-level failures: cooldown, may retry on another account. A
        // 429 says itself how long the account is out, when it says at all.
        manager.recordFailure(
          account.token.email,
          classifyFailure(lastStatus),
          undefined,
          lastStatus === 429
            ? rateLimitedUntil(upstream.headers, Date.now(), lastErrBody)
            : undefined,
        );
      }
      // Otherwise none of this provider's accounts will answer it. In a model
      // group another provider may: the vendors differ in what they accept,
      // and are seldom overloaded together.
      if (!RETRYABLE_STATUSES.has(lastStatus)) {
        if (open.size === 1) break;
        open.delete(manager.provider);
        console.error(
          `${tag}: ${manager.provider} turned down ${route.model ?? "a request"} (${lastStatus}), asking another provider: ${lastErrBody.slice(0, 300)}`,
        );
        continue;
      }
      if (attempt < maxRetries - 1) {
        const shouldContinue = await waitForRetry(
          (attempt + 1) * 1000,
          requestController.signal,
        );
        if (!shouldContinue) return;
      }
    }
  } finally {
    resp.off("close", abortRequest);
  }

  // Client already gone — don't try to write the terminal error response.
  if (
    requestController.signal.aborted ||
    resp.destroyed ||
    resp.writableEnded
  ) {
    return;
  }

  // Forward upstream Retry-After verbatim — most useful on 429.
  if (lastRetryAfter) resp.setHeader("Retry-After", lastRetryAfter);

  // Translate upstream error body if an adapter is provided. This prevents
  // provider-shaped errors (e.g. Anthropic JSON, Codex JSON) leaking into a
  // client expecting OpenAI Chat error shape.
  const adapter = route.errorAdapter;
  if (adapter) {
    try {
      const translated = adapter(lastStatus, lastErrBody);
      resp.status(lastStatus).json(translated);
      return;
    } catch {
      // fall through to default handling
    }
  }

  try {
    const parsed = lastErrBody ? JSON.parse(lastErrBody) : null;
    if (parsed && typeof parsed === "object") {
      resp.status(lastStatus).json(parsed);
    } else {
      resp
        .status(lastStatus)
        .json({ error: { message: "Upstream request failed" } });
    }
  } catch {
    resp
      .status(lastStatus)
      .json({ error: { message: "Upstream request failed" } });
  }
}
