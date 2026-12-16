/**
 * What a provider says about a subscription account's allowance, on every
 * response it gives, success or 429. One shape for both, Anthropic's, so
 * that one rule can choose among all the accounts (see Rotation).
 *
 * Anthropic sends it as `anthropic-ratelimit-unified-*` headers (the ones
 * Claude Code reads to show usage):
 *
 *   status          allowed | allowed_warning | rejected: is its limit hit?
 *   representative-claim  which limit that is: five_hour, seven_day, or
 *                   one model's own (seven_day_opus, seven_day_sonnet, ...)
 *   reset           epoch seconds when that limit refills
 *   5h-*, 7d-*      per window: utilization (a fraction, can pass 1), reset,
 *                   status (rejected once that window is spent)
 *   overage-status  allowed | rejected: may it carry on as paid extra usage?
 *
 * A hit limit refuses requests only when extra usage may not take over
 * (Claude Code's own rule): `rejected` with overage `allowed` still serves.
 *
 * ChatGPT sends it as `x-codex-*` headers (the ones Codex reads to show
 * usage), two windows (five hours and a week on a Team plan), each with:
 *
 *   {primary,secondary}-used-percent, -window-minutes, -reset-at
 *   credits-has-credits, credits-unlimited  may it carry on, on paid credits?
 *
 * A window at 100% is spent. Cursor responses carry neither, and nor does
 * count_tokens, so for them this reads null.
 */

export interface AllowanceWindow {
  utilization: number | null;
  /** Epoch milliseconds. */
  resetsAt: number | null;
  status: string | null;
}

export interface Allowance {
  status: string | null;
  /** Which limit `status` and `resetsAt` describe. */
  claim: string | null;
  /** Epoch milliseconds when the limiting window refills. */
  resetsAt: number | null;
  windows: { [name: string]: AllowanceWindow };
  overage: string | null;
  /** Epoch milliseconds. */
  observedAt: number;
}

const PREFIX = "anthropic-ratelimit-unified-";
const WINDOWS = ["5h", "7d"];
// The limits that cover every model. A model's own cap leaves the account
// serving the others.
const ACCOUNT_WIDE = new Set(["five_hour", "seven_day"]);

function num(value: string | null): number | null {
  if (value === null || value.trim() === "") return null;
  const n = Number(value);
  return Number.isFinite(n) ? n : null;
}

function epochMs(value: string | null): number | null {
  const seconds = num(value);
  return seconds === null ? null : seconds * 1000;
}

export function readAllowance(
  headers: Headers,
  now = Date.now(),
): Allowance | null {
  return readAnthropic(headers, now) ?? readCodex(headers, now);
}

/** 300 → "5h", 10080 → "7d": Anthropic's names for the same windows. */
function windowName(minutes: number): string {
  return minutes % 1440 === 0 ? `${minutes / 1440}d` : `${minutes / 60}h`;
}

function readCodex(headers: Headers, now: number): Allowance | null {
  const get = (name: string) => headers.get(`x-codex-${name}`);
  const yes = (name: string) => get(name)?.toLowerCase() === "true";
  const windows: Allowance["windows"] = {};
  for (const which of ["primary", "secondary"]) {
    const used = num(get(`${which}-used-percent`));
    const minutes = num(get(`${which}-window-minutes`));
    if (used === null || !minutes) continue;
    windows[windowName(minutes)] = {
      utilization: used / 100,
      resetsAt: epochMs(get(`${which}-reset-at`)),
      status: used >= 100 ? "rejected" : "allowed",
    };
  }
  if (Object.keys(windows).length === 0) return null;
  // Out until every spent window has refilled.
  const spent = Object.values(windows).filter((w) => w.status === "rejected");
  const refills = spent.map((w) => w.resetsAt).filter((t) => t !== null);
  return {
    status: spent.length ? "rejected" : "allowed",
    claim: null,
    resetsAt: refills.length ? Math.max(...refills) : null,
    windows,
    overage:
      yes("credits-has-credits") || yes("credits-unlimited")
        ? "allowed"
        : "rejected",
    observedAt: now,
  };
}

function codexRefill(errorBody: string): number | null {
  const seconds = /"resets_at":\s*(\d+)/.exec(errorBody)?.[1];
  return epochMs(seconds ?? null);
}

function readAnthropic(headers: Headers, now: number): Allowance | null {
  const get = (name: string) => headers.get(PREFIX + name);
  const windows: Allowance["windows"] = {};
  for (const name of WINDOWS) {
    const window: AllowanceWindow = {
      utilization: num(get(`${name}-utilization`)),
      resetsAt: epochMs(get(`${name}-reset`)),
      status: get(`${name}-status`),
    };
    if (
      window.utilization !== null ||
      window.resetsAt !== null ||
      window.status !== null
    ) {
      windows[name] = window;
    }
  }
  const status = get("status");
  if (status === null && Object.keys(windows).length === 0) return null;
  return {
    status,
    claim: get("representative-claim"),
    resetsAt: epochMs(get("reset")),
    windows,
    overage: get("overage-status"),
    observedAt: now,
  };
}

/** Its limit is hit, but it carries on as paid extra usage. */
export function servesOnExtraUsage(allowance: Allowance): boolean {
  return (
    allowance.status === "rejected" &&
    (allowance.overage === "allowed" || allowance.overage === "allowed_warning")
  );
}

/**
 * The limit it hit covers every model: the five-hour or weekly allowance. A
 * response that does not name its limit counts only when one of those
 * windows says it is spent.
 */
export function limitIsAccountWide(allowance: Allowance): boolean {
  if (allowance.claim !== null) return ACCOUNT_WIDE.has(allowance.claim);
  return Object.values(allowance.windows).some((w) => w.status === "rejected");
}

/**
 * When a 429'd account can serve again, by its own account. Undefined when
 * the response does not say, and the caller's own backoff applies.
 *   - five-hour or weekly allowance spent: its refill time
 *   - one model's cap spent: undefined, as the account still serves the
 *     other models
 *   - any other 429 (a burst, or one while on extra usage): Retry-After
 * For ChatGPT, a spent window means its refill time whatever the credits:
 * had they been taking over, there would be no 429. Its error names that
 * time too, {"error": {"resets_at": <epoch seconds>}}, should the headers
 * not.
 */
export function rateLimitedUntil(
  headers: Headers,
  now = Date.now(),
  errorBody = "",
): number | undefined {
  const retryAfter = num(headers.get("retry-after"));
  const retryAt =
    retryAfter !== null && retryAfter > 0 ? now + retryAfter * 1000 : undefined;
  const refill = readCodex(headers, now)?.resetsAt ?? codexRefill(errorBody);
  if (refill && refill > now) return refill;
  const allowance = readAnthropic(headers, now);
  if (allowance?.status === "rejected" && !servesOnExtraUsage(allowance)) {
    if (!limitIsAccountWide(allowance)) return undefined;
    return allowance.resetsAt !== null && allowance.resetsAt > now
      ? allowance.resetsAt
      : retryAt;
  }
  return retryAt;
}
