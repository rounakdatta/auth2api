import { ProviderId } from "../auth/types";
import { limitIsAccountWide, servesOnExtraUsage } from "./allowance";
import type {
  AccountFailureKind,
  AccountManager,
  AccountResult,
  AccountState,
} from "./manager";

const STICKY_MIN_MS = 20 * 60 * 1000; // 20 minutes
const STICKY_MAX_MS = 60 * 60 * 1000; // 60 minutes

function randomStickyDuration(): number {
  return STICKY_MIN_MS + Math.random() * (STICKY_MAX_MS - STICKY_MIN_MS);
}

// rank() classes, best first.
const RANK_ASK = 0;
const RANK_PLAN = 1;
const RANK_EXTRA_USAGE = 2;
// An account that was asked and still said nothing ranks as plan allowance
// that refills last: it takes its turn after the accounts known to refill
// sooner.
const UNKNOWN_REFILL = Number.MAX_SAFE_INTEGER;

/** Orders ranks element by element; a missing element is 0. */
function compareRank(a: number[], b: number[]): number {
  for (let i = 0; i < Math.max(a.length, b.length); i++) {
    const d = (a[i] ?? 0) - (b[i] ?? 0);
    if (d !== 0) return d;
  }
  return 0;
}

// Lower = more recoverable, preferred when all accounts are unavailable
const FAILURE_PRIORITY: Record<AccountFailureKind, number> = {
  rate_limit: 0,
  server: 1,
  network: 2,
  forbidden: 3,
  auth: 4,
};

/**
 * Which account to prefer, from what its provider last said about it. Lower
 * sorts first:
 *   [ASK]            not heard from yet, or the week it described has
 *                    ended: ask it, so the choice works from facts; once
 *                    a stretch at most, as it may keep saying nothing
 *   [PLAN, t]        within its plan allowance: the week that refills
 *                    soonest (t) first, since whatever is left of it is
 *                    lost at the refill, while the other accounts'
 *                    allowance stays in reserve
 *   [EXTRA_USAGE, t] a limit hit (a window, or one model's cap), so it
 *                    serves on paid extra usage or not at all: only when no
 *                    account has plan allowance left
 * A cap on one model alone, with no extra usage paid, leaves the account
 * on [PLAN]: it still serves the other models.
 * When none of the accounts reports an allowance (Cursor), all rank [ASK],
 * so they take turns.
 */
function rank(acct: AccountState, now: number, reporting: boolean): number[] {
  const allowance = acct.allowance;
  const week = allowance?.windows["7d"];
  if (!allowance || !week || week.resetsAt === null || week.resetsAt <= now) {
    return reporting && now - acct.askedAt < STICKY_MAX_MS
      ? [RANK_PLAN, UNKNOWN_REFILL]
      : [RANK_ASK];
  }
  const limitHit =
    (allowance.status === "rejected" &&
      allowance.resetsAt !== null &&
      allowance.resetsAt > now &&
      (servesOnExtraUsage(allowance) || limitIsAccountWide(allowance))) ||
    Object.values(allowance.windows).some(
      (w) => w.status === "rejected" && w.resetsAt !== null && w.resetsAt > now,
    );
  return [limitHit ? RANK_EXTRA_USAGE : RANK_PLAN, week.resetsAt];
}

/**
 * Chooses the account that serves the next request, out of one provider's
 * accounts or out of several providers' together (a model group): the same
 * rules either way.
 */
export class Rotation {
  private current: AccountState | null = null;
  private stickyUntil: number = 0; // timestamp until which current is sticky

  constructor(private readonly managers: AccountManager[]) {}

  /**
   * Sticky account selection. The current account keeps serving for a
   * sticky 20-60 min, so prompt caches stay warm and a brief failure
   * elsewhere does not pull traffic back and forth. When that ends, or the
   * account cools down, the best-ranked account not in cooldown serves (see
   * rank), taking turns with any that rank equal. The one exception: an
   * account that has started on paid extra usage gives way at once to one
   * with plan allowance.
   *
   * `only` names the providers that can serve this one request.
   */
  getNextAccount(only?: ReadonlySet<ProviderId>): AccountResult {
    const seats = this.managers
      .filter((manager) => !only || only.has(manager.provider))
      .flatMap((manager) =>
        manager.states().map((state) => ({ manager, state })),
      );
    if (seats.length === 0) {
      return { account: null, failureKind: null, retryAfterMs: null };
    }

    const now = Date.now();
    const usable = seats.filter(({ state }) => state.cooldownUntil <= now);
    const reporting = seats.some(({ state }) => state.allowance !== null);
    const rankOf = (seat: (typeof seats)[number]) =>
      rank(seat.state, now, reporting);

    if (usable.length > 0) {
      const best = usable.map(rankOf).sort(compareRank)[0];

      const current = usable.find(({ state }) => state === this.current);
      if (
        current &&
        now < this.stickyUntil &&
        !(rankOf(current)[0] === RANK_EXTRA_USAGE && best[0] < RANK_EXTRA_USAGE)
      ) {
        return { account: current.manager.available(current.state) };
      }

      // Equals take turns, starting after the last one served.
      const last = seats.findIndex(({ state }) => state === this.current);
      const turns = [...seats.slice(last + 1), ...seats.slice(0, last + 1)];
      const next = turns.find(
        (seat) =>
          usable.includes(seat) && compareRank(rankOf(seat), best) === 0,
      )!;
      const asking = best[0] === RANK_ASK && reporting;
      if (asking) next.state.askedAt = now;
      // One request that the current account's provider cannot serve is a
      // detour: everybody else's stretch with that account goes on.
      if (!this.current || last >= 0) {
        this.current = next.state;
        // Asking an unheard-from account is one request, not a stretch: the
        // next request chooses again, from what it said.
        this.stickyUntil = asking ? now : now + randomStickyDuration();
      }
      return { account: next.manager.available(next.state) };
    }

    // All accounts in cooldown. Say when the first one that waiting can
    // bring back is back: a spent allowance can sit out for hours while
    // another account is seconds from serving again.
    const recoverable = (kind: AccountFailureKind) =>
      kind !== "auth" && kind !== "forbidden";
    const first = seats[0].state;
    let bestKind: AccountFailureKind = first.lastFailureKind ?? "network";
    let bestRemainingMs = Math.max(0, first.cooldownUntil - now);
    for (const { state: acct } of seats.slice(1)) {
      const kind = acct.lastFailureKind ?? "network";
      const remainingMs = Math.max(0, acct.cooldownUntil - now);
      const better =
        recoverable(kind) !== recoverable(bestKind)
          ? recoverable(kind)
          : recoverable(kind)
            ? remainingMs < bestRemainingMs ||
              (remainingMs === bestRemainingMs &&
                FAILURE_PRIORITY[kind] < FAILURE_PRIORITY[bestKind])
            : FAILURE_PRIORITY[kind] < FAILURE_PRIORITY[bestKind] ||
              (FAILURE_PRIORITY[kind] === FAILURE_PRIORITY[bestKind] &&
                remainingMs < bestRemainingMs);
      if (better) {
        bestKind = kind;
        bestRemainingMs = remainingMs;
      }
    }

    return {
      account: null,
      failureKind: bestKind,
      retryAfterMs: recoverable(bestKind) ? bestRemainingMs : null,
    };
  }
}
