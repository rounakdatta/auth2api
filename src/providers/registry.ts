import { ProviderId } from "../auth/types";
import { resolveModel } from "../upstream/translator";
import { buildAnthropicProvider } from "./anthropic";
import { buildCodexProvider } from "./codex";
import { buildCursorProvider } from "./cursor";
import { Rotation } from "../accounts/rotation";
import { Provider } from "./types";

/** A provider, and the model to ask it for. */
export interface Candidate {
  provider: Provider;
  model: string;
}

/** Who can answer for a requested model name, and whose turn it is. */
export interface Target {
  candidates: Candidate[];
  accounts: Pick<Rotation, "getNextAccount">;
}

export interface ProviderRegistry {
  get(id: ProviderId): Provider;
  /** Provider that should serve `model`. Falls back to anthropic. */
  forModel(model: string): Provider;
  /** The providers that can answer for `model`: several for a model group. */
  target(model: string): Target;
  /** Model groups that at least one logged-in account can serve. */
  groups(): string[];
  all(): Provider[];
  /** Providers that have at least one logged-in account. */
  withAccounts(): Provider[];
}

function buildGroup(
  name: string,
  models: string[],
  providerOf: (model: string) => Provider | undefined,
): Target {
  const candidates = (Array.isArray(models) ? models : []).map((listed) => {
    const model = resolveModel(listed);
    const provider = providerOf(model);
    if (!provider) {
      throw new Error(`model-groups: ${name}: no provider serves "${listed}"`);
    }
    return { provider, model };
  });
  if (candidates.length === 0) {
    throw new Error(`model-groups: ${name} lists no models`);
  }
  if (new Set(candidates.map((c) => c.provider)).size < candidates.length) {
    throw new Error(`model-groups: ${name} lists two models of one provider`);
  }
  const managers = candidates.map((c) => c.provider.manager);
  return { candidates, accounts: new Rotation(managers) };
}

export function buildRegistry(
  authDir: string,
  modelGroups: Record<string, string[]> = {},
): ProviderRegistry {
  const anthropic = buildAnthropicProvider(authDir);
  const codex = buildCodexProvider(authDir);
  const cursor = buildCursorProvider(authDir);
  const byId: Record<ProviderId, Provider> = { anthropic, codex, cursor };
  const ordered: Provider[] = [anthropic, codex, cursor];
  const groups = new Map(
    Object.entries(modelGroups ?? {}).map(([name, models]) => [
      name,
      buildGroup(name, models, (model) =>
        [cursor, codex, anthropic].find((p) => p.matchesModel(model)),
      ),
    ]),
  );

  const forModel = (model: string): Provider => {
    const resolved = resolveModel(model);
    // Explicit `cursor-` / `cr/` prefix always wins so users can force the
    // Cursor backend when they have multiple providers logged in.
    if (cursor.matchesModel(resolved)) return cursor;

    // "Cursor exclusive" mode: when only Cursor has accounts, route every
    // unknown / Anthropic-style / OpenAI-style model through Cursor. This
    // lets clients with hard-coded names (`claude-sonnet-4-5`, `gpt-5.5`,
    // `opus`) work against auth2api without a `cursor-` prefix.
    const cursorOnly =
      cursor.manager.accountCount > 0 &&
      anthropic.manager.accountCount === 0 &&
      codex.manager.accountCount === 0;
    if (cursorOnly) return cursor;

    // Multi-provider setups: fall back to the explicit family routes.
    if (codex.matchesModel(resolved)) return codex;
    if (anthropic.matchesModel(resolved)) return anthropic;
    // Unknown model + multi-provider: keep historical behaviour and
    // dispatch to anthropic so the client gets a clear "no account" error
    // for the right provider.
    return anthropic;
  };

  return {
    get: (id) => {
      const p = byId[id];
      if (!p) throw new Error(`Unknown provider: ${id}`);
      return p;
    },
    forModel,
    target: (model) => {
      const group = groups.get(model);
      if (group) return group;
      const provider = forModel(model);
      return {
        candidates: [{ provider, model: resolveModel(model) }],
        accounts: provider.manager,
      };
    },
    groups: () =>
      [...groups]
        .filter(([, { candidates }]) =>
          candidates.some((c) => c.provider.manager.accountCount > 0),
        )
        .map(([name]) => name),
    all: () => ordered.slice(),
    withAccounts: () => ordered.filter((p) => p.manager.accountCount > 0),
  };
}
