import test, { TestContext } from "node:test";
import assert from "node:assert/strict";

import { AccountManager } from "../src/accounts/manager";
import { callCodexResponses } from "../src/upstream/codex-api";
import {
  __resetCodexModelsCache,
  listCodexModels,
} from "../src/upstream/codex-models";

const config: any = {
  cloaking: { codex: { "cli-version": "0.178.0" } },
  timeouts: { "messages-ms": 5000, "stream-messages-ms": 5000 },
};
const account: any = { token: { accessToken: "t" }, chatgptAccountId: "acct" };

const DONE = new TextEncoder().encode(
  'event: response.completed\ndata: {"response":{"id":"r","output":[]}}\n\n',
);

/** ChatGPT's backend, played by `answer`; returns the requests it got. */
function backend(t: TestContext, answer: (body: any, url: URL) => Response) {
  const seen: any[] = [];
  t.mock.method(global, "fetch", async (input: any, init: any) => {
    const body = init.body ? JSON.parse(init.body) : undefined;
    seen.push({ url: new URL(String(input)), body, headers: init.headers });
    return answer(body, new URL(String(input)));
  });
  return seen;
}

const ask = (body: object) =>
  callCodexResponses({ body, request: {} as any, account, config });

test("a model that will not go without reasoning gets the least it allows, learnt once", async (t) => {
  const seen = backend(t, ({ model, reasoning }) =>
    model === "always" && reasoning?.effort === "none"
      ? Response.json(
          {
            error: { message: "Unsupported value", param: "reasoning.effort" },
          },
          { status: 400 },
        )
      : new Response(DONE),
  );
  const efforts = async (model: string, effort: string) => {
    seen.length = 0;
    const resp = await ask({ model, reasoning: { effort } });
    assert.equal(resp.status, 200);
    return seen.map(({ body }) => body.reasoning.effort);
  };
  assert.deepEqual(await efforts("always", "none"), ["none", "low"]);
  assert.deepEqual(await efforts("always", "none"), ["low"]);
  assert.deepEqual(await efforts("can-do-without", "none"), ["none"]);
  // No current model takes "minimal".
  assert.deepEqual(await efforts("can-do-without", "minimal"), ["low"]);
  assert.deepEqual(await efforts("always", "high"), ["high"]);
});

test("reasoning that was not asked for gets room of its own in the token limit", async (t) => {
  const seen = backend(t, ({ model, reasoning }) =>
    model === "must-reason" && reasoning.effort === "none"
      ? Response.json({ error: { param: "reasoning.effort" } }, { status: 400 })
      : new Response(DONE),
  );
  const limits = async (model: string, effort: string, limit?: number) => {
    seen.length = 0;
    const reasoning = { effort };
    await ask({ model, reasoning, ...(limit && { max_output_tokens: limit }) });
    return seen.map(({ body }) => body.max_output_tokens);
  };
  assert.deepEqual(await limits("need-not", "none", 100), [100]);
  assert.deepEqual(await limits("need-not", "minimal", 100), [100 + 16384]);
  assert.deepEqual(await limits("must-reason", "none", 100), [
    100,
    100 + 16384,
  ]);
  assert.deepEqual(await limits("must-reason", "none"), [undefined]);
  assert.deepEqual(await limits("must-reason", "low", 100), [100]);
});

test("any other refusal comes back as it was said", async (t) => {
  const seen = backend(t, () =>
    Response.json({ detail: "Bad input" }, { status: 400 }),
  );
  const resp = await ask({ model: "m", reasoning: { effort: "none" } });
  assert.equal(resp.status, 400);
  assert.deepEqual(await resp.json(), { detail: "Bad input" });
  assert.equal(seen.length, 1);
});

test("the backend is always asked to stream, the caller gets what it asked for", async (t) => {
  const seen = backend(t, () => new Response(DONE));
  const whole = await ask({ model: "m", stream: false });
  assert.deepEqual(await whole.json(), { id: "r", output: [] });
  const stream = await ask({ model: "m", stream: true });
  assert.match(await stream.text(), /^event: response\.completed/);
  assert.deepEqual(
    seen.map(({ body }) => body.stream),
    [true, true],
  );
});

test("the models listed are those this client version can use, less Codex's internal ones", async (t) => {
  __resetCodexModelsCache();
  t.after(__resetCodexModelsCache);
  const seen = backend(t, () =>
    Response.json({
      models: [
        { slug: "gpt-6.2-sol", visibility: "list" },
        { slug: "codex-auto-review", visibility: "hide" },
      ],
    }),
  );
  const manager = {
    getNextAccount: () => ({ account }),
  } as unknown as AccountManager;
  assert.deepEqual(await listCodexModels(manager, config), [
    { id: "gpt-6.2-sol", owned_by: "openai" },
  ]);
  assert.equal(seen[0].url.searchParams.get("client_version"), "0.178.0");
});
