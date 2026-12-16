import test, { TestContext } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { AddressInfo } from "node:net";

import { saveToken } from "../src/auth/token-storage";
import { ProviderId } from "../src/auth/types";
import { Config } from "../src/config";
import { buildRegistry } from "../src/providers/registry";
import { createServer } from "../src/server";

const GROUPS = { auto: ["claude-sonnet-5-5", "gpt-6.2-sol"] };
const DAY = 24 * 3600;

interface Seen {
  account: string;
  model: string;
  body: any;
}

/** What an account's vendor answers, given the request as it arrives there. */
type Answer = (seen: Seen) => Response;

const anthropicHeaders = (refillsInDays: number) => {
  const refill = String(Math.round(Date.now() / 1000 + refillsInDays * DAY));
  return {
    "anthropic-ratelimit-unified-status": "allowed",
    "anthropic-ratelimit-unified-reset": refill,
    "anthropic-ratelimit-unified-7d-status": "allowed",
    "anthropic-ratelimit-unified-7d-reset": refill,
    "anthropic-ratelimit-unified-7d-utilization": "0.5",
  };
};
const codexHeaders = (refillsInDays: number, used = 10) => ({
  "x-codex-secondary-used-percent": String(used),
  "x-codex-secondary-window-minutes": "10080",
  "x-codex-secondary-reset-at": String(
    Math.round(Date.now() / 1000 + refillsInDays * DAY),
  ),
  "x-codex-credits-has-credits": "False",
});

const claudeSays =
  (text: string, headers: Record<string, string> = {}): Answer =>
  () =>
    Response.json(
      {
        id: "msg_1",
        type: "message",
        role: "assistant",
        content: [{ type: "text", text }],
        stop_reason: "end_turn",
        usage: { input_tokens: 1, output_tokens: 2 },
      },
      { headers },
    );

const gptSays =
  (text: string, headers: Record<string, string> = {}): Answer =>
  () => {
    const ev = (event: string, data: object) =>
      `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`;
    const item = {
      id: "msg_1",
      type: "message",
      role: "assistant",
      content: [{ type: "output_text", text }],
    };
    return new Response(
      ev("response.created", { response: { id: "resp_1" } }) +
        ev("response.output_item.added", { item: { ...item, content: [] } }) +
        ev("response.output_text.delta", { delta: text }) +
        ev("response.output_item.done", { item }) +
        ev("response.completed", {
          response: {
            id: "resp_1",
            status: "completed",
            output: [],
            usage: { input_tokens: 1, output_tokens: 2 },
          },
        }),
      { headers: { "content-type": "text/event-stream", ...headers } },
    );
  };

const refuses =
  (status: number, message: string, headers: Record<string, string> = {}) =>
  () =>
    Response.json({ error: { message } }, { status, headers });

/**
 * The gateway with `accounts` logged in ("claude-…" at Anthropic, "gpt-…" at
 * ChatGPT) and both vendors played by their answers, which a test may change
 * as it goes.
 */
async function gateway(
  t: TestContext,
  accounts: Record<string, Answer>,
  groups: Record<string, string[]> = GROUPS,
  emailOf = (account: string) => account,
) {
  const authDir = fs.mkdtempSync(path.join(os.tmpdir(), "auth2api-groups-"));
  for (const account of Object.keys(accounts)) {
    const provider: ProviderId = account.startsWith("gpt")
      ? "codex"
      : "anthropic";
    saveToken(authDir, {
      accessToken: account,
      refreshToken: "r",
      email: emailOf(account),
      expiresAt: new Date(Date.now() + 365 * DAY * 1000).toISOString(),
      accountUuid: "u",
      provider,
    });
  }
  const config: Config = {
    host: "127.0.0.1",
    port: 0,
    "auth-dir": authDir,
    "api-keys": new Set(["key"]),
    "body-limit": "1mb",
    "model-groups": groups,
    cloaking: { "cli-version": "2.1.88", entrypoint: "cli" },
    timeouts: {
      "messages-ms": 5000,
      "stream-messages-ms": 5000,
      "count-tokens-ms": 5000,
    },
    debug: "off",
  };
  const registry = buildRegistry(authDir, groups);
  for (const provider of registry.all()) provider.manager.load();
  const server = http.createServer(createServer(config, registry));
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address() as AddressInfo;

  const seen: Seen[] = [];
  const refreshes: string[] = [];
  const realFetch = global.fetch;
  global.fetch = (async (input: any, init: any) => {
    const url = String(input);
    if (url.startsWith("http://127.0.0.1")) return realFetch(input, init);
    if (/token/.test(new URL(url).pathname) && !/count/.test(url)) {
      refreshes.push(new URL(url).hostname);
      const error = "refresh_token_invalidated";
      return Response.json({ error }, { status: 401 });
    }
    const account = init.headers.Authorization.replace("Bearer ", "");
    if (url.includes("/codex/models")) return Response.json({ models: [] });
    const body = JSON.parse(init.body);
    const request = { account, model: body.model, body };
    seen.push(request);
    if (url.includes("count_tokens")) return Response.json({ input_tokens: 9 });
    return accounts[account](request);
  }) as typeof fetch;
  const quiet = t.mock.method(console, "error", () => {});

  t.after(async () => {
    global.fetch = realFetch;
    quiet.mock.restore();
    await new Promise((resolve) => server.close(resolve));
    fs.rmSync(authDir, { recursive: true, force: true });
  });

  const call = async (urlPath: string, body?: object) => {
    const resp = await realFetch(`http://127.0.0.1:${port}${urlPath}`, {
      method: body ? "POST" : "GET",
      headers: { "x-api-key": "key", "content-type": "application/json" },
      body: body && JSON.stringify(body),
    });
    return { status: resp.status, body: (await resp.json()) as any };
  };
  const ask = (model: string, extra: object = {}) =>
    call("/v1/messages", {
      model,
      max_tokens: 50,
      messages: [{ role: "user", content: "hi" }],
      ...extra,
    });
  return { accounts, seen, refreshes, call, ask, registry };
}

const text = (reply: { body: any }) => reply.body.content[0].text;

// ── configuration ──

test("a group that cannot work is refused at startup", () => {
  const dir = os.tmpdir();
  assert.throws(() => buildRegistry(dir, { auto: [] }), /auto lists no models/);
  assert.throws(
    () => buildRegistry(dir, { auto: ["llama-4"] }),
    /no provider serves "llama-4"/,
  );
  assert.throws(
    () =>
      buildRegistry(dir, { auto: ["claude-sonnet-5-5", "claude-opus-5-5"] }),
    /two models of one provider/,
  );
});

test("groups are listed first among the models, while someone can serve them", async (t) => {
  const claude = await gateway(t, { "claude-a": claudeSays("a") });
  const { body } = await claude.call("/v1/models");
  assert.equal(body.data[0].id, "auto");
  assert.equal(body.data[0].owned_by, "auth2api");
  const none = buildRegistry(os.tmpdir(), GROUPS);
  assert.deepEqual(none.groups(), []);
});

// ── sharing the load ──

test("a group spends whichever account's week refills soonest, of either vendor", async (t) => {
  t.mock.timers.enable({ apis: ["Date"], now: Date.now() });
  const { accounts, seen, ask } = await gateway(t, {
    "claude-a": claudeSays("claude a", anthropicHeaders(5)),
    "claude-b": claudeSays("claude b", anthropicHeaders(3)),
    "gpt-c": gptSays("gpt c", codexHeaders(1)),
  });
  // The first serves its stretch, the others are heard once each; from then
  // on it is the one whose allowance would be lost soonest.
  await ask("auto");
  t.mock.timers.tick(61 * 60_000);
  for (let i = 0; i < 5; i++) await ask("auto");
  assert.deepEqual(
    seen.map((s) => s.account),
    ["claude-a", "claude-b", "gpt-c", "gpt-c", "gpt-c", "gpt-c"],
  );
  assert.equal(seen[seen.length - 1].model, "gpt-6.2-sol");

  // It is spent: the next soonest takes over, with its own vendor's model.
  accounts["gpt-c"] = refuses(429, "spent", codexHeaders(1, 100));
  assert.equal(text(await ask("auto")), "claude b");
  assert.equal(seen[seen.length - 1].model, "claude-sonnet-5-5");
  accounts["claude-b"] = refuses(429, "spent", {
    ...anthropicHeaders(3),
    "anthropic-ratelimit-unified-status": "rejected",
    "anthropic-ratelimit-unified-representative-claim": "seven_day",
  });
  assert.equal(text(await ask("auto")), "claude a");
});

test("a named model stays with its vendor, even when that is out", async (t) => {
  const { accounts, seen, ask } = await gateway(t, {
    "claude-a": claudeSays("claude a"),
    "gpt-c": gptSays("gpt c"),
  });
  assert.equal(text(await ask("claude-sonnet-5-5")), "claude a");
  assert.equal(text(await ask("gpt-6.2-sol")), "gpt c");
  accounts["claude-a"] = refuses(401, "expired");
  assert.equal((await ask("claude-sonnet-5-5")).status, 401);
  assert.equal((await ask("claude-sonnet-5-5")).status, 503);
  assert.ok(seen.filter((s) => s.account === "gpt-c").length === 1);
});

test("a group answers in the client's own format, whoever serves", async (t) => {
  for (const [account, answer] of [
    ["claude-a", claudeSays("hello")],
    ["gpt-c", gptSays("hello")],
  ] as const) {
    await t.test(account, async (t) => {
      const { call } = await gateway(t, { [account]: answer });
      const messages = [{ role: "user", content: "hi" }];
      const chat = await call("/v1/chat/completions", {
        model: "auto",
        messages,
      });
      assert.equal(chat.body.choices[0].message.content, "hello");
      const responses = await call("/v1/responses", {
        model: "auto",
        input: "hi",
      });
      assert.equal(responses.body.output[0].content[0].text, "hello");
      const anthropic = await call("/v1/messages", {
        model: "auto",
        max_tokens: 9,
        messages,
      });
      assert.equal(text(anthropic), "hello");
    });
  }
});

test("a group asks without the sampling settings that current models refuse", async (t) => {
  const { seen, ask } = await gateway(t, {
    "claude-a": claudeSays("claude a"),
    "gpt-c": gptSays("gpt c"),
  });
  const sampling = { temperature: 0, top_p: 0.9, top_k: 5 };
  await ask("auto", sampling);
  await ask("claude-haiku-4-5", sampling);
  const [inGroup, named] = seen.map(({ body }) => [
    body.temperature,
    body.top_p,
    body.top_k,
  ]);
  assert.deepEqual(inGroup, [undefined, undefined, undefined]);
  assert.deepEqual(named, [0, 0.9, 5]);
});

// ── when one will not answer ──

test("what one vendor turns down, the other answers, and nobody is benched for it", async (t) => {
  const { seen, ask, registry } = await gateway(t, {
    "claude-a": refuses(400, "thinking cannot be disabled for this model"),
    "gpt-c": gptSays("gpt c"),
  });
  const quick = { thinking: { type: "disabled" } };
  for (let i = 0; i < 4; i++) {
    assert.equal(text(await ask("auto", quick)), "gpt c");
  }
  assert.ok(seen.some((s) => s.account === "claude-a"));
  for (const { manager } of registry.withAccounts()) {
    assert.ok(manager.getSnapshots().every((s) => s.available));
  }
});

test("what both turn down comes back in the words of the last asked", async (t) => {
  const { seen, ask } = await gateway(t, {
    "claude-a": refuses(400, "not for me"),
    "gpt-c": refuses(400, "not for me either"),
  });
  const reply = await ask("auto");
  assert.equal(reply.status, 400);
  assert.match(reply.body.error.message, /not for me/);
  assert.equal(seen.length, 2);
});

test("with nobody else to ask, the client hears why it was turned down", async (t) => {
  const { ask } = await gateway(t, {
    "claude-a": refuses(400, "messages: too long"),
  });
  const reply = await ask("auto");
  assert.equal(reply.status, 400);
  assert.equal(reply.body.error.message, "messages: too long");
});

test("a login that has lapsed hands the request on at once", async (t) => {
  const { ask } = await gateway(t, {
    "claude-a": refuses(401, "expired"),
    "claude-b": refuses(401, "expired"),
    "gpt-c": gptSays("gpt c"),
  });
  const started = Date.now();
  assert.equal(text(await ask("auto")), "gpt c");
  assert.ok(Date.now() - started < 900, "no waiting in between");
});

test("two logins under one address are each refreshed on their own", async (t) => {
  const { ask, refreshes } = await gateway(
    t,
    { "claude-a": refuses(401, "expired"), "gpt-c": refuses(401, "expired") },
    GROUPS,
    () => "me@example.com",
  );
  assert.equal((await ask("auto")).status, 401);
  assert.equal(new Set(refreshes).size, 2, refreshes.join());
});

test("when all of Anthropic is overloaded, its clients hear so at once, and a group asks ChatGPT", async (t) => {
  const { seen, ask } = await gateway(t, {
    "claude-a": refuses(529, "Overloaded"),
    "claude-b": refuses(529, "Overloaded"),
    "gpt-c": gptSays("gpt c"),
  });
  const started = Date.now();
  const reply = await ask("claude-sonnet-5-5");
  assert.equal(reply.status, 529);
  assert.equal(reply.body.error.message, "Overloaded");
  assert.equal(seen.length, 1);
  assert.equal(text(await ask("auto")), "gpt c");
  assert.equal(seen.length, 3, "the other Claude account was not asked");
  assert.ok(Date.now() - started < 900, "no waiting in between");
});

test("with ChatGPT out as well, a group hears Anthropic's own words", async (t) => {
  const { ask } = await gateway(t, {
    "claude-a": refuses(529, "Overloaded"),
    "gpt-c": refuses(401, "expired"),
  });
  await ask("gpt-6.2-sol"); // benched by its lapsed login
  const reply = await ask("auto");
  assert.equal(reply.status, 529);
  assert.equal(reply.body.error.message, "Overloaded");
});

test("a failure told inside ChatGPT's stream moves on like any other", async (t) => {
  const busy: Answer = () =>
    new Response(
      'event: response.failed\ndata: {"response":{"error":' +
        '{"code":"server_is_overloaded","message":"busy"}}}\n\n',
    );
  const { ask } = await gateway(t, {
    "claude-a": claudeSays("claude a"),
    "gpt-c": busy,
  });
  for (let i = 0; i < 2; i++) assert.equal(text(await ask("auto")), "claude a");
});

// ── what only one of them can do ──

test("a request only one vendor can express goes to that one", async (t) => {
  const { seen, ask, call } = await gateway(t, {
    "claude-a": claudeSays("claude a"),
    "gpt-c": gptSays("gpt c"),
  });
  const bash = { tools: [{ type: "bash_20250124", name: "bash" }] };
  for (let i = 0; i < 3; i++) {
    assert.equal(text(await ask("auto", bash)), "claude a");
  }
  const image = {
    model: "auto",
    input: "hi",
    tools: [{ type: "image_generation" }],
  };
  for (let i = 0; i < 3; i++) {
    const reply = await call("/v1/responses", image);
    assert.equal(reply.body.output[0].content[0].text, "gpt c");
  }
  assert.equal(seen.length, 6, "the other was never asked");

  const reply = await ask("gpt-6.2-sol", bash);
  assert.equal(reply.status, 400);
  assert.match(reply.body.error.message, /bash_20250124 tool is Anthropic's/);
});

test("a request only one can serve does not move everyone else's stretch", async (t) => {
  const { accounts, seen, ask } = await gateway(t, {
    "claude-a": claudeSays("claude a"),
    "gpt-c": gptSays("gpt c"),
  });
  const served = async (extra?: object) => {
    seen.length = 0;
    await ask("auto", extra);
    return seen.map((s) => s.account);
  };
  assert.deepEqual(await served(), ["claude-a"]);
  // Turned down by the one whose stretch it is.
  accounts["claude-a"] = refuses(400, "not this one");
  assert.deepEqual(await served(), ["claude-a", "gpt-c"]);
  accounts["claude-a"] = claudeSays("claude a");
  assert.deepEqual(await served(), ["claude-a"]);
});

test("nor does one that its account's vendor cannot express", async (t) => {
  t.mock.timers.enable({ apis: ["Date"], now: Date.now() });
  const { seen, ask } = await gateway(t, {
    "claude-a": claudeSays("claude a", anthropicHeaders(5)),
    "gpt-c": gptSays("gpt c", codexHeaders(1)),
  });
  await ask("auto");
  t.mock.timers.tick(61 * 60_000);
  await ask("auto"); // hears from ChatGPT, whose week refills first
  const bash = { tools: [{ type: "bash_20250124", name: "bash" }] };
  seen.length = 0;
  for (const extra of [{}, bash, {}, bash, {}]) await ask("auto", extra);
  assert.deepEqual(
    seen.map((s) => s.account),
    ["gpt-c", "claude-a", "gpt-c", "claude-a", "gpt-c"],
  );
});

test("a schema OpenAI's strict mode refuses is asked for again, loosely", async (t) => {
  const strictness = ({ body }: Seen) => [
    body.text?.format.strict,
    body.tools?.[0].strict,
  ];
  const refusal = refuses(400, "Invalid schema: 'allOf' is not permitted.");
  const { seen, ask } = await gateway(t, {
    "gpt-c": (asked) =>
      strictness(asked).includes(true) ? refusal() : gptSays("{}")(asked),
  });
  const schema = {
    type: "object",
    properties: { a: { allOf: [{ type: "string" }] } },
    required: ["a"],
    additionalProperties: false,
  };
  const enforced = {
    output_config: { format: { type: "json_schema", schema } },
    tools: [{ name: "f", input_schema: schema, strict: true }],
  };
  assert.equal(text(await ask("gpt-6.2-sol", enforced)), "{}");
  assert.deepEqual(seen.map(strictness), [
    [true, true],
    [false, false],
  ]);
});

test("a refusal of what was not enforced is the client's to hear", async (t) => {
  const { seen, ask } = await gateway(t, {
    "gpt-c": refuses(400, "Invalid schema: not a JSON Schema at all."),
  });
  const schema = { type: "object", properties: { a: { type: "string" } } };
  const reply = await ask("gpt-6.2-sol", {
    output_config: { format: { type: "json_schema", schema } },
  });
  assert.equal(reply.status, 400);
  assert.match(reply.body.error.message, /not a JSON Schema/);
  assert.equal(seen.length, 1);
});

test("tokens are counted by the vendor that can", async (t) => {
  const { seen, call } = await gateway(t, {
    "claude-a": claudeSays("claude a"),
    "gpt-c": gptSays("gpt c"),
  });
  const count = await call("/v1/messages/count_tokens", {
    model: "auto",
    messages: [{ role: "user", content: "hi" }],
  });
  assert.equal(count.body.input_tokens, 9);
  assert.equal(seen[0].model, "claude-sonnet-5-5");
});
