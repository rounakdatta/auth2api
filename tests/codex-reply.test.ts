import test from "node:test";
import assert from "node:assert/strict";

import {
  begunReply,
  passOnReply,
  wholeReply,
} from "../src/upstream/codex-reply";
import { readSseEvents } from "../src/upstream/streaming";

const ev = (event: string, data: object) =>
  `event: ${event}\ndata: ${JSON.stringify({ type: event, ...data })}\n\n`;

/** An upstream that sends `events` and then closes, breaks off or hangs. */
function upstream(
  events: string[],
  then: "close" | "break" | "hang" = "close",
  headers: Record<string, string> = {},
) {
  const enc = new TextEncoder();
  const state = { cancelled: false };
  let next = 0;
  const body = new ReadableStream({
    pull(controller) {
      if (next < events.length) {
        controller.enqueue(enc.encode(events[next++]));
      } else if (then === "close") controller.close();
      else if (then === "break") controller.error(new Error("socket hang up"));
      else return new Promise(() => {});
    },
    cancel() {
      state.cancelled = true;
    },
  });
  return { state, resp: new Response(body, { status: 200, headers }) };
}

const CREATED = [
  ev("response.created", { response: { id: "resp_1", status: "in_progress" } }),
  ev("response.in_progress", { response: { id: "resp_1" } }),
];
const MESSAGE = {
  id: "msg_1",
  type: "message",
  status: "completed",
  role: "assistant",
  content: [{ type: "output_text", text: "Hello there", annotations: [] }],
};
const HELLO = [
  ev("response.output_item.added", {
    item: { ...MESSAGE, status: "in_progress", content: [] },
  }),
  ev("response.output_text.delta", { item_id: "msg_1", delta: "Hello" }),
  ev("response.output_text.delta", { item_id: "msg_1", delta: " there" }),
  ev("response.output_item.done", { item: MESSAGE }),
];
const COMPLETED = ev("response.completed", {
  response: {
    id: "resp_1",
    status: "completed",
    output: [],
    usage: { input_tokens: 3, output_tokens: 4 },
  },
});
const failed = (error: object) =>
  ev("response.failed", { response: { error } });

const error = async (resp: Response) => (await resp.json()).error;

// ── whole ──

test("a whole reply is the finished response, with the items it left out", async () => {
  const { resp } = upstream([...CREATED, ...HELLO, COMPLETED], "close", {
    "x-codex-primary-used-percent": "7",
  });
  const reply = await wholeReply(resp);
  assert.equal(reply.status, 200);
  assert.equal(
    reply.headers.get("x-codex-primary-used-percent"),
    "7",
    "the allowance is still read from it",
  );
  assert.deepEqual(await reply.json(), {
    id: "resp_1",
    status: "completed",
    output: [MESSAGE],
    usage: { input_tokens: 3, output_tokens: 4 },
  });
});

test("a reply cut short by its token limit is a reply, not a failure", async () => {
  const { resp } = upstream([
    ...CREATED,
    ...HELLO,
    ev("response.incomplete", {
      response: {
        status: "incomplete",
        incomplete_details: { reason: "max_output_tokens" },
        output: [],
      },
    }),
  ]);
  const reply = await (await wholeReply(resp)).json();
  assert.equal(reply.status, "incomplete");
  assert.deepEqual(reply.output, [MESSAGE]);
});

test("a reply that fails half-way is a failure, not a short reply", async () => {
  const { resp } = upstream([
    ...CREATED,
    ...HELLO.slice(0, 2),
    failed({ code: "server_error", message: "boom" }),
  ]);
  const reply = await wholeReply(resp);
  assert.equal(reply.status, 503);
  assert.equal((await error(reply)).message, "boom");
});

test("a stream that ends or breaks off before the end throws, so it is tried again", async () => {
  for (const then of ["close", "break"] as const) {
    const { resp } = upstream([...CREATED, ...HELLO], then);
    await assert.rejects(
      wholeReply(resp),
      then === "close" ? /before/ : /hang/,
    );
  }
});

test("what comes after the last event, a break or nothing at all, changes no reply", async () => {
  for (const then of ["break", "hang"] as const) {
    const sent = upstream([...CREATED, ...HELLO, COMPLETED], then);
    const reply = await (await wholeReply(sent.resp)).json();
    assert.deepEqual(reply.output, [MESSAGE]);
    if (then === "hang") assert.equal(sent.state.cancelled, true);
  }
});

// ── begun ──

test("a stream is handed on complete, once its reply has begun", async () => {
  const all = [...CREATED, ...HELLO, COMPLETED];
  const { resp } = upstream(all);
  const reply = await begunReply(resp);
  assert.equal(reply.status, 200);
  assert.equal(await reply.text(), all.join(""));
});

test("a stream is handed on as it comes, not held to its end", async () => {
  const { resp, state } = upstream([...CREATED, ...HELLO.slice(0, 2)], "hang");
  const reply = await begunReply(resp);
  const seen: string[] = [];
  for await (const { event } of readSseEvents(reply)) {
    seen.push(event);
    if (event === "response.output_text.delta") break;
  }
  assert.equal(seen.length, 4);
  // The client leaves: so does the request to ChatGPT.
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(state.cancelled, true);
});

test("a failure before the reply begins becomes the HTTP error it amounts to", async () => {
  const cases: [object, number][] = [
    [{ code: "server_is_overloaded", message: "busy" }, 503],
    [{ code: "slow_down", message: "busy" }, 503],
    [{ message: "no code at all" }, 503],
    [{ code: "rate_limit_exceeded", message: "Rate limit reached" }, 429],
    [{ type: "usage_limit_reached", message: "The usage limit" }, 429],
    [{ code: "insufficient_quota", message: "quota" }, 429],
    [{ code: "context_length_exceeded", message: "Too long" }, 400],
    [{ code: "invalid_prompt", message: "Flagged" }, 400],
    [{ type: "invalid_request_error", message: "Bad" }, 400],
  ];
  for (const [err, status] of cases) {
    const { resp, state } = upstream([...CREATED, failed(err)], "hang");
    const reply = await begunReply(resp);
    assert.equal(reply.status, status, JSON.stringify(err));
    assert.deepEqual(await error(reply), err);
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(state.cancelled, true, "nothing is left running");
  }
});

test("a bare error event counts too, in any of its shapes", async () => {
  const nested = ev("error", { error: { code: "slow_down", message: "busy" } });
  const flat = ev("error", { code: "invalid_prompt", message: "Flagged" });
  const words = ev("error", { error: "Something broke" });
  const told = async (event: string) => {
    const reply = await begunReply(upstream([event]).resp);
    return [reply.status, (await error(reply)).message];
  };
  assert.deepEqual(await told(nested), [503, "busy"]);
  assert.deepEqual(await told(flat), [400, "Flagged"]);
  assert.deepEqual(await told(words), [503, "Something broke"]);
});

test("Codex's own events are not the reply: a failure after them still counts", async () => {
  const own = [
    ev("response.metadata", { metadata: {} }),
    ev("codex.rate_limits", { plan_type: "team" }),
  ];
  const busy = failed({ code: "server_is_overloaded", message: "busy" });
  const { resp } = upstream([...CREATED, ...own, busy]);
  assert.equal((await begunReply(resp)).status, 503);
});

test("a rate limit told in words becomes a Retry-After", async () => {
  const after = async (message: string) => {
    const { resp } = upstream([
      failed({ code: "rate_limit_exceeded", message }),
    ]);
    return (await begunReply(resp)).headers.get("retry-after");
  };
  assert.equal(await after("Please try again in 11.054s."), "12");
  assert.equal(await after("Please try again in 250ms."), "1");
  assert.equal(await after("Please try again later."), null);
});

test("a stream that ends before its reply begins throws, so it is tried again", async () => {
  await assert.rejects(begunReply(upstream(CREATED).resp), /before/);
});

// ── passed on ──

test("a stream passed on is the public API's: its last event filled, Codex's own left out", async () => {
  const pass = passOnReply();
  const events = [...CREATED, ...HELLO, COMPLETED];
  const told: string[] = [];
  const own = ev("response.metadata", { metadata: {} });
  const sent = [own, ...events.slice(0, 3), own, ...events.slice(3)];
  for await (const { event, data } of readSseEvents(upstream(sent).resp)) {
    told.push(...pass(event, data));
  }
  assert.deepEqual(told.slice(0, -1), events.slice(0, -1));
  const last = JSON.parse(told[told.length - 1].split("data: ")[1]);
  assert.deepEqual(last.response.output, [MESSAGE]);
  assert.equal(last.response.id, "resp_1");
});
