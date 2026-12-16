import test from "node:test";
import assert from "node:assert/strict";

import {
  anthropicSSEToResponses,
  anthropicToOpenai,
  anthropicToResponses,
  makeResponsesState,
  openaiToAnthropic,
  responsesToAnthropic,
} from "../src/upstream/translator";
import { UnsupportedRequest } from "../src/upstream/unsupported";

// Claude, asked through OpenAI's Responses API.

const ask = (body: object) =>
  responsesToAnthropic({ model: "claude-sonnet-5-5", ...body });

// ── the request ──

test("a bare text is the user's message", () => {
  assert.deepEqual(ask({ input: "hi" }).messages, [
    { role: "user", content: "hi" },
  ]);
});

test("instructions, system and developer messages all become the system prompt", () => {
  const { system, messages } = ask({
    instructions: "one",
    input: [
      { role: "system", content: "two" },
      { role: "user", content: "hi" },
      { role: "developer", content: [{ type: "input_text", text: "three" }] },
    ],
    text: { format: { type: "json_object" } },
  });
  const said = system.map((s: any) => s.text);
  assert.deepEqual(
    said.filter((s: string) => !/JSON/.test(s)),
    ["one", "two", "three"],
  );
  assert.ok(said.some((s: string) => /valid JSON only/.test(s)));
  assert.deepEqual(messages, [{ role: "user", content: "hi" }]);
});

test("images and files come along, in messages and in what a tool returned", () => {
  const png = { type: "input_image", image_url: "data:image/png;base64,AAAA" };
  const { messages } = ask({
    input: [
      {
        role: "user",
        content: [
          png,
          { type: "input_image", image_url: "https://example.com/a.jpg" },
          {
            type: "input_file",
            filename: "a.pdf",
            file_data: "data:application/pdf;base64,BBBB",
          },
        ],
      },
      { type: "function_call_output", call_id: "c1", output: [png] },
    ],
  });
  const image = {
    type: "image",
    source: { type: "base64", media_type: "image/png", data: "AAAA" },
  };
  assert.deepEqual(messages, [
    {
      role: "user",
      content: [
        image,
        {
          type: "image",
          source: { type: "url", url: "https://example.com/a.jpg" },
        },
        {
          type: "document",
          title: "a.pdf",
          source: {
            type: "base64",
            media_type: "application/pdf",
            data: "BBBB",
          },
        },
      ],
    },
    {
      role: "user",
      content: [{ type: "tool_result", tool_use_id: "c1", content: [image] }],
    },
  ]);
});

test("a turn taken by ChatGPT carries on: its calls and their results, not its reasoning", () => {
  const { messages } = ask({
    input: [
      { role: "user", content: "weather?" },
      { type: "reasoning", id: "rs_1", summary: [], encrypted_content: "x" },
      {
        type: "function_call",
        id: "fc_1",
        call_id: "c1",
        name: "weather",
        arguments: '{"city":"Paris"}',
      },
      { type: "function_call_output", call_id: "c1", output: "11 degrees" },
    ],
  });
  assert.deepEqual(messages.slice(1), [
    {
      role: "assistant",
      content: [
        {
          type: "tool_use",
          id: "c1",
          name: "weather",
          input: { city: "Paris" },
        },
      ],
    },
    {
      role: "user",
      content: [
        { type: "tool_result", tool_use_id: "c1", content: "11 degrees" },
      ],
    },
  ]);
});

test("tools: functions, a flat choice, and web search", () => {
  const parameters = { type: "object", properties: {} };
  const body = ask({
    input: "hi",
    tools: [
      { type: "function", name: "weather", parameters },
      { type: "web_search", filters: { allowed_domains: ["nixos.org"] } },
    ],
    tool_choice: { type: "function", name: "weather" },
    parallel_tool_calls: false,
  });
  assert.deepEqual(body.tools, [
    { name: "weather", description: "", input_schema: parameters },
    {
      type: "web_search_20250305",
      name: "web_search",
      allowed_domains: ["nixos.org"],
    },
  ]);
  assert.deepEqual(body.tool_choice, {
    type: "tool",
    name: "weather",
    disable_parallel_tool_use: true,
  });
});

test("what Claude has no way to do is refused, not dropped", () => {
  for (const [body, why] of [
    [{ previous_response_id: "resp_1" }, /send the whole input/],
    [{ conversation: "conv_1" }, /send the whole input/],
    [{ input: [{ type: "item_reference", id: "msg_1" }] }, /whole input/],
    [
      { input: [{ role: "user", content: [{ type: "input_audio" }] }] },
      /input_audio/,
    ],
    [{ tools: [{ type: "image_generation" }] }, /ask a gpt model/],
    [
      { input: [{ role: "user", content: [{ type: "input_image" }] }] },
      /stores no files/,
    ],
    [
      { input: [{ role: "user", content: [{ type: "input_file" }] }] },
      /stores no files/,
    ],
  ] as const) {
    assert.throws(
      () => ask({ input: "hi", ...body }),
      (err: Error) =>
        err instanceof UnsupportedRequest && why.test(err.message),
    );
  }
});

test("a refusal in the conversation so far is what the assistant said", () => {
  const no = "I can't help with that.";
  const content = [{ type: "refusal", refusal: no }];
  const item = { type: "message", role: "assistant", content };
  const said = [{ role: "assistant", content: [{ type: "text", text: no }] }];
  assert.deepEqual(ask({ input: [item] }).messages, said);

  const chat = (message: object) =>
    openaiToAnthropic({ messages: [{ role: "assistant", ...message }] })
      .messages;
  assert.deepEqual(chat({ content }), said);
  assert.deepEqual(chat({ content: null, refusal: no }), [
    { role: "assistant", content: no },
  ]);
});

// ── the reply ──

const THINKING = { type: "thinking", thinking: "Paris is…", signature: "s" };
const TEXT = { type: "text", text: "Let me look." };
const CALL = {
  type: "tool_use",
  id: "toolu_1",
  name: "weather",
  input: { city: "Paris" },
};

/** What `output` should hold for the three blocks above, ids aside. */
const ITEMS = [
  {
    type: "reasoning",
    status: "completed",
    summary: [{ type: "summary_text", text: "Paris is…" }],
  },
  {
    type: "message",
    status: "completed",
    role: "assistant",
    content: [{ type: "output_text", text: "Let me look.", annotations: [] }],
  },
  {
    type: "function_call",
    status: "completed",
    call_id: "toolu_1",
    name: "weather",
    arguments: '{"city":"Paris"}',
  },
];
const withoutIds = (items: any[]) => items.map(({ id, ...item }) => item);

test("a whole reply: each block its own item, with an id of its own", () => {
  const reply = anthropicToResponses(
    {
      content: [THINKING, TEXT, CALL],
      stop_reason: "tool_use",
      usage: { input_tokens: 3, output_tokens: 4 },
    },
    "claude-sonnet-5-5",
  );
  assert.equal(reply.status, "completed");
  assert.deepEqual(withoutIds(reply.output), ITEMS);
  assert.equal(new Set(reply.output.map((i: any) => i.id)).size, 3);
});

test("a reply that cites is one message, its empty blocks left out", () => {
  const { output } = anthropicToResponses(
    {
      content: [
        { type: "thinking", thinking: "", signature: "s" },
        { type: "server_tool_use", id: "s1", name: "web_search", input: {} },
        { type: "web_search_tool_result", tool_use_id: "s1", content: [] },
        { type: "text", text: "It is " },
        { type: "text", text: "25.11." },
      ],
      stop_reason: "end_turn",
    },
    "claude-sonnet-5-5",
  );
  assert.equal(output.length, 1);
  assert.deepEqual(
    output[0].content.map((p: any) => p.text),
    ["It is ", "25.11."],
  );
});

const USAGE = {
  inputTokens: 3,
  outputTokens: 4,
  cacheCreationInputTokens: 0,
  cacheReadInputTokens: 1,
  reasoningOutputTokens: 0,
};

/** The Responses stream made from Claude's `events`, parsed. */
function stream(events: object[]): any[] {
  const state = makeResponsesState();
  return events
    .flatMap((data: any) =>
      anthropicSSEToResponses(data.type, data, state, "claude", USAGE),
    )
    .map((chunk) => {
      const [, event, data] = /^event: (.+)\ndata: (.+)\n\n$/.exec(chunk)!;
      const parsed = JSON.parse(data);
      assert.equal(parsed.type, event);
      return parsed;
    });
}
const block = (index: number, content_block: object, ...deltas: object[]) => [
  { type: "content_block_start", index, content_block },
  ...deltas.map((delta) => ({ type: "content_block_delta", index, delta })),
  { type: "content_block_stop", index },
];
const ending = (stop_reason: string) => [
  { type: "message_delta", delta: { stop_reason } },
  { type: "message_stop" },
];

test("a stream: every item opens, grows and closes in turn, and the last event has them all", () => {
  const events = stream([
    { type: "message_start", message: {} },
    ...block(
      0,
      { type: "thinking", thinking: "" },
      { type: "thinking_delta", thinking: "Paris " },
      { type: "thinking_delta", thinking: "is…" },
      { type: "signature_delta", signature: "s" },
    ),
    ...block(
      1,
      { type: "text", text: "" },
      { type: "text_delta", text: "Let " },
      { type: "text_delta", text: "me look." },
    ),
    ...block(
      2,
      { type: "tool_use", id: "toolu_1", name: "weather", input: {} },
      { type: "input_json_delta", partial_json: '{"city":' },
      { type: "input_json_delta", partial_json: '"Paris"}' },
    ),
    ...ending("tool_use"),
  ]);

  assert.deepEqual(
    events.map((e) => e.type.replace("response.", "")),
    [
      "created",
      "in_progress",
      "output_item.added",
      "reasoning_summary_part.added",
      "reasoning_summary_text.delta",
      "reasoning_summary_text.delta",
      "reasoning_summary_text.done",
      "reasoning_summary_part.done",
      "output_item.done",
      "output_item.added",
      "content_part.added",
      "output_text.delta",
      "output_text.delta",
      "output_text.done",
      "content_part.done",
      "output_item.done",
      "output_item.added",
      "function_call_arguments.delta",
      "function_call_arguments.delta",
      "function_call_arguments.done",
      "output_item.done",
      "completed",
    ],
  );
  assert.deepEqual(
    events.map((e) => e.sequence_number),
    events.map((_, i) => i + 1),
  );
  const done = events.filter((e) => e.type === "response.output_item.done");
  assert.deepEqual(
    done.map((e) => e.output_index),
    [0, 1, 2],
  );
  // Every event about an item names it, and where it stands.
  for (const e of events.filter((e) => e.item_id)) {
    assert.equal(e.item_id, done[e.output_index].item.id);
  }
  const { response } = events[events.length - 1];
  assert.deepEqual(
    response.output,
    done.map((e) => e.item),
  );
  assert.deepEqual(withoutIds(response.output), ITEMS);
  assert.equal(response.id, events[0].response.id);
  assert.equal(response.usage.total_tokens, 7);
});

test("Claude's own refusal is told as OpenAI tells one that cut the reply short", () => {
  const refused = { content: [], stop_reason: "refusal" };
  const whole = anthropicToResponses(refused, "claude");
  assert.equal(whole.status, "incomplete");
  assert.deepEqual(whole.incomplete_details, { reason: "content_filter" });
  const [choice] = anthropicToOpenai(refused, "claude").choices;
  assert.equal(choice.finish_reason, "content_filter");
});

test("a stream cut short by the limit ends as incomplete, one that breaks as failed", () => {
  const cut = stream([
    { type: "message_start", message: {} },
    ...block(0, TEXT, { type: "text_delta", text: "one two" }),
    ...ending("max_tokens"),
  ]);
  const last = cut[cut.length - 1];
  assert.equal(last.type, "response.incomplete");
  assert.deepEqual(last.response.incomplete_details, {
    reason: "max_output_tokens",
  });

  const broken = stream([
    { type: "message_start", message: {} },
    { type: "error", error: { type: "overloaded_error", message: "busy" } },
  ]);
  const { type, response } = broken[broken.length - 1];
  assert.equal(type, "response.failed");
  assert.equal(response.status, "failed");
  assert.deepEqual(response.error, {
    code: "overloaded_error",
    message: "busy",
  });
});
