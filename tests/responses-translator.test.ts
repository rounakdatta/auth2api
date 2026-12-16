import test from "node:test";
import assert from "node:assert/strict";

import {
  chatToResponsesRequest,
  anthropicToResponsesRequest,
  responsesToChatCompletion,
  responsesToAnthropicMessage,
  responsesSSEToChat,
  responsesSSEToAnthropic,
  makeResponsesToChatState,
  makeResponsesToAnthropicState,
} from "../src/upstream/responses-translator";
import { readSseEvents } from "../src/upstream/streaming";

/**
 * Build a `Response` whose body is a `ReadableStream` that yields each
 * supplied byte chunk in order. This lets us simulate exactly how the
 * upstream chunks arrive — important for the reader tests below where
 * the bug only manifests when the final chunk lands without a
 * trailing `\n`.
 */
function makeStreamingResponse(chunks: (string | Uint8Array)[]): Response {
  const enc = new TextEncoder();
  const body = new ReadableStream({
    start(controller) {
      for (const c of chunks) {
        controller.enqueue(typeof c === "string" ? enc.encode(c) : c);
      }
      controller.close();
    },
  });
  return new Response(body, { status: 200 });
}

// ───────────────── chatToResponsesRequest ─────────────────

test("chatToResponsesRequest: lifts system messages to instructions", () => {
  const out = chatToResponsesRequest({
    model: "gpt-5.5-medium",
    messages: [
      { role: "system", content: "Be terse." },
      { role: "developer", content: "Tone: concise." },
      { role: "user", content: "hi" },
    ],
    temperature: 0.5,
    max_completion_tokens: 100,
  });
  assert.equal(out.model, "gpt-5.5-medium");
  assert.equal(out.instructions, "Be terse.\n\nTone: concise.");
  assert.equal(out.input.length, 1);
  assert.equal(out.input[0].role, "user");
  assert.equal(out.input[0].content, "hi");
  assert.equal(out.temperature, 0.5);
  // Reasoning counts towards the limit, and nobody asked for it: room for it.
  assert.equal(out.max_output_tokens, 100 + 16384);
});

test("chatToResponsesRequest: a limit set along with an effort stands as given", () => {
  const ask = (fields: object) =>
    chatToResponsesRequest({
      model: "gpt-6.2-sol",
      messages: [{ role: "user", content: "hi" }],
      ...fields,
    }).max_output_tokens;
  assert.equal(ask({ max_tokens: 100, reasoning_effort: "low" }), 100);
  assert.equal(ask({ max_tokens: 5, reasoning_effort: "low" }), 16, "the least");
  assert.equal(ask({}), undefined);
});

test("chatToResponsesRequest: converts assistant tool_calls to function_call items", () => {
  const out = chatToResponsesRequest({
    model: "gpt-5.5-medium",
    messages: [
      { role: "user", content: "weather?" },
      {
        role: "assistant",
        content: null,
        tool_calls: [
          {
            id: "call_1",
            type: "function",
            function: { name: "get_weather", arguments: '{"city":"SF"}' },
          },
        ],
      },
      { role: "tool", tool_call_id: "call_1", content: "sunny" },
    ],
    tools: [
      {
        type: "function",
        function: {
          name: "get_weather",
          description: "Get weather",
          parameters: { type: "object", properties: { city: { type: "string" } } },
        },
      },
    ],
  });
  // user message + function_call + function_call_output
  assert.equal(out.input.length, 3);
  assert.equal(out.input[1].type, "function_call");
  assert.equal(out.input[1].name, "get_weather");
  assert.equal(out.input[1].call_id, "call_1");
  assert.equal(out.input[2].type, "function_call_output");
  assert.equal(out.input[2].call_id, "call_1");
  assert.equal(out.input[2].output, "sunny");
  // tool shape: Chat -> Responses (no nested .function)
  assert.equal(out.tools[0].type, "function");
  assert.equal(out.tools[0].name, "get_weather");
  assert.deepEqual(out.tools[0].parameters, {
    type: "object",
    properties: { city: { type: "string" } },
  });
});

test("chatToResponsesRequest: maps response_format json_schema and reasoning_effort", () => {
  const out = chatToResponsesRequest({
    model: "gpt-5.5-medium",
    messages: [{ role: "user", content: "x" }],
    reasoning_effort: "high",
    response_format: {
      type: "json_schema",
      json_schema: {
        name: "Out",
        strict: true,
        schema: { type: "object", properties: { y: { type: "string" } } },
      },
    },
  });
  assert.deepEqual(out.reasoning, { effort: "high" });
  assert.equal(out.text.format.type, "json_schema");
  assert.equal(out.text.format.name, "Out");
  assert.equal(out.text.format.strict, true);
});

// ───────────────── anthropicToResponsesRequest ─────────────────

test("anthropicToResponsesRequest: maps system, max_tokens, thinking", () => {
  const out = anthropicToResponsesRequest({
    model: "claude-sonnet-4-5",
    system: "You are precise.",
    max_tokens: 256,
    temperature: 0.7,
    thinking: { type: "enabled", budget_tokens: 8000 },
    messages: [{ role: "user", content: "hi" }],
  });
  assert.equal(out.instructions, "You are precise.");
  assert.equal(out.max_output_tokens, 256);
  assert.equal(out.temperature, 0.7);
  // 8000 budget → "medium" effort
  assert.deepEqual(out.reasoning, { effort: "medium" });
  assert.equal(out.input[0].role, "user");
});

test("anthropicToResponsesRequest: converts tool_use / tool_result blocks", () => {
  const out = anthropicToResponsesRequest({
    model: "claude-sonnet-4-5",
    max_tokens: 256,
    messages: [
      {
        role: "assistant",
        content: [
          { type: "text", text: "Calling get_weather." },
          {
            type: "tool_use",
            id: "tool_1",
            name: "get_weather",
            input: { city: "SF" },
          },
        ],
      },
      {
        role: "user",
        content: [
          {
            type: "tool_result",
            tool_use_id: "tool_1",
            content: "sunny",
          },
        ],
      },
    ],
    tools: [
      {
        name: "get_weather",
        description: "weather",
        input_schema: { type: "object" },
      },
    ],
  });
  // assistant text + function_call + function_call_output
  assert.equal(out.input[0].role, "assistant");
  assert.equal(out.input[1].type, "function_call");
  assert.equal(out.input[1].name, "get_weather");
  assert.equal(out.input[1].arguments, '{"city":"SF"}');
  assert.equal(out.input[2].type, "function_call_output");
  assert.equal(out.input[2].call_id, "tool_1");
  assert.equal(out.input[2].output, "sunny");
  assert.equal(out.tools[0].name, "get_weather");
  assert.equal(out.tools[0].type, "function");
});

test("anthropicToResponsesRequest: array system → instructions joined", () => {
  const out = anthropicToResponsesRequest({
    model: "claude-sonnet-4-5",
    max_tokens: 100,
    system: [
      { type: "text", text: "Part one." },
      { type: "text", text: "Part two." },
    ],
    messages: [{ role: "user", content: "hi" }],
  });
  assert.equal(out.instructions, "Part one.\n\nPart two.");
});

// ───────────────── responsesToChatCompletion (non-stream) ─────────────────

test("responsesToChatCompletion: assembles text + reasoning + tool calls", () => {
  const completion = responsesToChatCompletion(
    {
      status: "completed",
      output: [
        {
          type: "reasoning",
          summary: [{ type: "summary_text", text: "Thinking..." }],
        },
        {
          type: "message",
          content: [
            { type: "output_text", text: "Hello, " },
            { type: "output_text", text: "world!" },
          ],
        },
        {
          type: "function_call",
          call_id: "call_1",
          name: "do_thing",
          arguments: '{"x":1}',
        },
      ],
      usage: { input_tokens: 10, output_tokens: 5 },
    },
    "gpt-5.5-medium",
  );
  assert.equal(completion.object, "chat.completion");
  assert.equal(completion.model, "gpt-5.5-medium");
  assert.equal(completion.choices[0].message.content, "Hello, world!");
  assert.equal(
    completion.choices[0].message.reasoning_content,
    "Thinking...",
  );
  assert.equal(completion.choices[0].message.tool_calls[0].function.name, "do_thing");
  assert.equal(completion.choices[0].finish_reason, "tool_calls");
  assert.equal(completion.usage.prompt_tokens, 10);
  assert.equal(completion.usage.completion_tokens, 5);
  assert.equal(completion.usage.total_tokens, 15);
});

test("responsesToChatCompletion: incomplete status maps to length finish_reason", () => {
  const completion = responsesToChatCompletion(
    {
      status: "incomplete",
      output: [
        { type: "message", content: [{ type: "output_text", text: "trun" }] },
      ],
    },
    "gpt-5.5-medium",
  );
  assert.equal(completion.choices[0].finish_reason, "length");
});

// ───────────────── responsesToAnthropicMessage (non-stream) ─────────────────

test("responsesToAnthropicMessage: emits thinking + text + tool_use blocks in order", () => {
  const msg = responsesToAnthropicMessage(
    {
      status: "completed",
      output: [
        { type: "reasoning", summary: [{ type: "summary_text", text: "T" }] },
        { type: "message", content: [{ type: "output_text", text: "Hi" }] },
        {
          type: "function_call",
          call_id: "call_1",
          name: "f",
          arguments: '{"k":"v"}',
        },
      ],
      usage: { input_tokens: 3, output_tokens: 2 },
    },
    "claude-sonnet-4-5",
  );
  assert.equal(msg.role, "assistant");
  assert.equal(msg.model, "claude-sonnet-4-5");
  assert.equal(msg.content.length, 3);
  assert.equal(msg.content[0].type, "thinking");
  assert.equal(msg.content[1].type, "text");
  assert.equal(msg.content[2].type, "tool_use");
  assert.deepEqual(msg.content[2].input, { k: "v" });
  assert.equal(msg.stop_reason, "tool_use");
  assert.equal(msg.usage.input_tokens, 3);
  assert.equal(msg.usage.output_tokens, 2);
});

// ───────────────── responsesSSEToChat (streaming) ─────────────────

test("responsesSSEToChat: emits role primer, text deltas, finish + [DONE]", () => {
  const state = makeResponsesToChatState("gpt-5.5-medium");
  const chunks: string[] = [];
  chunks.push(...responsesSSEToChat("response.created", { type: "response.created" }, state));
  chunks.push(
    ...responsesSSEToChat("response.output_text.delta", { delta: "Hi" }, state),
  );
  chunks.push(
    ...responsesSSEToChat("response.output_text.delta", { delta: "!" }, state),
  );
  chunks.push(
    ...responsesSSEToChat(
      "response.completed",
      { response: { status: "completed" } },
      state,
    ),
  );

  const all = chunks.join("");
  // role primer
  assert.match(all, /"role":"assistant"/);
  // content deltas
  assert.match(all, /"content":"Hi"/);
  assert.match(all, /"content":"!"/);
  // finish_reason + DONE sentinel
  assert.match(all, /"finish_reason":"stop"/);
  assert.match(all, /data: \[DONE\]/);
  // every line should reference the same chatcmpl id
  const ids = [...all.matchAll(/"id":"(chatcmpl-[a-f0-9]+)"/g)].map((m) => m[1]);
  assert.ok(ids.length >= 3);
  assert.equal(new Set(ids).size, 1);
});

test("responsesSSEToChat: routes reasoning deltas to reasoning_content", () => {
  const state = makeResponsesToChatState("gpt-5.5-medium-thinking");
  const chunks = [
    ...responsesSSEToChat(
      "response.reasoning_summary_text.delta",
      { delta: "Considering options..." },
      state,
    ),
    ...responsesSSEToChat(
      "response.completed",
      { response: { status: "completed" } },
      state,
    ),
  ];
  const all = chunks.join("");
  assert.match(all, /"reasoning_content":"Considering options\.\.\."/);
});

test("responsesSSEToChat: streams tool_call argument deltas", () => {
  const state = makeResponsesToChatState("gpt-5.5-medium");
  const chunks = [
    ...responsesSSEToChat(
      "response.output_item.added",
      {
        item: { type: "function_call", call_id: "call_1", name: "do_thing" },
      },
      state,
    ),
    ...responsesSSEToChat(
      "response.function_call_arguments.delta",
      { item_id: "call_1", delta: '{"k":' },
      state,
    ),
    ...responsesSSEToChat(
      "response.function_call_arguments.delta",
      { item_id: "call_1", delta: '"v"}' },
      state,
    ),
    ...responsesSSEToChat(
      "response.completed",
      { response: { status: "completed" } },
      state,
    ),
  ];
  const all = chunks.join("");
  // tool call init carries name + id, deltas carry argument fragments
  assert.match(all, /"name":"do_thing"/);
  assert.match(all, /"arguments":"\{\\"k\\":"/);
  assert.match(all, /"arguments":"\\"v\\"\}"/);
  // finish_reason should be tool_calls
  assert.match(all, /"finish_reason":"tool_calls"/);
});

test("responsesSSEToChat: tool_call arg deltas resolve when item_id differs from call_id (real codex shape)", () => {
  // Codex's real wire format: `output_item.added` carries BOTH
  // `item.id` (`fc_…`) and `item.call_id` (`call_…`). Subsequent
  // `function_call_arguments.delta` events reference the item via
  // `item_id` which equals `item.id`, NOT `item.call_id`. The
  // translator must register the tool slot under both keys; before
  // the dual-key fix it only stored `call_id`, so all argument
  // deltas were silently dropped — clients got the function name
  // but no arguments.
  const state = makeResponsesToChatState("gpt-5.5-medium");
  const chunks = [
    ...responsesSSEToChat(
      "response.output_item.added",
      {
        item: {
          id: "fc_abc",
          call_id: "call_xyz",
          type: "function_call",
          name: "get_weather",
        },
      },
      state,
    ),
    ...responsesSSEToChat(
      "response.function_call_arguments.delta",
      { item_id: "fc_abc", delta: '{"city":"' },
      state,
    ),
    ...responsesSSEToChat(
      "response.function_call_arguments.delta",
      { item_id: "fc_abc", delta: 'Tokyo"}' },
      state,
    ),
    ...responsesSSEToChat(
      "response.completed",
      { response: { status: "completed" } },
      state,
    ),
  ];
  const all = chunks.join("");
  // The init chunk uses the public-facing call_id — clients see this id.
  assert.match(all, /"id":"call_xyz"/);
  // Both argument deltas survived.
  assert.match(all, /"arguments":"\{\\"city\\":\\""/);
  assert.match(all, /"arguments":"Tokyo\\"\}"/);
  assert.match(all, /"finish_reason":"tool_calls"/);
});

test("responsesSSEToAnthropic: tool_use input_json_delta resolves when item_id differs from call_id (real codex shape)", () => {
  const state = makeResponsesToAnthropicState("claude-sonnet-4-5");
  const out = [
    ...responsesSSEToAnthropic("response.created", {}, state),
    ...responsesSSEToAnthropic(
      "response.output_item.added",
      {
        item: {
          id: "fc_abc",
          call_id: "call_xyz",
          type: "function_call",
          name: "get_weather",
        },
      },
      state,
    ),
    ...responsesSSEToAnthropic(
      "response.function_call_arguments.delta",
      { item_id: "fc_abc", delta: '{"city":"Tokyo"}' },
      state,
    ),
    ...responsesSSEToAnthropic(
      "response.completed",
      { response: { status: "completed" } },
      state,
    ),
  ];
  const all = out.join("");
  assert.match(all, /"content_block":\{"type":"tool_use","id":"call_xyz","name":"get_weather"/);
  assert.match(all, /"type":"input_json_delta","partial_json":"\{\\"city\\":\\"Tokyo\\"\}"/);
  assert.match(all, /"stop_reason":"tool_use"/);
});

// ───────────────── responsesSSEToAnthropic (streaming) ─────────────────

test("responsesSSEToAnthropic: emits message_start → text block → message_stop", () => {
  const state = makeResponsesToAnthropicState("claude-sonnet-4-5");
  const out = [
    ...responsesSSEToAnthropic("response.created", {}, state),
    ...responsesSSEToAnthropic(
      "response.output_text.delta",
      { delta: "Hello" },
      state,
    ),
    ...responsesSSEToAnthropic(
      "response.output_text.delta",
      { delta: " world" },
      state,
    ),
    ...responsesSSEToAnthropic(
      "response.completed",
      {
        response: {
          status: "completed",
          usage: { input_tokens: 1, output_tokens: 2 },
        },
      },
      state,
    ),
  ];
  const all = out.join("");
  // event ordering & shape
  assert.match(all, /event: message_start/);
  assert.match(all, /"model":"claude-sonnet-4-5"/);
  assert.match(all, /"type":"text_delta","text":"Hello"/);
  assert.match(all, /"type":"text_delta","text":" world"/);
  assert.match(all, /event: content_block_stop/);
  assert.match(all, /"stop_reason":"end_turn"/);
  assert.match(all, /event: message_stop/);
});

test("responsesSSEToAnthropic: thinking block opens at index 0, text at index 1, never overlap", () => {
  const state = makeResponsesToAnthropicState("claude-sonnet-4-5");
  const out = [
    ...responsesSSEToAnthropic("response.created", {}, state),
    ...responsesSSEToAnthropic(
      "response.reasoning_summary_text.delta",
      { delta: "Thinking..." },
      state,
    ),
    ...responsesSSEToAnthropic(
      "response.output_text.delta",
      { delta: "Done." },
      state,
    ),
    ...responsesSSEToAnthropic(
      "response.completed",
      { response: { status: "completed" } },
      state,
    ),
  ];
  const all = out.join("");
  // thinking block must appear and have index 0
  assert.match(all, /"content_block":\{"type":"thinking"[^}]*\}/);
  assert.match(all, /"index":0[^}]*"thinking_delta"/);
  // text block must appear at index 1 and the thinking block must be
  // closed before any text delta is emitted
  const idxThinkingClose = all.indexOf('"content_block_stop","index":0');
  const idxTextStart = all.indexOf('"content_block_start","index":1');
  const idxTextDelta = all.indexOf("text_delta");
  assert.ok(idxThinkingClose > 0 && idxTextStart > idxThinkingClose);
  assert.ok(idxTextDelta > idxTextStart);
});

test("responsesSSEToAnthropic: tool calls become tool_use blocks with input_json_delta", () => {
  const state = makeResponsesToAnthropicState("claude-sonnet-4-5");
  const out = [
    ...responsesSSEToAnthropic("response.created", {}, state),
    ...responsesSSEToAnthropic(
      "response.output_item.added",
      {
        item: { type: "function_call", call_id: "call_1", name: "f" },
      },
      state,
    ),
    ...responsesSSEToAnthropic(
      "response.function_call_arguments.delta",
      { item_id: "call_1", delta: '{"x":1}' },
      state,
    ),
    ...responsesSSEToAnthropic(
      "response.completed",
      { response: { status: "completed" } },
      state,
    ),
  ];
  const all = out.join("");
  assert.match(all, /"content_block":\{"type":"tool_use","id":"call_1","name":"f"/);
  assert.match(all, /"type":"input_json_delta","partial_json":"\{\\"x\\":1\}"/);
  // tool_use must set stop_reason=tool_use in the final message_delta
  assert.match(all, /"stop_reason":"tool_use"/);
});

// ───────────────── readSseEvents (shared drain helper) ─────────────────

test("readSseEvents: emits each event/data pair in order", async () => {
  const resp = makeStreamingResponse([
    "event: a\ndata: {\"x\":1}\n\n",
    "event: b\ndata: {\"y\":2}\n\n",
  ]);
  const events: Array<{ event: string; data: any }> = [];
  for await (const ev of readSseEvents(resp)) events.push(ev);
  assert.deepEqual(events, [
    { event: "a", data: { x: 1 } },
    { event: "b", data: { y: 2 } },
  ]);
});

test("readSseEvents: stitches lines split across chunk boundaries", async () => {
  const resp = makeStreamingResponse([
    "event: a\nda",
    "ta: {\"x\":1}\n\nevent: b\n",
    "data: {\"y\":2}\n\n",
  ]);
  const events: Array<{ event: string; data: any }> = [];
  for await (const ev of readSseEvents(resp)) events.push(ev);
  assert.deepEqual(events, [
    { event: "a", data: { x: 1 } },
    { event: "b", data: { y: 2 } },
  ]);
});

test("readSseEvents: flushes the final un-terminated line on stream close", async () => {
  // Crucially: no trailing \n on the last data: line. Previous hand-rolled
  // drains in handlers would silently drop this final event.
  const resp = makeStreamingResponse([
    "event: response.completed\ndata: {\"response\":{\"status\":\"completed\"}}",
  ]);
  const events: Array<{ event: string; data: any }> = [];
  for await (const ev of readSseEvents(resp)) events.push(ev);
  assert.equal(events.length, 1);
  assert.equal(events[0].event, "response.completed");
  assert.deepEqual(events[0].data, { response: { status: "completed" } });
});

test("readSseEvents: handles \\r\\n line endings transparently", async () => {
  const resp = makeStreamingResponse([
    "event: a\r\ndata: {\"x\":1}\r\n\r\n",
  ]);
  const events: Array<{ event: string; data: any }> = [];
  for await (const ev of readSseEvents(resp)) events.push(ev);
  assert.deepEqual(events, [{ event: "a", data: { x: 1 } }]);
});

test("readSseEvents: tolerates unparseable JSON by yielding data:null", async () => {
  const resp = makeStreamingResponse([
    "event: a\ndata: not-json\n\n",
    "event: b\ndata: {\"y\":2}\n\n",
  ]);
  const events: Array<{ event: string; data: any }> = [];
  for await (const ev of readSseEvents(resp)) events.push(ev);
  assert.equal(events.length, 2);
  assert.equal(events[0].event, "a");
  assert.equal(events[0].data, null);
  assert.deepEqual(events[1], { event: "b", data: { y: 2 } });
});

test("responsesSSEToAnthropic: a single tool block emits exactly one content_block_stop even with split fc_/call_ ids", () => {
  // Regression cover: an earlier dual-keyed map iteration would
  // emit `content_block_stop` twice for a single tool call when
  // codex used different `item.id` (`fc_…`) and `item.call_id`
  // (`call_…`) values.
  const state = makeResponsesToAnthropicState("claude-sonnet-4-5");
  const out = [
    ...responsesSSEToAnthropic("response.created", {}, state),
    ...responsesSSEToAnthropic(
      "response.output_item.added",
      {
        item: {
          id: "fc_abc",
          call_id: "call_xyz",
          type: "function_call",
          name: "do_thing",
        },
      },
      state,
    ),
    ...responsesSSEToAnthropic(
      "response.function_call_arguments.delta",
      { item_id: "fc_abc", delta: '{"k":1}' },
      state,
    ),
    ...responsesSSEToAnthropic(
      "response.completed",
      { response: { status: "completed" } },
      state,
    ),
  ];
  const all = out.join("");
  // Count content_block_stop events for the tool block (index 0
  // since it's the first block opened in this stream).
  const stops = all.match(
    /"type":"content_block_stop","index":0/g,
  );
  assert.equal(stops?.length, 1, `expected exactly one content_block_stop for the tool block, saw ${stops?.length}`);
});

// ───────────────── what the Responses API says its own way ─────────────────

import { UnsupportedRequest } from "../src/upstream/unsupported";

const PNG = "data:image/png;base64,iVBOR";
const PDF = "data:application/pdf;base64,JVBER";
const chatAsk = (fields: object) =>
  chatToResponsesRequest({
    model: "gpt-6.2-sol",
    messages: [{ role: "user", content: "hi" }],
    ...fields,
  });
const anthropicAsk = (fields: object) =>
  anthropicToResponsesRequest({
    model: "gpt-6.2-sol",
    max_tokens: 100,
    messages: [{ role: "user", content: "hi" }],
    ...fields,
  });

test("chat: tools stay as loose as the client wrote them, and a choice goes flat", () => {
  const parameters = {
    type: "object",
    properties: { city: { type: "string" }, unit: { type: "string" } },
    required: ["city"],
  };
  const out = chatAsk({
    tools: [{ type: "function", function: { name: "weather", parameters } }],
    tool_choice: { type: "function", function: { name: "weather" } },
    parallel_tool_calls: false,
  });
  assert.equal(out.tools[0].strict, false, "unit stays optional");
  assert.deepEqual(out.tools[0].parameters, parameters);
  assert.deepEqual(out.tool_choice, { type: "function", name: "weather" });
  assert.equal(out.parallel_tool_calls, false);
  assert.equal(chatAsk({ tool_choice: "required" }).tool_choice, "required");
});

test("chat: images and files come along, in messages and in tool results", () => {
  const image = { type: "image_url", image_url: { url: PNG, detail: "low" } };
  const file = { type: "file", file: { filename: "a.pdf", file_data: PDF } };
  const out = chatAsk({
    messages: [
      { role: "user", content: [{ type: "text", text: "see" }, image, file] },
      {
        role: "assistant",
        content: null,
        tool_calls: [
          { id: "c1", type: "function", function: { name: "shot", arguments: "" } },
        ],
      },
      { role: "tool", tool_call_id: "c1", content: [image] },
    ],
  });
  const inputImage = { type: "input_image", image_url: PNG, detail: "low" };
  assert.deepEqual(out.input[0].content, [
    { type: "input_text", text: "see" },
    inputImage,
    { type: "input_file", filename: "a.pdf", file_data: PDF },
  ]);
  assert.equal(out.input[1].arguments, "{}");
  assert.deepEqual(out.input[2].output, [inputImage]);
});

test("messages: tool choices, strictness and structured output", () => {
  const tool = { name: "f", input_schema: { type: "object" } };
  const choose = (tool_choice: object) =>
    anthropicAsk({ tools: [tool], tool_choice });
  assert.equal(choose({ type: "auto" }).tool_choice, "auto");
  assert.equal(choose({ type: "any" }).tool_choice, "required");
  assert.equal(choose({ type: "none" }).tool_choice, "none");
  const one = choose({
    type: "tool",
    name: "f",
    disable_parallel_tool_use: true,
  });
  assert.deepEqual(one.tool_choice, { type: "function", name: "f" });
  assert.equal(one.parallel_tool_calls, false);
  assert.equal(one.tools[0].strict, false);

  const schema = { type: "object", additionalProperties: false };
  const out = anthropicAsk({
    output_config: { format: { type: "json_schema", schema } },
  });
  assert.deepEqual(out.text.format, {
    type: "json_schema",
    name: "output",
    schema,
    strict: true,
  });
});

test("messages: strict only where OpenAI takes the schema as it is", () => {
  const object = (properties: object, fields: object = {}) => ({
    type: "object",
    properties,
    required: Object.keys(properties),
    additionalProperties: false,
    ...fields,
  });
  const city = { type: "string" };
  const cases: [object, boolean][] = [
    [object({ city }), true],
    [object({ city, type: { type: "string" } }), true],
    [object({ stops: { type: "array", items: object({ city }) } }), true],
    // Anthropic allows all of these.
    [object({ city, note: city }, { required: ["city"] }), false],
    [object({ city }, { required: undefined }), false],
    [object({ city }, { additionalProperties: undefined }), false],
    [object({ city }, { type: undefined, required: [] }), false],
    [object({ at: object({ city }, { required: [] }) }), false],
    [
      object({
        at: { anyOf: [{ type: "null" }, { type: ["object"], properties: {} }] },
      }),
      false,
    ],
  ];
  for (const [schema, strict] of cases) {
    const { text, tools } = anthropicAsk({
      output_config: { format: { type: "json_schema", schema } },
      tools: [{ name: "f", input_schema: schema, strict: true }],
    });
    assert.equal(text.format.strict, strict, JSON.stringify(schema));
    assert.equal(tools[0].strict, strict);
  }
});

test("messages: effort as asked for, and room to think when it was not", () => {
  const ask = (fields: object) => {
    const { reasoning, max_output_tokens } = anthropicAsk(fields);
    return [reasoning?.effort, max_output_tokens];
  };
  assert.deepEqual(ask({}), [undefined, 100 + 16384]);
  assert.deepEqual(ask({ output_config: { effort: "max" } }), ["max", 100]);
  assert.deepEqual(ask({ thinking: { type: "adaptive" } }), [
    undefined,
    100 + 16384,
  ]);
  assert.deepEqual(ask({ thinking: { type: "disabled" } }), ["none", 100]);
  assert.deepEqual(
    ask({ thinking: { type: "enabled", budget_tokens: 30000 } }),
    ["high", 100],
  );
});

test("messages: images, documents and what a tool returned", () => {
  const b64 = (type: string, media_type: string, data: string) => ({
    type,
    source: { type: "base64", media_type, data },
  });
  const out = anthropicAsk({
    messages: [
      {
        role: "user",
        content: [
          b64("image", "image/png", "iVBOR"),
          { type: "image", source: { type: "url", url: "https://x.test/a.png" } },
          { ...b64("document", "application/pdf", "JVBER"), title: "a.pdf" },
          { type: "document", source: { type: "url", url: "https://x.test/b.pdf" } },
          { type: "document", source: { type: "text", data: "plain" } },
        ],
      },
      {
        role: "assistant",
        content: [
          { type: "thinking", thinking: "hm", signature: "s" },
          { type: "text", text: "Looking." },
          { type: "tool_use", id: "t1", name: "shot", input: {} },
        ],
      },
      {
        role: "user",
        content: [
          {
            type: "tool_result",
            tool_use_id: "t1",
            content: [{ type: "text", text: "ok" }, b64("image", "image/png", "iVBOR")],
          },
          { type: "text", text: "and now?" },
        ],
      },
    ],
  });
  assert.deepEqual(out.input, [
    {
      role: "user",
      content: [
        { type: "input_image", image_url: PNG },
        { type: "input_image", image_url: "https://x.test/a.png" },
        { type: "input_file", filename: "a.pdf", file_data: PDF },
        { type: "input_file", file_url: "https://x.test/b.pdf" },
        { type: "input_text", text: "plain" },
      ],
    },
    { role: "assistant", content: [{ type: "output_text", text: "Looking." }] },
    { type: "function_call", call_id: "t1", name: "shot", arguments: "{}" },
    {
      type: "function_call_output",
      call_id: "t1",
      output: [
        { type: "input_text", text: "ok" },
        { type: "input_image", image_url: PNG },
      ],
    },
    { role: "user", content: [{ type: "input_text", text: "and now?" }] },
  ]);
});

test("messages: what is known of a document or a search result comes along", () => {
  const source = { type: "text", data: "The sky is green." };
  const url = { type: "url", url: "https://x.test/b.pdf" };
  const pdf = { type: "base64", media_type: "application/pdf", data: "JVBER" };
  const about = { title: "a.pdf", context: "From 1850." };
  const { input } = anthropicAsk({
    messages: [
      {
        role: "user",
        content: [
          { type: "document", source, ...about },
          { type: "document", source: url, ...about },
          { type: "document", source: pdf, ...about },
          {
            type: "search_result",
            source: "https://x.test/sky",
            title: "Sky",
            content: [{ type: "text", text: "It is " }, { type: "text", text: "blue." }],
            citations: { enabled: false },
          },
        ],
      },
    ],
  });
  const said = (text: string) => ({ type: "input_text", text });
  assert.deepEqual(input[0].content, [
    said("a.pdf\nFrom 1850.\nThe sky is green."),
    said("a.pdf\nFrom 1850."),
    { type: "input_file", file_url: "https://x.test/b.pdf" },
    said("From 1850."),
    { type: "input_file", filename: "a.pdf", file_data: PDF },
    said("Sky\nhttps://x.test/sky\nIt is \nblue."),
  ]);
});

test("messages: a tool that failed says so", () => {
  const output = (content: unknown) =>
    anthropicAsk({
      messages: [
        {
          role: "user",
          content: [
            { type: "tool_result", tool_use_id: "t1", is_error: true, content },
          ],
        },
      ],
    }).input[0].output;
  assert.equal(output("exit code 1"), "Error: exit code 1");
  assert.equal(output(undefined), "Error: ");
  assert.deepEqual(output([{ type: "text", text: "exit code 1" }]), [
    { type: "input_text", text: "Error: " },
    { type: "input_text", text: "exit code 1" },
  ]);
});

test("messages: of a turn Claude took, its reasoning and its vendor's tools stay behind", () => {
  const { input } = anthropicAsk({
    messages: [
      {
        role: "assistant",
        content: [
          { type: "redacted_thinking", data: "x" },
          { type: "server_tool_use", id: "s1", name: "web_search", input: {} },
          { type: "web_search_tool_result", tool_use_id: "s1", content: [] },
          { type: "mcp_tool_use", id: "m1", name: "f", input: {} },
          { type: "mcp_tool_result", tool_use_id: "m1", content: [] },
          { type: "text", text: "It is 25.11.", citations: [{ url: "u" }] },
        ],
      },
    ],
  });
  assert.deepEqual(input, [
    {
      role: "assistant",
      content: [{ type: "output_text", text: "It is 25.11." }],
    },
  ]);
});

test("messages: Claude's web search is OpenAI's, its other tools are nobody else's", () => {
  const search = {
    type: "web_search_20250305",
    name: "web_search",
    allowed_domains: ["nixos.org"],
  };
  assert.deepEqual(anthropicAsk({ tools: [search] }).tools, [
    { type: "web_search", filters: { allowed_domains: ["nixos.org"] } },
  ]);
  for (const type of ["bash_20250124", "text_editor_20250728", "web_fetch_20250910"]) {
    assert.throws(
      () => anthropicAsk({ tools: [{ type, name: "x" }] }),
      UnsupportedRequest,
    );
  }
});

test("what the Responses API has no way to say is refused, not dropped", () => {
  const asks = (part: object) => ({
    messages: [{ role: "user", content: [part] }],
  });
  const summary = { type: "compaction", content: "What was said so far." };
  const source = { type: "text", data: "The sky is blue." };
  for (const ask of [
    () => chatAsk({ stop: ["END"] }),
    () => chatAsk(asks({ type: "file", file: { file_id: "file-1" } })),
    () => chatAsk(asks({ type: "input_audio", input_audio: { data: "A" } })),
    () => anthropicAsk({ stop_sequences: ["END"] }),
    () =>
      anthropicAsk(
        asks({ type: "image", source: { type: "file", file_id: "f" } }),
      ),
    () => anthropicAsk(asks(summary)),
    () =>
      anthropicAsk(
        asks({ type: "document", source, citations: { enabled: true } }),
      ),
  ]) {
    assert.throws(ask, UnsupportedRequest);
  }
  assert.doesNotThrow(() => chatAsk({ stop: null }));
  assert.doesNotThrow(() => anthropicAsk({ stop_sequences: [] }));
});

// ───────────────── replies of several parts ─────────────────

const said = (text: string) => ({
  type: "message",
  content: [{ type: "output_text", text }],
});
const USAGE = {
  input_tokens: 1000,
  input_tokens_details: { cached_tokens: 900 },
  output_tokens: 50,
  output_tokens_details: { reasoning_tokens: 30 },
};

test("a refusal comes through in each API's own way", () => {
  const no = "I can't help with that.";
  const reply = {
    output: [{ type: "message", content: [{ type: "refusal", refusal: no }] }],
  };
  const [{ message, finish_reason }] = responsesToChatCompletion(
    reply,
    "m",
  ).choices;
  assert.deepEqual(message, { role: "assistant", content: null, refusal: no });
  assert.equal(finish_reason, "stop");
  const { content, stop_reason } = responsesToAnthropicMessage(reply, "m");
  assert.deepEqual(content, [{ type: "text", text: no }]);
  assert.equal(stop_reason, "refusal");

  // The same, streamed.
  const events: [string, object][] = [
    ["response.refusal.delta", { delta: "I can't " }],
    ["response.refusal.delta", { delta: "help with that." }],
    ["response.completed", { response: {} }],
  ];
  const chat = makeResponsesToChatState("m", false);
  const deltas = events
    .flatMap(([event, data]) => responsesSSEToChat(event, data, chat))
    .filter((chunk) => chunk.startsWith("data: {"))
    .map((chunk) => JSON.parse(chunk.slice(6)).choices[0]);
  assert.equal(deltas.map((c) => c.delta.refusal ?? "").join(""), no);
  assert.equal(deltas.map((c) => c.delta.content ?? "").join(""), "");
  assert.equal(deltas[deltas.length - 1].finish_reason, "stop");

  const claude = makeResponsesToAnthropicState("m");
  const said = events
    .flatMap(([event, data]) => responsesSSEToAnthropic(event, data, claude))
    .map((chunk) => JSON.parse(chunk.split("data: ")[1]));
  assert.equal(said.map((e) => e.delta?.text ?? "").join(""), no);
  const end = said.find((e) => e.type === "message_delta");
  assert.equal(end.delta.stop_reason, "refusal");
});

test("a refusal in the conversation so far is what the assistant said", () => {
  const no = "I can't help with that.";
  const said = { type: "output_text", text: no };
  const history = (message: object) =>
    chatAsk({ messages: [{ role: "assistant", ...message }] }).input;
  assert.deepEqual(history({ content: null, refusal: no }), [
    { role: "assistant", content: no },
  ]);
  assert.deepEqual(history({ content: [{ type: "refusal", refusal: no }] }), [
    { role: "assistant", content: [said] },
  ]);
});

test("two messages in one reply do not run into each other in chat", () => {
  const reply = { output: [said("I'll look."), said("It is 24.")] };
  const whole = responsesToChatCompletion(reply, "m").choices[0].message;
  assert.equal(whole.content, "I'll look.\n\nIt is 24.");

  const state = makeResponsesToChatState("m");
  const streamed = reply.output
    .flatMap((item) => [
      ...responsesSSEToChat("response.output_item.added", { item }, state),
      ...responsesSSEToChat(
        "response.output_text.delta",
        { delta: item.content[0].text },
        state,
      ),
    ])
    .map((chunk) => JSON.parse(chunk.slice(6)).choices[0].delta.content)
    .join("");
  assert.equal(streamed, whole.content);
});

test("usage in each API's own terms: cached input is part of it, or beside it", () => {
  const chat = responsesToChatCompletion({ output: [], usage: USAGE }, "m");
  assert.deepEqual(chat.usage, {
    prompt_tokens: 1000,
    completion_tokens: 50,
    total_tokens: 1050,
    prompt_tokens_details: { cached_tokens: 900 },
    completion_tokens_details: { reasoning_tokens: 30 },
  });
  const message = responsesToAnthropicMessage({ output: [], usage: USAGE }, "m");
  assert.deepEqual(message.usage, {
    input_tokens: 100,
    cache_creation_input_tokens: 0,
    cache_read_input_tokens: 900,
    output_tokens: 50,
  });
});

test("a chat stream ends with its finish reason, then its usage, then [DONE]", () => {
  const response = {
    status: "incomplete",
    incomplete_details: { reason: "max_output_tokens" },
    usage: USAGE,
  };
  const end = (includeUsage: boolean) =>
    responsesSSEToChat(
      "response.incomplete",
      { response },
      makeResponsesToChatState("m", includeUsage),
    );
  const [, finish, usage, done] = end(true);
  assert.equal(JSON.parse(finish.slice(6)).choices[0].finish_reason, "length");
  assert.deepEqual(JSON.parse(usage.slice(6)).choices, []);
  assert.equal(JSON.parse(usage.slice(6)).usage.total_tokens, 1050);
  assert.equal(done, "data: [DONE]\n\n");
  assert.equal(end(false).length, 3);
});

test("an Anthropic stream closes each block before the next opens, and says why it ended", () => {
  const state = makeResponsesToAnthropicState("m");
  const call = { id: "fc_1", call_id: "c1", type: "function_call", name: "f" };
  const out = [
    ["response.created", {}],
    ["response.output_item.added", { item: said("") }],
    ["response.output_text.delta", { delta: "I'll look." }],
    ["response.output_item.done", { item: said("I'll look.") }],
    ["response.output_item.added", { item: call }],
    ["response.function_call_arguments.delta", { item_id: "fc_1", delta: "{}" }],
    ["response.output_item.done", { item: call }],
    ["response.output_item.added", { item: said("") }],
    ["response.output_text.delta", { delta: "Cut" }],
    [
      "response.incomplete",
      { response: { status: "incomplete", usage: USAGE } },
    ],
  ].flatMap(([event, data]) =>
    responsesSSEToAnthropic(event as string, data, state),
  );
  const told = out.map((chunk) => {
    const data = JSON.parse(chunk.split("data: ")[1]);
    return data.index === undefined ? data.type : `${data.type} ${data.index}`;
  });
  assert.deepEqual(told, [
    "message_start",
    "content_block_start 0",
    "content_block_delta 0",
    "content_block_stop 0",
    "content_block_start 1",
    "content_block_delta 1",
    "content_block_stop 1",
    "content_block_start 2",
    "content_block_delta 2",
    "content_block_stop 2",
    "message_delta",
    "message_stop",
  ]);
  const end = JSON.parse(out[out.length - 2].split("data: ")[1]);
  assert.equal(end.delta.stop_reason, "max_tokens");
  assert.equal(end.usage.cache_read_input_tokens, 900);
});
