import { readSseEvents } from "./streaming";
import { streamError } from "./responses-translator";

/**
 * Codex's backend only streams, and says 200 before it knows whether it can
 * answer: too busy, a limit hit, a prompt too long are all told as events of
 * the stream. While the client has seen nothing of the reply, such a failure
 * is handed on as the HTTP error it amounts to, so that another account can
 * be asked. Both functions throw when the stream breaks off first.
 */

const BEFORE_THE_REPLY = /^response\.(created|queued|in_progress)$/;
// Codex's own business with its backend. OpenAI's SDK throws on an event the
// public API does not have.
const NOT_PUBLIC = /^(response\.metadata$|codex\.)/;

/** The same stream, once the reply has begun. */
export async function begunReply(upstream: Response): Promise<Response> {
  const [ahead, reply] = upstream.body!.tee();
  for await (const { event, data } of readSseEvents(new Response(ahead))) {
    if (event === "response.failed" || event === "error") {
      void reply.cancel();
      return asHttpError(data, upstream.headers);
    }
    if (!BEFORE_THE_REPLY.test(event) && !NOT_PUBLIC.test(event)) {
      return new Response(reply, { headers: upstream.headers });
    }
  }
  throw new Error("codex ended the stream before the reply began");
}

/** The whole reply as one JSON body, the way the public API gives it. */
export async function wholeReply(upstream: Response): Promise<Response> {
  const output: any[] = [];
  for await (const { event, data } of readSseEvents(upstream)) {
    if (!data) continue;
    switch (event) {
      case "response.output_item.done":
        output.push(data.item);
        break;
      // Whatever becomes of the connection after its last event, the reply
      // is there.
      case "response.completed":
      case "response.incomplete": // cut short, by max_output_tokens say
        return new Response(JSON.stringify(withOutput(data.response, output)), {
          headers: upstream.headers,
        });
      case "response.failed":
      case "error":
        return asHttpError(data, upstream.headers);
    }
  }
  throw new Error("codex ended the stream before the reply was complete");
}

/** For handleStreamingResponse: a Codex stream, the way the public API has it. */
export function passOnReply(): (event: string, data: any) => string[] {
  const output: any[] = [];
  return (event, data) => {
    if (NOT_PUBLIC.test(event)) return [];
    if (event === "response.output_item.done") output.push(data.item);
    const told =
      event === "response.completed" || event === "response.incomplete"
        ? { ...data, response: withOutput(data.response, output) }
        : data;
    return [`event: ${event}\ndata: ${JSON.stringify(told)}\n\n`];
  };
}

/**
 * The finished response with its items in `output`, where the public API has
 * them; this backend often leaves that empty and tells them only one by one.
 */
function withOutput(response: any, items: any[]): any {
  return {
    ...response,
    output: response.output?.length ? response.output : items,
  };
}

function asHttpError(data: any, headers: Headers): Response {
  const error = streamError(data);
  const code = String(error.code ?? error.type ?? "");
  // Whatever is neither about load nor about a limit is about the request: a
  // prompt too long, an image it cannot read.
  const status =
    !code || /server|overload|slow_down|unavailable|timeout/.test(code)
      ? 503
      : /rate_limit|usage_limit|quota|credits/.test(code)
        ? 429
        : 400;
  const told = new Headers(headers);
  const wait = /try again in\s*([\d.]+)\s*(ms|s)/i.exec(error.message);
  if (wait) {
    const seconds = Number(wait[1]) / (wait[2] === "ms" ? 1000 : 1);
    told.set("retry-after", String(Math.ceil(seconds)));
  }
  return new Response(JSON.stringify({ error }), { status, headers: told });
}
