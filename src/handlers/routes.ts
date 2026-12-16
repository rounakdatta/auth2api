import { Candidate } from "../providers/registry";
import { UnsupportedRequest } from "../upstream/unsupported";
import { Route } from "../utils/http";

// The current models of every vendor sample in one fixed way. Claude's turn
// down a request that sets any of these, so in a group it would always end
// at another vendor.
const SAMPLING = ["temperature", "top_p", "top_k"];

/**
 * A route per provider that can express the request, each given the request
 * as it should ask it. Throws the UnsupportedRequest when none can.
 */
export function buildRoutes(
  candidates: Candidate[],
  request: any,
  build: (candidate: Candidate, body: any) => Route,
): Route[] {
  const routes: Route[] = [];
  let refusal: UnsupportedRequest | undefined;
  for (const candidate of candidates) {
    const body = { ...request };
    // A request without a model is for the upstream to turn down.
    if (request.model) body.model = candidate.model;
    if (candidates.length > 1) for (const name of SAMPLING) delete body[name];
    try {
      routes.push(build(candidate, body));
    } catch (err) {
      if (!(err instanceof UnsupportedRequest)) throw err;
      refusal = err;
    }
  }
  if (refusal && routes.length === 0) throw refusal;
  return routes;
}
