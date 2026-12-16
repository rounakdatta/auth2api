/**
 * A request that the provider's API has no way to express. The client hears
 * so as a 400; in a model group, another provider answers it instead.
 */
export class UnsupportedRequest extends Error {}
