export type MditErrorCode =
  | "WS_DISCONNECTED"
  | "WS_TIMEOUT"
  | "REQUEST_ERROR"
  | "HTTP_ERROR"
  | "GENERATION_ERROR"
  | "PROMPT_ASSIST_ERROR"
  | "BUSY";

export interface MditApiErrorOptions {
  code: MditErrorCode;
  status?: number;
  body?: unknown;
}

/**
 * Structured error thrown by `MditClient` for WebSocket, RPC, HTTP, or generation failures.
 */
export class MditApiError extends Error {
  readonly code: MditErrorCode;
  readonly status?: number;
  readonly body?: unknown;

  constructor(message: string, options: MditApiErrorOptions) {
    super(message);
    this.name = "MditApiError";
    this.code = options.code;
    this.status = options.status;
    this.body = options.body;
  }
}
