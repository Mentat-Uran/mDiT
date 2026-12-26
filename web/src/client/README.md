# `web/src/client` — Backend Interaction Layer

Self-contained, framework-agnostic frontend↔backend interaction layer for `mdit serve`.

## Layer Boundary

### Owned by `src/client/`
- **`types.ts`**: Wire protocol DTOs, recipe schemas (`model_schema`, `request_schema`, `pipeline`), output metadata, and WebSocket event payloads mirroring `src/server.rs`.
- **`errors.ts`**: Structured `MditApiError` (`WS_DISCONNECTED`, `WS_TIMEOUT`, `REQUEST_ERROR`, `HTTP_ERROR`, `GENERATION_ERROR`).
- **`ws.ts`**: Persistent `/v1/ws` WebSocket transport with JSON `ping`/`pong` heartbeat (RTT + dead-socket timeout), exponential-backoff auto-reconnect, correlated RPC multiplexing, streaming generation lifecycle, and server-push subscriptions (`server_info`, `outputs_changed`).
- **`client.ts`**: `MditClient` & `createMditClient` providing typed backend operations over WebSocket plus HTTP binary asset helpers (`fetchAssetBlob`, `resolveUrl`, `outputUrl`).
- **`validation.ts`**: Pure schema-driven Request JSON validator returning structured `ValidationIssue` codes + interpolation params + canonical English fallbacks.

### Strictly Excluded (Owned by `src/` UI Layer)
- React components, hooks, themes, and SCSS.
- Browser-only persistence & file/clipboard APIs (`localStorage`, `ClipboardItem`, `showSaveFilePicker`, DOM elements).
- UI localization dictionaries (`src/i18n/`).

### Enforcement Rule
- Code under `src/client/` must **never** import React, `src/ui/`, `src/components/`, or `src/i18n/`.
- Code outside `src/client/` must **never** call raw `fetch()` or `new WebSocket()` directly — all backend communication flows through `MditClient`.
