# Anthropic inbound compatibility (dual-mode)

`POST /v1/messages` is dual-mode. Model routing uses the **same** resolver as
OpenAI chat (`resolve_provider_and_model`).

| Resolved provider | Behavior |
|---|---|
| **claude** | Native Anthropic passthrough (fingerprint, billing header). No Anthropic→canonical. |
| **grok** / **codex** | Translated through canonical. Best-effort Anthropic shape. |
| other / missing | Anthropic-shaped 400 |

Native Claude forwards official `cache_control` (including top-level automatic)
unchanged and returns 400 for body `prompt_cache_key`. The last-4 slot cap is
translation-only; native passthrough does not rewrite client cache marks.

### Claude Door-2 `output_config` (issue #22)

On native Claude `/v1/messages`, client `output_config` is **honored**
(pass-through of the object, including `effort` and other members such as
`format`). Fingerprint pin defaults fill only when the client left
`output_config` unset. Precedence: **client > pin default > absent**.
Fingerprint fidelity does not strip client intent.

Full contracts: `docs/anthropic-frontend-multi-backend-plan.md`.

## count_tokens

| Provider | Behavior |
|---|---|
| claude | Native `/v1/messages/count_tokens` |
| grok / codex | **400** — token counting unsupported for this backend |

## Parallel tool control

Translated Messages inverts both explicit booleans of
`tool_choice.disable_parallel_tool_use` into canonical `parallel_tool_calls`.
Missing or null means absent; other types are a 400. Tool choice, including a
named tool, is kept. Native Claude Messages keeps its existing nested flag and
validation without canonical conversion. On the Claude backend, forced `any`
and `tool` go upstream as `auto` with the same flag, and the response carries
`x-omni-dropped: tool_choice`. See
[Tool choice](compatibility-matrix.md#tool-choice).

## Tool ID invariant

On the translated path, Anthropic `tool_use.id` is the **exact** backend
`tool_call_id` (no sanitize, no synthesize). Next-turn `tool_result.tool_use_id`
is passed through unchanged.

## `is_error` encoding (Grok/Codex wire)

Canonical `ToolResult.is_error` maps to OpenAI-style tool content:

| `is_error` | content | wire string |
|---|---|---|
| false | any | content as-is |
| true | empty | `"error"` |
| true | non-empty | `"ERROR: " + content` |

A `tool_result` with images keeps its text and image blocks in order. Grok
and Codex Responses send `function_call_output.output` as `input_text` and
`input_image` parts; the `ERROR: ` prefix goes on the first text part, or a
leading `"error"` part is added. A `document` block in `tool_result` is a 400.

## No thinking on translated wire

Historical `thinking` / `redacted_thinking` blocks are dropped. Response
thinking is never emitted on Grok/Codex Anthropic SSE/JSON.

## Documented lossy fields (translated path)

| Item | Behavior |
|---|---|
| User text interleaved with `tool_result` in one user message | All tool results first, then trailing text/images (OAI adjacency) |
| `top_k` | Dropped |
| `cache_control` | Translated per [`cache-translation.md`](cache-translation.md). Marks stay on content and tools. |
| `prompt_cache_key` | 400. Not an Anthropic field; do not add an Omni dialect on this interface. |
| `stop_sequences` | Grok → extras `stop`; Codex dropped. Response always `stop_sequence: null` |
| `max_tokens` for Codex | Required. REST forwards it as `max_output_tokens`. ChatGPT WebSocket ignores it and does not enforce it (`x-omni-dropped: max_output_tokens`, one warning). The proxy does not truncate. |
| Mid-conversation `role: "system"` | 400 |
| Trailing assistant prefill | 400 |
| `document` / hosted tools / computer use | 400 |
| Unknown top-level keys | Ignored |
| Image `detail` | Ignored on every backend. No canonical value and no `x-omni-dropped` record |
| Adjacent same-role after thinking drop | 400 (fail loud) |

## Request body size

`/v1/messages` and `/v1/messages/count_tokens` use the same
`MAX_REQUEST_BODY_BYTES` limit as Chat and Responses. A length-limit failure
on those two routes is HTTP 413 `request_too_large`. Any other body-read
failure stays HTTP 400 `invalid_request_error`. This happens before
the native or translated split. Chat and Responses keep the body-size status
their extractors already return.

## Errors (translated path)

| Failure | HTTP | Anthropic error type |
|---|---|---|
| Gateway key missing/invalid | 401 | authentication_error |
| Client bad request / unsupported | 400 | invalid_request_error |
| Upstream 413 | 413 | request_too_large |
| Other upstream 4xx | 400 | invalid_request_error |
| Upstream 429 | 429 | rate_limit_error |
| Upstream auth / missing provider credentials | **502** | api_error (never 401) |
| Upstream 5xx / transport / protocol | 502 | api_error |

After SSE `message_start`, failures are SSE `error` frames only (no happy
`message_stop`).

## Client tips

Point Anthropic clients at Omni with explicit `grok:…` or `codex:…` model ids
when multiple providers are enabled. The Claude Code preamble and billing
header are not applied on Grok/Codex.
