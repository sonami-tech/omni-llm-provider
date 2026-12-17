# Grok Provider

Grok-specific behavior lives in `crates/provider-grok`.

## Source Of Truth

- xAI mapping and streaming parser: `crates/provider-grok/src/lib.rs`
- Credential loader: `crates/provider-grok/src/credentials.rs`
- Gate notes: `docs/grok-gate.md`
- Capture procedure: `docs/providers/grok/CAPTURE.md`
- Shared capture framework: `tools/capture/`
- Compatibility capture wrappers: `tools/providers/grok/capture/`

## Invariant

Grok does not currently require Claude-style billing headers or injected
identity preambles. The maintained contract is:

- CLI-parity wire to `cli-chat-proxy.grok.com` (`POST /v1/responses`),
- fresh credential resolution per request (prefers `~/.grok/auth.json` OIDC),
- grok-shell fingerprint headers for the pinned CLI version,
- correct non-stream and stream decoding via the shared Responses parser,
- model catalog kept current; the active version and catalog are defined in
  `crates/provider-grok/src/lib.rs`. Catalog source is clean-HOME
  `GET /v1/models` on `cli-chat-proxy.grok.com`. See
  [Current catalog](#current-catalog).

`--grok-version` / `OMNI_GROK_VERSION` and match-system flags are removed
(issue #12). Rebaseline overwrites this pin; older wire needs an older Omni
release.

Default path credentials: `$XAI_CREDENTIALS_PATH`, then `~/.grok/auth.json`, then
`~/.xai/.credentials.json`. Custom endpoint mode is different by design.
`OMNI_GROK_BASE_URL` is Omni's forced override and uses only
`OMNI_GROK_AUTH_TOKEN`, `OMNI_GROK_API_KEY`, and `OMNI_GROK_CUSTOM_HEADERS`.
Legacy `GROK_MODELS_BASE_URL` remains supported and uses `XAI_API_KEY` per
request only, or no Authorization header if it is unset. Default CLI credentials
must not be sent to a custom endpoint.

Default tests use wiremock. Live calls require `OMNI_LIVE_TESTS=1`.

Capture and refresh-capture work uses `python3 -m tools.capture`; see
`docs/providers/grok/CAPTURE.md`.

## Current catalog

The 2026-12-17 clean-HOME general capture used the installed grok-shell
1.0.112 (`87734434fd21`, stable). Official `GET /v1/models` returned HTTP 200
with `grok-4.7`, `grok-4.7-build-fast`, `grok-4.6`, and `grok-4.5`, in that
order. The no-model inference request selected `grok-4.7`. The responses
POST returned HTTP 200 and the CLI exited 0. Fixed header values and body
shape still match the active pin. UA is `grok-shell/1.0.112 (linux; x86_64)`.

The catalog follows that fresh listing. Source of truth is `GROK_CATALOG`
in `crates/provider-grok/src/lib.rs`. The alias `grok` still selects
`grok-4.7`. This account-scoped listing does not prove model availability
for other account tiers. Unknown model IDs still pass through unchanged.
`xhigh` is listed for `grok-4.7`, `grok-4.7-build-fast`, and `grok-4.6`.
`grok-4.5` lists `low`, `medium`, and `high`. The existing effort mappings
remain unchanged. See [capture evidence](CAPTURE.md#2026-12-17-rebaseline).

## Prompt cache

xAI documents a cache miss as `cached_tokens: 0`. On Chat Completions that
counter is one of four fields on `usage.prompt_tokens_details`: `text_tokens`,
`audio_tokens`, `image_tokens`, and `cached_tokens`. See
[xAI prompt caching: usage and pricing](https://docs.x.ai/developers/advanced-api-usage/prompt-caching/usage-and-pricing).

Live calls on this account saw only hits (`cached_tokens` 128 or 1152). A
server prefix is always cached, so those calls did not return a miss.

## Reasoning effort

Maps explicit client effort to xAI `low|medium|high`, plus `xhigh` on
`grok-4.7`, `grok-4.7-build-fast`, and `grok-4.6` (aliases `minimal`→`low`, `max`→`high`). Explicit `"none"` omits the
field. Unmappable values, including `xhigh` on `grok-4.5`, fail loud (issue #20).

**Omit when client omits (issue #18):** if the client does not set effort, Omni
does not send one. The provider/model default applies (often `high` on
grok-4.5). No force-floor and no invented disable. Capture notes:
`docs/providers/grok/CAPTURE.md`. Operator summary: `docs/README.md`.

## Parallel tool control

`parallel_tool_calls` is a typed canonical boolean, not a provider extra.
Chat and Responses treat missing/null as absent and reject other types.
Translated Messages inverts both explicit disabling booleans. Explicit values
are emitted unchanged and absent controls stay absent, including named
single-call requests and no-tools requests. Both custom-auth Chat and default
CLI Responses builders carry the control.
Streaming and non-streaming paths share these mappings. Offline tests prove
serialization only; actual CLI acceptance of explicit true/false is unverified.

## Image detail

Chat Completions and Responses image `detail` is absent or exactly `auto`,
`low`, `high`, or `original`. Grok Responses and custom Grok Chat forward
those four values unchanged and omit an absent value. A Chat tool-result
image keeps `detail` on the hoisted `image_url` part.

## Provider Extras

Grok accepts these provider extras on OpenAI-compatible inbound surfaces:

- `service_tier`
- `search_parameters`
- `response_format`
- `seed`
- `stop`
- `n`
- `tools`

Unsupported extras fail loudly. `previous_response_id` is not forwarded on the
custom chat-completions override path.
