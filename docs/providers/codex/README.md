# Codex Provider

Codex-specific behavior lives in `crates/provider-codex`.

The active CLI version is `CODEX_VERSION` in `crates/provider-codex/src/lib.rs`.
`--codex-version` / `OMNI_CODEX_VERSION` and match-system flags are removed
(issue #12). Rebaseline overwrites this pin; older wire needs an older Omni
release.

## Source Of Truth

- Provider implementation and Responses mapping:
  `crates/provider-codex/src/lib.rs`
- Codex configuration source: `$CODEX_HOME/config.toml` or
  `~/.codex/config.toml`
- Codex auth source: `CODEX_API_KEY`, `OPENAI_API_KEY`,
  `CODEX_ACCESS_TOKEN`, `$CODEX_HOME/auth.json`, `~/.codex/auth.json`,
  configured env vars, or configured auth commands
- Omni routing and model catalog aggregation: `crates/bin/omni/src/main.rs`

## Invariant

Codex is an OpenAI-compatible backend for Omni's OpenAI inbound surfaces:

- `/v1/chat/completions` non-streaming and `stream:true`
- `/v1/responses` non-streaming and `stream:true`

Codex streaming uses native Responses SSE parsing in `provider-codex`; it does
not use buffered pseudo-streaming.

Anthropic `/v1/messages` for a Codex model is translated. Codex does not
attempt Anthropic wire fidelity. `max_tokens` stays required on that route.

## Config And Auth

The provider reads Codex config fresh per request. The current model comes from
`model`, and custom provider selection comes from `model_provider` plus
`[model_providers.<name>]`.

Default auto-detection enables Codex when `OMNI_CODEX_BASE_URL`, a non-empty
`CODEX_API_KEY`, `OPENAI_API_KEY`, `CODEX_ACCESS_TOKEN`, or Codex config/auth
files are present.

Supported custom-provider fields:

- `base_url`
- `wire_api = "responses"`
- `requires_openai_auth`
- `env_key`
- `experimental_bearer_token`
- `[model_providers.<name>.auth] command = "..."`
- `http_headers`
- `env_http_headers`
- `query_params`

Auth precedence for a custom provider is:

1. `[model_providers.<name>.auth]` command stdout token
2. `experimental_bearer_token`
3. OpenAI/Codex auth, only when `requires_openai_auth = true`
4. `env_key`
5. no Authorization header

That precedence is intentional: custom provider auth overrides ambient OpenAI
auth unless the config explicitly asks for OpenAI auth. Tests pin both the
override and no-auth cases so `auth.json`, `OPENAI_API_KEY`, or `CODEX_API_KEY`
cannot leak to arbitrary custom provider URLs by default.

The reserved built-in provider id is `openai`. Use `openai_base_url` to point
the built-in OpenAI provider at another base URL, or use a non-reserved
`model_provider` name for custom providers.

Default tests are hermetic and use wiremock. Live Codex calls should remain
explicitly opt-in because they may spend quota and depend on account state.

## Parallel tool control

`parallel_tool_calls` is a typed canonical boolean, not a provider extra.
Chat and Responses treat missing/null as absent and reject other types.
Translated Messages inverts both explicit disabling booleans. Explicit values
are emitted unchanged and absent controls stay absent, including named
single-call requests and no-tools requests. REST and ChatGPT WebSocket use the
same body builder.
Streaming and non-streaming paths share these mappings. Offline tests prove
serialization only; actual CLI acceptance of explicit true/false is unverified.

## Image detail

Chat Completions and Responses image `detail` is absent or exactly `auto`,
`low`, `high`, or `original`. REST and ChatGPT WebSocket share one body
builder. Both forward those four values unchanged on `input_image`, including
images inside tool results. An absent value omits the field.

## Provider Extras

Codex accepts these provider extras on OpenAI-compatible inbound surfaces and
forwards them to the upstream Responses-compatible body:

- `store`
- `previous_response_id`
- `metadata`
- `service_tier`
- `text`

Each is copied through unchanged, with one exception: when a non-null
`response_format` is also present, Omni merges the translated format into the
`text` object it forwards. See the merge rules below.

Codex also accepts Chat Completions `response_format`, but never forwards that
key. Responses has no `response_format`, so Omni translates it into
`text.format` and drops the original (issue #32). Translation rules:

- `{"type": "text"}` and `{"type": "json_object"}` map 1:1 into `text.format`.
- `{"type": "json_schema", ...}` unwraps the nested `json_schema` object into a
  flat `text.format` carrying `type`, `name`, and `schema`, plus `description`
  and `strict` when present. Null `description` / `strict` are omitted.
- `response_format: null` counts as absent. Omni does not invent `text`.

These `response_format` shapes are a 400:

- A non-null non-object, or a missing or non-string `type`.
- Any `type` other than `text`, `json_object`, or `json_schema`.
- An unknown field under `response_format`, or under
  `response_format.json_schema`.
- For `json_schema`: a missing or non-object `json_schema` wrapper, a missing
  or non-string `name`, a missing or non-object `schema`, a non-null
  non-string `description`, or a non-null non-boolean `strict`.

The merge into `text` keeps client intent:

- No `text` extra: Omni creates `{"format": <mapped>}`.
- `text` without `format`: Omni adds `format` and keeps siblings such as
  `verbosity`.
- `text.format` already equal to the mapped value: accepted unchanged.
- `text.format` set to anything else: 400, never a silent overwrite.
- `text` present but not an object, `text: null` included: 400. A null `text`
  is not treated as absent the way `response_format: null` is. These rules
  apply only when a non-null `response_format` is also present. On its own,
  `text` is forwarded exactly as the client sent it.

Both Codex transports build the request from the same body builder, so the REST
path and the ChatGPT WebSocket path send the same `text` and `text.format`.
The output cap is the exception: see [Output cap](#output-cap).

## Output cap

Caller output caps are `max_completion_tokens` or `max_tokens` on
`/v1/chat/completions`, `max_output_tokens` on `/v1/responses`, and
`max_tokens` on `/v1/messages`. `/v1/messages` still requires `max_tokens`.

The REST path (API key or custom gateway) forwards that cap as
`max_output_tokens`. The ChatGPT WebSocket path does not. That backend
rejects `max_output_tokens`, `max_completion_tokens`, and `max_tokens`, and
it has no other output-cap field. The proxy removes the cap before
`response.create`. It does not truncate the output.

Which path runs follows the transport actually used, not the model name.
ChatGPT OAuth on the default OpenAI-shaped config uses the WebSocket path.
An API key or a custom gateway uses REST.

When the WebSocket path drops a caller-supplied cap, the proxy logs one
warning for that request (model, route, and requested value) and sets the
response header `x-omni-dropped: max_output_tokens` on streaming and
non-streaming responses, including when the upstream request fails after
the drop. REST does not log that warning and does not set the header. A
request with no cap sets neither.

Unsupported extras fail loudly.

## Capture

Rebaseline overwrites the single pin, including the model catalog. The catalog
source is `codex debug models --bundled` (`visibility=list` slugs). A custom
Responses `base_url` is not a reason to skip. If that command fails or lists
no models, stop. Do not keep the previous pin's catalog.

The 2026-12-26 clean-HOME general capture used Codex CLI 0.180.0.
`POST /responses` on the configured custom endpoint returned HTTP 200 and
the CLI exited 0. The saved extract was capped before the terminal SSE
event. The fresh bundled catalog has twelve `visibility=list` slugs,
sorted by priority for Omni's catalog. Membership and priority order are
unchanged, with `gpt-6.3-astra` at priority 1. A local CLI 0.178.0 run with an
empty config selected `gpt-6.3-astra`; this was not repeated on 0.180.0.
By operator choice, Omni's empty-home default and the `gpt` alias stay on
`gpt-6.2-sol`. The bundled dump's array order is not priority order. The
active version, catalog ids, default, and aliases are defined by
`CODEX_VERSION`, `DEFAULT_CODEX_MODEL`, and `CODEX_CATALOG` in
`crates/provider-codex/src/lib.rs`. Family aliases name the newest slug in
each family: `astra` selects `gpt-6.3-astra`, `sol` selects `gpt-6.2-sol`,
and `terra` still selects `gpt-6.1-terra`. The `gpt` alias follows the
configured model when the config names one. Hidden Daybreak and auto-review
slugs stay excluded.

The REST capture reconfirmed the UA's Ubuntu 26.4.0 shape,
`originator: codex_exec`, and `x-codex-beta-features: remote_compaction_v2`.
The UA version is `0.180.0`. The CLI also sent
`x-codex-exclude-stream-fields` and `x-codex-exclude`. Omni does not send
those CLI stream-shaping headers. Its `version`, `openai-beta`, and
`x-codex-routing-hint` headers were absent. Those absences on a custom REST
route do not prove a built-in WebSocket change.

A 2026-12-29 recheck on Codex CLI 0.180.0 returned HTTP 200 with the same
bundled catalog, priority order, and fixed headers, so the pin is unchanged.

The separate 2026-11-07 isolated local probe used fake ChatGPT auth, a loopback
custom provider, and blocked external proxy traffic. It recorded WebSocket
upgrade requests, but deliberately returned HTTP 503 and did not complete
inference. Upgrade/prewarm metadata had 19 keys. The fresh live REST capture
has 22 actual-turn keys, including `root_turn_id`, `turn_trigger`, and
`turn_started_at_unix_ms`; these stay outside Omni's synthetic prewarm metadata.
No new WebSocket probe was run.

The fresh live REST capture reported `sandbox: "seccomp"`. The configured
model was `gpt-6.2-sol`, and that request sent
`node_repl_auto_review_required: true`, matching that slug's bundled flag.
The bundled catalog sets the same flag false on `gpt-6-luna` and older
slugs. Omni keeps one stand-in value, `true`, and does not vary it per model.
The other synthetic flags still match. The prior local probe used
`sandbox_mode: "read-only"`; the configured live REST capture used
`"workspace-write"`. Omni keeps its read-only stand-in. The captured body
included `parallel_tool_calls`, `text`, and `tool_choice`. The CLI also sent
the Responses-lite header and configured reasoning/text preferences. Omni
keeps its existing shape-only contract and omits CLI session data and defaults.

**Verification limit:** `auth.json` selects ChatGPT sign-in, and the config
selects a custom Responses provider. This capture followed that provider, so
it does not prove current built-in ChatGPT WebSocket requirements or live
acceptance. The `version` and `x-codex-routing-hint` headers were absent on
this custom route. Omni retains them from the 0.161.0 built-in live evidence
rather than inferring a built-in change from this route. OAuth refresh
traffic was not captured; its existing UA stays unchanged. No ambient env
key was forwarded and no host approval override was set. Staged config and
auth stayed on tmpfs and were deleted after evidence extraction. The CLI
also made plugin and telemetry requests; these are not inference or OAuth
refresh proof. This pass did not repeat the isolated Omni live matrix.
`gpt-5.5` stays in the catalog because the bundled listing still marks it
visible. `use_responses_lite` is false only for `gpt-5.5`.

**Separate behavior follow-up:** the fresh bundled catalog lists `xhigh` on
every visibility=list slug. It lists `max` on every listed slug except
`gpt-5.5`, and `ultra` on every listed slug except `gpt-6-luna`,
`gpt-5.6-luna`, and `gpt-5.5`. `gpt-6.3-astra` also lists `persistent`.
Omni already forwards `xhigh`, maps `max` to `high`, and rejects `ultra`
and `persistent`. This rebaseline does not change that mapping.

```sh
python3 -m tools.capture catalog --provider codex
```

Use the shared capture framework in `tools/capture/` when Codex wire behavior,
auth refresh, or custom `base_url` routing changes:

```sh
# General capture (requires OMNI_CAPTURE_LIVE=1 or --live-capture)
python3 -m tools.capture capture run --provider codex --mode general --live-capture

# Refresh capture forces stale auth and also needs OMNI_CAPTURE_REFRESH=1
python3 -m tools.capture capture run --provider codex --mode refresh \
  --live-capture --refresh-capture

# Dry-run prints the planned mitmdump and codex commands without network I/O
python3 -m tools.capture capture run --provider codex --mode general --dry-run
```

Refresh validation proves traffic to the selected API `base_url` (from
`openai_base_url` or `[model_providers.<id>].base_url`). Separate auth-host proof
awaits a stable observed auth endpoint; do not invent auth hosts.

When the config sets no base URL, the built-in provider host follows the
staged `auth.json`. ChatGPT sign-in requires `chatgpt.com`. An API key
requires `api.openai.com`.

Dry-run uses placeholder credential paths only. It does not copy real credentials
or create a tmpfs workdir.

The shared CLI copies `config.toml` and `auth.json` into an isolated
`CODEX_HOME`, runs `codex exec -c 'mcp_servers={}' -` with the prompt on stdin,
and records traffic through a local mitmproxy. If the selected custom provider
uses `OPENAI_API_KEY` or `CODEX_API_KEY` as `env_key`, explicitly set
`OMNI_CAPTURE_CODEX_ENV_KEY_HOST` to the selected non-reserved provider's
HTTPS `base_url` hostname before a live capture; otherwise the runner refuses
to forward an ambient key. The reserved `openai` provider, active Codex
profiles, and URLs with userinfo or non-ASCII/escaped host syntax cannot use
this exception. Do not set the approval variable from an untrusted config. Live runs remove the tmpfs workdir
(including staged credential copies) by default. `KEEP_FLOW=1` retains the
workdir and raw flow on tmpfs and prints warnings. Extract with:

```sh
python3 -m tools.capture extract flow <capture.flow> --provider codex
```

Raw `.flow` files contain live bearer tokens. Keep them on tmpfs only and never
commit them.

Refresh capture requires `auth.json`; API-key-only Codex setups cannot prove the
OAuth refresh path.
