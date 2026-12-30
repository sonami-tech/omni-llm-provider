# Grok Capture Procedure

Use this when xAI changes request requirements, headers, model access, streaming
shape, or credential behavior.

## Safety

- Captures may contain live bearer tokens.
- Never commit raw captures or unredacted headers.
- Do not call xAI or run a MITM capture without explicit operator approval.

## Shared Capture CLI

For provider wire drift, prefer the shared capture framework in `tools/capture/`:

```sh
# General capture (requires OMNI_CAPTURE_LIVE=1 or --live-capture)
python3 -m tools.capture capture run --provider grok --mode general --live-capture

# Refresh capture forces stale credentials and also needs OMNI_CAPTURE_REFRESH=1
python3 -m tools.capture capture run --provider grok --mode refresh \
  --live-capture --refresh-capture

# Dry-run prints the planned mitmdump and grok commands without network I/O
python3 -m tools.capture capture run --provider grok --mode general --dry-run
```

Dry-run uses placeholder credential paths only. It does not copy real credentials
or create a tmpfs workdir.

The shared CLI stages credentials into a clean tmpfs HOME, drives `grok --single`
through a local mitmproxy, and writes a redacted Markdown extract. Live runs
remove the tmpfs workdir (including staged credential copies) by default.
`KEEP_FLOW=1` retains the workdir and raw flow on tmpfs and prints warnings.
Use `tools.capture extract flow` for mitmproxy `.flow` files. Refresh capture
requires OIDC credentials in `~/.grok/auth.json`; static xAI key files cannot be
force-expired.

`tools/providers/grok/capture/extract_grok_http.py` remains a compatibility
wrapper around `tools.capture extract jsonl` for sanitized JSONL exports.

## Procedure

1. Start a local Omni server with only Grok enabled:

   ```sh
   OMNI_PROVIDERS=grok cargo run -p omni -- --no-auth --port 18322
   ```

   Prefer a random or otherwise unused loopback port. Do not reuse a running
   operator instance.

2. Send a minimal non-stream request and a stream request through Omni, only
   after approval:

   ```sh
   curl -sS http://127.0.0.1:18322/v1/chat/completions \
     -H 'content-type: application/json' \
     -d '{"model":"grok","messages":[{"role":"user","content":"Say OK"}],"max_tokens":8}'
   ```

3. If wire details are needed, capture at one boundary:

   - Preferred for Omni behavior: point `GrokProvider::new_for_test` at
     wiremock and assert headers/body in Rust.
   - Preferred for provider drift: use a short-lived local proxy and redact
     `Authorization` before storing any report.

4. Extract and review with:

   ```sh
   python3 -m tools.capture extract jsonl <capture-jsonl> --provider grok
   ```

   Or the compatibility wrapper:

   ```sh
   python3 tools/providers/grok/capture/extract_grok_http.py <capture-jsonl>
   ```

   The expected JSONL input is one object per request with optional `method`,
   `url`, `headers`, `body`, `status`, and `response_headers` fields. The tool is
   intentionally simple so sanitized exports from mitmproxy or browser tooling can
   be normalized without preserving raw secrets.

5. Obtain this pin's catalog from captured `GET /v1/models` on
   `cli-chat-proxy.grok.com` (`python3 -m tools.capture catalog --provider grok
   --flow-file ...`). If that listing is missing or empty, stop. Do not keep
   the previous pin's catalog.

   The shared capture already uses a clean tmpfs HOME. Do **not** take the
   catalog or default from the operator machine's `grok models` UI or from
   `~/.grok/config.toml` (`[models] default`, custom `[model.*]` entries).
   Those are local overrides. Confirm the pin default from the no-`--model`
   `POST /v1/responses` body and from proxy `default_model`.

6. Update code/tests:

   - `crates/provider-grok/src/lib.rs` for request/response mapping.
   - `crates/provider-grok/src/credentials.rs` for credential file changes.
   - Wiremock tests for auth, body shape, errors, and streaming frames.
   - `docs/grok-gate.md` if gate behavior changes.

7. Verify:

   ```sh
   cargo test -p provider-grok
   cargo test --workspace
   cargo clippy --workspace --all-targets -- -D warnings
   ```

8. Optional live smoke, only with approval:

   ```sh
   OMNI_LIVE_TESTS=1 cargo test -p provider-grok test_send_real_if_key_present
   ```

## Done Criteria

- Default tests pass without xAI credentials or network.
- Any new xAI wire requirement is pinned in a hermetic test.
- Docs link to source files instead of copying volatile model lists.

## Current Wire + Model Findings

The active version, header values, and catalog are defined in
`crates/provider-grok/src/lib.rs`. The latest clean-HOME general capture
retires the prior catalog retention exception; see the 2026-11-09 findings
below.

### Previous capture (2026-10-15, grok-shell 1.0.67)

The fresh `GET /v1/models` returned HTTP 200 with only `grok-4.7`, with
low, medium, high, and xhigh effort. The Free-tier account has a temporary
Grok 4.7 promo. The operator renewed the four-model catalog exception at
that time; the 2026-11-09 rebaseline below retires it.

The no-model inference request selected `grok-4.7` and completed with
HTTP 200 after one CLI-managed 429 retry. Background session-title
requests to `grok-4.6` returned HTTP 429. Tokenization calls to
`api.x.ai` returned 429 and are outside Omni's inference path.

UA and `x-grok-client-version` use the installed CLI version. Token-auth,
authenticate-response, client identifier, headless mode, model override,
and SSE accept headers remain present. The chat body keeps the same
top-level keys (`include`, `input`, `model`, `prompt_cache_key`, `reasoning`,
`store`, `stream`, `tools`). CLI-only session metadata stays omitted by Omni.
The main completed response contained usage and cache-read counts; this
capture does not establish cache-miss behavior.

The updated Omni binary's live streaming and non-streaming smoke requests
to `grok-4.7` both returned HTTP 429. Those acceptance checks remain blocked
by account rate limits; the successful CLI capture is separate evidence.

### 2026-11-07 rebaseline

The clean-HOME general capture used grok-shell 1.0.77. Fresh `GET /v1/models`
returned HTTP 200 with only `grok-4.7`, matching both proxy `default_model`
and the no-model inference request. Main inference returned HTTP 200 with a
completed SSE event and usage, including cache-read counts. Tokenization
requests returned HTTP 429. A background `grok-4.6` request had HTTP 200 but
no captured response body, so its completion is unproven.

The main request retains the existing top-level body keys and fixed header
shape; UA and client-version identify the installed CLI. This is CLI evidence,
not an Omni live smoke test. Raw flows and staged credentials were RAM-only
and removed after inspection. Refresh capture was not run.

The operator explicitly renewed the four-model catalog exception for this
pin. The active pin and exact header goldens now follow the inspected CLI
capture while retaining the 1.0.41 catalog. This approval does not establish
current acceptance for all four models. The 2026-11-09 rebaseline below
supersedes that retention decision.

### 2026-11-09 rebaseline

The rebuilt isolated Omni server passed all three inbound APIs in streaming
and non-streaming modes in a serial recheck (six completed replies). The
initial concurrent run hit HTTP 429 on three paths and received a completed
refusal to an exact-output prompt on another. The recheck used a normal
question with three-second spacing. This confirms basic route acceptance;
media, tool loops, and cache-miss behavior were not live-tested in this pass.

The fresh clean-HOME general capture used the installed grok-shell 1.0.77
(`50ca579fa996`, stable), unchanged from the previous pin. Official
`GET /v1/models` on `cli-chat-proxy.grok.com` returned HTTP 200 with only
`grok-4.7`. It advertises low, medium, high, and xhigh effort, with high as
the default. Proxy `default_model` and the no-`--model` request both selected
`grok-4.7`.

The main inference request at 21:51:01 UTC returned HTTP 200 and a complete
SSE `response.completed` event with status `completed`. Usage reported
12,760 input tokens, 23 output tokens, and 8,576 cached input tokens. This
establishes CLI completion and cache-read accounting, not cache-miss behavior
or an Omni live smoke result.

UA remains `grok-shell/1.0.77 (linux; x86_64)` and client-version remains
`1.0.77`. The fixed token-auth, authenticate-response, client identifier,
headless mode, model override, and SSE accept headers are unchanged. The
OIDC user-id header was present. Existing omissions of CLI session, trace,
compaction, and loop-guard headers remain unchanged. The main body keeps
`include`, `input`, `model`, `prompt_cache_key`, `reasoning`, `store`,
`stream`, and `tools`; CLI reasoning was high with concise summary.

The catalog now follows the fresh listing. The three unlisted IDs are no
longer advertised, and the prior issue #56 retention exception is retired.
Unknown model passthrough and existing model-specific effort mappings are
unchanged. This is evidence for the captured account, not a paid-tier or
global inventory.

Tokenization calls returned HTTP 429. A background `grok-4.6` request had
HTTP 200 but no captured response body, so completion is unproven. One
additional `grok-4.7` flow had no captured HTTP response; it is not counted
as a successful inference. These do not change the completed main request.

Shared extract redaction was checked against source credential values and
captured sensitive request headers. Raw flows, extracts, CLI output, and
staged credentials stayed on tmpfs and were removed after inspection. No
refresh capture, credential-refresh UA change, installation, or shared
service change was made.

### 2026-12-02 rebaseline

The clean-HOME general capture used grok-shell 1.0.98 (`11c359439e88`,
stable). Official `GET /v1/models` on `cli-chat-proxy.grok.com` returned
HTTP 200 with four ids, in order: `grok-4.7`, `grok-4.7-build-fast`,
`grok-4.6`, and `grok-4.5`. Each advertises high as the default effort.
`grok-4.7`, `grok-4.7-build-fast`, and `grok-4.6` also list `xhigh`.
`grok-4.5` lists `low`, `medium`, and `high`. The no-`--model` request
selected `grok-4.7`.

The main inference request returned HTTP 200 and a `response.completed`
event. Reasoning was high with a concise summary. Usage was present. This
establishes CLI completion, not an Omni live smoke result and not
cache-miss behavior.

UA is `grok-shell/1.0.98 (linux; x86_64)` and client-version is `1.0.98`.
The fixed token-auth value `xai-grok-cli`, authenticate-response, client
identifier, headless mode, model override, and SSE accept headers are
unchanged. The OIDC user-id header was present. Existing omissions of CLI
session, trace, compaction, and loop-guard headers remain unchanged. The
main body keeps `include`, `input`, `model`, `prompt_cache_key`,
`reasoning`, `store`, `stream`, and `tools`.

The catalog follows the fresh listing. The alias `grok` still selects
`grok-4.7`. Unknown model passthrough and existing effort mappings are
unchanged. This is evidence for the captured account, not a paid-tier or
global inventory.

Raw flows, extracts, CLI output, and staged credentials stayed on tmpfs
and were removed after inspection. No refresh capture was run.

### 2026-12-09 rebaseline

The clean-HOME general capture used grok-shell 1.0.106 (`f5c6f2a85b5a`,
stable). Official `GET /v1/models` on `cli-chat-proxy.grok.com` returned
HTTP 200 with four ids, in order: `grok-4.7`, `grok-4.7-build-fast`,
`grok-4.6`, and `grok-4.5`. The visible effort rows for `grok-4.7`,
`grok-4.7-build-fast`, and `grok-4.6` still list `xhigh` and default to
`high`. The extract cap cut off the `grok-4.5` effort rows; that id remains
in the listing and its existing low/medium/high mapping stays. The
no-`--model` request selected `grok-4.7`.

The main inference POST returned HTTP 200 and the CLI exited 0. The saved
extract was capped before the terminal SSE event. Reasoning and usage were
not re-copied from that truncated body. Tokenize calls to `api.x.ai`
returned HTTP 200. This is CLI evidence, not an Omni live smoke result and
not cache-miss behavior.

UA is `grok-shell/1.0.106 (linux; x86_64)` and client-version is `1.0.106`.
The fixed token-auth value `xai-grok-cli`, authenticate-response, client
identifier, headless mode, model override, and SSE accept headers are
unchanged. The OIDC user-id header was present. Existing omissions of CLI
session, trace, compaction, and loop-guard headers remain unchanged. The
main body keeps `include`, `input`, `model`, `prompt_cache_key`,
`reasoning`, `store`, `stream`, and `tools`.

The catalog follows the fresh listing. The alias `grok` still selects
`grok-4.7`. Unknown model passthrough and existing effort mappings are
unchanged. This is evidence for the captured account, not a paid-tier or
global inventory.

Raw flows, extracts, CLI output, and staged credentials stayed on tmpfs
and were removed after inspection. No refresh capture was run.

### 2026-12-11 recheck

A fresh clean-HOME capture confirmed the same CLI version, catalog order,
fixed headers, and default inference model. The main Responses POST returned
HTTP 200 and the CLI exited 0. The extract ended before the terminal SSE
event. Grok keeps its 1.0.106 pin.

### 2026-12-17 rebaseline

The clean-HOME general capture used grok-shell 1.0.112 (`87734434fd21`,
stable). Official `GET /v1/models` on `cli-chat-proxy.grok.com` returned
HTTP 200 with four ids, in order: `grok-4.7`, `grok-4.7-build-fast`,
`grok-4.6`, and `grok-4.5`. The no-`--model` request selected `grok-4.7`.
The extract cap cut off part of the effort rows; the existing effort
mappings stay.

The main Responses POST returned HTTP 200 and the CLI exited 0. The extract
ended before the terminal SSE event. Tokenize calls to `api.x.ai` returned
HTTP 200. This is CLI evidence, not an Omni live smoke result.

UA is `grok-shell/1.0.112 (linux; x86_64)` and client-version is `1.0.112`.
The fixed token-auth value, authenticate-response, client identifier,
headless mode, model override, and SSE accept headers are unchanged. The
OIDC user-id header was present. Existing omissions of CLI session, trace,
compaction, and loop-guard headers remain unchanged. The main body keeps
`include`, `input`, `model`, `prompt_cache_key`, `reasoning`, `store`,
`stream`, and `tools`.

Raw flows, extracts, CLI output, and staged credentials stayed on tmpfs
and were removed after inspection. No refresh capture was run.

### 2026-12-21 rebaseline

The clean-HOME general capture used grok-shell 1.0.116 (`d45bc0d81417`,
stable). `GET /v1/models` on `cli-chat-proxy.grok.com` returned HTTP 200 with
the same four ids in the same order: `grok-4.7`, `grok-4.7-build-fast`,
`grok-4.6`, and `grok-4.5`. The no-`--model` request selected `grok-4.7`.

The main Responses POST returned HTTP 200 and the CLI exited 0. The extract
ended before the terminal SSE event. A secondary `grok-4.7` request without
tools had no captured HTTP response; it is not counted as a successful
inference. This is CLI evidence, not an Omni live smoke result.

UA is `grok-shell/1.0.116 (linux; x86_64)` and client-version is `1.0.116`.
The fixed headers, the header omissions, and the main body keys are the same
as in the 2026-12-17 rebaseline. No refresh capture was run.

### 2026-12-26 recheck

A fresh clean-HOME capture confirmed the same CLI version (1.0.116), catalog
order, fixed headers, main body keys, and default inference model. The main
Responses POST returned HTTP 200 and the CLI exited 0. The extract ended
before the terminal SSE event. A secondary `grok-4.7` request without tools
had no captured HTTP response; it is not counted as a successful inference.
Grok keeps its 1.0.116 pin. No refresh capture was run.

### 2026-12-29 rebaseline

The clean-HOME general capture used grok-shell 1.0.122 (`6601fc1d2a9d`,
stable). `GET /v1/models` on `cli-chat-proxy.grok.com` returned HTTP 200 with
the same four ids in the same order: `grok-4.7`, `grok-4.7-build-fast`,
`grok-4.6`, and `grok-4.5`. The no-`--model` request selected `grok-4.7`.
The extract cap cut off part of the effort rows; the existing effort
mappings stay.

The main Responses POST returned HTTP 200 and the CLI exited 0. The extract
ended before the terminal SSE event. Two secondary requests had no captured
HTTP response: a `grok-4.7` turn summary without tools and a `grok-4.6`
request with one tool. They are not counted as successful inferences. This is
CLI evidence, not an Omni live smoke result.

UA is `grok-shell/1.0.122 (linux; x86_64)` and client-version is `1.0.122`.
The fixed headers, the header omissions, and the main body keys are the same
as in the 2026-12-21 rebaseline. No refresh capture was run.

### Custom endpoint override

`OMNI_GROK_BASE_URL` (and legacy `GROK_MODELS_BASE_URL`) switches to an
OpenAI-compatible `/chat/completions` gateway with custom auth only. That is an
operator override, not a second catalog mode.

### Thinking / reasoning_effort

- Responses (default): nested `"reasoning": { "effort": "..." }`
- Custom chat: top-level `"reasoning_effort": "low"|"medium"|"high"`
- On `grok-4.5`, CLI default is `high` and reasoning cannot be disabled.
- **Omit contract (issue #18):** client omits effort (or sends `"none"`) → Omni
  omits the upstream field → provider/model default applies (often `high`). No
  force-floor and no invented disable. Explicit set values map or fail loud
  (issue #20).
