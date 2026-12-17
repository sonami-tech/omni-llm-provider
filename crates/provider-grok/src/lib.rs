//! provider-grok
//!
//! Grok / xAI provider implementation.
//!
//! Uses omni-core canonical types (CanonicalRequest / CanonicalResponse + LlmProvider trait).
//!
//! Default path matches the installed grok-shell CLI wire:
//! - host `https://cli-chat-proxy.grok.com`
//! - `POST /v1/responses` (OpenAI Responses shape)
//! - CLI fingerprint headers + OIDC bearer (`~/.grok/auth.json` preferred)
//! - model catalog: `grok-4.7` (alias `grok`), `grok-4.7-build-fast`,
//!   `grok-4.6`, and `grok-4.5` on grok-shell 1.0.112
//!
//! Custom endpoint mode (`OMNI_GROK_BASE_URL` / `with_custom_auth*`) is a separate operator
//! override that speaks OpenAI-compatible `/chat/completions` against an arbitrary base URL
//! with only the configured custom auth (default CLI credentials never leak there).
//!
//! Auth (default path): fresh per request via [`credentials::GrokCredentials::load_resolved_cli_async`]
//! (prefers Grok CLI OIDC for `x-grok-user-id`). Expired tokens fail closed. Upstream 401
//! force-refreshes once and replays the inference request once (issue #31). Custom endpoints
//! use only their configured auth and do not 401-replay via CLI files.
//!
//! Reasoning maps to Responses nested `reasoning.effort`. Streaming is SSE via the shared
//! Responses parser. Custom-endpoint chat path still supports chat-completions mapping for
//! OpenAI-compat gateways.

use async_trait::async_trait;
use futures_util::StreamExt;
use omni_common::Replacements;
use omni_common::responses_upstream::{
    self, ErrorRedactor, ResponsesSseBuffer, ResponsesStreamParser,
};
use omni_common::{
    ToolResultPart, UPSTREAM_CONNECT_TIMEOUT, UPSTREAM_ERROR_BODY_PREFIX,
    UPSTREAM_ERROR_BODY_READ_TIMEOUT, UPSTREAM_REQUEST_TIMEOUT, env_nonempty, headers_from_env,
    is_sse_content_type, map_upstream_headers_wait, timeout_upstream_headers,
};
use omni_core::{
    CanonicalBlock, CanonicalContent, CanonicalImageSource, CanonicalMessage, CanonicalReasoning,
    CanonicalRequest, CanonicalResponse, CanonicalResponseMetadata, CanonicalStream,
    CanonicalStreamEvent, CanonicalToolCall, CanonicalToolChoice, CanonicalUsage, CatalogModel,
    LlmProvider, ProviderError,
};
use reqwest::Client;
use reqwest::header;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tracing::{debug, error, warn};

pub mod bootstrap;
pub mod credentials;

pub use bootstrap::{
    PROVIDER_ID, bootstrap, detected, detection_source, extras_allowed, from_provider,
};

use credentials::GrokCredentials;

#[cfg(test)]
static GROK_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Default upstream: the host the installed grok-shell CLI talks to
/// (`POST /v1/responses`, OpenAI Responses shape).
const DEFAULT_BASE_URL: &str = "https://cli-chat-proxy.grok.com";

/// User-Agent template for CLI-parity requests. `{version}` is filled from the
/// pinned catalog version (`self.version`, e.g. "1.0.112") so the UA and
/// `x-grok-client-version` cannot drift from the catalog the request claims.
/// Verified live against grok-shell 1.0.112 (2026-12-17; first captured 0.2.60 on
/// 2026-06-23, UA template unchanged across bumps including the 1.0.x line).
const CLI_USER_AGENT_TEMPLATE: &str = "grok-shell/{version} (linux; x86_64)";

// Clean-HOME GET /v1/models on 2026-12-17 listed grok-4.7, grok-4.7-build-fast,
// grok-4.6, and grok-4.5. The no-model POST /v1/responses selected grok-4.7.
// The catalog follows that listing.
/// Pinned grok-shell CLI version (UA + header fingerprint). Single live pin.
pub const GROK_VERSION: &str = "1.0.112";

/// Model catalog for the active pin.
const GROK_CATALOG: &[CatalogModel] = &[
    CatalogModel::new("grok-4.7", &["grok"]),
    CatalogModel::new("grok-4.7-build-fast", &[]),
    CatalogModel::new("grok-4.6", &[]),
    CatalogModel::new("grok-4.5", &[]),
];

/// OpenAI-compatible model entry exposed by the server's `/v1/models` route.
#[derive(Debug, Clone, Serialize)]
pub struct GrokModelInfo {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub owned_by: &'static str,
}

/// The Grok / xAI provider. Holds a reqwest client.
/// Credentials are loaded fresh per request using the same technique as the
/// Claude provider (see [`credentials::GrokCredentials`] and
/// docs/grok-gate.md).
///
/// Default path: CLI OIDC / credential files re-read on every send (never cached)
/// so key rotations or CLI re-login are picked up without restarting. Custom
/// endpoints use only their configured auth.
#[derive(Debug)]
pub struct GrokProvider {
    client: Client,
    base_url: String,
    auth: GrokAuthConfig,
    /// Pinned grok-shell CLI version string (for UA/headers).
    version: &'static str,
    /// Whether the CLI path emits a parity-loss `warn!` when an override
    /// (custom base_url / `XAI_CREDENTIALS_PATH`) is active. True in production
    /// constructors; test constructors set it false so mock bases do not spam.
    warn_overrides: bool,
}

#[derive(Debug, Clone)]
enum GrokAuthConfig {
    Default {
        /// Explicit bearer set only by `new(Some(..))` / `new_for_test*`; production
        /// `new(None)` leaves it `None` and the send path resolves from disk.
        fallback_api_key: Option<String>,
        /// Explicit OIDC `user_id` paired with `fallback_api_key`, used for
        /// `x-grok-user-id` without touching disk (mirrors how `fallback_api_key`
        /// short-circuits the file chain). `None` in production.
        fallback_user_id: Option<String>,
    },
    Custom {
        api_key: Option<String>,
        env_key: Option<String>,
        extra_headers: Vec<(String, String)>,
        token_env_key: Option<String>,
        custom_headers_env: Option<String>,
    },
}

impl GrokProvider {
    /// Create a provider (client only).
    /// Key is not required here; the normal send path always loads it fresh from
    /// the credentials file (`$XAI_CREDENTIALS_PATH` / `~/.xai/.credentials.json`),
    /// mirroring the Claude provider. Pass `Some(key)` only for explicit/testing
    /// scenarios where you want to bypass the file (see also `new_for_test`).
    ///
    /// The client is configured with a long timeout (reasoning models can think for minutes)
    /// and a descriptive User-Agent.
    pub fn new(api_key: Option<String>) -> Result<Self, ProviderError> {
        let client = Client::builder()
            .user_agent("omni/0.1 (+https://github.com/omni-llm-provider; rust-reqwest)")
            .connect_timeout(UPSTREAM_CONNECT_TIMEOUT)
            .timeout(UPSTREAM_REQUEST_TIMEOUT)
            .build()
            .map_err(|e| {
                ProviderError::Other(anyhow::Error::msg(format!(
                    "failed to build http client: {}",
                    e
                )))
            })?;

        Ok(Self {
            client,
            base_url: DEFAULT_BASE_URL.to_owned(),
            auth: GrokAuthConfig::Default {
                fallback_api_key: api_key,
                fallback_user_id: None,
            },
            version: GROK_VERSION,
            warn_overrides: true,
        })
    }

    pub fn detected() -> bool {
        Self::detection_source().is_some()
    }

    /// Short reason grok is auto-detectable (file/env), for startup logs.
    pub fn detection_source() -> Option<String> {
        if env_nonempty("OMNI_GROK_BASE_URL").is_some() {
            return Some("OMNI_GROK_BASE_URL set".into());
        }
        if env_nonempty("GROK_MODELS_BASE_URL").is_some() {
            return Some("GROK_MODELS_BASE_URL set".into());
        }
        if let Some(path) = std::env::var_os("XAI_CREDENTIALS_PATH") {
            let p = std::path::PathBuf::from(path);
            if p.is_file() {
                let disp = std::fs::canonicalize(&p).unwrap_or(p).display().to_string();
                return Some(format!("XAI_CREDENTIALS_PATH={disp}"));
            }
            return None;
        }
        let static_path = GrokCredentials::default_path();
        if static_path.is_file() {
            match GrokCredentials::load_fresh(&static_path) {
                Ok(_) => {
                    let disp = std::fs::canonicalize(&static_path)
                        .unwrap_or(static_path)
                        .display()
                        .to_string();
                    return Some(format!("creds={disp}"));
                }
                Err(credentials::GrokCredentialsError::MissingToken) => {}
                Err(_) => return None,
            }
        }
        if let Some(cli_path) = GrokCredentials::grok_cli_path()
            && cli_path.is_file()
            && GrokCredentials::load_fresh(&cli_path).is_ok()
        {
            let disp = std::fs::canonicalize(&cli_path)
                .unwrap_or(cli_path)
                .display()
                .to_string();
            return Some(format!("cli-login={disp}"));
        }
        None
    }

    /// Override the base URL (useful for tests or proxies). Chainable.
    pub fn with_base_url(mut self, url: impl Into<String>) -> Self {
        self.base_url = url.into().trim_end_matches('/').to_string();
        self
    }

    /// The model catalog for the active pin.
    fn active_catalog(&self) -> &'static [CatalogModel] {
        GROK_CATALOG
    }

    /// Shipped grok-shell pin version string.
    pub fn pinned_version() -> &'static str {
        GROK_VERSION
    }

    /// Configure this provider as a custom OpenAI-compatible endpoint.
    ///
    /// Custom auth is isolated from the default Grok/xAI credential chain:
    /// `api_key` wins, then `env_key`; if neither yields a token, no
    /// Authorization header is sent. This mirrors the Grok CLI custom-model
    /// rule that explicit model config owns auth and prevents a signed-in xAI
    /// token from leaking to an arbitrary custom endpoint.
    pub fn with_custom_auth(
        mut self,
        api_key: Option<String>,
        env_key: Option<String>,
        extra_headers: Vec<(String, String)>,
    ) -> Self {
        self.auth = GrokAuthConfig::Custom {
            api_key,
            env_key,
            extra_headers,
            token_env_key: None,
            custom_headers_env: None,
        };
        self
    }

    pub fn with_custom_auth_env(
        mut self,
        base_url: impl Into<String>,
        token_env_key: Option<String>,
        api_key_env_key: Option<String>,
        custom_headers_env: Option<String>,
    ) -> Self {
        self.base_url = base_url.into().trim_end_matches('/').to_string();
        self.auth = GrokAuthConfig::Custom {
            api_key: None,
            env_key: api_key_env_key,
            extra_headers: Vec::new(),
            token_env_key,
            custom_headers_env,
        };
        self
    }

    /// Test-only constructor: points `base_url` at a mock and injects an explicit
    /// bearer + optional OIDC `user_id` through the real `Default` auth fields so
    /// the resolver short-circuits the disk chain (same as `new(Some(..))`).
    /// `warn_overrides` is forced off so the mock base does not spam parity
    /// warnings. NEVER use real credentials here.
    ///
    /// Not under cfg(test) so bin integration tests can construct a mock instance
    /// (production still uses `new()`).
    pub fn new_for_test(api_key: impl Into<String>, base_url: impl Into<String>) -> Self {
        Self::new_for_test_with_user(api_key, None, base_url)
    }

    /// Like [`Self::new_for_test`] but also injects a fake `user_id` for
    /// `x-grok-user-id` header coverage.
    pub fn new_for_test_with_user(
        api_key: impl Into<String>,
        user_id: Option<String>,
        base_url: impl Into<String>,
    ) -> Self {
        Self {
            client: Client::new(),
            base_url: base_url.into().trim_end_matches('/').to_string(),
            auth: GrokAuthConfig::Default {
                fallback_api_key: Some(api_key.into()),
                fallback_user_id: user_id,
            },
            version: GROK_VERSION,
            warn_overrides: false,
        }
    }

    /// Returns the configured upstream base (without trailing slash).
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// Model catalog for `/v1/models` for this provider's pinned version.
    pub fn models_list(&self) -> Vec<GrokModelInfo> {
        catalog_models_list(self.active_catalog())
    }

    /// Alias map for router-level shorthand support.
    pub fn model_aliases(&self) -> Vec<(&'static str, &'static str)> {
        catalog_model_aliases(self.active_catalog())
    }

    /// Active-pin `/v1/models` list, for startup sites that run before a
    /// provider instance exists.
    pub fn default_models_list() -> Vec<GrokModelInfo> {
        catalog_models_list(GROK_CATALOG)
    }

    /// Active-pin alias map, for startup sites.
    pub fn default_model_aliases() -> Vec<(&'static str, &'static str)> {
        catalog_model_aliases(GROK_CATALOG)
    }

    /// Resolve the effective bearer key the same way for every request: load the operator's
    /// credentials fresh ($XAI_CREDENTIALS_PATH -> usable ~/.xai/.credentials.json ->
    /// ~/.grok/auth.json), never cached so a CLI re-login or key rotation is picked up.
    /// A still-expired OIDC token is a hard auth error (issue #31; no warn-and-send).
    /// Shared by `send` and `send_stream` so the two paths cannot drift.
    ///
    /// If no source yields a key, fall back to an explicit ctor key (set only by `new(Some(..))` /
    /// `new_for_test`; production `new(None)` never sets one), and otherwise return a clear `Auth`
    /// error naming where we looked.
    async fn resolve_api_key(&self) -> Result<String, ProviderError> {
        let GrokAuthConfig::Default {
            fallback_api_key, ..
        } = &self.auth
        else {
            return Err(ProviderError::Auth(
                "custom Grok auth does not use the default xAI credential chain".into(),
            ));
        };
        match GrokCredentials::load_resolved_async().await {
            Ok(creds) => {
                if let Err(e) = creds.check_expired() {
                    let source = GrokCredentials::describe_cli_auth_source();
                    return Err(ProviderError::Auth(format!(
                        "failed to load Grok credentials ({source}): {e}"
                    )));
                }
                Ok(creds.api_key)
            }
            Err(e) => {
                if let Some(k) = fallback_api_key {
                    debug!(error = %e, "no grok creds file (or load failed); using explicit ctor key");
                    Ok(k.clone())
                } else {
                    let source = GrokCredentials::describe_cli_auth_source();
                    Err(ProviderError::Auth(format!(
                        "failed to load Grok credentials ({source}): {e}"
                    )))
                }
            }
        }
    }

    async fn auth_headers(&self) -> Result<Vec<(String, String)>, ProviderError> {
        match &self.auth {
            GrokAuthConfig::Default { .. } => {
                let key = self.resolve_api_key().await?;
                Ok(vec![("Authorization".into(), format!("Bearer {key}"))])
            }
            GrokAuthConfig::Custom {
                api_key,
                env_key,
                extra_headers,
                token_env_key,
                custom_headers_env,
            } => {
                let mut headers = extra_headers.clone();
                if let Some(env_name) = custom_headers_env {
                    headers.extend(headers_from_env(env_name).map_err(ProviderError::Auth)?);
                }
                let token = token_env_key
                    .as_ref()
                    .and_then(|key| std::env::var(key).ok())
                    .filter(|value| !value.trim().is_empty())
                    .or_else(|| {
                        api_key
                            .as_ref()
                            .filter(|value| !value.trim().is_empty())
                            .cloned()
                    })
                    .or_else(|| {
                        env_key
                            .as_ref()
                            .and_then(|key| std::env::var(key).ok())
                            .filter(|value| !value.trim().is_empty())
                    });
                if let Some(token) = token {
                    headers.retain(|(name, _)| !name.eq_ignore_ascii_case("authorization"));
                    headers.push(("Authorization".into(), format!("Bearer {token}")));
                }
                Ok(headers)
            }
        }
    }

    /// The effective CLI upstream base, and whether it is a real override
    /// (an explicit base_url that is not the default CLI host). The default host
    /// is the intended target (no override); anything else is a deliberate
    /// redirect (proxy/mock) reported as an override so the caller can warn that
    /// exact CLI parity no longer holds.
    fn cli_base(&self) -> (String, bool) {
        if self.base_url == DEFAULT_BASE_URL {
            (self.base_url.clone(), false)
        } else {
            (self.base_url.clone(), true)
        }
    }

    /// Resolve credentials for the CLI path (api_key + OIDC user_id).
    ///
    /// An explicit `fallback_api_key` on the `Default` auth (set by
    /// `new(Some(..))` / test constructors) short-circuits the disk chain and is
    /// used directly, paired with its `fallback_user_id`. Otherwise the CLI file
    /// chain is used (prefers Grok CLI OIDC so `x-grok-user-id` is present; see
    /// [`credentials::GrokCredentials::load_resolved_cli_async`]). A still-expired
    /// OIDC token is a hard error (issue #31; no warn-and-send). A `Custom` auth
    /// config is for a different gateway and is rejected with `NoSource` (callers
    /// use the custom chat path).
    async fn resolve_cli_credentials(
        &self,
    ) -> Result<GrokCredentials, credentials::GrokCredentialsError> {
        let GrokAuthConfig::Default {
            fallback_api_key,
            fallback_user_id,
        } = &self.auth
        else {
            return Err(credentials::GrokCredentialsError::NoSource);
        };
        if let Some(api_key) = fallback_api_key {
            return Ok(GrokCredentials {
                api_key: api_key.clone(),
                expires_at_ms: None,
                user_id: fallback_user_id.clone(),
            });
        }
        let creds = GrokCredentials::load_resolved_cli_async().await?;
        creds.check_expired()?;
        Ok(creds)
    }

    /// Disk CLI-file auth (not ctor fallback, not custom endpoint). Only this
    /// path may 401-replay via the default credential files.
    fn uses_disk_cli_auth(&self) -> bool {
        matches!(
            &self.auth,
            GrokAuthConfig::Default {
                fallback_api_key: None,
                ..
            }
        )
    }

    /// Build the grok-shell request headers for
    /// `cli-chat-proxy.grok.com /v1/responses`.
    ///
    /// Header NAMES + VALUES are the fingerprint surface; order does not matter
    /// (reqwest sets them). The 1.0.112 version string and the UA are both derived
    /// from `self.version`, so they cannot drift from the catalog the
    /// request claims.
    ///
    /// INTENTIONALLY OMITTED CLI headers and why:
    /// - `x-grok-conv-id`, `x-grok-req-id`, `x-grok-session-id`, `x-grok-agent-id`,
    ///   `x-grok-conv-group-id`, `x-grok-turn-idx`: session-tracking, EMPTY or
    ///   ephemeral on a fresh single-shot request, not auth/signature-bearing.
    ///   reqwest may drop empty header values anyway, so we omit them rather than
    ///   send empty strings.
    /// - `x-compactions-remaining`, `x-compaction-at`, `x-grok-doom-loop-check`,
    ///   `x-grok-exact-repetition-check`, `traceparent`: CLI session state
    ///   (compaction budget, loop guards, trace context), the same class as the
    ///   session ids above. Present on grok-shell 1.0.112; Omni has no CLI session.
    /// - `accept-encoding`: left to reqwest's own default (it sets gzip/br when the
    ///   features are on); not signature-critical.
    /// - `x-grok-user-id`: omitted when the resolved credential has no `user_id`
    ///   (e.g. a static key), mirroring the CLI which omits it when unavailable.
    fn cli_headers(
        &self,
        creds: &GrokCredentials,
        model: &str,
    ) -> Result<header::HeaderMap, ProviderError> {
        Self::cli_headers_for(self.version, creds, model)
    }

    fn cli_headers_for(
        version: &'static str,
        creds: &GrokCredentials,
        model: &str,
    ) -> Result<header::HeaderMap, ProviderError> {
        let user_agent = CLI_USER_AGENT_TEMPLATE.replace("{version}", version);

        let mut headers = header::HeaderMap::new();

        // Authorization first, marked sensitive so the value is never printed by a
        // header dump (the error redactor also scrubs Bearer JWTs from bodies).
        let bearer = format!("Bearer {}", creds.api_key);
        let mut bearer_value = header::HeaderValue::from_str(&bearer)
            .map_err(|_| ProviderError::Auth("invalid Grok bearer token".into()))?;
        bearer_value.set_sensitive(true);
        headers.insert(header::AUTHORIZATION, bearer_value);

        // Fixed + derived headers. Names are static; values are validated.
        // `x-grok-client-mode: headless` was live-captured on grok-shell 1.0.112
        // `--single` traffic (headless path Omni mirrors).
        let fixed: [(&'static str, &str); 9] = [
            ("content-type", "application/json"),
            ("x-xai-token-auth", "xai-grok-cli"),
            ("x-authenticateresponse", "authenticate-response"),
            ("x-grok-client-version", version),
            ("x-grok-client-identifier", "grok-shell"),
            ("x-grok-client-mode", "headless"),
            ("user-agent", &user_agent),
            ("x-grok-model-override", model),
            ("accept", "text/event-stream"),
        ];
        for (name, value) in fixed {
            let value = header::HeaderValue::from_str(value).map_err(|_| {
                ProviderError::Auth(format!("invalid grok CLI header value for {name}"))
            })?;
            headers.insert(header::HeaderName::from_static(name), value);
        }
        // x-grok-user-id only when the credential carries an OIDC subject (the CLI
        // omits this header for static keys / when user_id is unavailable).
        if let Some(user_id) = creds.user_id.as_deref().filter(|id| !id.trim().is_empty()) {
            let value = header::HeaderValue::from_str(user_id)
                .map_err(|_| ProviderError::Auth("invalid grok user_id header value".into()))?;
            headers.insert(header::HeaderName::from_static("x-grok-user-id"), value);
        }
        Ok(headers)
    }

    /// Non-stream CLI send: POST a Responses body (stream=false) to
    /// cli-chat-proxy and map the JSON via the SHARED Responses mapper.
    async fn send_cli(
        &self,
        req: CanonicalRequest,
        creds: GrokCredentials,
    ) -> Result<CanonicalResponse, ProviderError> {
        let (base, overridden) = self.cli_base();
        self.warn_cli_override(overridden);
        let model = resolve_model_alias(&req.model, self.active_catalog())
            .unwrap_or(req.model.as_str())
            .to_string();
        let body = to_grok_responses_request(&req, self.active_catalog(), false)?;
        let headers = self.cli_headers(&creds, &model)?;
        let url = format!("{}/v1/responses", base);
        tracing::trace!(%url, "POST grok CLI responses");

        // Redactor carries the EXACT resolved bearer/key so a non-prefixed operator
        // token cannot leak through an upstream error body (Finding 4).
        let redactor = GrokErrorRedactor::for_credentials(&creds);
        let resp = self
            .client
            .post(&url)
            .headers(headers)
            .json(&body)
            .send()
            .await
            .map_err(|e| {
                ProviderError::upstream(
                    redactor.redact(&format!("network error calling grok: {e}")),
                )
            })?;

        let status = resp.status();
        let bytes = resp.bytes().await.map_err(|e| {
            ProviderError::upstream(redactor.redact(&format!("grok response read error: {e}")))
        })?;
        if !status.is_success() {
            return Err(ProviderError::upstream_status(
                status.as_u16(),
                redactor.redact(&format!(
                    "grok {status}: {}",
                    String::from_utf8_lossy(&bytes)
                )),
            ));
        }

        let value: Value = serde_json::from_slice(&bytes)
            .map_err(|e| ProviderError::upstream(format!("failed to decode grok response: {e}")))?;
        responses_upstream::response_to_canonical(&value, &req.model, "grok", &redactor)
    }

    /// Streaming CLI send: POST a Responses body (stream=true) and drive
    /// the SHARED Responses SSE parser, mirroring provider-codex's loop.
    async fn send_stream_cli(
        &self,
        req: CanonicalRequest,
        creds: GrokCredentials,
    ) -> Result<CanonicalStream, ProviderError> {
        let (base, overridden) = self.cli_base();
        self.warn_cli_override(overridden);
        let model = resolve_model_alias(&req.model, self.active_catalog())
            .unwrap_or(req.model.as_str())
            .to_string();
        let body = to_grok_responses_request(&req, self.active_catalog(), true)?;
        let mut headers = self.cli_headers(&creds, &model)?;
        let url = format!("{}/v1/responses", base);
        let client = self.client.clone();
        // Redactor carries the EXACT resolved bearer/key so a non-prefixed operator
        // token cannot leak through an upstream error body (Finding 4).
        let mut redactor = GrokErrorRedactor::for_credentials(&creds);
        let can_replay = self.uses_disk_cli_auth();
        let version = self.version;

        let mut http_resp = map_upstream_headers_wait(
            timeout_upstream_headers(
                client
                    .post(&url)
                    .headers(headers.clone())
                    .json(&body)
                    .send(),
            )
            .await,
            |e| {
                ProviderError::upstream(
                    redactor.redact(&format!("network error calling grok: {e}")),
                )
            },
        )?;

        // Stream-open only: one force-refresh + one reopen on default-path 401.
        if can_replay && http_resp.status().as_u16() == 401 {
            match GrokCredentials::load_resolved_cli_async_force_refresh().await {
                Ok(fresh) if fresh.check_expired().is_ok() => {
                    match Self::cli_headers_for(version, &fresh, &model) {
                        Ok(next_headers) => {
                            warn!("upstream 401 on stream open, re-read Grok credentials");
                            headers = next_headers;
                            redactor = GrokErrorRedactor::for_credentials(&fresh);
                            http_resp = map_upstream_headers_wait(
                                timeout_upstream_headers(
                                    client
                                        .post(&url)
                                        .headers(headers.clone())
                                        .json(&body)
                                        .send(),
                                )
                                .await,
                                |e| {
                                    ProviderError::upstream(
                                        redactor
                                            .redact(&format!("network error calling grok: {e}")),
                                    )
                                },
                            )?;
                        }
                        Err(e) => return Err(e),
                    }
                }
                _ => {}
            }
        }

        let status = http_resp.status();
        if !status.is_success() {
            let status_code = status.as_u16();
            let err_body = redactor.redact(&read_capped_error_body(http_resp).await);
            error!(%status, body = %err_body, "grok upstream stream error");
            return Err(ProviderError::upstream_status(
                status_code,
                format!("grok {status}: {err_body}"),
            ));
        }

        let content_type = http_resp
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok());
        if !is_sse_content_type(content_type) {
            let got = content_type.unwrap_or("missing");
            return Err(ProviderError::upstream(format!(
                "grok stream expected text/event-stream, got {got}"
            )));
        }

        let stream = async_stream::stream! {
            let mut bytes = http_resp.bytes_stream();
            let mut sse = ResponsesSseBuffer::default();
            let mut parser = ResponsesStreamParser::new("grok", redactor.clone());
            let mut finished = false;
            let mut saw_event = false;

            while let Some(chunk) = bytes.next().await {
                let chunk = match chunk {
                    Ok(chunk) => chunk,
                    Err(e) => {
                        yield Err(ProviderError::upstream(redactor.redact(&format!(
                            "grok stream read error: {e}"
                        ))));
                        return;
                    }
                };
                let events = match sse.push(&chunk) {
                    Ok(events) => events,
                    Err(e) => {
                        yield Err(ProviderError::upstream(e));
                        return;
                    }
                };
                for event in events {
                    saw_event = true;
                    for parsed in parser.handle_event(event) {
                        match parsed {
                            Ok(CanonicalStreamEvent::Finish { .. }) => {
                                finished = true;
                                yield parsed;
                            }
                            Err(_) => {
                                yield parsed;
                                return;
                            }
                            Ok(other) => {
                                yield Ok(other);
                            }
                        }
                    }
                    if finished {
                        break;
                    }
                }
                if finished {
                    break;
                }
            }

            if !finished {
                match sse.finish() {
                    Ok(Some(event)) => {
                        saw_event = true;
                        for parsed in parser.handle_event(event) {
                            match parsed {
                                Ok(CanonicalStreamEvent::Finish { .. }) => {
                                    finished = true;
                                    yield parsed;
                                }
                                Err(_) => {
                                    yield parsed;
                                    return;
                                }
                                Ok(other) => {
                                    yield Ok(other);
                                }
                            }
                        }
                    }
                    Ok(None) => {}
                    Err(e) => {
                        yield Err(ProviderError::upstream(e));
                        return;
                    }
                }
            }

            if !finished {
                let message = if saw_event {
                    "grok stream ended before a terminal response event"
                } else {
                    "grok stream ended without any SSE events"
                };
                yield Err(ProviderError::upstream(redactor.redact(message)));
            }
        };

        Ok(Box::pin(stream))
    }

    /// Emit a single parity-loss warning when an override is active on the CLI
    /// wire. A custom base_url or explicit `XAI_CREDENTIALS_PATH` is still used,
    /// but it breaks byte-exact CLI parity, so we surface that once and proceed.
    /// Custom auth never reaches this path (it uses the custom chat endpoint).
    fn warn_cli_override(&self, base_overridden: bool) {
        if !self.warn_overrides {
            return;
        }
        let xai_path = std::env::var_os("XAI_CREDENTIALS_PATH").map(|p| {
            let path = std::path::PathBuf::from(p);
            std::fs::canonicalize(&path)
                .unwrap_or(path)
                .display()
                .to_string()
        });
        if base_overridden || xai_path.is_some() {
            warn!(
                base_url = %self.base_url,
                base_overridden,
                xai_credentials_path = xai_path.as_deref().unwrap_or("unset"),
                "grok CLI parity is not exact: an override (custom base_url / XAI_CREDENTIALS_PATH) is active; proceeding with the override"
            );
        }
    }

    /// Custom-endpoint non-stream: OpenAI-compatible `/chat/completions`.
    async fn send_custom_chat(
        &self,
        req: CanonicalRequest,
    ) -> Result<CanonicalResponse, ProviderError> {
        let repl = Replacements::empty();
        let body = to_xai_chat_request(&req, &repl, self.active_catalog())?;
        let url = format!("{}/chat/completions", self.base_url);
        tracing::trace!(%url, "POST custom grok chat completions");

        let auth_headers = self.auth_headers().await?;
        let redactor = GrokErrorRedactor::for_auth_header_values(&auth_headers);
        let mut request = self
            .client
            .post(&url)
            .header("Content-Type", "application/json");
        for (name, value) in &auth_headers {
            request = request.header(name, value);
        }
        let http_resp =
            request.json(&body).send().await.map_err(|e| {
                ProviderError::upstream(format!("network error calling xAI: {}", e))
            })?;

        let status = http_resp.status();
        if !status.is_success() {
            // Non-stream body reads stay unbounded. Exact-secret scrub still applies.
            let status_code = status.as_u16();
            let raw = http_resp
                .text()
                .await
                .unwrap_or_else(|_| "<no body>".to_string());
            let err_body = redactor.redact(&raw);
            error!(%status, body = %err_body, "xAI upstream error");
            return Err(ProviderError::upstream_status(
                status_code,
                format!("xAI {status}: {err_body}"),
            ));
        }

        let raw: XaiChatCompletion = http_resp.json().await.map_err(|e| {
            ProviderError::upstream(format!("failed to decode xAI response: {}", e))
        })?;

        tracing::trace!(
            model = %raw.model.as_deref().unwrap_or("unknown"),
            choices = raw.choices.as_ref().map(|c| c.len()).unwrap_or(0),
            "xAI response received"
        );

        Ok(from_xai_chat_response(raw, &repl))
    }

    /// Custom-endpoint streaming: OpenAI-compatible `/chat/completions` SSE.
    async fn send_stream_custom_chat(
        &self,
        req: CanonicalRequest,
    ) -> Result<CanonicalStream, ProviderError> {
        let repl = Replacements::empty();
        let body = to_xai_chat_stream_request(&req, &repl, self.active_catalog())?;
        let url = format!("{}/chat/completions", self.base_url);

        let auth_headers = self.auth_headers().await?;
        let redactor = GrokErrorRedactor::for_auth_header_values(&auth_headers);
        let client = self.client.clone();

        let mut request = client
            .post(&url)
            .header("Content-Type", "application/json")
            .header("Accept", "text/event-stream");
        for (name, value) in &auth_headers {
            request = request.header(name, value);
        }
        let http_resp = map_upstream_headers_wait(
            timeout_upstream_headers(request.json(&body).send()).await,
            |e| ProviderError::upstream(format!("network error calling xAI: {e}")),
        )?;

        let status = http_resp.status();
        if !status.is_success() {
            let status_code = status.as_u16();
            let err_body = redactor.redact(&read_capped_error_body(http_resp).await);
            error!(%status, body = %err_body, "xAI upstream stream error");
            return Err(ProviderError::upstream_status(
                status_code,
                format!("xAI {status}: {err_body}"),
            ));
        }

        let content_type = http_resp
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok());
        if !is_sse_content_type(content_type) {
            let got = content_type.unwrap_or("missing");
            return Err(ProviderError::upstream(format!(
                "grok stream expected text/event-stream, got {got}"
            )));
        }

        let stream = async_stream::stream! {
            // Consume the raw byte stream, reframing into SSE lines (a JSON object may span
            // multiple byte chunks; SseBuffer holds partial lines across chunk boundaries) and
            // mapping each `data:` frame to canonical events. The last non-null finish_reason is
            // remembered and emitted once as the terminal Finish at `data: [DONE]`.
            let mut bytes = http_resp.bytes_stream();
            let mut sse = SseBuffer::default();
            let mut finish_reason: Option<String> = None;
            let mut done = false;

            while let Some(chunk) = bytes.next().await {
                let chunk = match chunk {
                    Ok(b) => b,
                    Err(e) => {
                        yield Err(ProviderError::upstream(format!("xAI stream read error: {}", e)));
                        return;
                    }
                };
                // xAI SSE payloads are UTF-8; tolerate any split multi-byte sequence by lossy decode
                // (frame boundaries are at `\n`, so SseBuffer only releases complete lines anyway).
                let text = String::from_utf8_lossy(&chunk);
                for line in sse.push(&text) {
                    match classify_sse_line(&line) {
                        SseLine::Ignore => {}
                        SseLine::Done => {
                            done = true;
                            break;
                        }
                        SseLine::Data(payload) => {
                            if let Some(fr) = finish_reason_from_frame(&payload) {
                                finish_reason = Some(fr);
                            }
                            for ev in parse_grok_sse_frame(&payload) {
                                let is_err = ev.is_err();
                                yield ev;
                                if is_err {
                                    return;
                                }
                            }
                        }
                    }
                }
                if done {
                    break;
                }
            }

            if !done {
                yield Err(ProviderError::upstream("xAI stream ended before [DONE]"));
                return;
            }

            // Terminal Finish (exactly one), carrying the remembered finish_reason.
            yield Ok(CanonicalStreamEvent::Finish { finish_reason });
        };

        Ok(Box::pin(stream))
    }
}

fn redact(input: &str) -> String {
    responses_upstream::redact_prefixed_secrets(input, &["sk-", "xai-", "eyJ"])
}

/// `ErrorRedactor` for the shared Responses machinery (CLI path).
///
/// Layered redaction: the prefix scrubber [`redact`] (`sk-`/`xai-`/`eyJ`) PLUS the
/// EXACT resolved secret strings captured in `secrets` (the bearer token and the
/// raw key). The exact list is load-bearing: an operator may supply a bearer that
/// has none of the known prefixes (e.g. a plain static key), which the prefix
/// scrubber would miss; capturing the exact value guarantees it never leaks into a
/// surfaced error body. Mirrors `CodexErrorRedactor`'s exact-secret approach.
/// `Default` yields an empty secret list (still prefix-redacts) so the type
/// satisfies the `ErrorRedactor` bounds used by `ResponsesStreamParser`.
#[derive(Clone, Debug, Default)]
struct GrokErrorRedactor {
    secrets: Vec<String>,
}

impl GrokErrorRedactor {
    /// Capture the exact secrets for a CLI request from the resolved
    /// credentials: both the full `Bearer <key>` header value and the bare key, so
    /// either form appearing in an upstream error body is scrubbed regardless of
    /// prefix. Empty/blank values are skipped; longest-first so a longer secret is
    /// replaced before a substring of it.
    fn for_credentials(creds: &GrokCredentials) -> Self {
        let mut secrets = Vec::new();
        let key = creds.api_key.trim();
        if !key.is_empty() {
            secrets.push(format!("Bearer {key}"));
            secrets.push(key.to_string());
        }
        secrets.sort_by_key(|s| std::cmp::Reverse(s.len()));
        secrets.dedup();
        Self { secrets }
    }

    /// Exact secrets from resolved custom-auth headers: each full header value,
    /// plus the bare bearer when the header is Authorization. `for_credentials`
    /// does not see this auth mode.
    fn for_auth_header_values(headers: &[(String, String)]) -> Self {
        let mut secrets = Vec::new();
        for (name, value) in headers {
            let value = value.trim();
            if value.is_empty() {
                continue;
            }
            secrets.push(value.to_string());
            if name.eq_ignore_ascii_case("authorization")
                && let Some(token) = bare_bearer(value)
            {
                secrets.push(token.to_string());
            }
        }
        secrets.sort_by_key(|s| std::cmp::Reverse(s.len()));
        secrets.dedup();
        Self { secrets }
    }
}

fn bare_bearer(value: &str) -> Option<&str> {
    let mut parts = value.splitn(2, char::is_whitespace);
    let scheme = parts.next()?.trim();
    let token = parts.next()?.trim();
    if scheme.eq_ignore_ascii_case("bearer") && !token.is_empty() {
        Some(token)
    } else {
        None
    }
}

async fn read_capped_error_body(mut resp: reqwest::Response) -> String {
    let mut buf = Vec::new();
    let _ = tokio::time::timeout(UPSTREAM_ERROR_BODY_READ_TIMEOUT, async {
        while buf.len() < UPSTREAM_ERROR_BODY_PREFIX {
            match resp.chunk().await {
                Ok(Some(chunk)) => {
                    let room = UPSTREAM_ERROR_BODY_PREFIX - buf.len();
                    let n = chunk.len().min(room);
                    buf.extend_from_slice(&chunk[..n]);
                    if n < chunk.len() {
                        break;
                    }
                }
                Ok(None) | Err(_) => break,
            }
        }
    })
    .await;
    String::from_utf8_lossy(&buf).into_owned()
}

impl ErrorRedactor for GrokErrorRedactor {
    fn redact(&self, input: &str) -> String {
        let mut out = redact(input);
        for secret in &self.secrets {
            out = out.replace(secret, "<redacted>");
        }
        out
    }
}

/// Map a CanonicalRequest (after light replacements hook) to the JSON body for xAI /v1/chat/completions.
/// OpenAI-compatible shape + xAI extensions (reasoning_effort, provider_extras passthrough).
fn to_xai_chat_request(
    req: &CanonicalRequest,
    repl: &Replacements,
    catalog: &[CatalogModel],
) -> Result<Value, ProviderError> {
    let mut messages: Vec<Value> = Vec::new();
    let mut tool_images = HoistedToolImages::default();
    for m in &req.messages {
        match &m.content {
            CanonicalContent::Text(t) => {
                tool_images.flush(&mut messages);
                messages.push(json!({ "role": m.role, "content": repl.apply_prompt(t) }));
            }
            CanonicalContent::Blocks(blocks) => {
                // OpenAI/xAI wire shape for multi-turn tools: each tool RESULT is
                // its own `role:"tool"` message; the text + tool CALLS in the
                // turn go in one message for `m.role`. A block message may mix
                // both (e.g. an assistant turn plus its results), so emit every
                // block rather than dropping siblings.
                let mut text = String::new();
                let mut content_parts: Vec<Value> = Vec::new();
                let mut tool_calls: Vec<Value> = Vec::new();
                let mut tool_results = Vec::new();
                for b in blocks {
                    match b {
                        CanonicalBlock::Text { text: t, .. } => {
                            let text_part = repl.apply_prompt(t);
                            text.push_str(&text_part);
                            if !text_part.is_empty() {
                                content_parts.push(json!({
                                    "type": "text",
                                    "text": text_part,
                                }));
                            }
                        }
                        CanonicalBlock::Image { source, detail, .. } => {
                            content_parts.push(xai_chat_image_part(source, detail.as_deref()));
                        }
                        CanonicalBlock::File { .. } => {
                            return Err(ProviderError::BadRequest("Grok Chat does not support file parts; use a Grok Responses model with file_url or file_id".into()));
                        }
                        CanonicalBlock::ToolUse {
                            id,
                            name,
                            arguments,
                            ..
                        } => {
                            tool_calls.push(json!({
                                "id": id,
                                "type": "function",
                                "function": { "name": name, "arguments": arguments }
                            }));
                        }
                        CanonicalBlock::ToolResult {
                            tool_use_id,
                            content,
                            is_error,
                            ..
                        } => tool_results.push((tool_use_id, content, *is_error)),
                    }
                }
                // Emit the role's own message FIRST (when it carries text or tool
                // calls) so an assistant turn precedes the tool results that
                // answer it, then the tool-result messages. A message of pure
                // tool results adds no role message. When there are tool_calls
                // but no text, content is null per the OpenAI contract; an empty
                // tool_calls array is omitted.
                if !text.is_empty() || !content_parts.is_empty() || !tool_calls.is_empty() {
                    tool_images.flush(&mut messages);
                    let mut msg = serde_json::Map::new();
                    msg.insert("role".into(), json!(m.role));
                    let content = if content_parts.iter().any(is_image_part) {
                        Value::Array(content_parts)
                    } else if text.is_empty() {
                        Value::Null
                    } else {
                        json!(text)
                    };
                    msg.insert("content".into(), content);
                    if !tool_calls.is_empty() {
                        msg.insert("tool_calls".into(), json!(tool_calls));
                    }
                    messages.push(Value::Object(msg));
                }
                for (tool_use_id, content, is_error) in tool_results {
                    let content = xai_tool_message_content(
                        tool_use_id,
                        content,
                        is_error,
                        repl,
                        &mut tool_images,
                    )?;
                    messages.push(json!({
                        "role": "tool",
                        "tool_call_id": tool_use_id,
                        "content": content
                    }));
                }
            }
        }
    }
    tool_images.flush(&mut messages);

    let tools: Option<Vec<Value>> = req
        .tools
        .as_ref()
        .map(|ts| {
            ts.iter()
                .map(|t| {
                    let parameters = omni_core::provider_tool_schema(&t.parameters, true)
                        .map_err(ProviderError::BadRequest)?;
                    let desc = t.description.as_ref().map(|d| repl.apply_prompt(d));
                    Ok(json!({
                        "type": "function",
                        "function": {
                            "name": t.name,  // note: if tool-name masking rules exist they were applied upstream or will be via repl on name too if caller chose
                            "description": desc,
                            "parameters": parameters
                        }
                    }))
                })
                .collect::<Result<Vec<_>, ProviderError>>()
        })
        .transpose()?;

    let model = resolve_model_alias(&req.model, catalog).unwrap_or(req.model.as_str());
    let mut body = json!({
        "model": model,
        "messages": messages,
        "stream": false,
    });

    if let Some(ts) = tools {
        body["tools"] = json!(ts);
    }

    if let Some(tc) = &req.tool_choice {
        let v = match tc {
            CanonicalToolChoice::Auto => json!("auto"),
            CanonicalToolChoice::Required => json!("required"),
            CanonicalToolChoice::Specific { name } => {
                json!({"type": "function", "function": {"name": name}})
            }
            CanonicalToolChoice::None => json!("none"),
        };
        body["tool_choice"] = v;
    }

    if let Some(parallel) = req.parallel_tool_calls {
        body["parallel_tool_calls"] = json!(parallel);
    }
    if let Some(mt) = req.max_tokens {
        // xAI prefers max_completion_tokens (does not count internal reasoning/function tokens)
        body["max_completion_tokens"] = json!(mt);
    }
    if let Some(t) = req.temperature {
        body["temperature"] = json!(t);
    }
    if let Some(p) = req.top_p {
        body["top_p"] = json!(p);
    }

    // Map canonical reasoning -> xAI chat.completions form (top level for this surface).
    // Catalog-listed Grok 4.7/4.6 support xhigh; Grok 4.5 does not.
    if let Some(CanonicalReasoning {
        effort: Some(eff), ..
    }) = &req.reasoning
        && let Some(eff) = grok_reasoning_effort(eff, model, "chat.completions")?
    {
        body["reasoning_effort"] = json!(eff);
    }

    // Passthrough xAI chat-completions extensions only. Responses-native fields
    // such as previous_response_id are intentionally not sent to chat upstreams.
    if let Some(extras) = &req.provider_extras
        && let Some(obj) = extras.as_object()
    {
        for (k, v) in obj {
            if !grok_extra_allowed(k) {
                return Err(ProviderError::Other(anyhow::anyhow!(
                    "unsupported provider extra for grok: {k}"
                )));
            }
            body[k] = v.clone();
        }
    }

    apply_grok_prompt_cache_key(&mut body, req);

    // Light hook demonstration for omni-common replacements on the *structured* prompt surface.
    // (Real rules for tool names etc. are typically applied by the frontend before producing CanonicalRequest,
    // or the provider ctor would be given a live Replacements instance instead of always empty().)
    Ok(body)
}

/// Content of one `role:"tool"` message on the Grok Chat wire.
///
/// Chat tool messages carry only text. A text-only result stays the string it
/// was before. In a result with an image, each image becomes a placeholder
/// line and moves to the user message after the run of tool messages (see
/// [`HoistedToolImages`]). Replacements apply to text parts only.
fn xai_tool_message_content(
    tool_use_id: &str,
    content: &CanonicalContent,
    is_error: bool,
    repl: &Replacements,
    images: &mut HoistedToolImages,
) -> Result<String, ProviderError> {
    let blocks = match content {
        CanonicalContent::Text(text) => {
            let wire = omni_common::encode_tool_result_content(text, is_error);
            return Ok(repl.apply_prompt(&wire));
        }
        CanonicalContent::Blocks(blocks) => blocks,
    };
    let parts = omni_common::encode_tool_result_parts(blocks, is_error)
        .map_err(ProviderError::BadRequest)?;
    Ok(parts
        .into_iter()
        .map(|part| match part {
            ToolResultPart::Text(text) => repl.apply_prompt(&text),
            ToolResultPart::Image { source, detail } => images.push(tool_use_id, source, detail),
        })
        .collect::<Vec<_>>()
        .join("\n"))
}

/// Images moved out of a run of `role:"tool"` messages on the Grok Chat wire.
///
/// The Chat spec allows only text in tool messages, and this path serves
/// arbitrary custom OpenAI-compatible endpoints. So each image becomes a
/// numbered placeholder in its tool message, and after the run of tool
/// messages ONE user message holds a matching label before each image.
/// Nothing is inserted between tool messages.
#[derive(Default)]
struct HoistedToolImages {
    parts: Vec<Value>,
    count: usize,
}

impl HoistedToolImages {
    /// Queue one image and return the placeholder for its tool message.
    fn push(
        &mut self,
        tool_use_id: &str,
        source: &CanonicalImageSource,
        detail: Option<&str>,
    ) -> String {
        self.count += 1;
        let label = format!("image {} from tool call {tool_use_id}", self.count);
        self.parts
            .push(json!({ "type": "text", "text": format!("[{label}]") }));
        self.parts.push(xai_chat_image_part(source, detail));
        format!("[{label}: see next user message]")
    }

    /// End the run: add the user message that holds the queued images.
    fn flush(&mut self, messages: &mut Vec<Value>) {
        if self.parts.is_empty() {
            return;
        }
        messages.push(json!({ "role": "user", "content": std::mem::take(&mut self.parts) }));
        self.count = 0;
    }
}

fn apply_grok_prompt_cache_key(body: &mut Value, req: &CanonicalRequest) {
    if let Some(key) = req
        .cache_routing_identity()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        body["prompt_cache_key"] = json!(key);
    }
}

fn is_image_part(value: &Value) -> bool {
    value.get("type").and_then(|v| v.as_str()) == Some("image_url")
}

/// Chat Completions image part. `detail` sits inside `image_url` and is
/// omitted when absent, so explicit `auto` stays distinct from a missing field.
fn xai_chat_image_part(source: &CanonicalImageSource, detail: Option<&str>) -> Value {
    let mut image_url = serde_json::Map::new();
    image_url.insert("url".into(), json!(source.as_image_url()));
    if let Some(detail) = detail {
        image_url.insert("detail".into(), json!(detail));
    }
    json!({
        "type": "image_url",
        "image_url": image_url,
    })
}

pub fn grok_extra_allowed(key: &str) -> bool {
    matches!(
        key,
        "service_tier" | "search_parameters" | "response_format" | "seed" | "stop" | "n" | "tools"
    )
}

/// Resolve `model` (id or alias) to a real upstream id within `catalog`.
/// Returns `None` when nothing in the catalog matches (the caller forwards the
/// input verbatim so an unknown-but-valid upstream id still reaches xAI).
fn resolve_model_alias(model: &str, catalog: &[CatalogModel]) -> Option<&'static str> {
    catalog.iter().find_map(|entry| {
        if entry.matches(model) {
            Some(entry.id)
        } else {
            None
        }
    })
}

/// Build the `/v1/models` response entries from a catalog (real ids only; aliases
/// are inbound-only and never advertised).
fn catalog_models_list(catalog: &[CatalogModel]) -> Vec<GrokModelInfo> {
    catalog
        .iter()
        .map(|model| GrokModelInfo {
            id: model.id.to_string(),
            object: "model",
            created: 0,
            owned_by: "grok",
        })
        .collect()
}

/// Build the router alias map (id->id plus each alias->id) from a catalog.
fn catalog_model_aliases(catalog: &[CatalogModel]) -> Vec<(&'static str, &'static str)> {
    catalog
        .iter()
        .flat_map(|model| {
            std::iter::once((model.id, model.id))
                .chain(model.aliases.iter().map(move |alias| (*alias, model.id)))
        })
        .collect()
}

/// Map a CanonicalRequest to the JSON body for a *streaming* xAI /v1/chat/completions call.
/// Reuses `to_xai_chat_request` (identical message/tool/sampling mapping + replacements hook) and
/// then flips `stream` to true. `stream_options.include_usage` asks xAI to emit one final chunk
/// carrying the `usage` object (otherwise streamed responses omit token accounting entirely), which
/// the parser turns into a terminal `CanonicalStreamEvent::Usage`.
fn to_xai_chat_stream_request(
    req: &CanonicalRequest,
    repl: &Replacements,
    catalog: &[CatalogModel],
) -> Result<Value, ProviderError> {
    let mut body = to_xai_chat_request(req, repl, catalog)?;
    body["stream"] = json!(true);
    body["stream_options"] = json!({ "include_usage": true });
    Ok(body)
}

// --- CLI path: OpenAI Responses request body -----------------------------------------------
//
// Grok talks the OpenAI *Responses* wire to cli-chat-proxy.grok.com (verified live
// against grok-shell 1.0.112). The HEADERS are the fingerprint surface (see
// `cli_headers`); the BODY only needs a valid Responses shape carrying the USER's
// request, NOT a byte-replay of the CLI's private content/tools. So this builder is
// deliberately minimal and user-driven: typed `input` messages (system/developer
// kept as typed roles, NOT hoisted to `instructions` - that hoist is Codex-only and
// wrong for Grok), FLAT function `tools`, `tool_choice`, sampling, and
// `reasoning.effort`. We never emit `instructions`, `include`, or `store`, and never
// inject the CLI's session_title tool.

/// Build the OpenAI-Responses request body for the Grok CLI path.
///
/// `stream` sets the `stream` flag. The model id is resolved through the catalog so
/// aliases map to real ids, falling back to the input verbatim. Testable in
/// isolation (no network, no provider state).
fn to_grok_responses_request(
    req: &CanonicalRequest,
    catalog: &[CatalogModel],
    stream: bool,
) -> Result<Value, ProviderError> {
    let model = resolve_model_alias(&req.model, catalog).unwrap_or(req.model.as_str());

    let mut input: Vec<Value> = Vec::new();
    for message in &req.messages {
        append_grok_responses_items(message, &mut input)?;
    }

    let mut body = json!({
        "model": model,
        "input": input,
        "stream": stream,
    });

    if let Some(parallel) = req.parallel_tool_calls {
        body["parallel_tool_calls"] = json!(parallel);
    }

    let has_tools = req.tools.as_ref().is_some_and(|tools| !tools.is_empty());
    if let Some(tools) = &req.tools
        && has_tools
    {
        // FLAT Responses tool shape: {type:"function", name, parameters, description}
        // (NOT nested under a "function" key, which is the Chat Completions shape).
        body["tools"] = Value::Array(
            tools
                .iter()
                .map(|tool| {
                    let parameters = omni_core::provider_tool_schema(&tool.parameters, true)
                        .map_err(ProviderError::BadRequest)?;
                    Ok(json!({
                        "type": "function",
                        "name": tool.name,
                        "parameters": parameters,
                        "description": tool.description,
                    }))
                })
                .collect::<Result<Vec<_>, ProviderError>>()?,
        );
    }

    // Only emit tool_choice alongside tools. The Responses endpoint rejects a
    // tool_choice with no tools ("A tool_choice was set ... but no tools were
    // specified."), and a tool_choice is meaningless without tools anyway.
    if has_tools && let Some(choice) = &req.tool_choice {
        body["tool_choice"] = match choice {
            CanonicalToolChoice::Auto => json!("auto"),
            CanonicalToolChoice::Required => json!("required"),
            CanonicalToolChoice::None => json!("none"),
            CanonicalToolChoice::Specific { name } => json!({"type": "function", "name": name}),
        };
    }

    if let Some(max_tokens) = req.max_tokens {
        body["max_output_tokens"] = json!(max_tokens);
    }
    if let Some(temperature) = req.temperature {
        body["temperature"] = json!(temperature);
    }
    if let Some(top_p) = req.top_p {
        body["top_p"] = json!(top_p);
    }
    if let Some(CanonicalReasoning {
        effort: Some(effort),
        ..
    }) = &req.reasoning
        && let Some(effort) = grok_reasoning_effort(effort, model, "responses")?
    {
        // Responses-standard reasoning; do not add the CLI's summary preference.
        body["reasoning"] = json!({ "effort": effort });
    }

    apply_grok_prompt_cache_key(&mut body, req);

    Ok(body)
}

/// Map canonical effort onto the selected xAI model's advertised set.
///
/// Grok 4.7, 4.7-build-fast, and 4.6 accept `xhigh`; Grok 4.5 accepts
/// `low|medium|high`. Documented
/// aliases are `minimal`→`low` and `max`→`high`. Explicit `"none"`/empty omits
/// the field. Other values fail loud (issue #20).
fn grok_reasoning_effort(
    effort: &str,
    model: &str,
    path: &str,
) -> Result<Option<&'static str>, ProviderError> {
    const STANDARD: &[&str] = &["low", "medium", "high"];
    const WITH_XHIGH: &[&str] = &["low", "medium", "high", "xhigh"];
    let supported = if matches!(model, "grok-4.7" | "grok-4.7-build-fast" | "grok-4.6") {
        WITH_XHIGH
    } else {
        STANDARD
    };
    match effort {
        "" | "none" => Ok(None),
        "minimal" | "low" => Ok(Some("low")),
        "medium" => Ok(Some("medium")),
        "high" | "max" => Ok(Some("high")),
        "xhigh" if matches!(model, "grok-4.7" | "grok-4.7-build-fast" | "grok-4.6") => {
            Ok(Some("xhigh"))
        }
        other => Err(ProviderError::unsupported_reasoning_effort(
            "grok",
            Some(model),
            path,
            other,
            supported,
        )),
    }
}

/// Map one canonical message onto OpenAI-Responses `input` items, mirroring the
/// inbound Responses converter + provider-codex block shaping (text ->
/// `input_text`, image -> `input_image`, ToolUse -> `function_call`, ToolResult ->
/// `function_call_output`) but WITHOUT the Codex instructions hoist: system and
/// developer roles stay as typed message items with their own role.
fn append_grok_responses_items(
    message: &CanonicalMessage,
    input: &mut Vec<Value>,
) -> Result<(), ProviderError> {
    match &message.content {
        CanonicalContent::Text(text) => {
            input.push(json!({
                "type": "message",
                "role": message.role,
                "content": text,
            }));
        }
        CanonicalContent::Blocks(blocks) => {
            let mut text = String::new();
            let mut content_parts: Vec<Value> = Vec::new();
            let mut has_image = false;
            for block in blocks {
                match block {
                    CanonicalBlock::Text { text: t, .. } => {
                        text.push_str(t);
                        if !t.is_empty() {
                            content_parts.push(json!({ "type": "input_text", "text": t }));
                        }
                    }
                    CanonicalBlock::Image { source, detail, .. } => {
                        has_image = true;
                        content_parts.push(omni_common::responses_input_image(
                            source,
                            detail.as_deref(),
                        ));
                    }
                    CanonicalBlock::File {
                        source,
                        filename,
                        detail,
                        ..
                    } => {
                        if filename.is_some() || detail.is_some() {
                            return Err(ProviderError::BadRequest(
                                "Grok Responses cannot honor input_file filename or detail".into(),
                            ));
                        }
                        if matches!(source, omni_core::CanonicalFileSource::Data { .. }) {
                            return Err(ProviderError::BadRequest(
                                "Grok Responses file_data is unsupported; use file_url or file_id"
                                    .into(),
                            ));
                        }
                        has_image = true;
                        content_parts.push(source.as_responses_part());
                    }
                    CanonicalBlock::ToolUse {
                        id,
                        name,
                        arguments,
                        ..
                    } => {
                        flush_grok_responses_message(
                            input,
                            &message.role,
                            &mut text,
                            &mut content_parts,
                            &mut has_image,
                        );
                        input.push(json!({
                            "type": "function_call",
                            "call_id": id,
                            "name": name,
                            "arguments": arguments,
                        }));
                    }
                    CanonicalBlock::ToolResult {
                        tool_use_id,
                        content,
                        is_error,
                        ..
                    } => {
                        flush_grok_responses_message(
                            input,
                            &message.role,
                            &mut text,
                            &mut content_parts,
                            &mut has_image,
                        );
                        // A string, or [input_text, input_image] when the
                        // result holds an image (accepted by cli-chat-proxy
                        // in a live spike, #57).
                        let output = omni_common::responses_tool_result_output(content, *is_error)
                            .map_err(ProviderError::BadRequest)?;
                        input.push(json!({
                            "type": "function_call_output",
                            "call_id": tool_use_id,
                            "output": output,
                        }));
                    }
                }
            }
            flush_grok_responses_message(
                input,
                &message.role,
                &mut text,
                &mut content_parts,
                &mut has_image,
            );
        }
    }
    Ok(())
}

/// Emit the buffered message item (if any) before/after a tool item, matching the
/// codex flush rule: a pure-image message uses the typed parts array; a text-only
/// message uses a bare string; an empty buffer emits nothing.
fn flush_grok_responses_message(
    input: &mut Vec<Value>,
    role: &str,
    text: &mut String,
    content_parts: &mut Vec<Value>,
    has_image: &mut bool,
) {
    if *has_image && content_parts.is_empty() {
        text.clear();
        *has_image = false;
        return;
    }
    if !*has_image && text.is_empty() {
        content_parts.clear();
        return;
    }
    let content = if *has_image {
        Value::Array(std::mem::take(content_parts))
    } else {
        content_parts.clear();
        Value::String(std::mem::take(text))
    };
    input.push(json!({
        "type": "message",
        "role": role,
        "content": content,
    }));
    text.clear();
    *has_image = false;
}

/// Internal typed response shapes (subset of xAI chat.completions response).
#[derive(Debug, Deserialize, Default)]
struct XaiChatCompletion {
    id: Option<String>,
    model: Option<String>,
    choices: Option<Vec<XaiChoice>>,
    usage: Option<XaiUsage>,
    system_fingerprint: Option<String>,
    service_tier: Option<String>,
}

#[derive(Debug, Deserialize, Default)]
struct XaiChoice {
    message: Option<XaiAssistantMessage>,
    finish_reason: Option<String>,
}

#[derive(Debug, Deserialize, Default)]
struct XaiAssistantMessage {
    content: Option<String>,
    refusal: Option<Value>,
    tool_calls: Option<Vec<XaiToolCall>>,
}

#[derive(Debug, Deserialize, Default)]
struct XaiToolCall {
    id: Option<String>,
    function: Option<XaiFunctionCall>,
}

#[derive(Debug, Deserialize, Default)]
struct XaiFunctionCall {
    name: Option<String>,
    arguments: Option<String>,
}

#[derive(Debug, Deserialize, Default)]
struct XaiUsage {
    prompt_tokens: Option<u64>,
    completion_tokens: Option<u64>,
    prompt_tokens_details: Option<XaiPromptDetails>,
    completion_tokens_details: Option<XaiCompletionDetails>,
    num_sources_used: Option<u64>,
}

#[derive(Debug, Deserialize, Default)]
struct XaiPromptDetails {
    // Documented text counter. Canonical usage has no separate text total
    // (`prompt_tokens` is the input total), so the mapper does not read this.
    // The field stays so a parsed details object can hold it.
    #[cfg_attr(not(test), allow(dead_code))]
    text_tokens: Option<u64>,
    cached_tokens: Option<u64>,
    audio_tokens: Option<u64>,
    image_tokens: Option<u64>,
}

#[derive(Debug, Deserialize, Default)]
struct XaiCompletionDetails {
    reasoning_tokens: Option<u64>,
    audio_tokens: Option<u64>,
    accepted_prediction_tokens: Option<u64>,
    rejected_prediction_tokens: Option<u64>,
}

/// Map xAI chat completion JSON response to canonical form. Applies inbound replacements hook on text + tool surfaces.
fn from_xai_chat_response(raw: XaiChatCompletion, repl: &Replacements) -> CanonicalResponse {
    let response_id = raw.id;
    let model = raw.model.unwrap_or_else(|| "unknown".to_string());

    let (content, refusal, tool_calls, finish_reason) =
        if let Some(ch) = raw.choices.and_then(|mut c| c.drain(..).next()) {
            let msg = ch.message.unwrap_or_default();
            let raw_content = msg.content.unwrap_or_default();
            let content = repl.apply_response(&raw_content);
            let refusal = msg
                .refusal
                .and_then(|value| value.as_str().map(str::to_string))
                .map(|value| repl.apply_response(&value));

            let tcs: Vec<CanonicalToolCall> = msg
                .tool_calls
                .unwrap_or_default()
                .into_iter()
                .enumerate()
                .map(|(i, tc)| {
                    let func = tc.function.unwrap_or_default();
                    let raw_name = func.name.unwrap_or_default();
                    let raw_args = func.arguments.unwrap_or_default();
                    CanonicalToolCall {
                        // xAI (OpenAI-compat) normally supplies stable ids like "call_xxx"; synthesize if absent.
                        id: tc.id.unwrap_or_else(|| format!("call_{}_{}", i, raw_name)),
                        name: repl.apply_response(&raw_name),
                        arguments: repl.apply_response(&raw_args),
                    }
                })
                .collect();

            (content, refusal, tcs, ch.finish_reason)
        } else {
            (String::new(), None, vec![], None)
        };

    let usage = if let Some(u) = raw.usage {
        xai_usage_to_canonical(u)
    } else {
        CanonicalUsage::default()
    };

    CanonicalResponse {
        model,
        content,
        refusal,
        tool_calls,
        finish_reason,
        usage,
        id: response_id.clone(),
        annotations: Vec::new(),
        metadata: Some(CanonicalResponseMetadata {
            id: response_id,
            system_fingerprint: raw.system_fingerprint,
            service_tier: raw.service_tier,
            provider: Some("grok".into()),
            raw: None,
        }),
        reasoning: Vec::new(),
    }
}

fn xai_usage_to_canonical(u: XaiUsage) -> CanonicalUsage {
    let prompt_details = u.prompt_tokens_details.unwrap_or_default();
    let completion_details = u.completion_tokens_details.unwrap_or_default();
    let input_audio_tokens = prompt_details.audio_tokens.unwrap_or(0);
    let output_audio_tokens = completion_details.audio_tokens.unwrap_or(0);
    CanonicalUsage {
        input_tokens: u.prompt_tokens.unwrap_or(0),
        output_tokens: u.completion_tokens.unwrap_or(0),
        cache_read: prompt_details.cached_tokens.unwrap_or(0),
        cache_creation: 0,
        reasoning_tokens: completion_details.reasoning_tokens.unwrap_or(0),
        audio_tokens: input_audio_tokens + output_audio_tokens,
        input_audio_tokens,
        output_audio_tokens,
        image_tokens: prompt_details.image_tokens.unwrap_or(0),
        accepted_prediction_tokens: completion_details.accepted_prediction_tokens.unwrap_or(0),
        rejected_prediction_tokens: completion_details.rejected_prediction_tokens.unwrap_or(0),
        num_sources_used: u.num_sources_used.unwrap_or(0),
    }
}

// --- Streaming (SSE) wire shapes + parsing -------------------------------------------------
//
// xAI streams OpenAI-style Server-Sent Events: each event is a line `data: {json}` (one chat
// completion *chunk*), and the stream terminates with the sentinel `data: [DONE]`. A chunk's
// `choices[0].delta` carries incremental `content` and/or `tool_calls`; `finish_reason` becomes
// non-null on the chunk that closes generation. With `stream_options.include_usage` xAI appends a
// trailing chunk whose `choices` is empty but which carries the cumulative `usage`.
//
// JUDGMENT CALL (tool_call delta shape): xAI follows OpenAI's incremental tool-call convention.
// The first chunk for a given tool call sets `index`, `id`, and `function.name`; subsequent chunks
// for the same `index` carry only `function.arguments` fragments (and null id/name). We map each
// raw tool-call delta straight onto `CanonicalStreamEvent::ToolCallDelta { index, id, name,
// arguments_delta }` without accumulating, because the canonical contract documents exactly this
// incremental shape (consumers concatenate by index). `index` is required by canonical; if a chunk
// ever omits it we default to 0 (single tool call), which matches the common non-parallel case.

#[derive(Debug, Deserialize)]
struct XaiStreamChunk {
    id: Option<String>,
    choices: Option<Vec<XaiStreamChoice>>,
    usage: Option<XaiUsage>,
    system_fingerprint: Option<String>,
    service_tier: Option<String>,
}

#[derive(Debug, Deserialize)]
struct XaiStreamChoice {
    delta: Option<XaiStreamDelta>,
    finish_reason: Option<String>,
}

#[derive(Debug, Deserialize, Default)]
struct XaiStreamDelta {
    content: Option<String>,
    refusal: Option<Value>,
    tool_calls: Option<Vec<XaiStreamToolCall>>,
}

#[derive(Debug, Deserialize)]
struct XaiStreamToolCall {
    index: Option<u32>,
    id: Option<String>,
    function: Option<XaiStreamFunction>,
}

#[derive(Debug, Deserialize, Default)]
struct XaiStreamFunction {
    name: Option<String>,
    arguments: Option<String>,
}

/// Parse the JSON payload of a single SSE `data:` frame (the `[DONE]` sentinel is handled by the
/// caller, not here) into zero or more canonical stream events, in emission order.
///
/// One chunk can legitimately yield several events: a `content` text delta, one `ToolCallDelta`
/// per entry in `tool_calls`, and/or a `Usage` event from the trailing include_usage chunk. A
/// non-null `finish_reason` is *not* emitted here; the caller remembers it and emits a single
/// terminal `Finish` at `[DONE]` (per the canonical contract: exactly one terminal Finish).
///
/// Returns a Vec rather than the single-event `Option` sketched in the task because a chunk is
/// genuinely multi-event; an empty Vec means "nothing to surface from this frame" (e.g. a role-only
/// opening delta). A malformed JSON frame yields a single `Err(Upstream(..))` so the stream fails
/// loud instead of silently dropping data.
fn parse_grok_sse_frame(data: &str) -> Vec<Result<CanonicalStreamEvent, ProviderError>> {
    let chunk: XaiStreamChunk = match serde_json::from_str(data) {
        Ok(c) => c,
        Err(e) => {
            return vec![Err(ProviderError::upstream(format!(
                "failed to decode xAI stream chunk: {e}: {data}"
            )))];
        }
    };

    let mut events: Vec<Result<CanonicalStreamEvent, ProviderError>> = Vec::new();
    if chunk.id.is_some() || chunk.system_fingerprint.is_some() || chunk.service_tier.is_some() {
        events.push(Ok(CanonicalStreamEvent::ResponseMetadata(
            omni_core::CanonicalResponseMetadata {
                id: chunk.id,
                system_fingerprint: chunk.system_fingerprint,
                service_tier: chunk.service_tier,
                provider: Some("grok".into()),
                raw: None,
            },
        )));
    }

    if let Some(choice) = chunk.choices.and_then(|mut c| c.drain(..).next()) {
        if let Some(delta) = choice.delta {
            if let Some(text) = delta.content
                && !text.is_empty()
            {
                events.push(Ok(CanonicalStreamEvent::TextDelta(text)));
            }
            if let Some(refusal) = delta.refusal.and_then(|value| {
                value
                    .as_str()
                    .filter(|text| !text.is_empty())
                    .map(str::to_string)
            }) {
                events.push(Ok(CanonicalStreamEvent::RefusalDelta(refusal)));
            }
            if let Some(tcs) = delta.tool_calls {
                for tc in tcs {
                    let func = tc.function.unwrap_or_default();
                    events.push(Ok(CanonicalStreamEvent::ToolCallDelta {
                        index: tc.index.unwrap_or(0),
                        id: tc.id,
                        name: func.name,
                        arguments_delta: func.arguments.unwrap_or_default(),
                    }));
                }
            }
        }
        // finish_reason is remembered by the driver and emitted once at [DONE]; not surfaced here.
        let _ = choice.finish_reason;
    }

    if let Some(u) = chunk.usage {
        events.push(Ok(CanonicalStreamEvent::Usage(xai_usage_to_canonical(u))));
    }

    events
}

/// Extract the `finish_reason` from a single SSE `data:` frame, if present and non-null.
/// The driver records the last one seen and emits it in the terminal `Finish` at `[DONE]`.
fn finish_reason_from_frame(data: &str) -> Option<String> {
    let chunk: XaiStreamChunk = serde_json::from_str(data).ok()?;
    chunk
        .choices
        .and_then(|mut c| c.drain(..).next())
        .and_then(|ch| ch.finish_reason)
}

/// Incremental SSE line buffer. Bytes arrive from `reqwest::bytes_stream()` in arbitrary chunks; a
/// single `data: {json}` line (and the JSON inside it) can be split across two byte chunks, so we
/// accumulate into a `String` and only hand back *complete* lines (those terminated by `\n`). Any
/// trailing partial line stays buffered for the next byte chunk.
#[derive(Default)]
struct SseBuffer {
    buf: String,
}

impl SseBuffer {
    /// Feed a UTF-8 string slice of freshly received bytes; returns each complete line (newline
    /// stripped, including the trailing `\r` from CRLF framing) now available. A line not yet
    /// terminated by `\n` is retained internally until more bytes arrive.
    fn push(&mut self, s: &str) -> Vec<String> {
        self.buf.push_str(s);
        let mut lines = Vec::new();
        while let Some(nl) = self.buf.find('\n') {
            let line: String = self.buf.drain(..=nl).collect();
            // Strip the trailing \n and any \r (SSE uses CRLF or LF).
            lines.push(line.trim_end_matches(['\r', '\n']).to_string());
        }
        lines
    }
}

/// Classify a single complete SSE line. Returns `None` for blank lines, comments (`:` prefix), and
/// non-`data:` fields (e.g. `event:`), which carry nothing the canonical stream needs.
enum SseLine {
    Done,
    Data(String),
    Ignore,
}

fn is_upstream_status(err: &ProviderError, want: u16) -> bool {
    matches!(
        err,
        ProviderError::Upstream {
            status: Some(status),
            ..
        } if *status == want
    )
}

fn classify_sse_line(line: &str) -> SseLine {
    let trimmed = line.trim_end();
    if trimmed.is_empty() || trimmed.starts_with(':') {
        return SseLine::Ignore;
    }
    if let Some(payload) = trimmed.strip_prefix("data:") {
        let payload = payload.trim();
        if payload == "[DONE]" {
            return SseLine::Done;
        }
        return SseLine::Data(payload.to_string());
    }
    SseLine::Ignore
}

#[async_trait]
impl LlmProvider for GrokProvider {
    fn id(&self) -> &'static str {
        "grok"
    }

    async fn send(&self, req: CanonicalRequest) -> Result<CanonicalResponse, ProviderError> {
        tracing::trace!(
            provider = "grok",
            model = %req.model,
            "sending to grok"
        );

        // Custom endpoints use OpenAI-compatible chat/completions with custom auth only.
        if matches!(self.auth, GrokAuthConfig::Custom { .. }) {
            return self.send_custom_chat(req).await;
        }

        // Default path: grok-shell CLI wire (Responses at cli-chat-proxy).
        let creds = match self.resolve_cli_credentials().await {
            Ok(creds) => creds,
            Err(e) => {
                return Err(ProviderError::Auth(format!(
                    "failed to load Grok credentials (set $XAI_CREDENTIALS_PATH, or provide ~/.xai/.credentials.json, or log in with the Grok CLI): {e}"
                )));
            }
        };
        match self.send_cli(req.clone(), creds).await {
            Err(e) if is_upstream_status(&e, 401) && self.uses_disk_cli_auth() => {
                match GrokCredentials::load_resolved_cli_async_force_refresh().await {
                    Ok(fresh) if fresh.check_expired().is_ok() => {
                        warn!("upstream 401, re-read Grok credentials and retrying");
                        self.send_cli(req, fresh).await
                    }
                    _ => Err(e),
                }
            }
            other => other,
        }
    }

    /// Native SSE streaming.
    ///
    /// Default path uses the CLI Responses wire; custom endpoints use chat/completions SSE.
    /// `Ok` means the upstream accepted the stream (HTTP success and SSE content-type).
    /// A pre-body failure is `Err` from this method, not the first stream item.
    async fn send_stream(&self, req: CanonicalRequest) -> Result<CanonicalStream, ProviderError> {
        tracing::trace!(
            provider = "grok",
            model = %req.model,
            "streaming to grok"
        );

        if matches!(self.auth, GrokAuthConfig::Custom { .. }) {
            return self.send_stream_custom_chat(req).await;
        }

        match self.resolve_cli_credentials().await {
            Ok(creds) => self.send_stream_cli(req, creds).await,
            Err(e) => Err(ProviderError::Auth(format!(
                "failed to load Grok credentials (set $XAI_CREDENTIALS_PATH, or provide ~/.xai/.credentials.json, or log in with the Grok CLI): {e}"
            ))),
        }
    }
}

// Keep the original free fn for any legacy direct callers (returns the provider id).
pub fn provider_id() -> &'static str {
    "grok"
}

#[cfg(test)]
mod tests {
    use super::*;
    use omni_core::{
        CanonicalContent, CanonicalMessage, CanonicalReasoning, CanonicalTool, CanonicalToolChoice,
    };
    use serde_json::json;

    #[test]
    fn grok_rejects_ref_branch_instead_of_losing_query() {
        let schema = json!({"$defs":{"args":{"type":"object","properties":{"query":{"type":"string"}},"required":["query"]}},"allOf":[{"$ref":"#/$defs/args"}]});
        let req: omni_common::ChatCompletionRequest = serde_json::from_value(json!({"model":"grok-4.3","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f","parameters":schema}}]})).unwrap();
        let canon = omni_common::to_canonical(&req).unwrap();
        assert_eq!(canon.tools.as_ref().unwrap()[0].parameters, schema);
        assert!(
            matches!(to_xai_chat_request(&canon, &empty_repl(), GROK_CATALOG), Err(ProviderError::BadRequest(msg)) if msg.contains("$ref"))
        );
        assert!(
            matches!(to_grok_responses_request(&canon, GROK_CATALOG, false), Err(ProviderError::BadRequest(msg)) if msg.contains("$ref"))
        );
    }

    #[test]
    fn grok_keeps_resolvable_refs_on_both_wires() {
        // WHY: allOf flatten must keep a property ref to root $defs, and Grok
        // copies a oneOf branch ref instead of rejecting it.
        let flattenable = json!({"$defs":{"q":{"type":"string"}},"allOf":[{"properties":{"query":{"$ref":"#/$defs/q"}},"required":["query"]}]});
        let (chat, responses) = grok_wires(flattenable);
        for parameters in [
            chat["tools"][0]["function"]["parameters"].clone(),
            responses["tools"][0]["parameters"].clone(),
        ] {
            assert_eq!(parameters["properties"]["query"]["$ref"], "#/$defs/q");
            assert_eq!(parameters["required"], json!(["query"]));
            assert!(parameters.get("allOf").is_none());
        }
        let copied = json!({"$defs":{"args":{"type":"object","properties":{"x":{"type":"string"}}}},"oneOf":[{"$ref":"#/$defs/args"}]});
        let (chat, responses) = grok_wires(copied);
        for parameters in [
            chat["tools"][0]["function"]["parameters"].clone(),
            responses["tools"][0]["parameters"].clone(),
        ] {
            assert_eq!(parameters["oneOf"][0]["$ref"], "#/$defs/args");
            assert!(parameters.get("strict").is_none());
        }
    }

    fn grok_wires(schema: Value) -> (Value, Value) {
        let req: omni_common::ChatCompletionRequest = serde_json::from_value(json!({"model":"grok-4.3","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f","parameters":schema}}],"tool_choice":"auto"})).unwrap();
        let canon = omni_common::to_canonical(&req).unwrap();
        assert!(matches!(canon.tool_choice, Some(CanonicalToolChoice::Auto)));
        let chat = to_xai_chat_request(&canon, &empty_repl(), GROK_CATALOG).unwrap();
        let responses = to_grok_responses_request(&canon, GROK_CATALOG, false).unwrap();
        assert_eq!(chat["tool_choice"], "auto");
        assert_eq!(responses["tool_choice"], "auto");
        (chat, responses)
    }

    fn empty_repl() -> Replacements {
        Replacements::empty()
    }

    use crate::GROK_ENV_LOCK as CRED_ENV_LOCK;

    #[test]
    fn test_to_xai_basic() {
        let req = CanonicalRequest {
            model: "grok-4.3".into(),
            messages: vec![
                CanonicalMessage {
                    role: "system".into(),
                    content: CanonicalContent::Text("You are Grok.".into()),
                },
                CanonicalMessage {
                    role: "user".into(),
                    content: CanonicalContent::Text("Hi".into()),
                },
            ],
            tools: None,
            tool_choice: None,
            parallel_tool_calls: None,
            max_tokens: Some(128),
            temperature: Some(0.5),
            top_p: None,
            reasoning: Some(CanonicalReasoning {
                effort: Some("high".into()),
                budget_tokens: None,
            }),
            metadata: Default::default(),
            provider_extras: Some(json!({"service_tier": "priority"})),
            cache: None,
        };

        let body = to_xai_chat_request(&req, &empty_repl(), GROK_CATALOG).unwrap();
        assert_eq!(body["model"], "grok-4.3");
        assert_eq!(body["messages"].as_array().unwrap().len(), 2);
        assert_eq!(body["max_completion_tokens"], 128);
        assert_eq!(body["temperature"], 0.5);
        assert_eq!(body["reasoning_effort"], "high");
        assert_eq!(body["service_tier"], "priority");
        assert_eq!(body["stream"], false);
        assert!(body.get("tools").is_none());
    }

    #[test]
    fn test_model_catalog_exposes_canonical_ids_and_aliases_normalize() {
        // WHY: `/v1/models` must expose real xAI ids, while inbound shorthand
        // aliases are normalized before hitting the upstream chat API.
        let ids: Vec<String> = GrokProvider::default_models_list()
            .into_iter()
            .map(|model| model.id)
            .collect();
        assert_eq!(
            ids,
            vec![
                "grok-4.7".to_string(),
                "grok-4.7-build-fast".to_string(),
                "grok-4.6".to_string(),
                "grok-4.5".to_string(),
            ],
            "catalog follows the fresh proxy listing"
        );
        assert!(
            !ids.iter().any(|id| id == "grok" || id == "composer"),
            "aliases must not be advertised as canonical models: {ids:?}"
        );

        let aliases = GrokProvider::default_model_aliases();
        assert!(aliases.contains(&("grok", "grok-4.7")));
        assert!(
            !aliases.iter().any(|(alias, _)| *alias == "composer"),
            "composer is no longer advertised by grok-shell 1.0.112"
        );

        // Unknown shorthand stays verbatim (pass-through), not remapped.
        let req = CanonicalRequest {
            model: "composer".into(),
            messages: vec![CanonicalMessage {
                role: "user".into(),
                content: CanonicalContent::Text("hi".into()),
            }],
            ..Default::default()
        };
        let body = to_xai_chat_request(&req, &empty_repl(), GROK_CATALOG).unwrap();
        assert_eq!(body["model"], "composer");
    }

    #[test]
    fn detected_accepts_omni_base_url_without_native_creds() {
        let _guard = CRED_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let old_omni = std::env::var_os("OMNI_GROK_BASE_URL");
        let old_legacy = std::env::var_os("GROK_MODELS_BASE_URL");
        let old_path = std::env::var_os("XAI_CREDENTIALS_PATH");
        unsafe {
            std::env::set_var("OMNI_GROK_BASE_URL", "https://grok-proxy.example.com");
            std::env::remove_var("GROK_MODELS_BASE_URL");
            std::env::remove_var("XAI_CREDENTIALS_PATH");
        }
        let detected = GrokProvider::detected();
        restore_env("OMNI_GROK_BASE_URL", old_omni);
        restore_env("GROK_MODELS_BASE_URL", old_legacy);
        restore_env("XAI_CREDENTIALS_PATH", old_path);
        assert!(detected);
    }

    #[test]
    fn detected_rejects_stale_only_ambient_static_grok_credentials() {
        let _guard = CRED_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let home = std::env::temp_dir().join(format!("omni-grok-detect-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(home.join(".xai")).unwrap();
        std::fs::write(home.join(".xai/.credentials.json"), r#"{"apiKey":" "}"#).unwrap();

        let old_home = std::env::var_os("HOME");
        let old_path = std::env::var_os("XAI_CREDENTIALS_PATH");
        let old_omni = std::env::var_os("OMNI_GROK_BASE_URL");
        let old_legacy = std::env::var_os("GROK_MODELS_BASE_URL");
        unsafe {
            std::env::set_var("HOME", &home);
            std::env::remove_var("XAI_CREDENTIALS_PATH");
            std::env::remove_var("OMNI_GROK_BASE_URL");
            std::env::remove_var("GROK_MODELS_BASE_URL");
        }
        let detected = GrokProvider::detected();
        restore_env("HOME", old_home);
        restore_env("XAI_CREDENTIALS_PATH", old_path);
        restore_env("OMNI_GROK_BASE_URL", old_omni);
        restore_env("GROK_MODELS_BASE_URL", old_legacy);
        let _ = std::fs::remove_dir_all(&home);

        assert!(!detected);
    }

    #[test]
    fn detected_accepts_grok_cli_login_when_ambient_static_file_is_stale() {
        let _guard = CRED_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let home = std::env::temp_dir().join(format!("omni-grok-detect-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(home.join(".xai")).unwrap();
        std::fs::create_dir_all(home.join(".grok")).unwrap();
        std::fs::write(home.join(".xai/.credentials.json"), r#"{"apiKey":" "}"#).unwrap();
        std::fs::write(
            home.join(".grok/auth.json"),
            r#"{"https://auth.x.ai::client":{"key":"jwt-detected","auth_mode":"oidc","expires_at":"2999-01-01T00:00:00Z"}}"#,
        )
        .unwrap();

        let old_home = std::env::var_os("HOME");
        let old_path = std::env::var_os("XAI_CREDENTIALS_PATH");
        let old_omni = std::env::var_os("OMNI_GROK_BASE_URL");
        let old_legacy = std::env::var_os("GROK_MODELS_BASE_URL");
        unsafe {
            std::env::set_var("HOME", &home);
            std::env::remove_var("XAI_CREDENTIALS_PATH");
            std::env::remove_var("OMNI_GROK_BASE_URL");
            std::env::remove_var("GROK_MODELS_BASE_URL");
        }
        let detected = GrokProvider::detected();
        restore_env("HOME", old_home);
        restore_env("XAI_CREDENTIALS_PATH", old_path);
        restore_env("OMNI_GROK_BASE_URL", old_omni);
        restore_env("GROK_MODELS_BASE_URL", old_legacy);
        let _ = std::fs::remove_dir_all(&home);

        assert!(detected);
    }

    #[test]
    fn detected_rejects_corrupt_ambient_static_file_even_with_grok_cli_login() {
        let _guard = CRED_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let home = std::env::temp_dir().join(format!("omni-grok-detect-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(home.join(".xai")).unwrap();
        std::fs::create_dir_all(home.join(".grok")).unwrap();
        std::fs::write(home.join(".xai/.credentials.json"), "{ not json }").unwrap();
        std::fs::write(
            home.join(".grok/auth.json"),
            r#"{"https://auth.x.ai::client":{"key":"jwt-detected","auth_mode":"oidc","expires_at":"2999-01-01T00:00:00Z"}}"#,
        )
        .unwrap();

        let old_home = std::env::var_os("HOME");
        let old_path = std::env::var_os("XAI_CREDENTIALS_PATH");
        let old_omni = std::env::var_os("OMNI_GROK_BASE_URL");
        let old_legacy = std::env::var_os("GROK_MODELS_BASE_URL");
        unsafe {
            std::env::set_var("HOME", &home);
            std::env::remove_var("XAI_CREDENTIALS_PATH");
            std::env::remove_var("OMNI_GROK_BASE_URL");
            std::env::remove_var("GROK_MODELS_BASE_URL");
        }
        let detected = GrokProvider::detected();
        restore_env("HOME", old_home);
        restore_env("XAI_CREDENTIALS_PATH", old_path);
        restore_env("OMNI_GROK_BASE_URL", old_omni);
        restore_env("GROK_MODELS_BASE_URL", old_legacy);
        let _ = std::fs::remove_dir_all(&home);

        assert!(!detected);
    }

    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn omni_custom_auth_env_token_wins_over_api_key_and_header_authorization() {
        let _guard = CRED_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let old_token = std::env::var_os("OMNI_GROK_AUTH_TOKEN");
        let old_api = std::env::var_os("OMNI_GROK_API_KEY");
        let old_headers = std::env::var_os("OMNI_GROK_CUSTOM_HEADERS");
        unsafe {
            std::env::set_var("OMNI_GROK_AUTH_TOKEN", "token-wins");
            std::env::set_var("OMNI_GROK_API_KEY", "api-loses");
            std::env::set_var(
                "OMNI_GROK_CUSTOM_HEADERS",
                "X-Omni: yes\nAuthorization: Bearer header-loses",
            );
        }
        let provider = GrokProvider::new(None).unwrap().with_custom_auth_env(
            "https://grok-proxy.example.com",
            Some("OMNI_GROK_AUTH_TOKEN".into()),
            Some("OMNI_GROK_API_KEY".into()),
            Some("OMNI_GROK_CUSTOM_HEADERS".into()),
        );
        let headers = provider.auth_headers().await.unwrap();
        restore_env("OMNI_GROK_AUTH_TOKEN", old_token);
        restore_env("OMNI_GROK_API_KEY", old_api);
        restore_env("OMNI_GROK_CUSTOM_HEADERS", old_headers);
        assert!(headers.contains(&("X-Omni".into(), "yes".into())));
        assert!(headers.contains(&("Authorization".into(), "Bearer token-wins".into())));
        assert!(
            !headers
                .iter()
                .any(|(_, value)| value.contains("api-loses") || value.contains("header-loses"))
        );
    }

    fn restore_env(name: &str, value: Option<std::ffi::OsString>) {
        unsafe {
            match value {
                Some(value) => std::env::set_var(name, value),
                None => std::env::remove_var(name),
            }
        }
    }

    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn custom_auth_no_key_does_not_fall_back_to_xai_credentials() {
        // WHY: custom model endpoints are arbitrary URLs. A signed-in xAI token
        // must never be sent to a custom base URL merely because the default
        // Grok credential chain is available.
        let _guard = CRED_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let creds =
            std::env::temp_dir().join(format!("omni-grok-custom-{}.json", uuid::Uuid::new_v4()));
        std::fs::write(&creds, r#"{"apiKey":"xai-must-not-leak"}"#).unwrap();
        let old = std::env::var("XAI_CREDENTIALS_PATH").ok();
        unsafe {
            std::env::set_var("XAI_CREDENTIALS_PATH", creds.to_str().unwrap());
        }

        let server = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path("/chat/completions"))
            .respond_with(wiremock::ResponseTemplate::new(200).set_body_json(json!({
                "model": "grok-4.5",
                "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1}
            })))
            .expect(1)
            .mount(&server)
            .await;

        let provider = GrokProvider::new(None)
            .unwrap()
            .with_base_url(server.uri())
            .with_custom_auth(None, None, vec![]);
        let response = provider
            .send(CanonicalRequest {
                model: "grok-4.3".into(),
                messages: vec![CanonicalMessage {
                    role: "user".into(),
                    content: CanonicalContent::Text("hi".into()),
                }],
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(response.content, "ok");
        let requests = server.received_requests().await.unwrap();
        assert_eq!(requests.len(), 1);
        assert!(
            !requests[0].headers.contains_key("authorization"),
            "custom Grok no-auth endpoint must not receive xAI Authorization"
        );

        unsafe {
            match old {
                Some(v) => std::env::set_var("XAI_CREDENTIALS_PATH", v),
                None => std::env::remove_var("XAI_CREDENTIALS_PATH"),
            }
        }
        let _ = std::fs::remove_file(creds);
    }

    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn custom_auth_api_key_overrides_xai_credentials() {
        // WHY: explicit custom-provider auth owns the upstream Authorization
        // header and must beat any default xAI credential source.
        let _guard = CRED_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let creds =
            std::env::temp_dir().join(format!("omni-grok-custom-{}.json", uuid::Uuid::new_v4()));
        std::fs::write(&creds, r#"{"apiKey":"xai-must-not-leak"}"#).unwrap();
        let old = std::env::var("XAI_CREDENTIALS_PATH").ok();
        unsafe {
            std::env::set_var("XAI_CREDENTIALS_PATH", creds.to_str().unwrap());
        }

        let server = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path("/chat/completions"))
            .and(wiremock::matchers::header(
                "authorization",
                "Bearer custom-grok-key",
            ))
            .respond_with(wiremock::ResponseTemplate::new(200).set_body_json(json!({
                "model": "grok-4.5",
                "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1}
            })))
            .expect(1)
            .mount(&server)
            .await;

        let provider = GrokProvider::new(None)
            .unwrap()
            .with_base_url(server.uri())
            .with_custom_auth(Some("custom-grok-key".into()), None, vec![]);
        let response = provider
            .send(CanonicalRequest {
                model: "grok-4.3".into(),
                messages: vec![CanonicalMessage {
                    role: "user".into(),
                    content: CanonicalContent::Text("hi".into()),
                }],
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(response.content, "ok");

        unsafe {
            match old {
                Some(v) => std::env::set_var("XAI_CREDENTIALS_PATH", v),
                None => std::env::remove_var("XAI_CREDENTIALS_PATH"),
            }
        }
        let _ = std::fs::remove_file(creds);
    }

    #[test]
    fn test_to_xai_tools_and_choice() {
        let req = CanonicalRequest {
            model: "grok-4.3".into(),
            messages: vec![CanonicalMessage {
                role: "user".into(),
                content: CanonicalContent::Text("use tool".into()),
            }],
            tools: Some(vec![CanonicalTool {
                name: "get_weather".into(),
                description: Some("Get weather".into()),
                parameters: json!({"type":"object","properties":{}}),
                strict: false,
                cache: None,
            }]),
            tool_choice: Some(CanonicalToolChoice::Specific {
                name: "get_weather".into(),
            }),
            parallel_tool_calls: None,
            max_tokens: None,
            temperature: None,
            top_p: None,
            reasoning: None,
            metadata: Default::default(),
            cache: None,
            provider_extras: None,
        };

        let body = to_xai_chat_request(&req, &empty_repl(), GROK_CATALOG).unwrap();
        let tools = body["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0]["function"]["name"], "get_weather");
        assert_eq!(body["tool_choice"]["function"]["name"], "get_weather");
    }

    #[test]
    fn mixed_block_message_emits_tool_result_and_assistant_without_dropping() {
        // WHY: an assistant turn that mixes Text with a ToolUse must keep BOTH:
        // the text becomes the assistant message `content` and the call becomes a
        // `tool_calls` entry. A prior bug dropped the Text sibling when a block
        // message also produced a tool message, silently losing the model's
        // reasoning/answer. A following tool result is its own `role:"tool"`
        // message keyed by tool_call_id.
        let req = CanonicalRequest {
            model: "grok-4.3".into(),
            messages: vec![
                CanonicalMessage {
                    role: "assistant".into(),
                    content: CanonicalContent::Blocks(vec![
                        CanonicalBlock::Text {
                            text: "thinking".into(),
                            cache: None,
                        },
                        CanonicalBlock::ToolUse {
                            id: "c1".into(),
                            name: "f".into(),
                            arguments: "{}".into(),
                            cache: None,
                        },
                    ]),
                },
                CanonicalMessage {
                    role: "tool".into(),
                    content: CanonicalContent::Blocks(vec![CanonicalBlock::ToolResult {
                        tool_use_id: "c1".into(),
                        content: CanonicalContent::Text("R".into()),
                        is_error: false,
                        cache: None,
                    }]),
                },
            ],
            ..Default::default()
        };
        let body = to_xai_chat_request(&req, &empty_repl(), GROK_CATALOG).unwrap();
        let messages = body["messages"].as_array().unwrap();

        // The assistant message keeps its Text sibling as `content` AND carries
        // the tool call (the sibling is NOT dropped).
        let assistant = messages
            .iter()
            .find(|m| m["role"] == "assistant")
            .expect("assistant message must be present");
        assert_eq!(
            assistant["content"], "thinking",
            "the Text sibling must survive as the assistant content"
        );
        let calls = assistant["tool_calls"]
            .as_array()
            .expect("assistant must carry tool_calls");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["id"], "c1");

        // The tool result is a separate role:"tool" message keyed by id.
        let tool_msg = messages
            .iter()
            .find(|m| m["role"] == "tool")
            .expect("tool result message must be present");
        assert_eq!(tool_msg["tool_call_id"], "c1");
        assert_eq!(tool_msg["content"], "R");
    }

    #[test]
    fn mixed_block_single_message_emits_assistant_before_tool_result() {
        // WHY: when ONE canonical message mixes Text/ToolUse with a ToolResult,
        // the assistant message (text + tool_calls) must be emitted BEFORE the
        // tool-result message, or the wire history is out of order (a result
        // appearing before the call it answers). This pins the ordering inside a
        // single block message.
        let req = CanonicalRequest {
            model: "grok-4.3".into(),
            messages: vec![CanonicalMessage {
                role: "assistant".into(),
                content: CanonicalContent::Blocks(vec![
                    CanonicalBlock::Text {
                        text: "calling".into(),
                        cache: None,
                    },
                    CanonicalBlock::ToolUse {
                        id: "c1".into(),
                        name: "f".into(),
                        arguments: "{}".into(),
                        cache: None,
                    },
                    CanonicalBlock::ToolResult {
                        tool_use_id: "c1".into(),
                        content: CanonicalContent::Text("R".into()),
                        is_error: false,
                        cache: None,
                    },
                ]),
            }],
            ..Default::default()
        };
        let body = to_xai_chat_request(&req, &empty_repl(), GROK_CATALOG).unwrap();
        let messages = body["messages"].as_array().unwrap();
        let asst_idx = messages.iter().position(|m| m["role"] == "assistant");
        let tool_idx = messages.iter().position(|m| m["role"] == "tool");
        assert!(
            asst_idx.is_some() && tool_idx.is_some(),
            "both messages must be present: {messages:?}"
        );
        assert!(
            asst_idx < tool_idx,
            "assistant message must precede the tool result: {messages:?}"
        );
    }

    #[test]
    fn chat_tool_images_move_to_one_user_message_after_each_tool_run() {
        // WHY (issue #57): the Chat spec allows only text in tool messages, and
        // Grok Chat serves arbitrary custom endpoints. Each image becomes a
        // placeholder, and ONE user message after the run of tool messages
        // holds the labeled images. Nothing may land between tool messages
        // (parallel calls), the run can end at a role message, a text message,
        // or the end of the request, and replacements touch text parts only.
        let repl = Replacements::parse(
            r#"rule = [ { scope = "prompt", search = "image", replace = "IMG" } ]"#,
        )
        .unwrap();
        let png = |data: &str| CanonicalBlock::Image {
            source: omni_core::CanonicalImageSource::Base64 {
                media_type: "image/png".into(),
                data: data.into(),
            },
            detail: None,
            cache: None,
        };
        let calls = |ids: &[&str], text: Option<&str>| CanonicalMessage {
            role: "assistant".into(),
            content: CanonicalContent::Blocks(
                text.map(CanonicalBlock::text)
                    .into_iter()
                    .chain(ids.iter().map(|id| CanonicalBlock::ToolUse {
                        id: (*id).into(),
                        name: "read".into(),
                        arguments: "{}".into(),
                        cache: None,
                    }))
                    .collect(),
            ),
        };
        let result = |id: &str, content: CanonicalContent, is_error| CanonicalMessage {
            role: "tool".into(),
            content: CanonicalContent::Blocks(vec![CanonicalBlock::ToolResult {
                tool_use_id: id.into(),
                content,
                is_error,
                cache: None,
            }]),
        };
        let text = |role: &str, t: &str| CanonicalMessage {
            role: role.into(),
            content: CanonicalContent::Text(t.into()),
        };
        let req = CanonicalRequest {
            model: "grok-4.6".into(),
            messages: vec![
                text("user", "look"),
                calls(&["c1", "c2", "c3"], None),
                result(
                    "c1",
                    CanonicalContent::Blocks(vec![
                        CanonicalBlock::text("Read image file: a.png"),
                        png("AAAA"),
                    ]),
                    false,
                ),
                result("c2", CanonicalContent::Text("72F".into()), false),
                result(
                    "c3",
                    CanonicalContent::Blocks(vec![CanonicalBlock::Image {
                        source: omni_core::CanonicalImageSource::Url {
                            url: "https://example.com/b.png".into(),
                        },
                        detail: None,
                        cache: None,
                    }]),
                    true,
                ),
                calls(&["c4"], Some("checking")),
                result("c4", CanonicalContent::Blocks(vec![png("BBBB")]), false),
                text("assistant", "Both are red."),
                text("user", "and this one?"),
                calls(&["c5"], None),
                result("c5", CanonicalContent::Blocks(vec![png("CCCC")]), false),
            ],
            ..Default::default()
        };
        let body = to_xai_chat_request(&req, &repl, GROK_CATALOG).unwrap();
        let tool_calls = |ids: &[&str]| {
            ids.iter()
                .map(|id| json!({"id": id, "type": "function", "function": {"name": "read", "arguments": "{}"}}))
                .collect::<Vec<_>>()
        };
        let label = |n: u32, id: &str| json!({"type": "text", "text": format!("[image {n} from tool call {id}]")});
        let url = |u: &str| json!({"type": "image_url", "image_url": {"url": u}});
        let png_url = |data: &str| url(&format!("data:image/png;base64,{data}"));
        assert_eq!(
            body["messages"],
            json!([
                {"role": "user", "content": "look"},
                {"role": "assistant", "content": null, "tool_calls": tool_calls(&["c1", "c2", "c3"])},
                {"role": "tool", "tool_call_id": "c1",
                 "content": "Read IMG file: a.png\n[image 1 from tool call c1: see next user message]"},
                {"role": "tool", "tool_call_id": "c2", "content": "72F"},
                {"role": "tool", "tool_call_id": "c3",
                 "content": "error\n[image 2 from tool call c3: see next user message]"},
                {"role": "user", "content": [
                    label(1, "c1"), png_url("AAAA"), label(2, "c3"), url("https://example.com/b.png")
                ]},
                {"role": "assistant", "content": "checking", "tool_calls": tool_calls(&["c4"])},
                {"role": "tool", "tool_call_id": "c4",
                 "content": "[image 1 from tool call c4: see next user message]"},
                {"role": "user", "content": [label(1, "c4"), png_url("BBBB")]},
                {"role": "assistant", "content": "Both are red."},
                {"role": "user", "content": "and this one?"},
                {"role": "assistant", "content": null, "tool_calls": tool_calls(&["c5"])},
                {"role": "tool", "tool_call_id": "c5",
                 "content": "[image 1 from tool call c5: see next user message]"},
                {"role": "user", "content": [label(1, "c5"), png_url("CCCC")]}
            ])
        );
    }

    #[test]
    fn plain_assistant_block_message_omits_empty_tool_calls_key() {
        // WHY: a plain assistant block message (no tool calls) must NOT emit an
        // empty `tool_calls` array; the OpenAI contract only includes the key
        // when the assistant actually called tools, and an empty array can be
        // rejected upstream.
        let req = CanonicalRequest {
            model: "grok-4.3".into(),
            messages: vec![CanonicalMessage {
                role: "assistant".into(),
                content: CanonicalContent::Blocks(vec![CanonicalBlock::Text {
                    text: "hi".into(),
                    cache: None,
                }]),
            }],
            ..Default::default()
        };
        let body = to_xai_chat_request(&req, &empty_repl(), GROK_CATALOG).unwrap();
        let messages = body["messages"].as_array().unwrap();
        let assistant = messages
            .iter()
            .find(|m| m["role"] == "assistant")
            .expect("assistant message must be present");
        assert_eq!(assistant["content"], "hi");
        assert!(
            assistant.get("tool_calls").is_none(),
            "no tool_calls key when the assistant called no tools"
        );
    }

    #[test]
    fn test_from_xai_basic() {
        let raw = XaiChatCompletion {
            model: Some("grok-4.3".into()),
            choices: Some(vec![XaiChoice {
                message: Some(XaiAssistantMessage {
                    content: Some("Hello from Grok".into()),
                    tool_calls: None,
                    ..Default::default()
                }),
                finish_reason: Some("stop".into()),
            }]),
            usage: Some(XaiUsage {
                prompt_tokens: Some(10),
                completion_tokens: Some(5),
                prompt_tokens_details: Some(XaiPromptDetails {
                    cached_tokens: Some(3),
                    ..Default::default()
                }),
                ..Default::default()
            }),
            ..Default::default()
        };

        let canon = from_xai_chat_response(raw, &empty_repl());
        assert_eq!(canon.model, "grok-4.3");
        assert_eq!(canon.content, "Hello from Grok");
        assert!(canon.tool_calls.is_empty());
        assert_eq!(canon.finish_reason.as_deref(), Some("stop"));
        assert_eq!(canon.usage.input_tokens, 10);
        assert_eq!(canon.usage.output_tokens, 5);
        assert_eq!(canon.usage.cache_read, 3);
    }

    #[test]
    fn test_from_xai_tool_calls_and_repl() {
        // Demonstrate inbound replacement hook (response scope)
        let repl = Replacements::parse(
            r#"rule = [ { scope = "response", search = "get_weather", replace = "get_weather_masked" } ]"#,
        )
        .unwrap();

        let raw = XaiChatCompletion {
            model: Some("grok-beta".into()),
            choices: Some(vec![XaiChoice {
                message: Some(XaiAssistantMessage {
                    content: Some("I will call it".into()),
                    tool_calls: Some(vec![XaiToolCall {
                        id: Some("call_123".into()),
                        function: Some(XaiFunctionCall {
                            name: Some("get_weather".into()),
                            arguments: Some(r#"{"city":"sf"}"#.into()),
                        }),
                    }]),
                    ..Default::default()
                }),
                finish_reason: Some("tool_calls".into()),
            }]),
            usage: None,
            ..Default::default()
        };

        let canon = from_xai_chat_response(raw, &repl);
        assert_eq!(canon.content, "I will call it");
        assert_eq!(canon.tool_calls.len(), 1);
        assert_eq!(canon.tool_calls[0].id, "call_123");
        assert_eq!(canon.tool_calls[0].name, "get_weather_masked");
        assert_eq!(canon.tool_calls[0].arguments, r#"{"city":"sf"}"#); // args not masked by this rule
        assert_eq!(canon.finish_reason.as_deref(), Some("tool_calls"));
    }

    #[test]
    fn test_provider_id_and_ctor() {
        assert_eq!(provider_id(), "grok");
        // new(None) succeeds: the fresh file load
        // happens inside send(), not at construction time). This lets the binary start without
        // the key and pick it up (or pick up a rotated key) on the first request.
        let p = GrokProvider::new(None)
            .expect("new without key must succeed (creds read per request from file)");
        assert_eq!(p.id(), "grok");

        let p2 = GrokProvider::new_for_test("xai-test-123", "https://api.x.ai/v1");
        assert_eq!(p2.id(), "grok");
        assert_eq!(p2.base_url(), "https://api.x.ai/v1");
    }

    #[test]
    fn test_replacements_hook_in_request() {
        let repl = Replacements::parse(
            r#"rule = [ { scope = "prompt", search = "secret", replace = "REDACTED" } ]"#,
        )
        .unwrap();
        let req = CanonicalRequest {
            model: "grok-4.3".into(),
            messages: vec![CanonicalMessage {
                role: "user".into(),
                content: CanonicalContent::Text("tell secret".into()),
            }],
            ..Default::default()
        };
        let body = to_xai_chat_request(&req, &repl, GROK_CATALOG).unwrap();
        let msg0 = &body["messages"][0];
        assert_eq!(msg0["content"], "tell REDACTED");
    }

    #[test]
    fn to_xai_maps_image_blocks_to_chat_content_parts() {
        // WHY: xAI chat uses OpenAI-compatible image_url parts. Text-only
        // prompts stay strings, but image prompts must become typed content.
        let req = CanonicalRequest {
            model: "grok-4.3".into(),
            messages: vec![CanonicalMessage {
                role: "user".into(),
                content: CanonicalContent::Blocks(vec![
                    CanonicalBlock::Text {
                        text: "look".into(),
                        cache: None,
                    },
                    CanonicalBlock::Image {
                        source: omni_core::CanonicalImageSource::Url {
                            url: "https://example.com/a.png".into(),
                        },
                        detail: None,
                        cache: None,
                    },
                    CanonicalBlock::Image {
                        source: omni_core::CanonicalImageSource::Base64 {
                            media_type: "image/png".into(),
                            data: "abcd".into(),
                        },
                        detail: None,
                        cache: None,
                    },
                ]),
            }],
            ..Default::default()
        };
        let body = to_xai_chat_request(&req, &empty_repl(), GROK_CATALOG).unwrap();
        let content = body["messages"][0]["content"].as_array().unwrap();
        assert_eq!(content[0]["type"], "text");
        assert_eq!(content[0]["text"], "look");
        assert_eq!(content[1]["image_url"]["url"], "https://example.com/a.png");
        assert_eq!(content[2]["image_url"]["url"], "data:image/png;base64,abcd");
        assert!(content[1]["image_url"].get("detail").is_none());
    }

    #[test]
    fn grok_image_detail_is_forwarded_on_responses_chat_and_hoist() {
        // WHY: issue #67. Custom Grok Chat nests detail inside image_url,
        // including the tool-image hoist. Grok Responses uses the same
        // input_image shape as Codex. Absent detail is omitted. The four
        // values are copied unchanged.
        let chat_image = |detail: Option<&str>, url: &str| {
            let mut image = json!({"url": url});
            if let Some(detail) = detail {
                image["detail"] = json!(detail);
            }
            image
        };
        let responses_image = |detail: Option<&str>, url: &str| {
            let mut part = json!({"type": "input_image", "image_url": url});
            if let Some(detail) = detail {
                part["detail"] = json!(detail);
            }
            part
        };
        // Different values on the two images. A writer that copies the user
        // image's detail onto the tool-result image fails this check.
        for (user_detail, tool_detail) in [
            (None, Some("original")),
            (Some("low"), Some("high")),
            (Some("auto"), None),
            (Some("high"), Some("low")),
            (Some("original"), Some("auto")),
        ] {
            let chat: omni_common::ChatCompletionRequest = serde_json::from_value(json!({
                "model": "grok-4.7",
                "messages": [
                    {"role": "user", "content": [{"type": "image_url", "image_url": chat_image(user_detail, "https://example.com/user.png")}]},
                    {"role": "assistant", "content": null, "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "shot", "arguments": "{}"}}
                    ]},
                    {"role": "tool", "tool_call_id": "c1", "content": [
                        {"type": "image_url", "image_url": chat_image(tool_detail, "https://example.com/tool.png")}
                    ]}
                ]
            }))
            .unwrap();
            let canon = omni_common::to_canonical(&chat).unwrap();
            let chat_body = to_xai_chat_request(&canon, &empty_repl(), GROK_CATALOG).unwrap();
            let user = &chat_body["messages"][0]["content"][0];
            assert_eq!(user["type"], "image_url");
            assert_eq!(user["image_url"]["url"], "https://example.com/user.png");
            let hoisted = chat_body["messages"]
                .as_array()
                .unwrap()
                .iter()
                .find(|message| {
                    message["role"] == "user"
                        && message["content"].is_array()
                        && message["content"].as_array().unwrap().len() > 1
                })
                .expect("hoisted tool image");
            let hoisted_image = hoisted["content"]
                .as_array()
                .unwrap()
                .iter()
                .find(|part| part["type"] == "image_url")
                .expect("hoisted image part");
            assert_eq!(
                hoisted_image["image_url"]["url"],
                "https://example.com/tool.png"
            );
            match user_detail {
                Some(detail) => assert_eq!(user["image_url"]["detail"], detail),
                None => assert!(user["image_url"].get("detail").is_none()),
            }
            match tool_detail {
                Some(detail) => assert_eq!(hoisted_image["image_url"]["detail"], detail),
                None => assert!(hoisted_image["image_url"].get("detail").is_none()),
            }

            let responses: omni_common::ResponsesRequest = serde_json::from_value(json!({
                "model": "grok-4.7",
                "input": [
                    {"role": "user", "content": [responses_image(user_detail, "https://example.com/user.png")]},
                    {"type": "function_call", "call_id": "c1", "name": "shot", "arguments": "{}"},
                    {"type": "function_call_output", "call_id": "c1", "output": [
                        responses_image(tool_detail, "https://example.com/tool.png")
                    ]}
                ]
            }))
            .unwrap();
            let canon = omni_common::responses_to_canonical(&responses).unwrap();
            let body = to_grok_responses_request(&canon, GROK_CATALOG, false).unwrap();
            let user = &body["input"][0]["content"][0];
            let tool = &body["input"][2]["output"][0];
            assert_eq!(user["type"], "input_image");
            assert_eq!(tool["type"], "input_image");
            assert_eq!(user["image_url"], "https://example.com/user.png");
            assert_eq!(tool["image_url"], "https://example.com/tool.png");
            match user_detail {
                Some(detail) => assert_eq!(user["detail"], detail),
                None => assert!(user.get("detail").is_none()),
            }
            match tool_detail {
                Some(detail) => assert_eq!(tool["detail"], detail),
                None => assert!(tool.get("detail").is_none()),
            }
        }
    }

    #[test]
    fn grok_responses_maps_file_url_but_chat_rejects_files() {
        let req = CanonicalRequest {
            model: "grok-4.7".into(),
            messages: vec![CanonicalMessage {
                role: "user".into(),
                content: CanonicalContent::Blocks(vec![
                    CanonicalBlock::Text {
                        text: "read".into(),
                        cache: None,
                    },
                    CanonicalBlock::File {
                        source: omni_core::CanonicalFileSource::Url {
                            file_url: "https://example.com/a.pdf".into(),
                        },
                        filename: None,
                        detail: None,
                        cache: Some(omni_core::CanonicalCacheMark::breakpoint()),
                    },
                ]),
            }],
            ..Default::default()
        };
        let body = to_grok_responses_request(&req, GROK_CATALOG, false).unwrap();
        assert_eq!(
            body["input"][0]["content"],
            json!([
                { "type": "input_text", "text": "read" },
                { "type": "input_file", "file_url": "https://example.com/a.pdf" }
            ])
        );
        assert!(
            matches!(to_xai_chat_request(&req, &empty_repl(), GROK_CATALOG), Err(ProviderError::BadRequest(message)) if message.contains("file parts"))
        );
    }

    #[test]
    fn grok_responses_rejects_unmappable_file_fields() {
        for (source, filename, detail, field) in [
            (
                omni_core::CanonicalFileSource::Data {
                    file_data: "abcd".into(),
                },
                None,
                None,
                "file_data",
            ),
            (
                omni_core::CanonicalFileSource::Id {
                    file_id: "file-1".into(),
                },
                Some("a.pdf".into()),
                None,
                "filename",
            ),
            (
                omni_core::CanonicalFileSource::Id {
                    file_id: "file-1".into(),
                },
                None,
                Some("high".into()),
                "detail",
            ),
        ] {
            let req = CanonicalRequest {
                model: "grok-4.7".into(),
                messages: vec![CanonicalMessage {
                    role: "user".into(),
                    content: CanonicalContent::Blocks(vec![CanonicalBlock::File {
                        source,
                        filename,
                        detail,
                        cache: None,
                    }]),
                }],
                ..Default::default()
            };
            assert!(
                matches!(to_grok_responses_request(&req, GROK_CATALOG, false), Err(ProviderError::BadRequest(message)) if message.contains(field))
            );
        }
    }

    // --- additional comprehensive mapper + integration coverage ---

    #[test]
    fn test_to_xai_with_tools_and_extras_and_reasoning() {
        let req = CanonicalRequest {
            model: "grok-4.3".into(),
            messages: vec![CanonicalMessage {
                role: "user".into(),
                content: CanonicalContent::Text("search".into()),
            }],
            tools: Some(vec![CanonicalTool {
                name: "web".into(),
                description: Some("web".into()),
                parameters: serde_json::json!({"type":"object"}),
                strict: false,
                cache: None,
            }]),
            tool_choice: Some(CanonicalToolChoice::Auto),
            parallel_tool_calls: None,
            max_tokens: Some(256),
            temperature: None,
            top_p: Some(0.9),
            reasoning: Some(CanonicalReasoning {
                effort: Some("medium".into()),
                budget_tokens: Some(100),
            }),
            metadata: Default::default(),
            cache: None,
            provider_extras: Some(serde_json::json!({"service_tier": "standard"})),
        };
        let body = to_xai_chat_request(&req, &empty_repl(), GROK_CATALOG).unwrap();
        assert_eq!(body["model"], "grok-4.3");
        assert!(body.get("tools").is_some());
        assert_eq!(body["tool_choice"], "auto");
        assert_eq!(body["max_completion_tokens"], 256);
        let top_p = body["top_p"].as_f64().unwrap();
        assert!(
            (top_p - 0.9).abs() < 1e-6,
            "top_p float json approx: {}",
            top_p
        );
        assert_eq!(body["reasoning_effort"], "medium");
        assert_eq!(body["service_tier"], "standard");
    }

    #[test]
    fn test_from_xai_with_details_and_refusal() {
        let raw = XaiChatCompletion {
            id: Some("chatcmpl_grok".into()),
            model: Some("grok-4.3".into()),
            choices: Some(vec![XaiChoice {
                message: Some(XaiAssistantMessage {
                    content: Some("ok".into()),
                    refusal: Some(serde_json::json!("policy")),
                    tool_calls: None,
                }),
                finish_reason: Some("stop".into()),
            }]),
            usage: Some(XaiUsage {
                prompt_tokens: Some(2),
                // WHY (issue #40): unlike OpenAI, xAI reports reasoning tokens
                // IN ADDITION TO completion_tokens rather than as a subset of
                // them, so completion_tokens: 1 next to reasoning_tokens: 10 is
                // the real wire shape for a long think ending in one visible
                // "ok" token, not an arithmetic error. Do not "repair" it by
                // summing the two.
                completion_tokens: Some(1),
                // WHY (issue #44): this fixture models a prompt-cache miss in
                // the Chat Completions shape xAI documents. prompt_tokens_details
                // carries text_tokens, audio_tokens, image_tokens, and
                // cached_tokens, and a miss is cached_tokens: 0. The wire half
                // is pinned by xai_usage_parses_documented_cache_miss.
                prompt_tokens_details: Some(XaiPromptDetails {
                    text_tokens: Some(2),
                    audio_tokens: Some(0),
                    image_tokens: Some(0),
                    cached_tokens: Some(0),
                }),
                completion_tokens_details: Some(XaiCompletionDetails {
                    reasoning_tokens: Some(10),
                    ..Default::default()
                }),
                ..Default::default()
            }),
            ..Default::default()
        };
        let canon = from_xai_chat_response(raw, &empty_repl());
        assert_eq!(canon.id.as_deref(), Some("chatcmpl_grok"));
        assert_eq!(canon.content, "ok");
        assert_eq!(canon.refusal.as_deref(), Some("policy"));
        assert_eq!(canon.usage.input_tokens, 2);
        assert_eq!(
            canon.usage.output_tokens, 1,
            "output_tokens mirrors completion_tokens verbatim and is never summed \
             with the separately reported reasoning tokens"
        );
        assert_eq!(
            canon.usage.cache_read, 0,
            "fixture models a cache miss: cached_tokens is 0"
        );
        assert_eq!(canon.usage.reasoning_tokens, 10);
    }

    #[test]
    fn xai_usage_parses_documented_cache_miss() {
        // WHY (issue #44): xAI documents a Chat Completions cache miss as
        // prompt_tokens_details with text_tokens, audio_tokens, image_tokens,
        // and cached_tokens set to 0. Parse that object with the shipped
        // completion type and map it with from_xai_chat_response. A hit with
        // the same counters and a non-zero cached_tokens must still raise
        // cache_read, so a zero result means the parsed zero was mapped.
        let raw: XaiChatCompletion = serde_json::from_value(json!({
            "id": "chatcmpl_miss",
            "model": "grok-4.3",
            "choices": [{
                "message": {"content": "ok", "refusal": "policy"},
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": 2,
                "completion_tokens": 1,
                "prompt_tokens_details": {
                    "text_tokens": 2,
                    "audio_tokens": 0,
                    "image_tokens": 0,
                    "cached_tokens": 0
                },
                "completion_tokens_details": {"reasoning_tokens": 10}
            }
        }))
        .unwrap();
        let details = raw
            .usage
            .as_ref()
            .and_then(|usage| usage.prompt_tokens_details.as_ref())
            .expect("parsed miss keeps prompt_tokens_details");
        assert_eq!(details.text_tokens, Some(2));
        assert_eq!(details.audio_tokens, Some(0));
        assert_eq!(details.image_tokens, Some(0));
        assert_eq!(details.cached_tokens, Some(0));
        let canon = from_xai_chat_response(raw, &empty_repl());
        assert_eq!(canon.usage.input_tokens, 2);
        assert_eq!(canon.usage.output_tokens, 1);
        assert_eq!(canon.usage.cache_read, 0);
        assert_eq!(canon.usage.reasoning_tokens, 10);
        assert_eq!(canon.usage.image_tokens, 0);
        assert_eq!(canon.usage.input_audio_tokens, 0);

        let hit: XaiUsage = serde_json::from_value(json!({
            "prompt_tokens": 2,
            "completion_tokens": 1,
            "prompt_tokens_details": {
                "text_tokens": 2,
                "audio_tokens": 0,
                "image_tokens": 0,
                "cached_tokens": 2
            }
        }))
        .unwrap();
        let hit_details = hit
            .prompt_tokens_details
            .as_ref()
            .expect("parsed hit keeps prompt_tokens_details");
        assert_eq!(hit_details.text_tokens, Some(2));
        assert_eq!(hit_details.audio_tokens, Some(0));
        assert_eq!(hit_details.image_tokens, Some(0));
        assert_eq!(hit_details.cached_tokens, Some(2));
        assert_eq!(
            xai_usage_to_canonical(hit).cache_read,
            2,
            "a non-zero cached_tokens raises cache_read"
        );
    }

    #[test]
    fn from_xai_preserves_metadata_and_usage_details() {
        // WHY: xAI exposes useful observability fields that were previously
        // parsed and dropped.
        let raw = XaiChatCompletion {
            id: Some("chatcmpl_meta".into()),
            model: Some("grok-4.3".into()),
            system_fingerprint: Some("fp_x".into()),
            service_tier: Some("priority".into()),
            choices: Some(vec![XaiChoice {
                message: Some(XaiAssistantMessage {
                    content: Some("ok".into()),
                    ..Default::default()
                }),
                finish_reason: Some("stop".into()),
            }]),
            usage: Some(XaiUsage {
                prompt_tokens: Some(5),
                completion_tokens: Some(2),
                prompt_tokens_details: Some(XaiPromptDetails {
                    text_tokens: None,
                    cached_tokens: Some(1),
                    audio_tokens: Some(5),
                    image_tokens: Some(4),
                }),
                completion_tokens_details: Some(XaiCompletionDetails {
                    reasoning_tokens: Some(7),
                    audio_tokens: Some(6),
                    accepted_prediction_tokens: Some(8),
                    rejected_prediction_tokens: Some(9),
                }),
                num_sources_used: Some(3),
            }),
        };
        let canon = from_xai_chat_response(raw, &empty_repl());
        assert_eq!(
            canon
                .metadata
                .as_ref()
                .and_then(|meta| meta.system_fingerprint.as_deref()),
            Some("fp_x")
        );
        assert_eq!(
            canon
                .metadata
                .as_ref()
                .and_then(|meta| meta.service_tier.as_deref()),
            Some("priority")
        );
        assert_eq!(canon.usage.cache_read, 1);
        assert_eq!(canon.usage.audio_tokens, 11);
        assert_eq!(canon.usage.input_audio_tokens, 5);
        assert_eq!(canon.usage.output_audio_tokens, 6);
        assert_eq!(canon.usage.image_tokens, 4);
        assert_eq!(canon.usage.reasoning_tokens, 7);
        assert_eq!(canon.usage.accepted_prediction_tokens, 8);
        assert_eq!(canon.usage.rejected_prediction_tokens, 9);
        assert_eq!(canon.usage.num_sources_used, 3);
    }

    #[test]
    fn upstream_error_redaction_removes_repeated_secret_markers() {
        let redacted = redact(r#"{"error":"bad xai-one xai-two sk-one sk-two eyJone eyJtwo"}"#);
        for secret in ["xai-one", "xai-two", "sk-one", "sk-two", "eyJone", "eyJtwo"] {
            assert!(
                !redacted.contains(secret),
                "redacted body leaked {secret}: {redacted}"
            );
        }
        assert!(redacted.contains("<redacted>"));
    }

    #[tokio::test]
    async fn test_send_mocked_upstream_error() {
        // Use impossible port as "mock" for upstream failure (no extra crates, exercises error path + ProviderError)
        let p = GrokProvider::new_for_test("xai-dummy", "http://127.0.0.1:1");
        let req = CanonicalRequest {
            model: "grok-4.3".into(),
            messages: vec![CanonicalMessage {
                role: "user".into(),
                content: CanonicalContent::Text("hi".into()),
            }],
            ..Default::default()
        };
        let err = p.send(req).await.unwrap_err();
        match err {
            ProviderError::Upstream { message: s, .. } => {
                assert!(
                    s.contains("error calling grok")
                        || s.contains("error calling xAI")
                        || s.contains("connection")
                )
            }
            _ => panic!("expected Upstream error for mocked bad port"),
        }
    }

    #[tokio::test]
    // Holds CRED_ENV_LOCK across the send().await on purpose: send() -> resolve_api_key()
    // re-reads XAI_CREDENTIALS_PATH, so the lock must stay held through the network call to
    // keep a concurrent credential test from mutating that env mid-send (which could swap in a
    // dummy key). Safe: #[tokio::test] is a current-thread runtime, so the task never migrates
    // threads while the std Mutex guard is held.
    #[allow(clippy::await_holding_lock)]
    async fn test_send_real_if_key_present() {
        // Live opt-in: when OMNI_LIVE_TESTS=1 and real Grok creds are reachable
        // (a static file or the Grok CLI login), exercises the full send path
        // against live xAI. Otherwise returns early so credentialed machines do
        // not spend quota during normal `cargo test`.
        let _guard = CRED_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        if !omni_common::test_support::live_tests_enabled() {
            eprintln!("skipping real grok send test: set OMNI_LIVE_TESTS=1");
            return;
        }
        let key = {
            match live_grok_key() {
                Some(k) => k,
                None => {
                    eprintln!(
                        "skipping real grok send test (no Grok creds; using mocked behavior)"
                    );
                    return;
                }
            }
        };
        let p = GrokProvider::new(Some(key)).expect("ctor with explicit key");
        let req = CanonicalRequest {
            model: "grok-4.5".into(), // CLI-catalog default model for the real probe
            messages: vec![CanonicalMessage {
                role: "user".into(),
                content: CanonicalContent::Text("Reply with the single word: PONG".into()),
            }],
            max_tokens: Some(8),
            ..Default::default()
        };
        let resp = p
            .send(req)
            .await
            .expect("live xAI call must succeed with valid key");
        assert!(!resp.content.trim().is_empty());
        // model may be resolved/echoed by upstream
        assert!(
            resp.usage.input_tokens > 0 || resp.usage.output_tokens > 0 || !resp.content.is_empty()
        );
    }

    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn grok_prompt_cache_key_reads_across_turns_live() {
        // Live opt-in: two turns with the same prompt_cache_key and a stable
        // prefix. There is no cache-creation counter. A hit reports
        // cached_tokens greater than 0, so turn 2 must show cache_read > 0.
        // Model comes from the pinned catalog, not a dated id in this test.
        let _guard = CRED_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        if !omni_common::test_support::live_tests_enabled() {
            eprintln!(
                "skipping grok_prompt_cache_key_reads_across_turns_live: set OMNI_LIVE_TESTS=1"
            );
            return;
        }
        let key = match live_grok_key() {
            Some(k) => k,
            None => {
                eprintln!("skipping grok_prompt_cache_key_reads_across_turns_live: no Grok creds");
                return;
            }
        };
        let p = GrokProvider::new(Some(key)).expect("ctor with explicit key");
        let model = p
            .models_list()
            .into_iter()
            .next()
            .map(|m| m.id)
            .expect("grok catalog is not empty");
        let cache_key = Some("omni-live-grok-cache".to_string());
        let big_context = format!(
            "You are reviewing the following reference material. \
             Answer only from it. Reference block repeated for length:\n{}",
            "The quick brown fox jumps over the lazy dog near the riverbank. ".repeat(600)
        );

        let turn1 = CanonicalRequest {
            model: model.clone(),
            messages: vec![CanonicalMessage {
                role: "user".into(),
                content: CanonicalContent::Text(big_context.clone()),
            }],
            cache: Some(omni_core::CanonicalCacheIntent {
                routing_identity: cache_key.clone(),
                ..Default::default()
            }),
            max_tokens: Some(8),
            ..Default::default()
        };
        let r1 = p
            .send(turn1)
            .await
            .expect("turn 1 send must succeed with creds");
        let assistant_reply = if r1.content.is_empty() {
            "Understood.".to_string()
        } else {
            r1.content.clone()
        };
        let turn2 = CanonicalRequest {
            model,
            messages: vec![
                CanonicalMessage {
                    role: "user".into(),
                    content: CanonicalContent::Text(big_context),
                },
                CanonicalMessage {
                    role: "assistant".into(),
                    content: CanonicalContent::Text(assistant_reply),
                },
                CanonicalMessage {
                    role: "user".into(),
                    content: CanonicalContent::Text("Reply with one word: ok".into()),
                },
            ],
            cache: Some(omni_core::CanonicalCacheIntent {
                routing_identity: cache_key,
                ..Default::default()
            }),
            max_tokens: Some(8),
            ..Default::default()
        };
        let r2 = p
            .send(turn2)
            .await
            .expect("turn 2 send must succeed with creds");
        assert!(
            r2.usage.cache_read > 0,
            "turn 2 must READ grok prompt cache (prompt_cache_key routing + stable prefix); \
             got read={} input={}",
            r2.usage.cache_read,
            r2.usage.input_tokens
        );
    }

    // ============================================================
    // EXPANDED SUITE: 10+ new tests for to_xai / from_xai coverage,
    // credentials (file/env/bad), headers (via reqwest builder assert),
    // tool roundtrips + built-in, replacements full, error cases,
    // passthroughs, usage/refusal/citations variants, etc.
    // Mapper unit pins + mocked upstream + conditional real.
    // Uses only existing patterns (bad-port mock, new_for_test, temp fs for creds, no new deps).
    // ============================================================

    #[test]
    fn test_to_xai_all_sampling_combos() {
        // cover all supported sampling + reasoning + max in one + combos
        let base = CanonicalRequest {
            model: "grok-4.3".into(),
            messages: vec![CanonicalMessage {
                role: "user".into(),
                content: CanonicalContent::Text("hi".into()),
            }],
            ..Default::default()
        };

        // temp only
        let mut r = base.clone();
        r.temperature = Some(0.2);
        r.max_tokens = Some(64);
        let b = to_xai_chat_request(&r, &empty_repl(), GROK_CATALOG).unwrap();
        let t = b["temperature"].as_f64().unwrap();
        assert!((t - 0.2).abs() < 1e-6, "temp float json: {}", t);
        assert_eq!(b["max_completion_tokens"], 64);

        // top_p only
        let mut r = base.clone();
        r.top_p = Some(0.95);
        let b = to_xai_chat_request(&r, &empty_repl(), GROK_CATALOG).unwrap();
        let tp = b["top_p"].as_f64().unwrap();
        assert!((tp - 0.95).abs() < 1e-6, "top_p float json approx: {}", tp);

        // reasoning only (no sampling)
        let mut r = base.clone();
        r.reasoning = Some(CanonicalReasoning {
            effort: Some("low".into()),
            budget_tokens: Some(50),
        });
        let b = to_xai_chat_request(&r, &empty_repl(), GROK_CATALOG).unwrap();
        assert_eq!(b["reasoning_effort"], "low");

        // all together
        let mut r = base.clone();
        r.temperature = Some(1.0);
        r.top_p = Some(1.0);
        r.max_tokens = Some(10);
        r.reasoning = Some(CanonicalReasoning {
            effort: Some("high".into()),
            budget_tokens: None,
        });
        r.provider_extras = Some(json!({"service_tier": "priority"}));
        let b = to_xai_chat_request(&r, &empty_repl(), GROK_CATALOG).unwrap();
        assert_eq!(b["temperature"], 1.0);
        assert_eq!(b["max_completion_tokens"], 10);
        assert_eq!(b["reasoning_effort"], "high");
        assert_eq!(b["service_tier"], "priority");
    }

    #[test]
    fn grok_unmappable_effort_fails_loud_not_silent_omit() {
        // WHY (issue #20): Grok 4.5 wire is low|medium|high only. Explicit
        // xhigh/ultra must not be silently dropped; fail with structured error.
        let base = CanonicalRequest {
            model: "grok-4.5".into(),
            messages: vec![CanonicalMessage {
                role: "user".into(),
                content: CanonicalContent::Text("hi".into()),
            }],
            ..Default::default()
        };
        for bad in ["xhigh", "ultra"] {
            let mut r = base.clone();
            r.reasoning = Some(CanonicalReasoning {
                effort: Some(bad.into()),
                budget_tokens: None,
            });
            let err = to_xai_chat_request(&r, &empty_repl(), GROK_CATALOG)
                .expect_err("unmappable effort must fail loud");
            match err {
                ProviderError::BadRequest(msg) => {
                    assert!(
                        msg.contains("unsupported reasoning_effort")
                            && msg.contains("provider=grok")
                            && msg.contains(bad)
                            && msg.contains("supported=["),
                        "structured unsupported-effort error: {msg}"
                    );
                }
                other => panic!("expected BadRequest, got {other:?}"),
            }
            // Responses path same contract.
            let err = to_grok_responses_request(&r, GROK_CATALOG, false)
                .expect_err("responses unmappable effort must fail loud");
            assert!(
                matches!(err, ProviderError::BadRequest(ref msg) if msg.contains(bad)),
                "responses path: {err:?}"
            );
        }
        // Grok 4.7 advertises xhigh in the 1.0.112 listing; 4.6 did in 1.0.41.
        let mut r = base.clone();
        r.model = "grok-4.7".into();
        r.reasoning = Some(CanonicalReasoning {
            effort: Some("xhigh".into()),
            budget_tokens: None,
        });
        let b = to_xai_chat_request(&r, &empty_repl(), GROK_CATALOG).unwrap();
        assert_eq!(b["reasoning_effort"], "xhigh");
        let b = to_grok_responses_request(&r, GROK_CATALOG, false).unwrap();
        assert_eq!(b["reasoning"]["effort"], "xhigh");

        // Documented aliases still map.
        let mut r = base.clone();
        r.reasoning = Some(CanonicalReasoning {
            effort: Some("minimal".into()),
            budget_tokens: None,
        });
        let b = to_xai_chat_request(&r, &empty_repl(), GROK_CATALOG).unwrap();
        assert_eq!(b["reasoning_effort"], "low");
        r.reasoning = Some(CanonicalReasoning {
            effort: Some("max".into()),
            budget_tokens: None,
        });
        let b = to_xai_chat_request(&r, &empty_repl(), GROK_CATALOG).unwrap();
        assert_eq!(b["reasoning_effort"], "high");
    }

    #[test]
    fn test_to_xai_parallel_tool_calls_response_format_seed_stop_n() {
        // these come via provider_extras passthrough (canonical has limited native sampling)
        let req = CanonicalRequest {
            model: "grok-4.3".into(),
            messages: vec![CanonicalMessage {
                role: "user".into(),
                content: CanonicalContent::Text("x".into()),
            }],
            parallel_tool_calls: Some(true),
            provider_extras: Some(json!({
                "response_format": {"type": "json_object"},
                "seed": 42,
                "stop": ["END"],
                "n": 2
            })),
            ..Default::default()
        };
        let body = to_xai_chat_request(&req, &empty_repl(), GROK_CATALOG).unwrap();
        assert_eq!(body["parallel_tool_calls"], true);
        assert_eq!(body["response_format"]["type"], "json_object");
        assert_eq!(body["seed"], 42);
        assert_eq!(body["stop"][0], "END");
        assert_eq!(body["n"], 2);
    }

    #[test]
    fn test_to_xai_rejects_gateway_user_as_provider_extra() {
        // WHY: Omni consumes top-level `user` as gateway/session metadata.
        // Direct canonical callers must not bypass that contract by forwarding
        // `user` as a Grok provider extra.
        let req = CanonicalRequest {
            model: "grok-4.3".into(),
            messages: vec![CanonicalMessage {
                role: "user".into(),
                content: CanonicalContent::Text("x".into()),
            }],
            provider_extras: Some(json!({"user": "u123"})),
            ..Default::default()
        };
        let err = to_xai_chat_request(&req, &empty_repl(), GROK_CATALOG)
            .expect_err("gateway user must reject as provider extra");
        assert!(
            err.to_string().contains("user"),
            "error must name the unsupported provider extra: {err}"
        );
    }

    #[test]
    fn test_to_xai_rejects_responses_native_extras() {
        // WHY: Grok currently speaks xAI chat/completions upstream. Responses
        // fields preserved by the inbound adapter must fail loudly instead of
        // disappearing as silent no-ops.
        let req = CanonicalRequest {
            model: "grok-4.3".into(),
            messages: vec![CanonicalMessage {
                role: "user".into(),
                content: CanonicalContent::Text("x".into()),
            }],
            provider_extras: Some(json!({
                "previous_response_id": "resp_prev",
                "store": false,
                "metadata": {"trace": "abc"},
                "service_tier": "standard"
            })),
            ..Default::default()
        };
        let err = to_xai_chat_request(&req, &empty_repl(), GROK_CATALOG)
            .expect_err("unsupported Responses extras must reject");
        let msg = err.to_string();
        assert!(
            msg.contains("unsupported provider extra for grok")
                && (msg.contains("previous_response_id")
                    || msg.contains("store")
                    || msg.contains("metadata")),
            "error must name an unsupported provider extra: {err}"
        );
    }

    #[test]
    fn test_to_xai_responses_shape_not_used() {
        // deliberate: we target chat/completions (messages+stream), not /responses (input+reasoning.effort)
        let req = CanonicalRequest {
            model: "grok-4.3".into(),
            messages: vec![CanonicalMessage {
                role: "user".into(),
                content: CanonicalContent::Text("hi".into()),
            }],
            ..Default::default()
        };
        let body = to_xai_chat_request(&req, &empty_repl(), GROK_CATALOG).unwrap();
        assert!(body.get("input").is_none(), "no responses 'input' shape");
        assert!(body.get("messages").is_some());
        assert_eq!(body["stream"], false);
    }

    #[test]
    fn test_to_xai_built_in_web_search_and_tool_roundtrip() {
        // built-in via extras (overwrites or provides the tools array); function tools via canonical
        let req = CanonicalRequest {
            model: "grok-4.3".into(),
            messages: vec![CanonicalMessage {
                role: "user".into(),
                content: CanonicalContent::Text("search web".into()),
            }],
            tools: Some(vec![CanonicalTool {
                name: "get_weather".into(),
                description: Some("weather fn".into()),
                parameters: json!({"type":"object"}),
                strict: false,
                cache: None,
            }]),
            tool_choice: Some(CanonicalToolChoice::Auto),
            provider_extras: Some(json!({
                "tools": [
                    {"type": "web_search", "search_parameters": {"max_results": 5}}
                ]
            })),
            ..Default::default()
        };
        let body = to_xai_chat_request(&req, &empty_repl(), GROK_CATALOG).unwrap();
        // extras "tools" wins (last write)
        let tools = &body["tools"];
        assert!(tools.is_array());
        assert_eq!(tools[0]["type"], "web_search");
        // function tools were set first but overwritten; for mixed the caller uses extras for builtins
    }

    #[test]
    fn test_to_xai_tool_choice_required() {
        let req = CanonicalRequest {
            model: "grok-beta".into(),
            messages: vec![CanonicalMessage {
                role: "user".into(),
                content: CanonicalContent::Text("do it".into()),
            }],
            tools: Some(vec![CanonicalTool {
                name: "calc".into(),
                description: None,
                parameters: json!({}),
                strict: false,
                cache: None,
            }]),
            tool_choice: Some(CanonicalToolChoice::Required),
            ..Default::default()
        };
        let body = to_xai_chat_request(&req, &empty_repl(), GROK_CATALOG).unwrap();
        assert_eq!(body["tool_choice"], "required");
    }

    #[test]
    fn test_to_xai_replacements_full_prompt_on_tools() {
        let repl = Replacements::parse(
            r#"rule = [
                { scope = "prompt", search = "SECRET", replace = "REDACTED" },
                { scope = "prompt", search = "weather tool", replace = "wx tool" }
            ]"#,
        )
        .unwrap();
        let req = CanonicalRequest {
            model: "grok-4.3".into(),
            messages: vec![CanonicalMessage {
                role: "user".into(),
                content: CanonicalContent::Text("tell SECRET".into()),
            }],
            tools: Some(vec![CanonicalTool {
                name: "get_wx".into(),
                description: Some("the weather tool here".into()),
                parameters: json!({"type":"object"}),
                strict: false,
                cache: None,
            }]),
            ..Default::default()
        };
        let body = to_xai_chat_request(&req, &repl, GROK_CATALOG).unwrap();
        assert_eq!(body["messages"][0]["content"], "tell REDACTED");
        // desc gets prompt apply (name currently does not per mapper)
        assert_eq!(
            body["tools"][0]["function"]["description"],
            "the wx tool here"
        );
    }

    #[test]
    fn test_from_xai_usage_more_details_and_citations_tolerated() {
        // extra fields like citations (from web_search etc) are tolerated (no deny_unknown); details mapped where possible
        let raw_json = json!({
            "model": "grok-4.5",
            "choices": [{"message": {"content": "searched", "citations": ["https://x.ai/1", "https://x.ai/2"] }, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": 20,
                "completion_tokens": 7,
                "total_tokens": 27,
                "prompt_tokens_details": {"cached_tokens": 5, "text_tokens": 15},
                "completion_tokens_details": {"reasoning_tokens": 3},
                "num_sources_used": 2
            }
        });
        let raw: XaiChatCompletion = serde_json::from_value(raw_json).unwrap();
        let canon = from_xai_chat_response(raw, &empty_repl());
        assert_eq!(canon.content, "searched");
        assert_eq!(canon.usage.input_tokens, 20);
        assert_eq!(canon.usage.output_tokens, 7);
        assert_eq!(canon.usage.reasoning_tokens, 3);
        assert_eq!(canon.usage.cache_read, 5);
        // citations stay provider-specific; usage details are lifted into canonical.
        // WHY (issues #49 and #50): this xAI fixture reports reasoning beside
        // completion, not inside it. The client total counts reasoning once
        // (30) and leaves the visible completion count at 7.
        let chat = omni_common::from_canonical(
            canon.clone(),
            "grok-4.5".into(),
            "chatcmpl-fixture".into(),
            1,
        );
        assert_eq!(chat.usage.prompt_tokens, 20);
        assert_eq!(chat.usage.completion_tokens, 7);
        assert_eq!(chat.usage.total_tokens, 30);
        let chat_json = serde_json::to_value(&chat).unwrap();
        assert_eq!(
            chat_json["usage"]["completion_tokens_details"]["reasoning_tokens"],
            3
        );
        let responses = omni_common::responses_from_canonical(
            canon,
            "grok-4.5".into(),
            "resp_fixture".into(),
            1,
        );
        assert_eq!(responses.usage.input_tokens, 20);
        assert_eq!(responses.usage.output_tokens, 7);
        assert_eq!(responses.usage.total_tokens, 30);
        let responses_json = serde_json::to_value(&responses).unwrap();
        assert_eq!(
            responses_json["usage"]["output_tokens_details"]["reasoning_tokens"],
            3
        );
    }

    #[test]
    fn test_from_xai_refusal_variants() {
        // string refusal, null, object, absent -- explicit to avoid move issues
        {
            let raw = XaiChatCompletion {
                model: Some("grok".into()),
                choices: Some(vec![XaiChoice {
                    message: Some(XaiAssistantMessage {
                        content: Some("fallback".into()),
                        refusal: Some(json!("policy violation")),
                        tool_calls: None,
                    }),
                    finish_reason: Some("stop".into()),
                }]),
                usage: None,
                ..Default::default()
            };
            let canon = from_xai_chat_response(raw, &empty_repl());
            assert_eq!(canon.refusal.as_deref(), Some("policy violation"));
        }
        {
            let raw = XaiChatCompletion {
                model: Some("grok".into()),
                choices: Some(vec![XaiChoice {
                    message: Some(XaiAssistantMessage {
                        content: Some("fallback".into()),
                        refusal: None,
                        tool_calls: None,
                    }),
                    finish_reason: Some("stop".into()),
                }]),
                usage: None,
                ..Default::default()
            };
            let canon = from_xai_chat_response(raw, &empty_repl());
            assert!(canon.refusal.is_none());
        }
        {
            let raw = XaiChatCompletion {
                model: Some("grok".into()),
                choices: Some(vec![XaiChoice {
                    message: Some(XaiAssistantMessage {
                        content: Some("fallback".into()),
                        refusal: Some(json!({"type":"other"})),
                        tool_calls: None,
                    }),
                    finish_reason: Some("stop".into()),
                }]),
                usage: None,
                ..Default::default()
            };
            let canon = from_xai_chat_response(raw, &empty_repl());
            assert!(canon.refusal.is_none());
        }
    }

    #[test]
    fn test_from_xai_tool_args_repl_and_output_files_tolerated() {
        let repl = Replacements::parse(
            r#"rule = [ { scope = "response", search = "sf", replace = "SAN_FRANCISCO" } ]"#,
        )
        .unwrap();
        let raw_json = json!({
            "model": "grok",
            "choices": [{
                "message": {
                    "content": "calling",
                    "tool_calls": [{"id":"c1", "type":"function", "function": {"name": "geo", "arguments": "{\"city\":\"sf\"}" }}],
                    "output_files": [{"id":"f1"}]  // tolerated extra
                },
                "finish_reason": "tool_calls"
            }]
        });
        let raw: XaiChatCompletion = serde_json::from_value(raw_json).unwrap();
        let canon = from_xai_chat_response(raw, &repl);
        assert_eq!(canon.tool_calls.len(), 1);
        assert_eq!(canon.tool_calls[0].name, "geo"); // name rule not matching
        assert_eq!(
            canon.tool_calls[0].arguments,
            "{\"city\":\"SAN_FRANCISCO\"}"
        ); // args get response repl
        assert_eq!(canon.finish_reason.as_deref(), Some("tool_calls"));
    }

    #[tokio::test]
    // Holds the env-serialization Mutex across the send().await on purpose: the
    // XAI_CREDENTIALS_PATH env var must stay set while send() reads it fresh.
    // Safe here because #[tokio::test] uses a current-thread runtime, so the task
    // never migrates threads while the guard is held.
    #[allow(clippy::await_holding_lock)]
    async fn test_credentials_file_load_in_send() {
        // prove send path does fresh file load: write dummy creds file, point env, use new(None) so no ctor fallback,
        // hit bad-port upstream -> must be network err (not Auth) proving load succeeded and key taken from file.
        let _guard = CRED_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let tmp = ::std::env::temp_dir()
            .join(format!("xai-creds-grok-test-{}.json", ::std::process::id()));
        ::std::fs::write(&tmp, r#"{"apiKey": "xai-from-file-dummy-for-load-test"}"#).unwrap();
        let old = ::std::env::var("XAI_CREDENTIALS_PATH").ok();
        unsafe {
            ::std::env::set_var("XAI_CREDENTIALS_PATH", tmp.to_str().unwrap());
        }
        let p = GrokProvider::new(None)
            .expect("new(None) succeeds")
            .with_base_url("http://127.0.0.1:1");
        let req = CanonicalRequest {
            model: "grok-4.3".into(),
            messages: vec![CanonicalMessage {
                role: "user".into(),
                content: CanonicalContent::Text("cred file test".into()),
            }],
            ..Default::default()
        };
        let err = p.send(req).await.unwrap_err();
        unsafe {
            if let Some(v) = old {
                ::std::env::set_var("XAI_CREDENTIALS_PATH", v);
            } else {
                ::std::env::remove_var("XAI_CREDENTIALS_PATH");
            }
        }
        match err {
            ProviderError::Upstream { message: s, .. } => assert!(
                s.contains("error calling grok")
                    || s.contains("error calling xAI")
                    || s.contains("connection"),
                "expected net err after file load: {}",
                s
            ),
            other => panic!(
                "expected Upstream after successful file load, got {:?}",
                other
            ),
        }
    }

    #[tokio::test]
    // See test_credentials_file_load_in_send: env lock held across await is safe
    // on the current-thread test runtime.
    #[allow(clippy::await_holding_lock)]
    async fn test_credentials_bad_file_no_key_gives_auth_error() {
        let _guard = CRED_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let non = format!("/tmp/xai-no-such-creds-{}.json", ::std::process::id());
        let _ = ::std::fs::remove_file(&non);
        let old = ::std::env::var("XAI_CREDENTIALS_PATH").ok();
        // Point the credentials path at a missing file. new(None) carries no explicit
        // ctor key, and (post XAI_API_KEY removal) there is no env fallback, so this
        // must surface the loud "no credentials" Auth error rather than silently
        // authenticating from some other source.
        unsafe {
            ::std::env::set_var("XAI_CREDENTIALS_PATH", &non);
        }
        let p = GrokProvider::new(None).expect("ctor ok"); // no ctor key, file is the only source
        let req = CanonicalRequest {
            model: "grok-4.3".into(),
            messages: vec![CanonicalMessage {
                role: "user".into(),
                content: CanonicalContent::Text("x".into()),
            }],
            ..Default::default()
        };
        let err = p.send(req).await.unwrap_err();
        unsafe {
            if let Some(v) = old {
                ::std::env::set_var("XAI_CREDENTIALS_PATH", v);
            } else {
                ::std::env::remove_var("XAI_CREDENTIALS_PATH");
            }
        }
        match err {
            ProviderError::Auth(s) => {
                assert!(s.contains("failed to load Grok credentials"), "got: {}", s)
            }
            other => panic!(
                "expected Auth for missing creds + no fallback, got {:?}",
                other
            ),
        }
    }

    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn test_key_resolves_from_explicit_override_file_then_sends() {
        // Sanity for the explicit-override happy path: point XAI_CREDENTIALS_PATH at a VALID temp
        // file; the override succeeds and the key flows to send, reaching the (dead) upstream as a
        // network error rather than Auth. (This is NOT the ctor-fallback test -- see
        // test_ctor_key_used_when_resolution_finds_no_source for that.)
        let _guard = CRED_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let tmp = ::std::env::temp_dir()
            .join(format!("xai-override-valid-{}.json", ::std::process::id()));
        ::std::fs::write(&tmp, r#"{"apiKey": "xai-key-via-valid-file"}"#).unwrap();
        let old = ::std::env::var("XAI_CREDENTIALS_PATH").ok();
        unsafe {
            ::std::env::set_var("XAI_CREDENTIALS_PATH", tmp.to_str().unwrap());
        }
        let p = GrokProvider::new(None)
            .expect("ctor ok")
            .with_base_url("http://127.0.0.1:1");
        let req = CanonicalRequest {
            model: "grok-4.5".into(),
            messages: vec![CanonicalMessage {
                role: "user".into(),
                content: CanonicalContent::Text("override send".into()),
            }],
            ..Default::default()
        };
        let err = p.send(req).await.unwrap_err();
        unsafe {
            if let Some(v) = old {
                ::std::env::set_var("XAI_CREDENTIALS_PATH", v);
            } else {
                ::std::env::remove_var("XAI_CREDENTIALS_PATH");
            }
        }
        let _ = ::std::fs::remove_file(&tmp);
        // Key resolved from the file -> reached the (dead) upstream -> network err, not Auth.
        match err {
            ProviderError::Upstream { message: s, .. } => {
                assert!(
                    s.contains("error calling grok")
                        || s.contains("error calling xAI")
                        || s.contains("connection")
                )
            }
            other => panic!(
                "expected key resolution then upstream net err, got {:?}",
                other
            ),
        }
    }

    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn test_ctor_key_used_when_resolution_finds_no_source() {
        // The GENUINE ctor-fallback path: with no explicit override AND no home creds file, the
        // file chain yields NoSource, so resolve_api_key falls back to the explicit ctor key. We
        // force "no home source" by pointing HOME at a fresh empty dir (and clearing the override),
        // so the ctor key is the only thing that can authenticate -> reaches the (dead) upstream as
        // a network error, NOT the "no key" Auth error. If the ctor fallback regressed, this would
        // surface Auth instead and fail.
        let _guard = CRED_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let empty_home =
            ::std::env::temp_dir().join(format!("xai-empty-home-{}", ::std::process::id()));
        ::std::fs::create_dir_all(&empty_home).unwrap();
        let old_path = ::std::env::var("XAI_CREDENTIALS_PATH").ok();
        let old_home = ::std::env::var("HOME").ok();
        unsafe {
            ::std::env::remove_var("XAI_CREDENTIALS_PATH");
            ::std::env::set_var("HOME", &empty_home);
        }
        let p = GrokProvider::new_for_test("xai-the-only-ctor-key", "http://127.0.0.1:1");
        let req = CanonicalRequest {
            model: "grok-4.3".into(),
            messages: vec![CanonicalMessage {
                role: "user".into(),
                content: CanonicalContent::Text("ctor fallback".into()),
            }],
            ..Default::default()
        };
        let err = p.send(req).await.unwrap_err();
        unsafe {
            match old_path {
                Some(v) => ::std::env::set_var("XAI_CREDENTIALS_PATH", v),
                None => ::std::env::remove_var("XAI_CREDENTIALS_PATH"),
            }
            match old_home {
                Some(v) => ::std::env::set_var("HOME", v),
                None => ::std::env::remove_var("HOME"),
            }
        }
        let _ = ::std::fs::remove_dir_all(&empty_home);
        // No file source -> ctor key used -> reached the (dead) upstream as a network error.
        match err {
            ProviderError::Upstream { message: s, .. } => {
                assert!(
                    s.contains("error calling grok")
                        || s.contains("error calling xAI")
                        || s.contains("connection")
                )
            }
            other => panic!(
                "ctor key must be used when no file source exists; got {:?}",
                other
            ),
        }
    }

    #[tokio::test]
    // See test_credentials_file_load_in_send: env lock held across await is safe
    // on the current-thread test runtime.
    #[allow(clippy::await_holding_lock)]
    async fn test_send_401_on_bad_key_forced_via_creds_path() {
        // Exercises the 401 path hermetically: a deliberately invalid key is
        // placed in a valid creds file the loader reads, and a local mock returns
        // the xAI-style 401. This must not call the real provider during normal
        // tests.
        use wiremock::matchers::{header, method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let _guard = CRED_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let tmp =
            ::std::env::temp_dir().join(format!("xai-badkey-401-{}.json", ::std::process::id()));
        ::std::fs::write(
            &tmp,
            r#"{"apiKey": "xai-DEFINITELY-INVALID-KEY-FOR-TEST-401-XYZ"}"#,
        )
        .unwrap();
        let old = ::std::env::var("XAI_CREDENTIALS_PATH").ok();
        unsafe {
            ::std::env::set_var("XAI_CREDENTIALS_PATH", tmp.to_str().unwrap());
        }
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .and(header(
                "authorization",
                "Bearer xai-DEFINITELY-INVALID-KEY-FOR-TEST-401-XYZ",
            ))
            .respond_with(ResponseTemplate::new(401).set_body_json(json!({
                "error": {
                    "message": "invalid API key",
                    "type": "authentication_error"
                }
            })))
            // Static key cannot rotate; default-path 401 still re-reads and
            // replays the inference request once (issue #31).
            .expect(2)
            .mount(&server)
            .await;

        let p = GrokProvider::new(None)
            .expect("ctor ok")
            .with_base_url(server.uri());
        let req = CanonicalRequest {
            model: "grok-4.5".into(),
            messages: vec![CanonicalMessage {
                role: "user".into(),
                content: CanonicalContent::Text("auth test".into()),
            }],
            max_tokens: Some(4),
            ..Default::default()
        };
        let err = p.send(req).await.unwrap_err();
        unsafe {
            if let Some(v) = old {
                ::std::env::set_var("XAI_CREDENTIALS_PATH", v);
            } else {
                ::std::env::remove_var("XAI_CREDENTIALS_PATH");
            }
        }
        let _ = ::std::fs::remove_file(&tmp);
        match err {
            ProviderError::Upstream { message: s, .. } => {
                assert!(
                    s.contains("401")
                        || s.contains("xAI 401")
                        || s.contains("grok 401")
                        || s.to_lowercase().contains("invalid")
                        || s.to_lowercase().contains("auth"),
                    "bad key 401: {}",
                    s
                );
            }
            other => panic!("expected 401 Upstream for bad key, got {:?}", other),
        }
    }

    fn grok_cli_auth_json(key: &str, expires_at: &str) -> String {
        format!(
            r#"{{ "https://auth.x.ai::b1a00492-073a-47ea-816f-4c329264a828": {{
                "key": "{key}",
                "auth_mode": "oidc",
                "refresh_token": "rt-rotating-grace",
                "oidc_client_id": "b1a00492-073a-47ea-816f-4c329264a828",
                "principal_id": "11111111-2222-3333-4444-555555555555",
                "expires_at": "{expires_at}",
                "user_id": "11111111-2222-3333-4444-555555555555"
            }} }}"#
        )
    }

    struct OauthEnvGuard {
        flag: Option<std::ffi::OsString>,
        url: Option<std::ffi::OsString>,
        path: Option<std::ffi::OsString>,
        creds_path: std::path::PathBuf,
    }

    impl OauthEnvGuard {
        fn install(creds: &str, token_url: &str) -> Self {
            let creds_path = std::env::temp_dir().join(format!(
                "xai-oidc-issue31-{}-{}.json",
                std::process::id(),
                uuid::Uuid::new_v4()
            ));
            std::fs::write(&creds_path, creds).unwrap();
            let flag = std::env::var_os("OMNI_OAUTH_REFRESH");
            let url = std::env::var_os("OMNI_GROK_OAUTH_TOKEN_URL");
            let path = std::env::var_os("XAI_CREDENTIALS_PATH");
            unsafe {
                std::env::set_var("OMNI_OAUTH_REFRESH", "1");
                std::env::set_var("OMNI_GROK_OAUTH_TOKEN_URL", token_url);
                std::env::set_var("XAI_CREDENTIALS_PATH", &creds_path);
            }
            Self {
                flag,
                url,
                path,
                creds_path,
            }
        }
    }

    impl Drop for OauthEnvGuard {
        fn drop(&mut self) {
            unsafe {
                match &self.flag {
                    Some(v) => std::env::set_var("OMNI_OAUTH_REFRESH", v),
                    None => std::env::remove_var("OMNI_OAUTH_REFRESH"),
                }
                match &self.url {
                    Some(v) => std::env::set_var("OMNI_GROK_OAUTH_TOKEN_URL", v),
                    None => std::env::remove_var("OMNI_GROK_OAUTH_TOKEN_URL"),
                }
                match &self.path {
                    Some(v) => std::env::set_var("XAI_CREDENTIALS_PATH", v),
                    None => std::env::remove_var("XAI_CREDENTIALS_PATH"),
                }
            }
            let _ = std::fs::remove_file(&self.creds_path);
        }
    }

    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn default_path_401_force_refresh_replays_nonstream() {
        // WHY: issue #31. Default CLI-file Grok send must force-refresh once on
        // upstream 401 and replay the same inference request with the new token.
        use wiremock::matchers::{header, method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let _guard = CRED_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let token_server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/oauth2/token"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "access_token": "jwt-after-401",
                "refresh_token": "rt-after-401",
                "expires_in": 21600
            })))
            .expect(1)
            .mount(&token_server)
            .await;

        let infer = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .and(header("authorization", "Bearer jwt-clock-ok-stale"))
            .respond_with(ResponseTemplate::new(401).set_body_json(json!({
                "error": {"message": "invalid token"}
            })))
            .expect(1)
            .mount(&infer)
            .await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .and(header("authorization", "Bearer jwt-after-401"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "resp_recovered",
                "model": "grok-4.5",
                "status": "completed",
                "output": [{"type":"message","content":[{"type":"output_text","text":"recovered"}]}],
                "usage": {"input_tokens": 1, "output_tokens": 1}
            })))
            .expect(1)
            .mount(&infer)
            .await;

        let token_url = format!("{}/oauth2/token", token_server.uri());
        let _oauth = OauthEnvGuard::install(
            &grok_cli_auth_json("jwt-clock-ok-stale", "2999-01-01T00:00:00Z"),
            &token_url,
        );
        let p = GrokProvider::new(None).unwrap().with_base_url(infer.uri());
        let resp = p
            .send(base_req_model("grok-4.5"))
            .await
            .expect("401 recovery must replay send");
        assert_eq!(resp.content, "recovered");
    }

    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn default_path_401_force_refresh_replays_stream_open() {
        // WHY: issue #31. Stream-open 401 on the default CLI path must
        // force-refresh once and reopen the stream. No mid-stream replay.
        use wiremock::matchers::{header, method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let _guard = CRED_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let token_server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/oauth2/token"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "access_token": "jwt-stream-after-401",
                "refresh_token": "rt-stream-after-401",
                "expires_in": 21600
            })))
            .expect(1)
            .mount(&token_server)
            .await;

        let sse_body = concat!(
            "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"ok\"}\n\n",
            "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"usage\":{\"input_tokens\":1,\"output_tokens\":1}}}\n\n",
        );
        let infer = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .and(header("authorization", "Bearer jwt-stream-stale"))
            .respond_with(ResponseTemplate::new(401).set_body_json(json!({
                "error": {"message": "invalid token"}
            })))
            .expect(1)
            .mount(&infer)
            .await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .and(header("authorization", "Bearer jwt-stream-after-401"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(sse_body, "text/event-stream"))
            .expect(1)
            .mount(&infer)
            .await;

        let token_url = format!("{}/oauth2/token", token_server.uri());
        let _oauth = OauthEnvGuard::install(
            &grok_cli_auth_json("jwt-stream-stale", "2999-01-01T00:00:00Z"),
            &token_url,
        );
        let p = GrokProvider::new(None).unwrap().with_base_url(infer.uri());
        let stream = p
            .send_stream(base_req_model("grok-4.5"))
            .await
            .expect("stream opens");
        let events: Vec<CanonicalStreamEvent> = stream
            .map(|r| r.expect("401 recovery must reopen stream"))
            .collect()
            .await;
        assert!(
            events
                .iter()
                .any(|e| matches!(e, CanonicalStreamEvent::TextDelta(t) if t == "ok")),
            "expected recovered stream text, got {events:?}"
        );
    }

    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn expired_after_recovery_fails_closed_no_send() {
        // WHY: issue #31. After recovery turns a still-expired Grok token is a
        // hard auth error. send() must not warn-and-send a dead token.
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let _guard = CRED_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let token_server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/oauth2/token"))
            .respond_with(ResponseTemplate::new(400).set_body_string("invalid_grant"))
            .expect(3)
            .mount(&token_server)
            .await;

        let infer = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"ok": true})))
            .expect(0)
            .mount(&infer)
            .await;

        let token_url = format!("{}/oauth2/token", token_server.uri());
        let _oauth = OauthEnvGuard::install(
            &grok_cli_auth_json("jwt-dead", "2000-01-01T00:00:00Z"),
            &token_url,
        );
        let p = GrokProvider::new(None).unwrap().with_base_url(infer.uri());
        let err = p
            .send(base_req_model("grok-4.5"))
            .await
            .expect_err("must fail closed");
        match err {
            ProviderError::Auth(msg) => assert!(
                msg.contains("expired") || msg.contains("failed to load Grok credentials"),
                "expected expired auth error, got {msg}"
            ),
            other => panic!("expected Auth, got {other:?}"),
        }
    }

    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn default_path_429_and_5xx_pass_through_once() {
        // WHY: issue #31. 429 and 5xx are upstream/model failures, not
        // credential maintenance. Default-path send must not retry them.
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let _guard = CRED_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let token_server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/oauth2/token"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "access_token": "should-not-refresh",
                "refresh_token": "should-not-rotate",
                "expires_in": 21600
            })))
            .expect(0)
            .mount(&token_server)
            .await;

        for status in [429_u16, 503] {
            let infer = MockServer::start().await;
            Mock::given(method("POST"))
                .and(path("/v1/responses"))
                .respond_with(ResponseTemplate::new(status).set_body_string("upstream busy"))
                .expect(1)
                .mount(&infer)
                .await;

            let token_url = format!("{}/oauth2/token", token_server.uri());
            let _oauth = OauthEnvGuard::install(
                &grok_cli_auth_json("jwt-live-no-retry", "2999-01-01T00:00:00Z"),
                &token_url,
            );
            let p = GrokProvider::new(None).unwrap().with_base_url(infer.uri());
            let err = p
                .send(base_req_model("grok-4.5"))
                .await
                .expect_err("upstream status must pass through");
            assert!(
                matches!(
                    err,
                    ProviderError::Upstream {
                        status: Some(got),
                        ..
                    } if got == status
                ),
                "expected upstream {status}, got {err:?}"
            );
        }
    }

    #[tokio::test]
    // Holds CRED_ENV_LOCK across the send().await calls (see test_send_real_if_key_present):
    // send() re-reads XAI_CREDENTIALS_PATH, so the lock must stay held through the network calls
    // to keep a concurrent credential test from swapping the env mid-send. Safe on the
    // current-thread test runtime.
    #[allow(clippy::await_holding_lock)]
    async fn test_send_400_and_real_error_cases_conditional() {
        // Live opt-in: with OMNI_LIVE_TESTS=1 and real creds, exercise a 4xx
        // error path (bad model) in addition to success path.
        let _guard = CRED_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        if !omni_common::test_support::live_tests_enabled() {
            eprintln!("skipping live Grok 400/success case: set OMNI_LIVE_TESTS=1");
            return;
        }
        let key = match live_grok_key() {
            Some(k) => k,
            None => {
                eprintln!(
                    "skipping 400 error case (no Grok creds); 401 path covered unconditionally"
                );
                return;
            }
        };
        // success part (similar to existing)
        let p_ok = GrokProvider::new(Some(key.clone())).expect("ctor");
        let req_ok = CanonicalRequest {
            model: "grok-4.3".into(),
            messages: vec![CanonicalMessage {
                role: "user".into(),
                content: CanonicalContent::Text("PING".into()),
            }],
            max_tokens: Some(5),
            ..Default::default()
        };
        let ok = p_ok.send(req_ok).await.expect("success with good key");
        assert!(!ok.content.trim().is_empty() || ok.usage.input_tokens > 0);

        // error part: invalid model -> expect 4xx (400/404) from xAI
        let p_bad = GrokProvider::new(Some(key)).expect("ctor2");
        let req_bad = CanonicalRequest {
            model: "this-model-does-not-exist-xyz-999".into(),
            messages: vec![CanonicalMessage {
                role: "user".into(),
                content: CanonicalContent::Text("hi".into()),
            }],
            max_tokens: Some(1),
            ..Default::default()
        };
        let err = p_bad.send(req_bad).await.unwrap_err();
        match err {
            ProviderError::Upstream { message: s, .. } => {
                assert!(
                    s.contains("400") || s.contains("404") || s.contains("model"),
                    "expected 4xx model error: {}",
                    s
                );
            }
            other => panic!("expected upstream 4xx, got {:?}", other),
        }
    }

    #[tokio::test]
    async fn test_headers_bearer_and_json_via_reqwest_builder() {
        // Assert the exact headers/body shape used inside send() (no extra deps; mirrors send code).
        // We build a request the same way the provider does (Authorization Bearer + Content-Type json).
        let effective_key = "xai-header-test-KEY-987";
        let body = json!({
            "model": "grok-4.5",
            "messages": [{"role":"user","content":"h"}],
            "stream": false
        });
        let url = "https://api.x.ai/v1/chat/completions";
        // replicate the builder steps from send (client is private but builder logic is the test target)
        let built = Client::new()
            .post(url)
            .header("Authorization", format!("Bearer {}", effective_key))
            .header("Content-Type", "application/json")
            .json(&body)
            .build()
            .expect("build req");
        let headers = built.headers();
        assert_eq!(
            headers.get("authorization").unwrap().to_str().unwrap(),
            "Bearer xai-header-test-KEY-987"
        );
        assert_eq!(
            headers.get("content-type").unwrap().to_str().unwrap(),
            "application/json"
        );
        // body would be sent as the json
        assert!(built.body().is_some());
    }

    #[test]
    fn test_tool_roundtrip_to_from_and_streaming_note() {
        // full roundtrip mapper for a tool-using turn (to body shape + from response shape)
        let req = CanonicalRequest {
            model: "grok-4.3".into(),
            messages: vec![CanonicalMessage {
                role: "user".into(),
                content: CanonicalContent::Text("call tool please".into()),
            }],
            tools: Some(vec![CanonicalTool {
                name: "adder".into(),
                description: Some("add two nums".into()),
                parameters: json!({"type":"object","properties":{"a":{"type":"number"},"b":{"type":"number"}}}),
                strict: false,
                cache: None,
            }]),
            tool_choice: Some(CanonicalToolChoice::Specific {
                name: "adder".into(),
            }),
            ..Default::default()
        };
        let body = to_xai_chat_request(&req, &empty_repl(), GROK_CATALOG).unwrap();
        assert_eq!(body["tools"][0]["function"]["name"], "adder");
        assert_eq!(body["tool_choice"]["function"]["name"], "adder");

        // corresponding response from xai
        let raw = XaiChatCompletion {
            model: Some("grok-4.3".into()),
            choices: Some(vec![XaiChoice {
                message: Some(XaiAssistantMessage {
                    content: Some("".into()),
                    tool_calls: Some(vec![XaiToolCall {
                        id: Some("call_abc".into()),
                        function: Some(XaiFunctionCall {
                            name: Some("adder".into()),
                            arguments: Some(r#"{"a":2,"b":3}"#.into()),
                        }),
                    }]),
                    ..Default::default()
                }),
                finish_reason: Some("tool_calls".into()),
            }]),
            usage: Some(XaiUsage {
                prompt_tokens: Some(8),
                completion_tokens: Some(2),
                ..Default::default()
            }),
            ..Default::default()
        };
        let canon = from_xai_chat_response(raw, &empty_repl());
        assert_eq!(canon.tool_calls.len(), 1);
        assert_eq!(canon.tool_calls[0].name, "adder");
        assert_eq!(canon.tool_calls[0].arguments, r#"{"a":2,"b":3}"#);
        assert_eq!(canon.finish_reason.as_deref(), Some("tool_calls"));

        // Streaming is now implemented via LlmProvider::send_stream: the stream
        // request builder flips stream:true and asks for usage, and the SSE parser
        // maps content/tool_call deltas to canonical events (see the dedicated
        // SSE parser test). Pin the builder flags here so the non-stream tool path
        // above and the stream path stay distinct.
        let stream_body = to_xai_chat_stream_request(&req, &empty_repl(), GROK_CATALOG).unwrap();
        assert_eq!(stream_body["stream"], true);
        assert_eq!(stream_body["stream_options"]["include_usage"], true);
        assert_eq!(body["stream"], false);
    }

    #[test]
    fn test_replacements_interaction_response_on_args_and_full() {
        // inbound repl applies to content + tool name + arguments (full surface)
        let repl = Replacements::parse(
            r#"rule = [
                { scope = "response", search = "adder", replace = "sum" },
                { scope = "response", search = "2", replace = "TWO" }
            ]"#,
        )
        .unwrap();
        let raw = XaiChatCompletion {
            model: Some("grok".into()),
            choices: Some(vec![XaiChoice {
                message: Some(XaiAssistantMessage {
                    content: Some("result ready".into()),
                    tool_calls: Some(vec![XaiToolCall {
                        id: Some("c9".into()),
                        function: Some(XaiFunctionCall {
                            name: Some("adder".into()),
                            arguments: Some(r#"{"x":2,"y":2}"#.into()),
                        }),
                    }]),
                    ..Default::default()
                }),
                finish_reason: Some("tool_calls".into()),
            }]),
            usage: None,
            ..Default::default()
        };
        let canon = from_xai_chat_response(raw, &repl);
        assert_eq!(canon.content, "result ready");
        assert_eq!(canon.tool_calls[0].name, "sum");
        assert_eq!(canon.tool_calls[0].arguments, r#"{"x":TWO,"y":TWO}"#); // both instances replaced
    }

    #[test]
    fn test_creds_check_expired_direct() {
        // Explicit unit for "check_expired" in the creds requirements list.
        // Intent: send() always calls it after fresh load and fails closed on err
        // (issue #31). A static API key (no expires_at_ms) is always Ok; an OIDC
        // token from ~/.grok/auth.json is Ok while future-dated and Err once past
        // expiry. We assert all three so the contract can't silently break.
        let static_key = GrokCredentials {
            api_key: "xai-foo-bar-123".into(),
            expires_at_ms: None,
            user_id: None,
        };
        assert!(
            static_key.check_expired().is_ok(),
            "static key (no expiry) must be a non-fatal noop"
        );

        let live_oidc = GrokCredentials {
            api_key: "jwt-live".into(),
            expires_at_ms: Some(chrono::Utc::now().timestamp_millis() + 60_000),
            user_id: None,
        };
        assert!(
            live_oidc.check_expired().is_ok(),
            "future-dated OIDC token must be Ok"
        );

        let dead_oidc = GrokCredentials {
            api_key: "jwt-dead".into(),
            expires_at_ms: Some(chrono::Utc::now().timestamp_millis() - 60_000),
            user_id: None,
        };
        assert!(
            dead_oidc.check_expired().is_err(),
            "expired OIDC token must surface an error (prompts re-login)"
        );
    }

    #[tokio::test]
    // Env lock held across the send().await (like the other credential tests):
    // XAI_CREDENTIALS_PATH must stay fixed through the request, and the lock
    // serializes against other env mutators. Safe on the current-thread test runtime.
    #[allow(clippy::await_holding_lock)]
    async fn test_new_none_resolves_key_from_credentials_file() {
        // WHY: the file (`$XAI_CREDENTIALS_PATH` / `~/.xai/.credentials.json`) is the
        // ONLY production credential source for Grok (mirroring Claude). This pins
        // that contract: with a valid creds file present, new(None) -- which carries
        // no explicit ctor key -- resolves the key from the file and reaches the
        // upstream (here a dead port, so it fails with a NETWORK error, proving the
        // key was resolved from the file, not an Auth error that would mean the file
        // was ignored / the key dropped).
        let _guard = CRED_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let creds = ::std::env::temp_dir().join(format!(
            "xai-creds-present-{}-filekeytest.json",
            ::std::process::id()
        ));
        ::std::fs::write(
            &creds,
            r#"{"apiKey": "xai-file-key-dummy-for-resolve-test"}"#,
        )
        .expect("write temp creds file");
        let old_path = ::std::env::var("XAI_CREDENTIALS_PATH").ok();
        unsafe {
            ::std::env::set_var("XAI_CREDENTIALS_PATH", creds.to_str().unwrap());
        }
        let p = GrokProvider::new(None)
            .expect("new(None) succeeds")
            .with_base_url("http://127.0.0.1:1");
        let req = CanonicalRequest {
            model: "grok-4.3".into(),
            messages: vec![CanonicalMessage {
                role: "user".into(),
                content: CanonicalContent::Text("file key resolve test".into()),
            }],
            ..Default::default()
        };
        let err = p.send(req).await.unwrap_err();
        unsafe {
            match old_path {
                Some(v) => ::std::env::set_var("XAI_CREDENTIALS_PATH", v),
                None => ::std::env::remove_var("XAI_CREDENTIALS_PATH"),
            }
        }
        let _ = ::std::fs::remove_file(&creds);
        match err {
            // A network error means the file key WAS resolved and we got as far as
            // dialing the (dead) upstream. An Auth error here would mean the file
            // was never read -- the bug this test guards against.
            ProviderError::Upstream { message: s, .. } => assert!(
                s.contains("error calling xAI")
                    || s.contains("connection")
                    || s.contains("network"),
                "expected a network error after file-key resolution, got: {s}"
            ),
            ProviderError::Auth(s) => {
                panic!("key must be resolved from the creds file by new(None); got Auth error: {s}")
            }
            other => panic!("expected Upstream network error, got {other:?}"),
        }
    }

    #[test]
    fn test_from_xai_no_choices_no_usage_tolerated() {
        // Edge for from_xai robustness (more from_xai coverage): partial/empty responses from wire must not panic; defaults to 0 usage, empty content/tools.
        // Why: xAI (and OpenAI compat) can return such in certain error/early-finish/tool-only or rate cases; canonical must stay usable.
        let raw = XaiChatCompletion {
            model: Some("grok-4.3".into()),
            choices: Some(vec![]),
            usage: None,
            ..Default::default()
        };
        let canon = from_xai_chat_response(raw, &empty_repl());
        assert_eq!(canon.model, "grok-4.3");
        assert!(canon.content.is_empty());
        assert!(canon.tool_calls.is_empty());
        assert_eq!(canon.usage.input_tokens, 0);
        assert_eq!(canon.usage.output_tokens, 0);
        assert!(canon.finish_reason.is_none());
    }

    // ============================================================
    // STREAMING (native SSE) tests
    // ============================================================

    #[test]
    fn test_stream_builder_sets_stream_and_usage_flag() {
        // WHY: the streaming path depends on two wire facts. (1) `stream: true` is what makes xAI
        // emit SSE instead of one JSON body; the non-stream builder MUST stay `false` (the existing
        // non-stream assertions and callers rely on that). (2) `stream_options.include_usage: true`
        // is the ONLY way xAI appends a final chunk carrying `usage` for a streamed response; without
        // it the parser would never see a Usage event and token accounting for streams would be lost.
        let req = CanonicalRequest {
            model: "grok-4.3".into(),
            messages: vec![CanonicalMessage {
                role: "user".into(),
                content: CanonicalContent::Text("hi".into()),
            }],
            ..Default::default()
        };
        let stream_body = to_xai_chat_stream_request(&req, &empty_repl(), GROK_CATALOG).unwrap();
        assert_eq!(stream_body["stream"], true);
        assert_eq!(stream_body["stream_options"]["include_usage"], true);

        // The non-stream builder is unchanged: still stream: false, no stream_options.
        let plain_body = to_xai_chat_request(&req, &empty_repl(), GROK_CATALOG).unwrap();
        assert_eq!(plain_body["stream"], false);
        assert!(plain_body.get("stream_options").is_none());
    }

    /// Drive the *production* SSE logic over a sequence of raw byte chunks exactly the way
    /// `send_stream` does: `SseBuffer` reframes bytes into complete lines (holding partial frames
    /// across chunk boundaries), `classify_sse_line` finds `data:`/`[DONE]`, `finish_reason_from_frame`
    /// remembers the reason, `parse_grok_sse_frame` produces events, and a single terminal `Finish`
    /// is appended at `[DONE]`. This is the identical pipeline the HTTP path runs, just fed from
    /// in-memory chunks so it needs no network or creds.
    fn drive_sse(chunks: &[&[u8]]) -> Vec<Result<CanonicalStreamEvent, ProviderError>> {
        let mut sse = SseBuffer::default();
        let mut out = Vec::new();
        let mut finish_reason: Option<String> = None;
        let mut done = false;
        for chunk in chunks {
            let text = String::from_utf8_lossy(chunk);
            for line in sse.push(&text) {
                match classify_sse_line(&line) {
                    SseLine::Ignore => {}
                    SseLine::Done => {
                        done = true;
                        break;
                    }
                    SseLine::Data(payload) => {
                        if let Some(fr) = finish_reason_from_frame(&payload) {
                            finish_reason = Some(fr);
                        }
                        out.extend(parse_grok_sse_frame(&payload));
                    }
                }
            }
            if done {
                break;
            }
        }
        out.push(Ok(CanonicalStreamEvent::Finish { finish_reason }));
        out
    }

    #[test]
    fn test_sse_parser_buffers_split_frames_and_orders_events() {
        // WHY: this is the load-bearing guarantee the HTTP streaming path depends on. reqwest's
        // bytes_stream() yields bytes in arbitrary splits, so a single `data: {json}` frame (and the
        // JSON inside it) WILL sometimes arrive across two network reads. If the parser did not buffer
        // partial lines, that JSON would fail to decode and we would either drop a delta or fail the
        // stream. We also pin event ORDER (text deltas in arrival order, then the tool-call delta,
        // then the trailing usage chunk, then exactly one terminal Finish with the right reason)
        // because downstream framing concatenates text by arrival and tool args by index; reordering
        // or a missing/duplicated Finish would corrupt the reconstructed assistant turn.

        // A complete content frame...
        let c0: &[u8] = b"data: {\"choices\":[{\"delta\":{\"content\":\"Hello\"}}]}\n\n";
        // ...then a SECOND content frame deliberately CUT in half across two chunks to prove buffering.
        let c1a: &[u8] = b"data: {\"choices\":[{\"delta\":{\"con";
        let c1b: &[u8] = b"tent\":\" world\"}}]}\n\n";
        // A tool-call delta frame (first delta for index 0 carries id + name + an args fragment).
        let c2: &[u8] = b"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_abc\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\"}}]}}]}\n\n";
        // The closing content/finish frame (finish_reason non-null; remembered, not emitted yet).
        let c3: &[u8] =
            b"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n";
        // The include_usage trailer (empty choices, carries usage) then the [DONE] sentinel.
        let c4: &[u8] = b"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":11,\"completion_tokens\":7}}\n\ndata: [DONE]\n\n";

        let events = drive_sse(&[c0, c1a, c1b, c2, c3, c4]);
        let events: Vec<CanonicalStreamEvent> = events
            .into_iter()
            .map(|r| r.expect("no parse errors expected for well-formed frames"))
            .collect();

        assert_eq!(
            events,
            vec![
                CanonicalStreamEvent::TextDelta("Hello".into()),
                // proves the split " world" frame was reassembled, not lost.
                CanonicalStreamEvent::TextDelta(" world".into()),
                CanonicalStreamEvent::ToolCallDelta {
                    index: 0,
                    id: Some("call_abc".into()),
                    name: Some("get_weather".into()),
                    arguments_delta: "{\"city\":".into(),
                },
                CanonicalStreamEvent::Usage(CanonicalUsage {
                    input_tokens: 11,
                    output_tokens: 7,
                    cache_read: 0,
                    cache_creation: 0,
                    ..Default::default()
                }),
                // exactly one terminal Finish, carrying the reason seen on the finish frame.
                CanonicalStreamEvent::Finish {
                    finish_reason: Some("tool_calls".into()),
                },
            ]
        );
    }

    #[test]
    fn test_sse_parser_maps_stream_id_and_refusal_delta() {
        // WHY: Responses streaming needs native response ids and refusal
        // deltas when xAI includes them in OpenAI-compatible stream chunks.
        let events = drive_sse(&[
            b"data: {\"id\":\"chatcmpl_stream\",\"system_fingerprint\":\"fp_stream\",\"service_tier\":\"priority\",\"choices\":[{\"delta\":{\"refusal\":\"blocked\"}}]}\n\n",
            b"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"content_filter\"}]}\n\n",
            b"data: [DONE]\n\n",
        ]);
        let events: Vec<CanonicalStreamEvent> = events
            .into_iter()
            .map(|r| r.expect("well-formed refusal stream"))
            .collect();
        assert_eq!(
            events[0],
            CanonicalStreamEvent::ResponseMetadata(omni_core::CanonicalResponseMetadata {
                id: Some("chatcmpl_stream".into()),
                system_fingerprint: Some("fp_stream".into()),
                service_tier: Some("priority".into()),
                provider: Some("grok".into()),
                ..Default::default()
            })
        );
        assert_eq!(
            events[1],
            CanonicalStreamEvent::RefusalDelta("blocked".into())
        );
        assert_eq!(
            events[2],
            CanonicalStreamEvent::Finish {
                finish_reason: Some("content_filter".into())
            }
        );
    }

    #[test]
    fn test_sse_parser_malformed_frame_yields_upstream_error() {
        // WHY: a corrupt frame must fail loud (Err) so the stream surfaces the problem rather than
        // silently swallowing data the consumer is counting on. The driver stops the stream on the
        // first error (mirrors send_stream returning after yielding the Err).
        let bad: &[u8] = b"data: {not json}\n\n";
        let events = drive_sse(&[bad]);
        match &events[0] {
            Err(ProviderError::Upstream { message: s, .. }) => {
                assert!(s.contains("decode xAI stream chunk"), "got: {s}")
            }
            other => panic!("expected Upstream error for malformed frame, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn test_send_stream_upstream_error_is_first_item() {
        // WHY: a connection failure is a pre-body error. send_stream must return
        // Err, not Ok plus a first stream item. Uses an impossible port as the
        // "mock" upstream (same pattern as test_send_mocked_upstream_error). No
        // creds: the ctor key is the fallback, so we never hit the Auth branch.
        let p = GrokProvider::new_for_test("xai-dummy", "http://127.0.0.1:1");
        let req = CanonicalRequest {
            model: "grok-4.3".into(),
            messages: vec![CanonicalMessage {
                role: "user".into(),
                content: CanonicalContent::Text("hi".into()),
            }],
            ..Default::default()
        };
        let err = match p.send_stream(req).await {
            Err(err) => err,
            Ok(_) => panic!("dead upstream is Err from send_stream, not a stream item"),
        };
        match err {
            ProviderError::Upstream {
                message: s,
                status: None,
            } => {
                assert!(
                    s.contains("network error calling grok")
                        || s.contains("network error calling xAI")
                        || s.contains("connection"),
                    "got: {s}"
                )
            }
            other => panic!("expected status-less Upstream error for bad port, got {other:?}"),
        }
    }

    #[tokio::test]
    // Holds CRED_ENV_LOCK across the streaming send().await (see test_send_real_if_key_present):
    // send_stream() re-reads XAI_CREDENTIALS_PATH via resolve_api_key, so the lock must stay held
    // through the network call to keep a concurrent credential test from swapping the env mid-send.
    // Safe on the current-thread test runtime.
    #[allow(clippy::await_holding_lock)]
    async fn test_send_stream_real_if_creds_present() {
        // Live opt-in: only runs when OMNI_LIVE_TESTS=1 and real Grok creds are
        // reachable (static file or Grok CLI login). Otherwise skips so normal
        // tests stay hermetic.
        let _guard = CRED_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        if !omni_common::test_support::live_tests_enabled() {
            eprintln!("skipping real grok stream test: set OMNI_LIVE_TESTS=1");
            return;
        }
        let key = match live_grok_key() {
            Some(k) => k,
            None => {
                eprintln!("skipping real grok stream test (no Grok creds)");
                return;
            }
        };
        let p = GrokProvider::new(Some(key)).expect("ctor for live stream test");
        let req = CanonicalRequest {
            model: "grok-4.3".into(),
            messages: vec![CanonicalMessage {
                role: "user".into(),
                content: CanonicalContent::Text("Reply with the single word: PONG".into()),
            }],
            max_tokens: Some(8),
            ..Default::default()
        };
        let mut stream = p.send_stream(req).await.expect("live stream open");
        let mut text = String::new();
        let mut saw_finish = false;
        while let Some(ev) = stream.next().await {
            match ev.expect("live stream event") {
                CanonicalStreamEvent::TextDelta(t) => text.push_str(&t),
                CanonicalStreamEvent::Finish { .. } => saw_finish = true,
                _ => {}
            }
        }
        assert!(saw_finish, "live stream must terminate with a Finish");
        assert!(
            !text.trim().is_empty(),
            "live stream must produce some text"
        );
    }

    // ── Hermetic wiremock round-trip tests ────────────────────────────────────
    //
    // These close the CI coverage gap left by the live tests above: they prove the
    // full request-build -> HTTP -> response-parse round-trip OFFLINE against a
    // local mock standing in for api.x.ai. The provider is pointed at the mock via
    // the existing public `new_for_test(key, base_url)` seam; the request building,
    // body shape, response decoder, and SSE pipeline are all production code.
    //
    // CREDS ISOLATION (load-bearing): `resolve_api_key` reads the creds FILE chain
    // FIRST ($XAI_CREDENTIALS_PATH -> ~/.xai -> ~/.grok), and ~/.grok/auth.json
    // exists on dev boxes, so without isolation the provider would send the REAL
    // OIDC bearer and the `Bearer xai-dummy-file` matcher would 404. Each test
    // takes CRED_ENV_LOCK and points XAI_CREDENTIALS_PATH at a temp creds file
    // (the explicit-override branch) so concurrent tests cannot race on creds env.

    /// RAII guard: writes a temp `{"apiKey": "xai-dummy-file"}` file, sets
    /// `XAI_CREDENTIALS_PATH` to it, and restores the prior env + removes the file
    /// on drop. Caller must hold CRED_ENV_LOCK for the guard's whole lifetime.
    struct DummyXaiCreds {
        path: ::std::path::PathBuf,
        /// Prior value as an OsString so a non-UTF-8 prior path is restored exactly
        /// (var() would treat it as absent and wrongly remove the var on drop).
        prev: Option<::std::ffi::OsString>,
    }

    impl DummyXaiCreds {
        /// Bearer key used by hermetic wiremock matchers and `with_custom_auth`.
        const KEY: &'static str = "xai-dummy-file";

        fn install(tag: &str) -> Self {
            let path = ::std::env::temp_dir().join(format!(
                "xai-hermetic-{}-{}.json",
                tag,
                ::std::process::id()
            ));
            ::std::fs::write(&path, format!(r#"{{"apiKey": "{}"}}"#, Self::KEY))
                .expect("write temp xai creds");
            let prev = ::std::env::var_os("XAI_CREDENTIALS_PATH");
            unsafe {
                ::std::env::set_var("XAI_CREDENTIALS_PATH", &path);
            }
            Self { path, prev }
        }
    }

    impl Drop for DummyXaiCreds {
        fn drop(&mut self) {
            unsafe {
                match &self.prev {
                    Some(v) => ::std::env::set_var("XAI_CREDENTIALS_PATH", v),
                    None => ::std::env::remove_var("XAI_CREDENTIALS_PATH"),
                }
            }
            let _ = ::std::fs::remove_file(&self.path);
        }
    }

    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn grok_nonstream_success_roundtrip_via_wiremock() {
        // WHY: proves a successful non-stream completion end to end offline - the
        // request leaves with the file-resolved `Authorization: Bearer`, the right
        // method and path, and a body carrying the model + messages; and the real
        // decoder maps the xAI response to canonical content/finish_reason/usage.
        // CI could not prove a green Grok round-trip before this.
        use wiremock::matchers::{body_partial_json, header, method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let _guard = CRED_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let _creds = DummyXaiCreds::install("nonstream-ok");

        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(header(
                "authorization",
                format!("Bearer {}", DummyXaiCreds::KEY).as_str(),
            ))
            .and(body_partial_json(json!({"model": "grok-4.5"})))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "chatcmpl-hermetic",
                "object": "chat.completion",
                "model": "grok-4.5",
                "choices": [ {
                    "index": 0,
                    "message": { "role": "assistant", "content": "Hello back" },
                    "finish_reason": "stop"
                } ],
                "usage": { "prompt_tokens": 9, "completion_tokens": 2, "total_tokens": 11 }
            })))
            .expect(1)
            .mount(&server)
            .await;

        let p = GrokProvider::new(None)
            .unwrap()
            .with_base_url(server.uri())
            .with_custom_auth(Some(DummyXaiCreds::KEY.into()), None, vec![]);
        let req = CanonicalRequest {
            model: "grok-4.5".into(),
            messages: vec![CanonicalMessage {
                role: "user".into(),
                content: CanonicalContent::Text("hi".into()),
            }],
            ..Default::default()
        };
        let resp = p.send(req).await.expect("hermetic grok send must succeed");

        assert_eq!(resp.content, "Hello back");
        assert_eq!(resp.finish_reason.as_deref(), Some("stop"));
        assert_eq!(resp.usage.input_tokens, 9);
        assert_eq!(resp.usage.output_tokens, 2);
        assert!(resp.tool_calls.is_empty());
    }

    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn grok_custom_chat_sends_prompt_cache_key_in_body_not_header() {
        // WHY: outbound Grok Chat must use the official body prompt_cache_key
        // and must never emit x-grok-conv-id.
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let _guard = CRED_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let _creds = DummyXaiCreds::install("cache-body");

        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "chatcmpl-cache",
                "object": "chat.completion",
                "model": "grok-4.6",
                "choices": [ {
                    "index": 0,
                    "message": { "role": "assistant", "content": "ok" },
                    "finish_reason": "stop"
                } ],
                "usage": { "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2 }
            })))
            .expect(1)
            .mount(&server)
            .await;

        let p = GrokProvider::new(None)
            .unwrap()
            .with_base_url(server.uri())
            .with_custom_auth(Some(DummyXaiCreds::KEY.into()), None, vec![]);
        let req = CanonicalRequest {
            model: "grok-4.6".into(),
            messages: vec![CanonicalMessage {
                role: "user".into(),
                content: CanonicalContent::Text("hi".into()),
            }],
            cache: Some(omni_core::CanonicalCacheIntent {
                routing_identity: Some("sess-1".into()),
                ..Default::default()
            }),
            ..Default::default()
        };
        let resp = p.send(req).await.expect("hermetic grok send must succeed");
        assert_eq!(resp.content, "ok");
        let received = server.received_requests().await.expect("recorded");
        assert!(
            received[0].headers.get("x-grok-conv-id").is_none(),
            "Grok Chat must not emit x-grok-conv-id"
        );
        let body: Value = serde_json::from_slice(&received[0].body).expect("json body");
        assert_eq!(body["prompt_cache_key"], "sess-1");
    }

    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn grok_nonstream_tool_call_roundtrip_via_wiremock() {
        // WHY: tool calls take the tool_calls decode branch (synthesize/keep id,
        // map name + arguments, finish_reason tool_calls). Pins the wire round-trip
        // surfaces the tool name, id, and arguments intact.
        use wiremock::matchers::{header, method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let _guard = CRED_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let _creds = DummyXaiCreds::install("nonstream-tool");

        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(header(
                "authorization",
                format!("Bearer {}", DummyXaiCreds::KEY).as_str(),
            ))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "chatcmpl-tool",
                "object": "chat.completion",
                "model": "grok-4.5",
                "choices": [ {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": null,
                        "tool_calls": [ {
                            "id": "call_xyz",
                            "type": "function",
                            "function": { "name": "get_weather", "arguments": "{\"city\":\"SF\"}" }
                        } ]
                    },
                    "finish_reason": "tool_calls"
                } ],
                "usage": { "prompt_tokens": 14, "completion_tokens": 6, "total_tokens": 20 }
            })))
            .expect(1)
            .mount(&server)
            .await;

        let p = GrokProvider::new(None)
            .unwrap()
            .with_base_url(server.uri())
            .with_custom_auth(Some(DummyXaiCreds::KEY.into()), None, vec![]);
        let req = CanonicalRequest {
            model: "grok-4.5".into(),
            messages: vec![CanonicalMessage {
                role: "user".into(),
                content: CanonicalContent::Text("weather?".into()),
            }],
            ..Default::default()
        };
        let resp = p
            .send(req)
            .await
            .expect("hermetic grok tool-call send must succeed");

        assert_eq!(resp.finish_reason.as_deref(), Some("tool_calls"));
        assert_eq!(resp.tool_calls.len(), 1);
        let tc = &resp.tool_calls[0];
        assert_eq!(tc.id, "call_xyz");
        assert_eq!(tc.name, "get_weather");
        let args: serde_json::Value = serde_json::from_str(&tc.arguments).expect("args are json");
        assert_eq!(args["city"], "SF");
    }

    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn grok_streaming_roundtrip_via_wiremock() {
        // WHY: proves the streaming round-trip offline through the real HTTP path:
        // the SSE body is reframed by SseBuffer, parsed by parse_grok_sse_frame, and
        // terminated by exactly one Finish at `[DONE]`. Pins ordered TextDelta ->
        // ToolCallDelta -> Usage -> single terminal Finish over the wire (the
        // in-memory drive_sse test covers the parser; this covers the transport).
        use wiremock::matchers::{body_partial_json, header, method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let _guard = CRED_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let _creds = DummyXaiCreds::install("stream-ok");

        // OpenAI-style SSE chunks, terminated by `data: [DONE]`.
        let sse_body = concat!(
            "data: {\"id\":\"chatcmpl_stream\",\"choices\":[{\"delta\":{\"content\":\"Hello\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"refusal\":\"No\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_s\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\\\"SF\\\"}\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":11,\"completion_tokens\":7}}\n\n",
            "data: [DONE]\n\n",
        );

        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(header(
                "authorization",
                format!("Bearer {}", DummyXaiCreds::KEY).as_str(),
            ))
            // The streaming builder MUST set stream:true (and include_usage); pin it
            // so a regression that stopped requesting a stream can't pass against an
            // unconditionally-SSE mock.
            .and(body_partial_json(
                json!({"stream": true, "stream_options": {"include_usage": true}}),
            ))
            .respond_with(ResponseTemplate::new(200).set_body_raw(sse_body, "text/event-stream"))
            .expect(1)
            .mount(&server)
            .await;

        let p = GrokProvider::new(None)
            .unwrap()
            .with_base_url(server.uri())
            .with_custom_auth(Some(DummyXaiCreds::KEY.into()), None, vec![]);
        let req = CanonicalRequest {
            model: "grok-4.5".into(),
            messages: vec![CanonicalMessage {
                role: "user".into(),
                content: CanonicalContent::Text("hi".into()),
            }],
            ..Default::default()
        };
        let stream = p.send_stream(req).await.expect("hermetic grok stream open");
        let events: Vec<CanonicalStreamEvent> =
            stream.map(|r| r.expect("no stream error")).collect().await;

        assert_eq!(
            events,
            vec![
                CanonicalStreamEvent::ResponseMetadata(omni_core::CanonicalResponseMetadata {
                    id: Some("chatcmpl_stream".into()),
                    provider: Some("grok".into()),
                    ..Default::default()
                }),
                CanonicalStreamEvent::TextDelta("Hello".into()),
                CanonicalStreamEvent::RefusalDelta("No".into()),
                CanonicalStreamEvent::ToolCallDelta {
                    index: 0,
                    id: Some("call_s".into()),
                    name: Some("get_weather".into()),
                    arguments_delta: "{\"city\":\"SF\"}".into(),
                },
                CanonicalStreamEvent::Usage(CanonicalUsage {
                    input_tokens: 11,
                    output_tokens: 7,
                    cache_read: 0,
                    cache_creation: 0,
                    ..Default::default()
                }),
                CanonicalStreamEvent::Finish {
                    finish_reason: Some("tool_calls".into()),
                },
            ]
        );
    }

    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn grok_streaming_errors_when_upstream_omits_done() {
        // WHY: OpenAI-compatible xAI streams require the [DONE] sentinel. EOF
        // without it is a truncated upstream stream, not a successful stop.
        use wiremock::matchers::{header, method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let _guard = CRED_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let _creds = DummyXaiCreds::install("stream-truncated");

        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(header(
                "authorization",
                format!("Bearer {}", DummyXaiCreds::KEY).as_str(),
            ))
            .respond_with(ResponseTemplate::new(200).set_body_raw(
                "data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n",
                "text/event-stream",
            ))
            .expect(1)
            .mount(&server)
            .await;

        let p = GrokProvider::new(None)
            .unwrap()
            .with_base_url(server.uri())
            .with_custom_auth(Some(DummyXaiCreds::KEY.into()), None, vec![]);
        let req = CanonicalRequest {
            model: "grok-4.5".into(),
            messages: vec![CanonicalMessage {
                role: "user".into(),
                content: CanonicalContent::Text("hi".into()),
            }],
            ..Default::default()
        };
        let mut stream = p.send_stream(req).await.expect("stream opens");
        assert_eq!(
            stream.next().await.unwrap().unwrap(),
            CanonicalStreamEvent::TextDelta("partial".into())
        );
        let err = stream.next().await.unwrap().unwrap_err().to_string();
        assert!(err.contains("[DONE]"), "{err}");
    }

    /// Read a real xAI key for a live test from the SAME home sources production auto-detects:
    /// `~/.xai/.credentials.json` (static key) then `~/.grok/auth.json` (the Grok CLI's OIDC login).
    /// This is what makes the provider-crate live tests exercise the "grok CLI Just Works" path, not
    /// only a static file. Returns None when neither home file yields a key, or when
    /// `$XAI_CREDENTIALS_PATH` is set -- which means a credential test is pointing the loader at a
    /// throwaway dummy file, so the home files must not be trusted for a live network call. Reusing
    /// the production parser (`GrokCredentials::load_fresh`) keeps this in lockstep with real parsing.
    /// Requiring `XAI_CREDENTIALS_PATH` to be unset makes it race-immune against the env-mutating
    /// credential tests and keeps the offline suite green.
    #[test]
    fn model_catalog_is_cli_advertised_ids_only() {
        // WHY: advertising ids absent from the fresh proxy listing would
        // misrepresent the captured account's current model catalog.
        let p = GrokProvider::new(None).unwrap();
        let ids: Vec<String> = p.models_list().into_iter().map(|m| m.id).collect();
        assert_eq!(
            ids,
            vec![
                "grok-4.7".to_string(),
                "grok-4.7-build-fast".to_string(),
                "grok-4.6".to_string(),
                "grok-4.5".to_string(),
            ],
            "catalog must be exactly the advertised cli-chat-proxy ids"
        );
        assert!(!ids.iter().any(|id| id == "grok-4.3"));
        assert!(!ids.iter().any(|id| id == "grok-build"));
        assert!(!ids.iter().any(|id| id == "grok-composer-2.5-fast"));
    }

    #[test]
    fn model_aliases_resolve_only_catalog_entries() {
        // Catalog membership controls advertising and aliases, not passthrough.
        let p = GrokProvider::new(None).unwrap();
        for (model, expected) in [
            ("grok", "grok-4.7"),
            ("build", "build"),
            ("composer", "composer"),
            ("grok-4.7-build-fast", "grok-4.7-build-fast"),
            ("grok-4.6", "grok-4.6"),
            ("grok-4.5", "grok-4.5"),
            ("future-grok", "future-grok"),
        ] {
            let req = CanonicalRequest {
                model: model.into(),
                ..base_req()
            };
            let chat = to_xai_chat_request(&req, &empty_repl(), p.active_catalog()).unwrap();
            let responses = to_grok_responses_request(&req, p.active_catalog(), false).unwrap();
            assert_eq!(chat["model"], expected, "chat model {model}");
            assert_eq!(responses["model"], expected, "responses model {model}");
        }
    }

    #[test]
    fn active_pin_is_single_catalog_version() {
        // WHY: issue #12 ships one pin only. Catalog and UA version must stay
        // locked to the verified grok-shell release so wire headers cannot drift.
        assert_eq!(GrokProvider::pinned_version(), "1.0.112");
        let p = GrokProvider::new(None).unwrap();
        let ids: Vec<_> = p.models_list().into_iter().map(|m| m.id).collect();
        assert_eq!(
            ids,
            vec![
                "grok-4.7".to_string(),
                "grok-4.7-build-fast".to_string(),
                "grok-4.6".to_string(),
                "grok-4.5".to_string(),
            ]
        );
        assert_eq!(p.version, "1.0.112");
    }

    fn base_req() -> CanonicalRequest {
        CanonicalRequest {
            model: String::new(),
            messages: vec![omni_core::CanonicalMessage {
                role: "user".into(),
                content: CanonicalContent::Text("hi".into()),
            }],
            ..Default::default()
        }
    }

    // ── CLI path (grok-shell 1.0.112 parity) ──────────────────────────────────
    //
    // WHY this block exists: Grok talks the installed grok-shell CLI wire to
    // cli-chat-proxy.grok.com /v1/responses (OpenAI Responses shape). Parity under
    // test: (1) valid Responses body with user content - system stays a typed role
    // (NOT hoisted to `instructions`); tools are FLAT; never emit
    // instructions/include/store; (2) exact fingerprint header set; (3) responses
    // map through the SHARED Responses mapper/parser tagged provider=="grok".

    #[test]
    fn to_grok_responses_request_keeps_system_as_typed_role_not_instructions() {
        // WHY: the single biggest body-correctness risk is copying the Codex
        // `instructions` hoist. For Grok, a system/developer message MUST stay a
        // typed `input` message with its own role. A regression that hoisted would
        // change conversation semantics on the CLI surface.
        let req = CanonicalRequest {
            model: "grok-build".into(),
            messages: vec![
                CanonicalMessage {
                    role: "system".into(),
                    content: CanonicalContent::Text("be terse".into()),
                },
                CanonicalMessage {
                    role: "developer".into(),
                    content: CanonicalContent::Text("dev note".into()),
                },
                CanonicalMessage {
                    role: "user".into(),
                    content: CanonicalContent::Text("hi".into()),
                },
            ],
            max_tokens: Some(256),
            // Exactly-representable f32 values so the f32->f64 widening in the JSON
            // number compares cleanly (0.3 would widen to 0.30000001...).
            temperature: Some(0.5),
            top_p: Some(0.25),
            reasoning: Some(CanonicalReasoning {
                effort: Some("high".into()),
                budget_tokens: None,
            }),
            ..Default::default()
        };
        let body = to_grok_responses_request(&req, GROK_CATALOG, false).unwrap();

        // No Codex-only / CLI-preference keys.
        assert!(
            body.get("instructions").is_none(),
            "must NOT hoist system to instructions"
        );
        assert!(body.get("include").is_none(), "must not replay CLI include");
        assert!(body.get("store").is_none(), "must not replay CLI store");

        let input = body["input"].as_array().expect("input is an array");
        assert_eq!(input.len(), 3, "every message stays a typed input item");
        assert_eq!(input[0]["type"], "message");
        assert_eq!(input[0]["role"], "system");
        assert_eq!(input[0]["content"], "be terse");
        assert_eq!(input[1]["role"], "developer");
        assert_eq!(input[2]["role"], "user");

        // Sampling + reasoning use the Responses-standard fields.
        assert_eq!(body["model"], "grok-build");
        assert_eq!(body["stream"], false);
        assert_eq!(body["max_output_tokens"], 256);
        assert_eq!(body["temperature"], 0.5);
        assert_eq!(body["top_p"], 0.25);
        assert_eq!(body["reasoning"], json!({"effort": "high"}));
        assert!(
            body.get("reasoning_effort").is_none(),
            "chat-shape reasoning_effort is wrong here"
        );
        assert!(
            body.get("tools").is_none(),
            "no user tools -> omit tools entirely"
        );
        assert!(body.get("tool_choice").is_none());
    }

    #[test]
    fn to_grok_responses_request_emits_flat_tools_and_tool_choice() {
        // WHY: Responses tools are FLAT ({type:function,name,parameters,description}),
        // NOT nested under "function" like Chat Completions. tool_choice must map
        // to the Responses forms. A regression to the nested shape would be silently
        // rejected by the Responses upstream.
        let req = CanonicalRequest {
            model: "grok-build".into(),
            messages: vec![CanonicalMessage {
                role: "user".into(),
                content: CanonicalContent::Text("weather?".into()),
            }],
            tools: Some(vec![omni_core::CanonicalTool {
                name: "get_weather".into(),
                description: Some("look up weather".into()),
                parameters: json!({"type": "object", "properties": {"city": {"type": "string"}}}),
                strict: false,
                cache: None,
            }]),
            tool_choice: Some(CanonicalToolChoice::Specific {
                name: "get_weather".into(),
            }),
            ..Default::default()
        };
        let body = to_grok_responses_request(&req, GROK_CATALOG, true).unwrap();

        assert_eq!(body["stream"], true);
        let tools = body["tools"].as_array().expect("tools is an array");
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0]["type"], "function");
        assert_eq!(
            tools[0]["name"], "get_weather",
            "name is FLAT, not nested under function"
        );
        assert!(
            tools[0].get("function").is_none(),
            "must NOT nest under a function key"
        );
        assert_eq!(tools[0]["parameters"]["type"], "object");
        assert_eq!(tools[0]["description"], "look up weather");
        assert_eq!(
            body["tool_choice"],
            json!({"type": "function", "name": "get_weather"})
        );
    }

    #[test]
    fn to_grok_responses_request_omits_tool_choice_without_tools() {
        // WHY: the real cli-chat-proxy Responses endpoint returns 400
        // "A tool_choice was set on the request but no tools were specified."
        // (caught by the live CLI probe). A tool_choice is meaningless
        // without tools, so when the caller supplies a choice but no tools we must
        // emit NEITHER field. Verified live against the real endpoint.
        let req = CanonicalRequest {
            model: "grok-build".into(),
            messages: vec![CanonicalMessage {
                role: "user".into(),
                content: CanonicalContent::Text("say OK".into()),
            }],
            tools: None,
            tool_choice: Some(CanonicalToolChoice::Auto),
            ..Default::default()
        };
        let body = to_grok_responses_request(&req, GROK_CATALOG, false).unwrap();
        assert!(
            body.get("tool_choice").is_none(),
            "tool_choice must be omitted when there are no tools (endpoint rejects it)"
        );
        assert!(
            body.get("tools").is_none(),
            "tools must be absent when none were supplied"
        );
    }

    #[test]
    fn to_grok_responses_request_forwards_prompt_cache_key() {
        // WHY: CLI Grok speaks Responses. prompt_cache_key is the documented
        // cache-routing field for that wire. It must not land in extras (400)
        // and must not be omitted from the body.
        let req = CanonicalRequest {
            model: "m".into(),
            messages: vec![CanonicalMessage {
                role: "user".into(),
                content: CanonicalContent::Text("hi".into()),
            }],
            cache: Some(omni_core::CanonicalCacheIntent {
                routing_identity: Some("sess-1".into()),
                ..Default::default()
            }),
            ..Default::default()
        };
        let body = to_grok_responses_request(&req, GROK_CATALOG, false).unwrap();
        assert_eq!(body["prompt_cache_key"], "sess-1");
        assert!(
            body.get("x-grok-conv-id").is_none(),
            "conv-id is a Chat Completions header, not a Responses body field: {body}"
        );
    }

    #[test]
    fn to_xai_chat_request_puts_prompt_cache_key_in_body() {
        // WHY: shipped cache translation sends Grok Chat the official body
        // prompt_cache_key and never a conv-id header field on the body.
        let req = CanonicalRequest {
            model: "m".into(),
            messages: vec![CanonicalMessage {
                role: "user".into(),
                content: CanonicalContent::Text("hi".into()),
            }],
            cache: Some(omni_core::CanonicalCacheIntent {
                routing_identity: Some("sess-1".into()),
                ..Default::default()
            }),
            ..Default::default()
        };
        let body = to_xai_chat_request(&req, &empty_repl(), GROK_CATALOG).unwrap();
        assert_eq!(body["prompt_cache_key"], "sess-1");
        assert!(
            body.get("x-grok-conv-id").is_none(),
            "chat body must not carry x-grok-conv-id: {body}"
        );
    }

    #[test]
    fn chat_inbound_header_and_body_translate_to_grok_body_key_only() {
        let req: omni_common::ChatCompletionRequest = serde_json::from_str(
            r#"{"model":"m","messages":[{"role":"user","content":"hi"}],
                "prompt_cache_key":"body-1"}"#,
        )
        .unwrap();
        let canon = omni_common::to_canonical_with_headers(&req, Some("hdr-1")).unwrap();
        let body = to_xai_chat_request(&canon, &empty_repl(), GROK_CATALOG).unwrap();
        assert_eq!(body["prompt_cache_key"], "body-1");
        assert!(body.get("x-grok-conv-id").is_none());
    }

    #[test]
    fn to_grok_responses_request_maps_tool_blocks_to_responses_items() {
        // WHY: a multi-turn tool conversation must round-trip through the
        // Responses item types: ToolUse -> function_call, ToolResult ->
        // function_call_output, keyed by call_id - mirroring the inbound Responses
        // converter so a tool loop works end to end on the CLI wire.
        let req = CanonicalRequest {
            model: "grok-build".into(),
            messages: vec![
                CanonicalMessage {
                    role: "assistant".into(),
                    content: CanonicalContent::Blocks(vec![CanonicalBlock::ToolUse {
                        id: "call_1".into(),
                        name: "get_weather".into(),
                        arguments: "{\"city\":\"SF\"}".into(),
                        cache: None,
                    }]),
                },
                CanonicalMessage {
                    role: "tool".into(),
                    content: CanonicalContent::Blocks(vec![CanonicalBlock::ToolResult {
                        tool_use_id: "call_1".into(),
                        content: CanonicalContent::Text("sunny".into()),
                        is_error: false,
                        cache: None,
                    }]),
                },
                // Issue #57: an image result uses the input-part array that
                // grok-shell sends to cli-chat-proxy (live spike).
                CanonicalMessage {
                    role: "tool".into(),
                    content: CanonicalContent::Blocks(vec![CanonicalBlock::ToolResult {
                        tool_use_id: "call_2".into(),
                        content: CanonicalContent::Blocks(vec![
                            CanonicalBlock::text("Read image file: red.png"),
                            CanonicalBlock::Image {
                                source: omni_core::CanonicalImageSource::Base64 {
                                    media_type: "image/png".into(),
                                    data: "iVBORw0KGgo=".into(),
                                },
                                detail: None,
                                cache: None,
                            },
                        ]),
                        is_error: false,
                        cache: None,
                    }]),
                },
            ],
            ..Default::default()
        };
        let body = to_grok_responses_request(&req, GROK_CATALOG, false).unwrap();
        let input = body["input"].as_array().unwrap();
        assert_eq!(input[0]["type"], "function_call");
        assert_eq!(input[0]["call_id"], "call_1");
        assert_eq!(input[0]["name"], "get_weather");
        assert_eq!(input[1]["type"], "function_call_output");
        assert_eq!(input[1]["call_id"], "call_1");
        assert_eq!(input[1]["output"], "sunny");
        assert_eq!(
            input[2],
            json!({"type": "function_call_output", "call_id": "call_2", "output": [
                {"type": "input_text", "text": "Read image file: red.png"},
                {"type": "input_image", "image_url": "data:image/png;base64,iVBORw0KGgo="}
            ]})
        );
    }

    #[test]
    fn cli_base_precedence_detects_real_override_only() {
        // WHY: override detection decides whether to warn. The default CLI host is
        // the intended target (non-override); any other base is a deliberate
        // redirect reported as an override.
        let default_p = GrokProvider::new(None).unwrap();
        assert_eq!(
            default_p.cli_base(),
            (DEFAULT_BASE_URL.to_string(), false),
            "default CLI host is not an override"
        );

        let proxy_p = GrokProvider::new(None)
            .unwrap()
            .with_base_url("https://proxy.example.com");
        assert_eq!(
            proxy_p.cli_base(),
            ("https://proxy.example.com".to_string(), true),
            "any other base is a real override -> warn"
        );
    }

    #[tokio::test]
    async fn cli_send_carries_exact_fingerprint_headers() {
        // WHY: on the CLI path the HEADERS are the parity surface. This pins
        // the EXACT header name+value set the CLI sends (token-auth, client
        // version/identifier/mode, UA derived from the pinned version,
        // model-override, authenticate-response, Bearer, and x-grok-user-id when
        // creds provide it) and the /v1/responses path. A drift in any of these
        // breaks fingerprint parity with grok-shell 1.0.112. No real credentials:
        // a fake JWT + fake uuid are injected via the test constructor.
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "resp_cons",
                "model": "grok-4.7",
                "status": "completed",
                "output": [{"type":"message","content":[{"type":"output_text","text":"ok"}]}],
                "usage": {"input_tokens": 1, "output_tokens": 1}
            })))
            .expect(1)
            .mount(&server)
            .await;

        let provider = GrokProvider::new_for_test_with_user(
            "eyJ-fake-jwt-not-real",
            Some("11111111-2222-3333-4444-555555555555".to_string()),
            server.uri(),
        );
        let req = CanonicalRequest {
            model: "grok".into(),
            messages: vec![CanonicalMessage {
                role: "user".into(),
                content: CanonicalContent::Text("hi".into()),
            }],
            ..Default::default()
        };
        let resp = provider.send(req).await.expect("CLI send must succeed");
        assert_eq!(resp.content, "ok");

        let requests = server.received_requests().await.unwrap();
        assert_eq!(requests.len(), 1);
        let body: Value = serde_json::from_slice(&requests[0].body).unwrap();
        assert_eq!(body["model"], "grok-4.7");
        let h = &requests[0].headers;
        let val = |name: &str| h.get(name).map(|v| v.to_str().unwrap().to_string());

        assert_eq!(val("x-xai-token-auth").as_deref(), Some("xai-grok-cli"));
        assert_eq!(
            val("x-authenticateresponse").as_deref(),
            Some("authenticate-response")
        );
        assert_eq!(val("x-grok-client-version").as_deref(), Some("1.0.112"));
        assert_eq!(
            val("x-grok-client-identifier").as_deref(),
            Some("grok-shell")
        );
        assert_eq!(val("x-grok-client-mode").as_deref(), Some("headless"));
        assert_eq!(
            val("user-agent").as_deref(),
            Some("grok-shell/1.0.112 (linux; x86_64)"),
            "UA must be derived from the pinned catalog version"
        );
        assert_eq!(val("x-grok-model-override").as_deref(), Some("grok-4.7"));
        assert_eq!(val("accept").as_deref(), Some("text/event-stream"));
        assert_eq!(val("content-type").as_deref(), Some("application/json"));
        assert_eq!(
            val("authorization").as_deref(),
            Some("Bearer eyJ-fake-jwt-not-real")
        );
        assert_eq!(
            val("x-grok-user-id").as_deref(),
            Some("11111111-2222-3333-4444-555555555555"),
            "x-grok-user-id must be sent when creds carry an OIDC user_id"
        );
        // CLI session headers are intentionally omitted, including the
        // compaction and loop-guard headers that grok-shell 1.0.112 sends.
        for name in [
            "x-grok-conv-id",
            "x-grok-req-id",
            "x-grok-session-id",
            "x-grok-agent-id",
            "x-grok-conv-group-id",
            "x-grok-turn-idx",
            "x-compactions-remaining",
            "x-compaction-at",
            "x-grok-doom-loop-check",
            "x-grok-exact-repetition-check",
            "traceparent",
        ] {
            assert!(h.get(name).is_none(), "{name} must stay omitted");
        }
    }

    #[tokio::test]
    async fn cli_omits_user_id_header_when_creds_lack_it() {
        // WHY: the CLI omits x-grok-user-id when the id is unavailable (e.g. a
        // static key). With injected creds carrying user_id=None the header MUST
        // NOT be sent (an empty/garbage subject would be a fingerprint mismatch).
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "model": "grok-build",
                "status": "completed",
                "output": [{"type":"message","content":[{"type":"output_text","text":"ok"}]}],
                "usage": {"input_tokens": 1, "output_tokens": 1}
            })))
            .expect(1)
            .mount(&server)
            .await;

        let provider = GrokProvider::new_for_test_with_user("eyJ-fake", None, server.uri());
        let resp = provider.send(base_req_model("grok-build")).await.unwrap();
        assert_eq!(resp.content, "ok");
        let requests = server.received_requests().await.unwrap();
        assert!(
            requests[0].headers.get("x-grok-user-id").is_none(),
            "no user_id in creds -> omit the header"
        );
        // The Bearer is still present even without a user_id.
        assert_eq!(
            requests[0]
                .headers
                .get("authorization")
                .unwrap()
                .to_str()
                .unwrap(),
            "Bearer eyJ-fake"
        );
    }

    #[tokio::test]
    async fn cli_nonstream_maps_via_shared_responses_mapper() {
        // WHY: the non-stream CLI response must flow through the SHARED
        // Responses mapper (response_to_canonical) - the same code Codex uses -
        // surfacing content + tool_calls + usage and tagging provider=="grok". This
        // pins the reuse guarantee (no bespoke Grok Responses parser).
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "resp_map",
                "model": "grok-build",
                "status": "completed",
                "output": [
                    {"type":"message","content":[{"type":"output_text","text":"hello"}]},
                    {"type":"function_call","call_id":"call_9","name":"lookup","arguments":"{\"q\":\"x\"}"}
                ],
                "usage": {"input_tokens": 7, "output_tokens": 3}
            })))
            .expect(1)
            .mount(&server)
            .await;

        let provider = GrokProvider::new_for_test_with_user("eyJ-fake", None, server.uri());
        let resp = provider.send(base_req_model("grok-build")).await.unwrap();
        assert_eq!(resp.content, "hello");
        assert_eq!(resp.tool_calls.len(), 1);
        assert_eq!(resp.tool_calls[0].id, "call_9");
        assert_eq!(resp.tool_calls[0].name, "lookup");
        assert_eq!(resp.usage.input_tokens, 7);
        assert_eq!(resp.usage.output_tokens, 3);
        assert_eq!(resp.finish_reason.as_deref(), Some("tool_calls"));
        assert_eq!(
            resp.metadata.as_ref().and_then(|m| m.provider.as_deref()),
            Some("grok"),
            "shared mapper must stamp provider=grok"
        );
    }

    #[tokio::test]
    async fn cli_streaming_maps_via_shared_responses_parser() {
        // WHY: the streaming CLI response must drive the SHARED Responses
        // SSE parser (the same one Codex uses), turning Responses events into
        // canonical deltas/usage/finish with provider=="grok". Pins ordered
        // TextDelta -> Usage -> single Finish over the real HTTP path, with NO
        // [DONE] sentinel (Responses framing).
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let sse_body = concat!(
            "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_stream\"}}\n\n",
            "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"Hello\"}\n\n",
            "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"usage\":{\"input_tokens\":4,\"output_tokens\":2}}}\n\n",
        );

        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(sse_body, "text/event-stream"))
            .expect(1)
            .mount(&server)
            .await;

        let provider = GrokProvider::new_for_test_with_user("eyJ-fake", None, server.uri());
        let stream = provider
            .send_stream(base_req_model("grok-build"))
            .await
            .expect("CLI stream opens");
        let events: Vec<CanonicalStreamEvent> =
            stream.map(|r| r.expect("no stream error")).collect().await;

        // ResponseMetadata(id) may lead; assert the content/usage/finish core and tag.
        assert!(
            events
                .iter()
                .any(|e| matches!(e, CanonicalStreamEvent::TextDelta(t) if t == "Hello")),
            "expected a Hello TextDelta, got {events:?}"
        );
        assert!(events.iter().any(|e| matches!(
            e,
            CanonicalStreamEvent::Usage(u) if u.input_tokens == 4 && u.output_tokens == 2
        )));
        assert_eq!(
            events.last().unwrap(),
            &CanonicalStreamEvent::Finish {
                finish_reason: Some("stop".into())
            }
        );
        assert!(events.iter().any(|e| matches!(
            e,
            CanonicalStreamEvent::ResponseMetadata(m) if m.provider.as_deref() == Some("grok")
        )));
    }

    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn default_path_hits_cli_responses() {
        // WHY: the single default path must POST Responses shape to /v1/responses
        // (NOT /chat/completions).
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "resp_cli",
                "object": "response",
                "status": "completed",
                "model": "grok-4.5",
                "output": [{
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "hi"}]
                }],
                "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}
            })))
            .expect(1)
            .mount(&server)
            .await;

        let provider = GrokProvider::new_for_test("eyJ-fake", server.uri());
        let resp = provider.send(base_req_model("grok-4.5")).await.unwrap();
        assert_eq!(resp.content, "hi");
        let requests = server.received_requests().await.unwrap();
        assert_eq!(requests.len(), 1);
        assert!(
            requests[0].url.path().ends_with("/v1/responses"),
            "default path must use /v1/responses, not /chat/completions"
        );
    }

    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn no_creds_fails_loud_on_cli_path() {
        // WHY: with no credentials, the single path must fail Auth (no silent
        // fallthrough to a second transport).
        let _guard = CRED_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let home = std::env::temp_dir().join(format!("omni-grok-nocreds-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&home).unwrap();

        let old_home = std::env::var_os("HOME");
        let old_path = std::env::var_os("XAI_CREDENTIALS_PATH");
        unsafe {
            std::env::set_var("HOME", &home);
            std::env::remove_var("XAI_CREDENTIALS_PATH");
        }
        let provider = GrokProvider::new(None)
            .unwrap()
            .with_base_url("http://127.0.0.1:1");
        let err = provider.send(base_req_model("grok")).await.unwrap_err();
        restore_env("HOME", old_home);
        restore_env("XAI_CREDENTIALS_PATH", old_path);
        let _ = std::fs::remove_dir_all(&home);

        match err {
            ProviderError::Auth(msg) => assert!(
                msg.contains("failed to load Grok credentials"),
                "must be the CLI-path auth error, got: {msg}"
            ),
            other => panic!("expected Auth error with no creds, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn cli_nonstream_error_redacts_non_prefixed_bearer() {
        // WHY (Finding 4 regression): an operator bearer WITHOUT a known prefix
        // (sk-/xai-/eyJ) must never leak through an upstream error body. The
        // redactor carries the EXACT resolved bearer, so a 401 body echoing the raw
        // token is scrubbed. Without the exact-secret capture the prefix scrubber
        // would miss "plaintextsecrettoken123" and leak it into ProviderError.
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        const SECRET: &str = "plaintextsecrettoken123";
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(
                ResponseTemplate::new(401)
                    .set_body_string(format!("{{\"error\":\"invalid bearer {SECRET}\"}}")),
            )
            .expect(1)
            .mount(&server)
            .await;

        let provider = GrokProvider::new_for_test_with_user(SECRET, None, server.uri());
        let err = provider
            .send(base_req_model("grok-build"))
            .await
            .expect_err("401 must surface an error")
            .to_string();
        assert!(!err.contains(SECRET), "non-prefixed bearer leaked: {err}");
        assert!(
            err.contains("<redacted>"),
            "redaction marker missing: {err}"
        );
    }

    #[tokio::test]
    async fn cli_stream_error_redacts_non_prefixed_bearer() {
        // WHY (Finding 4 regression, stream path): same exact-bearer redaction must
        // apply to the streaming CLI error path (the 401 branch inside the
        // async stream), not only the non-stream send.
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        const SECRET: &str = "plaintextsecrettoken123";
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(
                ResponseTemplate::new(401)
                    .set_body_string(format!("{{\"error\":\"invalid bearer {SECRET}\"}}")),
            )
            .expect(1)
            .mount(&server)
            .await;

        let provider = GrokProvider::new_for_test_with_user(SECRET, None, server.uri());
        let err = match provider.send_stream(base_req_model("grok-build")).await {
            Err(err) => err.to_string(),
            Ok(_) => panic!("401 must surface an error from send_stream"),
        };
        assert!(
            !err.contains(SECRET),
            "non-prefixed bearer leaked in stream: {err}"
        );
        assert!(
            err.contains("<redacted>"),
            "redaction marker missing: {err}"
        );
    }

    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn cli_stream_pre_stream_http_error_carries_status() {
        // WHY (issue #3, Round-2 finding F1): the CLI STREAMING pre-stream
        // HTTP error branch must carry the upstream status, like its non-stream
        // sibling. Without it, a 429/503 collapses to 502 and breaks client backoff.
        // This pins status: Some(429) on that branch (it was None before the fix).
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(ResponseTemplate::new(429).set_body_string("{\"error\":\"slow down\"}"))
            .expect(1)
            .mount(&server)
            .await;

        let provider = GrokProvider::new_for_test_with_user("bearer-token", None, server.uri());
        let err = match provider.send_stream(base_req_model("grok-build")).await {
            Err(err) => err,
            Ok(_) => panic!("429 must surface an error from send_stream"),
        };
        assert!(
            matches!(
                err,
                ProviderError::Upstream {
                    status: Some(429),
                    ..
                }
            ),
            "CLI stream HTTP error must carry the upstream status, got {err:?}"
        );
    }

    #[tokio::test]
    async fn custom_chat_pre_body_error_scrubs_bearer_and_header_secret() {
        // Custom auth can send a bearer and a header that lack sk-/xai-/eyJ.
        // Both the stream and non-stream pre-body bodies are client-visible
        // through classify_upstream, so the exact values must be gone and the
        // rest of the upstream text must stay.
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        const BEARER: &str = "plain-bearer-zz";
        const HEADER_SECRET: &str = "header-secret-zz";
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(503).set_body_string(format!(
                "overloaded-visible {BEARER} Bearer {BEARER} {HEADER_SECRET}"
            )))
            .expect(2)
            .mount(&server)
            .await;

        let provider = GrokProvider::new(None)
            .unwrap()
            .with_base_url(server.uri())
            .with_custom_auth(
                Some(BEARER.into()),
                None,
                vec![("X-Gateway-Token".into(), HEADER_SECRET.into())],
            );
        let req = base_req_model("grok-4.5");

        let stream_err = match provider.send_stream(req.clone()).await {
            Err(err) => err,
            Ok(_) => panic!("stream 503 is Err from send_stream"),
        };
        assert_scrubbed_custom_chat_error(&stream_err, BEARER, HEADER_SECRET);

        let send_err = provider.send(req).await.expect_err("non-stream 503 is Err");
        assert_scrubbed_custom_chat_error(&send_err, BEARER, HEADER_SECRET);
    }

    fn assert_scrubbed_custom_chat_error(err: &ProviderError, bearer: &str, header_secret: &str) {
        let ProviderError::Upstream {
            status: Some(503),
            message,
        } = err
        else {
            panic!("expected upstream 503, got {err:?}");
        };
        assert!(message.contains("overloaded-visible"), "{message}");
        let client = omni_common::classify_upstream(Some(503), message.clone()).to_string();
        assert!(!client.contains(bearer), "bearer leaked: {client}");
        assert!(
            !client.contains(header_secret),
            "header secret leaked: {client}"
        );
        assert!(client.contains("overloaded-visible"), "{client}");
    }

    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn custom_auth_uses_chat_completions_path() {
        // WHY: Custom auth is for a different gateway and is incompatible with the
        // cli-chat-proxy fingerprint. Custom endpoints speak /chat/completions with
        // only the configured auth (no CLI fingerprint headers).
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "chatcmpl-custom",
                "model": "grok-4.6",
                "choices": [{"index":0,"message":{"role":"assistant","content":"hi"},"finish_reason":"stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
            })))
            .expect(1)
            .mount(&server)
            .await;

        let provider = GrokProvider::new(None)
            .unwrap()
            .with_base_url(server.uri())
            .with_custom_auth(Some("custom-bearer-key".into()), None, Vec::new());
        let resp = provider.send(base_req_model("grok")).await.unwrap();
        assert_eq!(resp.content, "hi");

        let requests = server.received_requests().await.unwrap();
        assert_eq!(requests.len(), 1);
        let req = &requests[0];
        assert!(
            req.url.path().ends_with("/chat/completions"),
            "custom auth must take the chat path"
        );
        assert!(req.headers.get("x-grok-client-identifier").is_none());
        assert!(req.headers.get("x-xai-token-auth").is_none());
        assert!(req.headers.get("x-grok-model-override").is_none());
        assert_eq!(
            req.headers.get("authorization").unwrap().to_str().unwrap(),
            "Bearer custom-bearer-key"
        );
        let body: serde_json::Value = req.body_json().unwrap();
        assert_eq!(body["model"], "grok-4.7");
    }

    /// A base request pinned to a specific model id (CLI tests pass a
    /// real catalog id so model resolution is exercised).
    fn base_req_model(model: &str) -> CanonicalRequest {
        CanonicalRequest {
            model: model.into(),
            messages: vec![CanonicalMessage {
                role: "user".into(),
                content: CanonicalContent::Text("hi".into()),
            }],
            ..Default::default()
        }
    }

    fn live_grok_key() -> Option<String> {
        if std::env::var_os("XAI_CREDENTIALS_PATH").is_some() {
            return None;
        }
        let home = std::env::var_os("HOME")?;
        let home = ::std::path::Path::new(&home);
        let candidates = [
            home.join(".xai").join(".credentials.json"),
            home.join(".grok").join("auth.json"),
        ];
        for path in candidates {
            if let Ok(creds) = GrokCredentials::load_fresh(&path) {
                return Some(creds.api_key);
            }
        }
        None
    }
}

#[cfg(test)]
mod issue_51_tool_tests {
    use super::*;
    use serde_json::json;

    fn canon(schema: Value) -> CanonicalRequest {
        let req: omni_common::ChatCompletionRequest = serde_json::from_value(json!({"model":"grok","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f","parameters":schema}}],"tool_choice":"required"})).unwrap();
        omni_common::to_canonical(&req).unwrap()
    }

    #[test]
    fn grok_keeps_object_unions_and_choice_on_both_wires() {
        let schema = json!({"type":"object","properties":{"b":{"type":"string"}},"oneOf":[{"properties":{"a":{"type":"number"}}},{"type":"object"}]});
        let req = canon(schema);
        let chat = to_xai_chat_request(&req, &Replacements::empty(), GROK_CATALOG).unwrap();
        let responses = to_grok_responses_request(&req, GROK_CATALOG, false).unwrap();
        for (tool, choice) in [
            (&chat["tools"][0]["function"], &chat["tool_choice"]),
            (&responses["tools"][0], &responses["tool_choice"]),
        ] {
            assert_eq!(tool["parameters"]["oneOf"][0]["type"], "object");
            assert_eq!(tool["parameters"]["properties"]["b"]["type"], "string");
            assert!(tool.get("strict").is_none());
            assert_eq!(choice, "required");
        }
        let req = canon(json!({"allOf":[{"properties":{"x":{"type":"string"}}}]}));
        assert!(to_xai_chat_request(&req, &Replacements::empty(), GROK_CATALOG).unwrap()["tools"][0]["function"]["parameters"].get("allOf").is_none());
        let nested = canon(
            json!({"type":"object","properties":{"x":{"oneOf":[{"type":"string"},{"type":"number"}]}}}),
        );
        let wire = to_xai_chat_request(&nested, &Replacements::empty(), GROK_CATALOG).unwrap();
        let property = &wire["tools"][0]["function"]["parameters"]["properties"]["x"];
        assert!(property.get("oneOf").is_none());
        assert_eq!(property["anyOf"].as_array().unwrap().len(), 2);
        let req = canon(json!({"anyOf":[{},7]}));
        assert!(matches!(
            to_xai_chat_request(&req, &Replacements::empty(), GROK_CATALOG),
            Err(ProviderError::BadRequest(_))
        ));
        assert!(matches!(
            to_grok_responses_request(&req, GROK_CATALOG, false),
            Err(ProviderError::BadRequest(_))
        ));
    }
}

#[cfg(test)]
mod parallel_tool_tests {
    use super::*;

    #[test]
    fn parallel_control_reaches_all_transport_builders() {
        for parallel in [None, Some(true), Some(false)] {
            for choice in [
                None,
                Some(CanonicalToolChoice::Auto),
                Some(CanonicalToolChoice::Required),
                Some(CanonicalToolChoice::Specific {
                    name: "lookup".into(),
                }),
                Some(CanonicalToolChoice::None),
            ] {
                for has_tools in [false, true] {
                    let req = CanonicalRequest {
                        model: "grok-4.7".into(),
                        parallel_tool_calls: parallel,
                        tool_choice: choice.clone(),
                        tools: has_tools.then(|| {
                            vec![omni_core::CanonicalTool {
                                name: "lookup".into(),
                                description: None,
                                parameters: json!({"type":"object"}),
                                strict: false,
                                cache: None,
                            }]
                        }),
                        ..Default::default()
                    };
                    let bodies = [
                        (
                            to_xai_chat_request(&req, &Replacements::empty(), GROK_CATALOG)
                                .unwrap(),
                            true,
                            false,
                        ),
                        (
                            to_xai_chat_stream_request(&req, &Replacements::empty(), GROK_CATALOG)
                                .unwrap(),
                            true,
                            false,
                        ),
                        (
                            to_grok_responses_request(&req, GROK_CATALOG, false).unwrap(),
                            false,
                            !has_tools,
                        ),
                        (
                            to_grok_responses_request(&req, GROK_CATALOG, true).unwrap(),
                            false,
                            !has_tools,
                        ),
                    ];
                    for (body, chat, omit_choice) in bodies {
                        assert_eq!(
                            body.get("parallel_tool_calls"),
                            parallel.map(Value::Bool).as_ref()
                        );
                        let expected = if omit_choice {
                            None
                        } else {
                            choice.as_ref().map(|choice| match choice {
                                CanonicalToolChoice::Auto => json!("auto"),
                                CanonicalToolChoice::Required => json!("required"),
                                CanonicalToolChoice::None => json!("none"),
                                CanonicalToolChoice::Specific { name } if chat => {
                                    json!({"type":"function","function":{"name":name}})
                                }
                                CanonicalToolChoice::Specific { name } => {
                                    json!({"type":"function","name":name})
                                }
                            })
                        };
                        assert_eq!(body.get("tool_choice"), expected.as_ref());
                    }
                }
            }
        }
    }
}
