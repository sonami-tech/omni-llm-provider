//! Omni multi-provider server binary.
//!
//! This is the only server binary. Provider-specific protocol, credential, and
//! fingerprint logic stays in `provider-claude`, `provider-grok`, and
//! `provider-codex`; this binary
//! owns HTTP routing, auth, stats, and OpenAI-compatible response framing.
//!
//! ## Supported configuration (per task)
//! - --providers claude,grok,codex   or   OMNI_PROVIDERS=... (comma sep, order preserved).
//!   When omitted, Omni enables all locally detected providers.
//! - --bind 127.0.0.1 by default, or --public as shorthand for --bind 0.0.0.0
//! - Canonical model routing: real model ids (e.g. "claude-sonnet-5-5", "grok-4.7")
//!   route directly when they uniquely identify an enabled provider.
//! - Alias routing: "opus", "sonnet", "haiku", "grok", and "gpt"
//!   resolve to current provider-owned model ids when unique.
//! - Optional prefix routing remains an escape hatch: "grok:foo", "claude:bar", or "codex:bar".
//!
//! ## Surfaces (unified OpenAI-compatible)
//! - POST /v1/chat/completions  (text + sampling; non-stream JSON and stream SSE)
//! - POST /v1/responses          (supported OpenAI Responses subset)
//! - GET  /v1/models , /models
//! - GET  /stats               (plain text by default, auto-refresh every 5s in browsers; ?format=json for JSON)
//! - GET  /stats/json          (JSON alias)
//! - GET  /health
//! - GET  /
//!
//! ## How it uses shared crates (per requirements)
//! - omni-common: auth_layer + AppError (OAI-shaped errors) + the shared http
//!   layer (to_canonical/from_canonical + the SSE stream framer).
//! - omni-core: CanonicalRequest/Response + LlmProvider trait for the delegation contract.
//! - Depends on provider-claude (full fingerprint provider), provider-grok, and provider-codex.
//!
//! ## Routing implementation (pure, unit-testable)
//! See `resolve_provider_and_model` below. Pure function; no side effects.
//! Prefix takes precedence. Provider keys in the map and for prefixes are "claude", "grok", "codex".
//!
//! ## Boundaries
//! - Claude fingerprint logic, stale-cch handling, betas, preamble, and fresh
//!   credential reads stay in `provider-claude`.
//! - Grok wire mapping and fresh xAI credential reads stay in `provider-grok`.
//! - Codex config/auth and Responses wire mapping stay in `provider-codex`.
//! - Auth and stats are server concerns handled here with `omni-common`.
//! - Empty key set (via --no-auth or no OMNI_API_KEYS) means "allow all".
//! - OAuth refresh for Claude/Codex/Grok primary logins is on by default;
//!   control globally or per provider via `--[no-]oauth-refresh[-{claude,codex,grok}]`
//!   or `OMNI_[CLAUDE_|CODEX_|GROK_]OAUTH_REFRESH` / `OMNI_NO_OAUTH_REFRESH`.
//! - Anthropic paths always reject dual non-empty `x-api-key` + `Authorization: Bearer`
//!   as ambiguous credentials (HTTP 400).
//! - Opt-in `--strict-cloud-fidelity` / `OMNI_STRICT_CLOUD_FIDELITY` enforces a single
//!   Anthropic auth header shape (`--anthropic-auth-scheme` / `OMNI_ANTHROPIC_AUTH_SCHEME`:
//!   `api-key` or `oauth`) and OpenAI chat token-cap fields for known model families.
//!
//! Build: cargo build -p omni
//! Run (claude only, no keys needed): OMNI_PROVIDERS=claude cargo run -p omni -- --no-auth --port 18321
//! Test: cargo test -p omni
//!
//! Documented here per "document any findings in the code or note for docs/" (no new .md).

use std::collections::{HashMap, HashSet};
use std::convert::Infallible;
use std::future::Future;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::Context;
use axum::{
    Router,
    body::Body,
    extract::{DefaultBodyLimit, Extension, Json, Query, State},
    http::{HeaderMap, Request, StatusCode, header},
    middleware,
    response::{
        IntoResponse, Response,
        sse::{Event, KeepAlive, Sse},
    },
    routing::{get, post},
};
use clap::Parser;
use futures_util::StreamExt;
use serde::Deserialize;
use tracing::{Instrument, info, warn};
use uuid::Uuid;

#[cfg(test)]
use omni_common::to_canonical;
use omni_common::{
    ActiveRequestGuard, ApiKeyId, AppError, ChatCompletionRequest, ConversationLog, KeyAttribution,
    Stats, TokenUsage, accumulate_anthropic_stream_usage, anthropic_to_canonical,
    canonical_to_anthropic, from_canonical, is_allowed_chat_finish_reason,
    is_anthropic_content_delta, parse_anthropic_object_no_dup_keys, peek_model_string,
    sse_from_canonical_stream_anthropic, to_canonical_with_headers,
    token_usage_from_anthropic_response,
};
use omni_core::{
    AnthropicNativeSurface, BootstrappedProvider, CanonicalResponse, CanonicalStream,
    CanonicalStreamEvent, LlmProvider, NativeAnthropicSseStream, ProviderError,
};

mod cloud_fidelity;
mod log_color;
mod request_status;
use cloud_fidelity::{
    AnthropicAuthScheme, anthropic_cred_presence, classify_openai_token_cap_family,
    strict_anthropic_scheme_ok, validate_strict_token_caps,
};
use log_color::{ColorFields, ColorMode};
use request_status::{
    FinishSite, RequestCompleteParams, format_conv_log_finish_summary, log_request_complete,
    log_request_start, map_anthropic_stop_reason, requested_model_if_differs,
    tokens_from_plain_usage,
};

const OMNI_ASCII_BANNER: &str = r#"
   ___  __  __ _   _ ___
  / _ \|  \/  | \ | |_ _|
 | | | | |\/| |  \| || |
 | |_| | |  | | |\  || |
  \___/|_|  |_|_| \_|___|
"#;

/// CLI for the light omni aggregator.
/// Env vars: OMNI_PROVIDERS, OMNI_BIND, OMNI_PUBLIC, OMNI_PORT, OMNI_NO_AUTH,
/// OMNI_NO_OAUTH_REFRESH, OMNI_STATS_DB, OMNI_STRICT_CLOUD_FIDELITY,
/// OMNI_ANTHROPIC_AUTH_SCHEME (clap env support). OMNI_API_KEYS configures auth
/// keys. OMNI_OAUTH_REFRESH=0 also disables OAuth refresh.
#[derive(Parser, Debug)]
#[command(
    name = "omni",
    version,
    about = "Omni LLM server (claude + grok + codex backends)"
)]
struct Cli {
    /// Comma-separated list of providers to enable (claude,grok,codex). If omitted, all detected providers are enabled.
    #[arg(long, env = "OMNI_PROVIDERS", value_delimiter = ',')]
    providers: Vec<String>,

    /// Listen port.
    #[arg(long, env = "OMNI_PORT", default_value_t = 18321)]
    port: u16,

    /// Listen address. Defaults to localhost only.
    #[arg(long, env = "OMNI_BIND")]
    bind: Option<String>,

    /// Listen on all interfaces. Equivalent to --bind 0.0.0.0.
    #[arg(long, env = "OMNI_PUBLIC")]
    public: bool,

    /// Disable API key auth (if omitted, still allows all unless OMNI_API_KEYS is set).
    #[arg(long, env = "OMNI_NO_AUTH")]
    no_auth: bool,

    /// Force-enable in-process OAuth credential refresh for all providers.
    /// Default is already on; use this with per-provider offs, or after a
    /// global off via env. Equivalent env: OMNI_OAUTH_REFRESH=1.
    #[arg(long = "oauth-refresh", conflicts_with = "no_oauth_refresh")]
    oauth_refresh: bool,

    /// Disable in-process OAuth credential refresh for all providers.
    /// Refresh is on by default. Equivalent env: OMNI_NO_OAUTH_REFRESH=1, or
    /// OMNI_OAUTH_REFRESH=0. Per-provider `--oauth-refresh-*` can re-enable one.
    #[arg(long = "no-oauth-refresh", env = "OMNI_NO_OAUTH_REFRESH")]
    no_oauth_refresh: bool,

    /// Force-enable Claude OAuth refresh (beats global off). Env:
    /// OMNI_CLAUDE_OAUTH_REFRESH=1.
    #[arg(
        long = "oauth-refresh-claude",
        conflicts_with = "no_oauth_refresh_claude"
    )]
    oauth_refresh_claude: bool,

    /// Disable Claude OAuth refresh (beats global on). Env:
    /// OMNI_CLAUDE_OAUTH_REFRESH=0.
    #[arg(
        long = "no-oauth-refresh-claude",
        conflicts_with = "oauth_refresh_claude"
    )]
    no_oauth_refresh_claude: bool,

    /// Force-enable Codex OAuth refresh (beats global off). Env:
    /// OMNI_CODEX_OAUTH_REFRESH=1.
    #[arg(
        long = "oauth-refresh-codex",
        conflicts_with = "no_oauth_refresh_codex"
    )]
    oauth_refresh_codex: bool,

    /// Disable Codex OAuth refresh (beats global on). Env:
    /// OMNI_CODEX_OAUTH_REFRESH=0.
    #[arg(
        long = "no-oauth-refresh-codex",
        conflicts_with = "oauth_refresh_codex"
    )]
    no_oauth_refresh_codex: bool,

    /// Force-enable Grok OAuth refresh (beats global off). Env:
    /// OMNI_GROK_OAUTH_REFRESH=1.
    #[arg(long = "oauth-refresh-grok", conflicts_with = "no_oauth_refresh_grok")]
    oauth_refresh_grok: bool,

    /// Disable Grok OAuth refresh (beats global on). Env:
    /// OMNI_GROK_OAUTH_REFRESH=0.
    #[arg(long = "no-oauth-refresh-grok", conflicts_with = "oauth_refresh_grok")]
    no_oauth_refresh_grok: bool,

    /// Path to the stats redb file. Defaults to `omni-stats.redb` in the
    /// process current working directory. Use a distinct path per concurrent
    /// instance.
    #[arg(long, env = "OMNI_STATS_DB")]
    stats_db: Option<PathBuf>,

    /// Log conversation prompts and responses to stderr.
    #[arg(long, env = "OMNI_LOG_CONVERSATIONS")]
    log_conversations: bool,

    /// File to write conversation logs to. Implies --log-conversations.
    #[arg(long, env = "OMNI_LOG_FILE", conflicts_with = "log_dir")]
    log_file: Option<PathBuf>,

    /// Directory to write one conversation log file per session id.
    #[arg(long, env = "OMNI_LOG_DIR", conflicts_with = "log_file")]
    log_dir: Option<PathBuf>,

    /// Rotate --log-file after this many bytes. Set to 0 to disable rotation.
    #[arg(
        long,
        env = "OMNI_LOG_MAX_BYTES",
        default_value_t = omni_common::DEFAULT_LOG_MAX_BYTES
    )]
    log_max_bytes: u64,

    /// Number of rotated conversation log files to keep.
    #[arg(
        long,
        env = "OMNI_LOG_BACKUPS",
        default_value_t = omni_common::DEFAULT_LOG_BACKUPS
    )]
    log_backups: usize,

    /// Opt-in cloud-fidelity checks: single Anthropic auth header shape and
    /// strict OpenAI chat token-cap fields for known model families.
    #[arg(long, env = "OMNI_STRICT_CLOUD_FIDELITY", default_value_t = false)]
    strict_cloud_fidelity: bool,

    /// Anthropic auth header scheme enforced when --strict-cloud-fidelity is on.
    /// `api-key` requires x-api-key only; `oauth` requires Authorization Bearer only.
    #[arg(
        long,
        env = "OMNI_ANTHROPIC_AUTH_SCHEME",
        value_enum,
        default_value_t = AnthropicAuthScheme::ApiKey
    )]
    anthropic_auth_scheme: AnthropicAuthScheme,

    /// Increase log verbosity. Default is warn. `-v` = info, `-vv` = debug,
    /// `-vvv` = trace. `RUST_LOG` overrides this when set.
    #[arg(short = 'v', long = "verbose", action = clap::ArgAction::Count)]
    verbose: u8,
}

/// Default log filter for a `-v` count when `RUST_LOG` is unset.
///
/// 0 → warn, 1 → info, 2 → debug, 3+ → trace.
fn default_log_filter(verbose: u8) -> &'static str {
    match verbose {
        0 => "warn",
        1 => "info",
        2 => "debug",
        _ => "trace",
    }
}

/// Build the tracing filter: `RUST_LOG` wins when set, otherwise `-v` count.
fn build_env_filter(verbose: u8) -> tracing_subscriber::EnvFilter {
    tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new(default_log_filter(verbose)))
}

/// Apply CLI flags that providers read via process environment.
///
/// Provider crates evaluate `OMNI_OAUTH_REFRESH` / per-provider
/// `OMNI_*_OAUTH_REFRESH` on each load; clap only populates the `Cli` struct, so
/// switches must be written into the process env before providers initialize.
/// Env-only operators skip this path and set those keys directly.
fn apply_cli_env_overrides(cli: &Cli) {
    // SAFETY: single-threaded startup before provider init / worker spawn.
    if cli.no_oauth_refresh {
        unsafe {
            std::env::set_var("OMNI_OAUTH_REFRESH", "0");
            std::env::set_var("OMNI_NO_OAUTH_REFRESH", "1");
        }
        tracing::info!("OAuth credential refresh disabled globally (--no-oauth-refresh)");
    } else if cli.oauth_refresh {
        unsafe {
            std::env::set_var("OMNI_OAUTH_REFRESH", "1");
            std::env::remove_var("OMNI_NO_OAUTH_REFRESH");
        }
        tracing::info!("OAuth credential refresh enabled globally (--oauth-refresh)");
    }

    set_provider_oauth_refresh_env(
        "claude",
        "OMNI_CLAUDE_OAUTH_REFRESH",
        cli.oauth_refresh_claude,
        cli.no_oauth_refresh_claude,
    );
    set_provider_oauth_refresh_env(
        "codex",
        "OMNI_CODEX_OAUTH_REFRESH",
        cli.oauth_refresh_codex,
        cli.no_oauth_refresh_codex,
    );
    set_provider_oauth_refresh_env(
        "grok",
        "OMNI_GROK_OAUTH_REFRESH",
        cli.oauth_refresh_grok,
        cli.no_oauth_refresh_grok,
    );
}

/// Write one provider's on/off CLI switch into process env.
///
/// Must only run during single-threaded startup. Clap `conflicts_with` ensures
/// `enable` and `disable` are never both true.
fn set_provider_oauth_refresh_env(provider: &str, env_key: &str, enable: bool, disable: bool) {
    // SAFETY: only called from apply_cli_env_overrides at single-threaded startup.
    if disable {
        unsafe {
            std::env::set_var(env_key, "0");
        }
        tracing::info!(provider, "OAuth credential refresh disabled for provider");
    } else if enable {
        unsafe {
            std::env::set_var(env_key, "1");
        }
        tracing::info!(provider, "OAuth credential refresh enabled for provider");
    }
}

#[derive(Clone)]
struct ProviderEntry {
    provider: Arc<dyn LlmProvider>,
    /// Optional native Anthropic Messages surface (Claude). Trait-object capability.
    anthropic_native: Option<Arc<dyn AnthropicNativeSurface>>,
    models: Vec<serde_json::Value>,
    catalog: ModelCatalog,
    /// Provider-owned extras allowlist (true = key permitted).
    extras_allowed: fn(&str) -> bool,
}

/// One registered provider factory: detect + bootstrap live in the provider crate.
struct ProviderFactory {
    id: &'static str,
    detected: fn() -> bool,
    detection_source: fn() -> Option<String>,
    bootstrap: fn() -> anyhow::Result<BootstrappedProvider>,
}

fn provider_factories() -> &'static [ProviderFactory] {
    &[
        ProviderFactory {
            id: provider_claude::PROVIDER_ID,
            detected: provider_claude::detected,
            detection_source: provider_claude::detection_source,
            bootstrap: provider_claude::bootstrap,
        },
        ProviderFactory {
            id: provider_grok::PROVIDER_ID,
            detected: provider_grok::detected,
            detection_source: provider_grok::detection_source,
            bootstrap: provider_grok::bootstrap,
        },
        ProviderFactory {
            id: provider_codex::PROVIDER_ID,
            detected: provider_codex::detected,
            detection_source: provider_codex::detection_source,
            bootstrap: provider_codex::bootstrap,
        },
    ]
}

fn factory_for(id: &str) -> Option<&'static ProviderFactory> {
    provider_factories().iter().find(|f| f.id == id)
}

fn entry_from_bootstrap(id: &str, boot: BootstrappedProvider) -> anyhow::Result<ProviderEntry> {
    let models = stamp_owned_by(id, boot.models)?;
    let mut catalog = ModelCatalog::default();
    for (alias, canonical) in boot.aliases {
        catalog.insert(&alias, &canonical);
    }
    Ok(ProviderEntry {
        provider: boot.provider,
        anthropic_native: boot.anthropic_native,
        models,
        catalog,
        extras_allowed: boot.extras_allowed,
    })
}

fn stamp_owned_by(
    provider: &str,
    models: Vec<serde_json::Value>,
) -> anyhow::Result<Vec<serde_json::Value>> {
    models
        .into_iter()
        .map(|mut value| {
            let obj = value
                .as_object_mut()
                .context("provider model catalog entry must serialize as an object")?;
            obj.get("id")
                .and_then(|v| v.as_str())
                .context("provider model catalog entry missing string id")?;
            obj.insert("owned_by".to_string(), serde_json::json!(provider));
            Ok(value)
        })
        .collect()
}

#[derive(Clone, Debug, Default)]
struct ModelCatalog {
    aliases: HashMap<String, String>,
}

#[derive(Clone)]
struct AppState {
    /// Map from provider key ("claude" | "grok" | "codex") to live provider + catalog.
    providers: HashMap<String, ProviderEntry>,
    stats: Option<Arc<Stats>>,
    conversation_log: Option<Arc<ConversationLog>>,
    /// Opt-in strict cloud-fidelity profile (auth shape + OpenAI token caps).
    strict_cloud_fidelity: bool,
    /// Anthropic header scheme required when `strict_cloud_fidelity` is on.
    anthropic_auth_scheme: AnthropicAuthScheme,
}

/// Closed over by the auth middleware (keys + strict profile).
#[derive(Clone)]
struct AuthConfig {
    valid_keys: Arc<HashSet<String>>,
    strict_cloud_fidelity: bool,
    anthropic_auth_scheme: AnthropicAuthScheme,
    /// Present only when the stats database opened. Attribution uses its secret.
    stats: Option<Arc<Stats>>,
}

/// Per-request correlation id (full UUID), generated once in `request_span_layer`
/// and read by the handlers via a request extension. The full UUID is the single
/// root each handler derives from: it forms the response ids (`chatcmpl-{uuid}` /
/// `resp_{uuid}`), and its 8-char prefix (`short_request_id`) is what appears in
/// BOTH the operational span (`request_id=`) and the conversation log. Because
/// both come from this one value, the span's `request_id` and the conversation
/// log's `request` always match (on the short form).
#[derive(Clone)]
struct RequestId(String);

/// One-way stats identity for the authenticated gateway key.
///
/// `id` is HMAC-SHA256 of the domain-separated raw key. The HMAC key stays in
/// the stats database. Session ids keep using [`ApiKeyId`] (the short display
/// mask). This value is not the raw key. When the stats database is unavailable
/// this extension is absent, and no id is invented.
#[derive(Clone, Debug)]
struct GatewayKeyAttribution {
    id: String,
    display: String,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // Parse first so `-v` can set the filter before the subscriber is installed.
    let cli = Cli::parse();

    // Resolve color policy once (env + stderr TTY), then install a field
    // formatter that gives request_id/session_id stable per-value hues and each
    // provider a fixed color. with_ansi gates the level/timestamp escape codes to
    // the same decision so a redirected or piped stream stays plain.
    let color_mode = ColorMode::from_env();
    tracing_subscriber::fmt()
        .with_env_filter(build_env_filter(cli.verbose))
        .with_ansi(matches!(color_mode, ColorMode::On))
        .fmt_fields(ColorFields::new(color_mode))
        .init();

    apply_cli_env_overrides(&cli);
    log_startup_banner();

    let (enabled, provider_source) = select_enabled_providers(&cli.providers)?;
    let detection_detail = format_provider_detection_detail(&enabled, provider_source);
    info!(
        ?enabled,
        source = provider_source,
        detail = %detection_detail,
        "omni enabled providers"
    );

    let mut providers_map: HashMap<String, ProviderEntry> = HashMap::new();
    for name in &enabled {
        let factory = factory_for(name).ok_or_else(|| {
            anyhow::anyhow!("unknown provider in list: {name} (no registered factory)")
        })?;
        let boot = (factory.bootstrap)()
            .with_context(|| format!("failed to initialize {} provider", factory.id))?;
        let entry = entry_from_bootstrap(factory.id, boot)?;
        providers_map.insert(name.clone(), entry);
    }

    let stats_path = cli.stats_db.clone().unwrap_or_else(default_stats_db_path);
    let stats: Option<Arc<Stats>> = match Stats::open(&stats_path) {
        Ok(s) => {
            info!(path = %stats_path.display(), "stats db opened");
            Some(Arc::new(s))
        }
        Err(e) => {
            warn!(path = %stats_path.display(), error = %e, "stats db open failed; continuing with stats disabled");
            None
        }
    };

    let state = AppState {
        providers: providers_map,
        stats,
        conversation_log: build_conversation_log(&cli)?,
        strict_cloud_fidelity: cli.strict_cloud_fidelity,
        anthropic_auth_scheme: cli.anthropic_auth_scheme,
    };
    // Auth keys: empty set => allow-all (see omni-common::auth_layer).
    // Support OMNI_API_KEYS= k1,k2,... for a non-empty set when !--no-auth.
    let (auth_keys, auth_cause, auth_key_count): (Arc<HashSet<String>>, &'static str, usize) =
        if cli.no_auth {
            (Arc::new(HashSet::new()), "--no-auth", 0)
        } else {
            let keys: HashSet<String> = std::env::var("OMNI_API_KEYS")
                .unwrap_or_default()
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            let count = keys.len();
            let cause = if count == 0 {
                "OMNI_API_KEYS empty/unset"
            } else {
                "OMNI_API_KEYS"
            };
            (Arc::new(keys), cause, count)
        };
    info!(
        no_auth_effective = auth_keys.is_empty(),
        cause = auth_cause,
        key_count = auth_key_count,
        strict_cloud_fidelity = state.strict_cloud_fidelity,
        ?state.anthropic_auth_scheme,
        "auth layer ready"
    );

    let bind_host = resolve_bind_host(cli.public, cli.bind.as_deref())?;
    let addr: SocketAddr = format!("{}:{}", bind_host, cli.port).parse()?;
    let startup_lines = startup_summary_lines(&state.providers, &enabled, addr);
    let app = build_router(Arc::new(state), auth_keys);

    for line in startup_lines {
        info!("{}", line);
    }

    axum::serve(tokio::net::TcpListener::bind(addr).await?, app)
        .await
        .context("server error")?;

    Ok(())
}

fn log_startup_banner() {
    info!(
        "\n{}\n\n  Omni LLM Provider\n  Version: {}\n",
        OMNI_ASCII_BANNER.trim_matches('\n'),
        env!("CARGO_PKG_VERSION")
    );
}

/// Largest request body that the Chat, Responses, and Anthropic routes accept.
/// Clients resend the whole history on each turn, and user turns and tool
/// results can carry base64 screenshots, so axum's 2 MB default is too small.
const MAX_REQUEST_BODY_BYTES: usize = 32 * 1024 * 1024;

fn build_router(state: Arc<AppState>, auth_keys: Arc<HashSet<String>>) -> Router {
    let auth = AuthConfig {
        valid_keys: auth_keys,
        strict_cloud_fidelity: state.strict_cloud_fidelity,
        anthropic_auth_scheme: state.anthropic_auth_scheme,
        stats: state.stats.clone(),
    };
    Router::new()
        .route("/health", get(health_handler))
        .route("/", get(root_handler))
        .route("/v1/chat/completions", post(chat_completions_handler))
        .route("/v1/responses", post(responses_handler))
        .route("/v1/messages", post(anthropic_messages_handler))
        .route(
            "/v1/messages/count_tokens",
            post(anthropic_count_tokens_handler),
        )
        .route("/v1/models", get(models_handler))
        .route("/models", get(models_handler))
        .route("/stats", get(stats_handler))
        .route("/stats/json", get(stats_json_handler))
        .with_state(state)
        // Raises the `Json` extractor limit (Chat and Responses). The
        // Anthropic routes read the raw body with the same constant.
        // Of the body-read failures on those routes, only length-limit is 413.
        .layer(DefaultBodyLimit::max(MAX_REQUEST_BODY_BYTES))
        // Always layer; empty keys still run dual-credential / strict checks on
        // Anthropic paths, then allow-all when no membership set is configured.
        .layer(middleware::from_fn({
            let auth = auth.clone();
            move |req, next| omni_auth_layer(auth.clone(), req, next)
        }))
        // Outermost: opens the correlation span before auth runs, so even an
        // auth rejection is logged with a request_id. Layers apply bottom-up,
        // so this must come after the auth layer to wrap it.
        .layer(middleware::from_fn(request_span_layer))
}

async fn omni_auth_layer(
    auth: AuthConfig,
    mut req: Request<Body>,
    next: middleware::Next,
) -> Response {
    let is_anthropic =
        req.uri().path() == "/v1/messages" || req.uri().path() == "/v1/messages/count_tokens";

    let creds = anthropic_cred_presence(req.headers());

    // Always-on for Anthropic paths: dual non-empty credentials are ambiguous
    // (before empty-key passthrough and independent of strict mode).
    if is_anthropic && creds.dual {
        return anthropic_error_response(AppError::BadRequest(
            "Ambiguous credentials: both non-empty x-api-key and Authorization Bearer headers were provided. Send exactly one."
                .into(),
        ));
    }
    if is_anthropic && (creds.ambiguous_bearer || creds.ambiguous_x_api_key) {
        return anthropic_error_response(AppError::BadRequest(
            "Ambiguous credentials: multiple distinct Authorization Bearer or x-api-key values were provided. Send exactly one."
                .into(),
        ));
    }

    if is_anthropic && auth.strict_cloud_fidelity {
        // When any credential material is presented, enforce the configured scheme.
        if let Err(msg) = strict_anthropic_scheme_ok(auth.anthropic_auth_scheme, &creds) {
            return anthropic_error_response(AppError::BadRequest(msg));
        }
        if auth.valid_keys.is_empty() {
            // Open auth: scheme shape only; missing credentials still allowed.
            return next.run(req).await;
        }
        let key = match auth.anthropic_auth_scheme {
            AnthropicAuthScheme::ApiKey => creds.x_api_key.clone(),
            AnthropicAuthScheme::Oauth => creds.bearer_token.clone(),
        };
        return match key {
            Some(key) if auth.valid_keys.contains(&key) => {
                insert_gateway_key(&mut req, &key, auth.stats.as_deref());
                next.run(req).await
            }
            Some(_) => anthropic_error_response(AppError::Unauthorized("Invalid API key".into())),
            None => {
                anthropic_error_response(AppError::Unauthorized(match auth.anthropic_auth_scheme {
                    AnthropicAuthScheme::ApiKey => {
                        "Missing API key. Include an 'x-api-key: <key>' header.".into()
                    }
                    AnthropicAuthScheme::Oauth => {
                        "Missing API key. Include an 'Authorization: Bearer <key>' header.".into()
                    }
                }))
            }
        };
    }

    if auth.valid_keys.is_empty() {
        return next.run(req).await;
    }

    // Default mode: single header (Bearer or, on Anthropic paths, x-api-key).
    // Dual Anthropic credentials already rejected above. Bearer scheme is
    // case-insensitive; scan uses all header values.
    let key = if is_anthropic {
        creds
            .bearer_token
            .clone()
            .or_else(|| creds.x_api_key.clone())
    } else {
        // Non-Anthropic paths: Authorization Bearer only (OpenAI-style).
        creds.bearer_token.clone()
    };

    match key {
        Some(key) if auth.valid_keys.contains(&key) => {
            insert_gateway_key(&mut req, &key, auth.stats.as_deref());
            next.run(req).await
        }
        Some(_) if is_anthropic => {
            anthropic_error_response(AppError::Unauthorized("Invalid API key".into()))
        }
        None if is_anthropic => anthropic_error_response(AppError::Unauthorized(
            "Missing API key. Include an 'x-api-key: <key>' or 'Authorization: Bearer <key>' header."
                .into(),
        )),
        Some(_) => AppError::Unauthorized("Invalid API key".into()).into_response(),
        None => AppError::Unauthorized(
            "Missing API key. Include 'Authorization: Bearer <key>' header.".into(),
        )
        .into_response(),
    }
}

/// Open a correlation span for the request and run the whole downstream inside
/// it, so every `tracing` line (including `warn!`/`error!` emitted from within a
/// provider mid-stream) carries `request_id`. `session_id` is not known until a
/// handler parses the body, so it starts `Empty` and each inference handler
/// records it late via `Span::current().record(...)`.
///
/// The full `request_id` is stashed in a request extension for the handlers to
/// read, so the id in this span and the id in the conversation log are the same
/// value from a single source.
async fn request_span_layer(mut req: Request<Body>, next: middleware::Next) -> Response {
    let request_id = Uuid::new_v4().to_string();
    let short_request_id: String = request_id.chars().take(8).collect();
    let span = tracing::info_span!(
        "request",
        request_id = %short_request_id,
        session_id = tracing::field::Empty,
        provider = tracing::field::Empty,
    );
    // Thin hang breadcrumb; model is unknown until the handler resolves it.
    let _enter = span.enter();
    log_request_start(None);
    drop(_enter);
    req.extensions_mut().insert(RequestId(request_id));
    next.run(req).instrument(span).await
}

/// Read the correlation id that `request_span_layer` stashed in the request
/// extensions. The Anthropic handlers take the raw `Request` (rather than an
/// `Extension` extractor) because they consume the body themselves, so they pull
/// the id out here.
///
/// In production every route goes through `request_span_layer` (see
/// `build_router`), so the extension is always present. The fallback exists only
/// for handlers exercised directly in unit tests, which build a bare `Request`.
/// If it ever fires in production it means a route was mounted without the span
/// layer — a bug — so it emits a `warn!` rather than silently forging a
/// mismatched id. (The chat/responses handlers can't reach this: they use an
/// `Extension<RequestId>` extractor, which 500s outright when the layer is
/// absent. This is the raw-`Request` equivalent of that loud failure.)
fn request_id_from(request: &Request<Body>) -> String {
    match request.extensions().get::<RequestId>() {
        Some(id) => id.0.clone(),
        None => {
            warn!("request without RequestId extension; span layer missing on this route?");
            Uuid::new_v4().to_string()
        }
    }
}

fn auth_key_id(key: &str) -> String {
    let chars: Vec<char> = key.chars().collect();
    if chars.len() < 12 {
        let suffix: String = chars.iter().rev().take(4).rev().collect();
        return format!("...{}", suffix);
    }
    let prefix: String = chars.iter().take(4).collect();
    let suffix: String = chars.iter().rev().take(4).rev().collect();
    format!("{}...{}", prefix, suffix)
}

/// Store the session mask and, when the stats database is open, the HMAC id.
/// Does not log the key. Does not invent an id when `stats` is absent.
fn insert_gateway_key(req: &mut Request<Body>, raw_key: &str, stats: Option<&Stats>) {
    let display = auth_key_id(raw_key);
    req.extensions_mut().insert(ApiKeyId(display.clone()));
    let Some(stats) = stats else {
        return;
    };
    req.extensions_mut().insert(GatewayKeyAttribution {
        id: stats.gateway_key_id(raw_key),
        display,
    });
}

fn attribution_of(key: &Option<GatewayKeyAttribution>) -> Option<KeyAttribution<'_>> {
    key.as_ref().map(|key| KeyAttribution {
        id: key.id.as_str(),
        display: key.display.as_str(),
    })
}

fn default_stats_db_path() -> PathBuf {
    PathBuf::from("omni-stats.redb")
}

fn build_conversation_log(cli: &Cli) -> anyhow::Result<Option<Arc<ConversationLog>>> {
    if let Some(path) = cli.log_dir.as_ref() {
        let log = ConversationLog::to_dir(path)
            .with_context(|| format!("failed to open conversation log dir {}", path.display()))?;
        info!(path = %path.display(), "conversation log enabled in directory mode");
        return Ok(Some(Arc::new(log)));
    }
    if let Some(path) = cli.log_file.as_ref() {
        let log = ConversationLog::to_file(path, cli.log_max_bytes, cli.log_backups)
            .with_context(|| format!("failed to open conversation log file {}", path.display()))?;
        info!(path = %path.display(), "conversation log enabled in file mode");
        return Ok(Some(Arc::new(log)));
    }
    if cli.log_conversations {
        info!("conversation log enabled to stderr");
        return Ok(Some(Arc::new(ConversationLog::to_stderr())));
    }
    Ok(None)
}

impl ModelCatalog {
    fn insert(&mut self, alias: &str, canonical: &str) {
        if let Some(existing) = self.aliases.get(alias) {
            assert_eq!(
                existing, canonical,
                "model alias {alias:?} maps to both {existing:?} and {canonical:?}"
            );
            return;
        }
        self.aliases
            .insert(alias.to_string(), canonical.to_string());
    }

    fn resolve(&self, model: &str) -> Option<&str> {
        self.aliases.get(model).map(String::as_str)
    }
}

fn format_aliases_for_log(providers: &HashMap<String, ProviderEntry>) -> Option<String> {
    // Prefer documented shorthands first, then every other advertised alias for
    // enabled providers (cap length so the launch screen stays readable).
    const MAX_ALIAS_PAIRS: usize = 24;
    let catalogs = provider_catalogs(providers);
    let preferred = ["sonnet", "opus", "haiku", "grok", "gpt"];
    let mut pairs = Vec::new();
    let mut seen = HashSet::new();
    for alias in preferred {
        let matches = model_matches(alias, &catalogs);
        if matches.len() == 1 {
            pairs.push(format!("{}={}", alias, matches[0].1));
            seen.insert(alias.to_string());
        }
    }
    let mut extras: Vec<(String, String)> = Vec::new();
    for entry in providers.values() {
        for (alias, canonical) in &entry.catalog.aliases {
            if alias == canonical || seen.contains(alias) {
                continue;
            }
            // Only unique bare aliases (same rule as routing).
            if model_matches(alias, &catalogs).len() == 1 {
                extras.push((alias.clone(), canonical.clone()));
                seen.insert(alias.clone());
            }
        }
    }
    extras.sort_by(|a, b| a.0.cmp(&b.0));
    for (alias, canonical) in extras {
        pairs.push(format!("{alias}={canonical}"));
    }
    if pairs.is_empty() {
        return None;
    }
    if pairs.len() > MAX_ALIAS_PAIRS {
        let more = pairs.len() - MAX_ALIAS_PAIRS;
        pairs.truncate(MAX_ALIAS_PAIRS);
        Some(format!("{}, +{more} more", pairs.join(", ")))
    } else {
        Some(pairs.join(", "))
    }
}

fn format_completions_example(providers: &HashMap<String, ProviderEntry>) -> String {
    // Prefer short aliases when unique; otherwise a real model id from each
    // enabled provider so the example only names what will actually route.
    let catalogs = provider_catalogs(providers);
    let mut examples = Vec::new();
    for preferred in ["grok", "gpt", "sonnet", "opus", "haiku"] {
        if model_matches(preferred, &catalogs).len() == 1 {
            examples.push(preferred.to_string());
        }
    }
    if examples.is_empty() {
        let mut provider_keys: Vec<_> = providers.keys().cloned().collect();
        provider_keys.sort();
        for key in provider_keys {
            if let Some(entry) = providers.get(&key) {
                if let Some(id) = entry
                    .models
                    .iter()
                    .filter_map(|m| m.get("id").and_then(|v| v.as_str()))
                    .next()
                {
                    examples.push(id.to_string());
                }
            }
        }
    }
    if examples.is_empty() {
        "completions example: (no models enabled)".into()
    } else if examples.len() == 1 {
        format!("completions example: model={}", examples[0])
    } else if examples.len() == 2 {
        format!(
            "completions example: model={} or {}",
            examples[0], examples[1]
        )
    } else {
        let last = examples.pop().unwrap();
        format!(
            "completions example: model={}, or {}",
            examples.join(", "),
            last
        )
    }
}

fn format_models_for_log(providers: &HashMap<String, ProviderEntry>) -> Option<String> {
    let mut provider_keys = providers.keys().cloned().collect::<Vec<_>>();
    provider_keys.sort();
    let mut groups = Vec::new();
    for provider in provider_keys {
        let Some(entry) = providers.get(&provider) else {
            continue;
        };
        let mut model_ids = entry
            .models
            .iter()
            .filter_map(|model| model.get("id").and_then(|id| id.as_str()))
            .map(str::to_string)
            .collect::<Vec<_>>();
        model_ids.sort();
        model_ids.dedup();
        if !model_ids.is_empty() {
            groups.push(format!("{}=[{}]", provider, model_ids.join(",")));
        }
    }
    if groups.is_empty() {
        None
    } else {
        Some(groups.join("; "))
    }
}

fn startup_summary_lines(
    providers: &HashMap<String, ProviderEntry>,
    enabled: &[String],
    addr: SocketAddr,
) -> Vec<String> {
    let model_text = format_models_for_log(providers).unwrap_or_else(|| "none".into());
    let alias_text = format_aliases_for_log(providers).unwrap_or_else(|| "none".into());
    vec![
        format!("omni listening on http://{addr}"),
        format!("providers: {}", enabled.join(",")),
        format!("models: {model_text}"),
        format!("aliases: {alias_text}"),
        format!(
            "oauth refresh: {}",
            omni_common::oauth_refresh_policy_summary()
        ),
        "endpoints: OpenAI Responses POST /v1/responses; OpenAI Chat Completions POST /v1/chat/completions; Anthropic Messages POST /v1/messages".to_string(),
        format!("try: curl http://{addr}/health"),
        format!("models endpoint: curl http://{addr}/v1/models"),
        format!("stats endpoint: curl http://{addr}/stats  (add ?format=json for JSON)"),
        format_completions_example(providers),
    ]
}

/// Resolve the configured listen host. `--public` is intentional shorthand for
/// all interfaces, while the default remains loopback-only.
fn resolve_bind_host(public: bool, bind: Option<&str>) -> anyhow::Result<String> {
    let bind = bind.map(str::trim).filter(|s| !s.is_empty());
    if public && bind.is_some() {
        anyhow::bail!("--public cannot be used with --bind/OMNI_BIND");
    }
    if public {
        return Ok("0.0.0.0".to_string());
    }
    Ok(bind.unwrap_or("127.0.0.1").to_string())
}

fn select_enabled_providers(raw: &[String]) -> anyhow::Result<(Vec<String>, &'static str)> {
    let configured = normalize_provider_list(raw)?;
    if !configured.is_empty() {
        return Ok((configured, "configured"));
    }

    let detected = detect_available_providers();
    if detected.is_empty() {
        anyhow::bail!(
            "no providers detected; configure Claude, Grok, or Codex credentials/custom endpoints, or pass --providers/OMNI_PROVIDERS explicitly"
        );
    }
    Ok((detected, "auto-detected"))
}

/// Concrete why-each-provider detail for the enabled-providers startup line.
fn format_provider_detection_detail(enabled: &[String], source: &str) -> String {
    let mut parts = Vec::new();
    for name in enabled {
        let reason = factory_for(name)
            .and_then(|f| (f.detection_source)())
            .unwrap_or_else(|| {
                if source == "configured" {
                    "configured".into()
                } else {
                    "unknown".into()
                }
            });
        parts.push(format!("{name}={reason}"));
    }
    parts.join("; ")
}

/// Normalize/validate a providers CLI/env list.
/// Accepts registered factory ids, trims, lowercases, dedups in order, rejects unknowns.
fn normalize_provider_list(raw: &[String]) -> anyhow::Result<Vec<String>> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    let known: Vec<&str> = provider_factories().iter().map(|f| f.id).collect();
    for r in raw {
        let p = r.trim().to_lowercase();
        if p.is_empty() {
            continue;
        }
        if factory_for(&p).is_none() {
            anyhow::bail!("unknown provider {:?}; supported: {}", r, known.join(","));
        }
        if seen.insert(p.clone()) {
            out.push(p);
        }
    }
    Ok(out)
}

#[cfg(test)]
fn normalize_providers(raw: &[String]) -> anyhow::Result<Vec<String>> {
    let out = normalize_provider_list(raw)?;
    if out.is_empty() {
        anyhow::bail!("at least one provider required (claude, grok, and/or codex)");
    }
    Ok(out)
}

fn detect_available_providers() -> Vec<String> {
    provider_factories()
        .iter()
        .filter(|f| (f.detected)())
        .map(|f| f.id.to_string())
        .collect()
}

/// Pure routing function. Extracted for easy unit testing of the core logic.
/// Returns (provider_key, provider_model).
///
/// Rules:
/// - If input contains "prefix:rest" (first :), use prefix (lowercased) if enabled
///   and normalize `rest` through that provider's alias catalog.
/// - Else if exactly one provider catalog matches the bare model, route there.
/// - Else if exactly one provider is enabled, route to it and normalize if possible.
/// - Else reject unknown or ambiguous bare names loudly.
fn resolve_provider_and_model(
    model: &str,
    catalogs: &HashMap<String, ModelCatalog>,
) -> Result<(String, String), String> {
    if let Some((pre, rest)) = model.split_once(':') {
        let key = pre.trim().to_lowercase();
        if let Some(catalog) = catalogs.get(&key) {
            let stripped = rest.trim().to_string();
            if stripped.is_empty() {
                return Err(format!("empty model after prefix for provider {}", key));
            }
            let normalized = catalog.resolve(&stripped).unwrap_or(&stripped);
            return Ok((key, normalized.to_string()));
        } else {
            let enabled = enabled_provider_keys(catalogs);
            return Err(format!(
                "provider '{}' not enabled (enabled: [{}])",
                key,
                enabled.join(",")
            ));
        }
    }

    let matches = model_matches(model, catalogs);
    match matches.as_slice() {
        [(provider, canonical)] => return Ok((provider.clone(), canonical.clone())),
        [] => {}
        _ => {
            let providers = matches
                .iter()
                .map(|(provider, canonical)| format!("{provider}:{canonical}"))
                .collect::<Vec<_>>()
                .join(", ");
            return Err(format!(
                "model '{}' is ambiguous across enabled providers ({providers}); use a provider prefix",
                model
            ));
        }
    }

    // Route an unknown id by its leading token. Every real model id across all
    // provider catalogs (current and historic) starts with claude/grok/gpt, so
    // the prefix IS the routing key - no custom `provider:` prefix needed. The
    // model forwards verbatim (pass-through); resolution never rewrites it.
    // Case-sensitive: all real ids are lowercase. Only routes if that provider
    // is enabled, otherwise falls through to the errors below.
    let token = model.split('-').next().unwrap_or("");
    let provider_for_token = match token {
        "claude" => Some("claude"),
        "grok" => Some("grok"),
        "gpt" => Some("codex"),
        _ => None,
    };
    if let Some(provider) = provider_for_token
        && catalogs.contains_key(provider)
    {
        return Ok((provider.to_string(), model.to_string()));
    }

    if catalogs.len() == 1
        && let Some((provider, catalog)) = catalogs.iter().next()
    {
        let normalized = catalog.resolve(model).unwrap_or(model);
        return Ok((provider.clone(), normalized.to_string()));
    }

    Err(format!(
        "unknown model '{}' for enabled providers [{}]; use a listed model id or a provider prefix",
        model,
        enabled_provider_keys(catalogs).join(",")
    ))
}

fn model_matches(model: &str, catalogs: &HashMap<String, ModelCatalog>) -> Vec<(String, String)> {
    let mut matches = catalogs
        .iter()
        .filter_map(|(provider, catalog)| {
            catalog
                .resolve(model)
                .map(|canonical| (provider.clone(), canonical.to_string()))
        })
        .collect::<Vec<_>>();
    matches.sort_by(|a, b| a.0.cmp(&b.0));
    matches
}

fn enabled_provider_keys(catalogs: &HashMap<String, ModelCatalog>) -> Vec<String> {
    let mut enabled = catalogs.keys().cloned().collect::<Vec<_>>();
    enabled.sort();
    enabled
}

fn provider_catalogs(providers: &HashMap<String, ProviderEntry>) -> HashMap<String, ModelCatalog> {
    providers
        .iter()
        .map(|(provider, entry)| (provider.clone(), entry.catalog.clone()))
        .collect()
}

/// Reject `provider_extras` keys the entry's allowlist does not permit.
fn check_provider_extras(
    provider: &str,
    entry: &ProviderEntry,
    extras: Option<&serde_json::Value>,
) -> Result<(), String> {
    let Some(obj) = extras.and_then(|value| value.as_object()) else {
        return Ok(());
    };
    if obj.is_empty() {
        return Ok(());
    }
    if let Some(key) = obj.keys().find(|key| !(entry.extras_allowed)(key)) {
        return Err(format!("unsupported provider extra for {provider}: {key}"));
    }
    Ok(())
}

/// Handler: GET /health
async fn health_handler() -> impl IntoResponse {
    (StatusCode::OK, "ok")
}

/// Handler: GET /
async fn root_handler() -> impl IntoResponse {
    "omni - multi-backend OpenAI-compatible server (claude + grok + codex via canonical model ids, aliases, or provider prefixes)"
}

/// Handler: GET /v1/models (and /models)
async fn models_handler(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let mut data = Vec::new();
    let mut providers = state.providers.keys().collect::<Vec<_>>();
    providers.sort();
    for p in providers {
        if let Some(entry) = state.providers.get(p) {
            data.extend(entry.models.iter().cloned());
        }
    }
    Json(serde_json::json!({ "object": "list", "data": data }))
}

/// Query for GET /stats — mirrors ckb-mcp: human text default, json optional.
#[derive(Debug, Deserialize, Default)]
struct StatsQuery {
    /// Output format: `human` (default) or `json`.
    #[serde(default)]
    format: Option<String>,
}

fn stats_disabled_human() -> String {
    "Omni LLM Provider Stats\n\
     ======================\n\n\
     Stats not enabled\n\
     stats db unavailable; counters not being recorded\n"
        .to_string()
}

fn stats_disabled_json() -> serde_json::Value {
    serde_json::json!({
        "stats_enabled": false,
        "note": "stats db unavailable; counters not being recorded",
    })
}

/// Handler: GET /stats — plain text by default; `?format=json` for JSON.
async fn stats_handler(
    State(state): State<Arc<AppState>>,
    Query(query): Query<StatsQuery>,
) -> Response {
    let format = query.format.as_deref().unwrap_or("human");
    match format {
        "json" => stats_json_response(&state),
        _ => stats_human_response(&state),
    }
}

/// Handler: GET /stats/json — always JSON (alias for `?format=json`).
async fn stats_json_handler(State(state): State<Arc<AppState>>) -> Response {
    stats_json_response(&state)
}

fn stats_human_response(state: &AppState) -> Response {
    let body = match &state.stats {
        Some(stats) => stats.format_human(Some(env!("CARGO_PKG_VERSION"))),
        None => stats_disabled_human(),
    };
    // Refresh keeps a browser tab current without JS; Cache-Control avoids stale
    // intermediate caches. curl and JSON clients ignore Refresh.
    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, "text/plain; charset=utf-8"),
            (header::CACHE_CONTROL, "no-store"),
            (header::HeaderName::from_static("refresh"), "5"),
        ],
        body,
    )
        .into_response()
}

fn stats_json_response(state: &AppState) -> Response {
    let body = match &state.stats {
        Some(stats) => match stats.format_json() {
            Ok(s) => s,
            Err(e) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    [(header::CONTENT_TYPE, "text/plain; charset=utf-8")],
                    format!("failed to serialize stats: {e}"),
                )
                    .into_response();
            }
        },
        None => serde_json::to_string_pretty(&stats_disabled_json())
            .unwrap_or_else(|_| r#"{"stats_enabled":false,"note":"stats db unavailable"}"#.into()),
    };
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "application/json")],
        body,
    )
        .into_response()
}

/// One warning per dropped or relaxed field, and its token merged into
/// `x-omni-dropped`. Sources: the Codex WebSocket path removed a caller output
/// cap; the Claude provider sent a forced tool choice as `auto`; the Claude
/// provider omitted explicit image `detail` (`low`, `high`, or `original`).
/// No-op when none happened. Success and upstream-error responses both get
/// the header.
fn observe_dropped_output_cap(response: Option<&mut Response>) {
    let mut tokens: Vec<&'static str> = Vec::new();
    if let Some(dropped) = omni_common::dropped_output_cap() {
        warn!(
            model = %dropped.model,
            route = %dropped.route,
            requested = dropped.requested,
            "chatgpt websocket dropped caller output cap"
        );
        tokens.push(omni_common::DROPPED_OUTPUT_CAP_HEADER_VALUE);
    }
    if let Some(relaxed) = omni_common::relaxed_tool_choice() {
        warn!(
            model = %relaxed.model,
            route = %relaxed.route,
            kind = %relaxed.kind,
            "claude forced tool_choice sent as auto"
        );
        tokens.push(omni_common::DROPPED_TOOL_CHOICE_HEADER_VALUE);
    }
    if let Some(dropped) = omni_common::dropped_image_detail() {
        warn!(
            model = %dropped.model,
            route = %dropped.route,
            "claude dropped image detail"
        );
        tokens.push(omni_common::DROPPED_IMAGE_DETAIL_HEADER_VALUE);
    }
    if tokens.is_empty() {
        return;
    }
    let Some(response) = response else {
        return;
    };
    let name = header::HeaderName::from_static(omni_common::DROPPED_OUTPUT_CAP_HEADER);
    let mut merged: Vec<String> = response
        .headers()
        .get_all(&name)
        .iter()
        .filter_map(|value| value.to_str().ok())
        .flat_map(|value| value.split(','))
        .map(str::trim)
        .filter(|token| !token.is_empty())
        .map(str::to_string)
        .collect();
    for token in tokens {
        if !merged.iter().any(|existing| existing == token) {
            merged.push(token.to_string());
        }
    }
    if let Ok(value) = header::HeaderValue::from_str(&merged.join(", ")) {
        response.headers_mut().insert(name, value);
    }
}

fn has_dropped_field_note() -> bool {
    omni_common::dropped_output_cap().is_some()
        || omni_common::relaxed_tool_choice().is_some()
        || omni_common::dropped_image_detail().is_some()
}

async fn finish_with_dropped_output_cap<F>(
    route: &'static str,
    fut: F,
) -> Result<axum::response::Response, AppError>
where
    F: Future<Output = Result<axum::response::Response, AppError>>,
{
    omni_common::with_inbound_route(route, async move {
        match fut.await {
            Ok(mut response) => {
                observe_dropped_output_cap(Some(&mut response));
                Ok(response)
            }
            Err(error) => {
                // The request already went upstream without the field. Put
                // the header on the error response before it leaves this
                // scope. Requests with no note stay `Err` so existing
                // callers still match.
                if has_dropped_field_note() {
                    let mut response = error.into_response();
                    observe_dropped_output_cap(Some(&mut response));
                    Ok(response)
                } else {
                    Err(error)
                }
            }
        }
    })
    .await
}

async fn finish_anthropic_response<F>(route: &'static str, fut: F) -> Response
where
    F: Future<Output = Response>,
{
    omni_common::with_inbound_route(route, async move {
        let mut response = fut.await;
        observe_dropped_output_cap(Some(&mut response));
        response
    })
    .await
}

/// Handler: POST /v1/chat/completions
async fn chat_completions_handler(
    state: State<Arc<AppState>>,
    headers: HeaderMap,
    api_key: Option<Extension<ApiKeyId>>,
    key_attr: Option<Extension<GatewayKeyAttribution>>,
    request_id: Extension<RequestId>,
    body: Json<ChatCompletionRequest>,
) -> Result<axum::response::Response, AppError> {
    finish_with_dropped_output_cap("/v1/chat/completions", async move {
        chat_completions_inner(
            state,
            headers,
            api_key,
            key_attr.map(|key| key.0),
            request_id,
            body,
        )
        .await
    })
    .await
}

async fn chat_completions_inner(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    api_key: Option<Extension<ApiKeyId>>,
    key_attr: Option<GatewayKeyAttribution>,
    Extension(RequestId(request_id)): Extension<RequestId>,
    Json(body): Json<ChatCompletionRequest>,
) -> Result<axum::response::Response, AppError> {
    let short_request_id = request_id.chars().take(8).collect::<String>();
    let session_id = chat_session_id(&headers, &body, api_key.as_ref().map(|k| k.0.0.as_str()));
    tracing::Span::current().record("session_id", session_id.as_str());
    log_json(
        &state,
        &session_id,
        &short_request_id,
        ">>>",
        "Inbound Chat Completions body",
        &body,
    );

    let requested_model = body.model.clone();
    let catalogs = provider_catalogs(&state.providers);
    let (prov_key, stripped_model) = resolve_provider_and_model(&requested_model, &catalogs)
        .map_err(|e| record_bad_request(&state, &requested_model, e))?;
    tracing::Span::current().record("provider", prov_key.as_str());
    let stats_key = stats_model_key(&prov_key, &stripped_model);

    let entry = state
        .providers
        .get(&prov_key)
        .ok_or_else(|| AppError::ServerError("provider disappeared".into()))?;
    let provider = &entry.provider;

    // Strict cloud-fidelity token-cap rules for known OpenAI-compatible wire
    // model ids on this chat surface (id shape, not provider backend). Unknown
    // models fail open. See TokenCapFamily docs.
    if state.strict_cloud_fidelity {
        let family = classify_openai_token_cap_family(&stripped_model);
        validate_strict_token_caps(family, body.max_tokens, body.max_completion_tokens)
            .map_err(|e| record_bad_request(&state, &stats_key, e))?;
    }

    // Build canonical *with the stripped model* so the delegated provider sees the real model name.
    let grok_conv_id = match headers.get("x-grok-conv-id") {
        None => None,
        Some(value) => Some(
            value
                .to_str()
                .map_err(|_| {
                    record_bad_request(&state, &stats_key, "x-grok-conv-id must be a string".into())
                })?
                .to_string(),
        ),
    };
    let mut canon = to_canonical_with_headers(&body, grok_conv_id.as_deref())
        .map_err(|e| record_bad_request(&state, &stats_key, e))?;
    canon.model = stripped_model.clone();
    check_provider_extras(&prov_key, entry, canon.provider_extras.as_ref())
        .map_err(|e| record_bad_request(&state, &stats_key, e))?;

    if let Some(stats) = &state.stats {
        stats.record_request(&stats_key, attribution_of(&key_attr));
    }

    let chat_id = format!("chatcmpl-{request_id}");
    let created = omni_common::unix_now_secs();

    if body.stream {
        // Streaming: delegate to the provider's native SSE stream and frame it as
        // OpenAI chat.completion.chunk events (terminated by [DONE]) via the shared
        // serializer. Prefix routing has already selected the provider above.
        let open_started = Instant::now();
        let stream = provider.send_stream(canon).await.map_err(|e| {
            let err_msg = e.to_string();
            // Complete twin only when record_* actually ran (stats present).
            if let Some(stats) = &state.stats {
                stats.record_error(&stats_key, &err_msg);
                log_terminal_error_complete(
                    &stats_key,
                    open_started.elapsed().as_secs_f64() * 1000.0,
                    false, // pre-body: stream never opened
                    false,
                    None,
                    Some(err_msg),
                    Some(requested_model.as_str()),
                    Some(stats.as_ref()),
                );
            }
            map_provider_err(e)
        })?;
        log_text(
            &state,
            &session_id,
            &short_request_id,
            "<<<",
            "Chat Completions stream opened",
            &format!("model={requested_model}"),
        );
        let stream = wrap_stream_for_stats(
            stream,
            state.stats.clone(),
            stats_key.clone(),
            state.conversation_log.clone(),
            session_id.clone(),
            short_request_id.clone(),
            "Chat Completions stream",
            Some(requested_model.clone()),
            key_attr.clone(),
        );
        // Echo the resolved canonical provider model, not shorthand aliases.
        let sse = omni_common::sse_from_canonical_stream(stream, stripped_model, chat_id, created);
        return Ok(sse.into_response());
    }

    // The actual delegation (thin by design).
    let _active = state.stats.as_deref().map(ActiveRequestGuard::new);
    let started = Instant::now();
    let mut canon_resp: CanonicalResponse = provider.send(canon).await.map_err(|e| {
        let err_msg = e.to_string();
        if let Some(stats) = &state.stats {
            stats.record_error(&stats_key, &err_msg);
            log_terminal_error_complete(
                &stats_key,
                started.elapsed().as_secs_f64() * 1000.0,
                false, // send failed before a response body with finish_reason
                false,
                None,
                Some(err_msg),
                Some(requested_model.as_str()),
                Some(stats.as_ref()),
            );
        }
        map_provider_err(e)
    })?;

    // error / error: is HTTP 502 before success accounting. Do not coerce it
    // to stop. Unknown non-error labels stay success and are coerced below.
    if is_error_finish_reason(canon_resp.finish_reason.as_deref()) {
        let err_msg = canon_resp
            .finish_reason
            .clone()
            .unwrap_or_else(|| "error".to_string());
        if let Some(stats) = &state.stats {
            stats.record_error(&stats_key, &err_msg);
            log_terminal_error_complete(
                &stats_key,
                started.elapsed().as_secs_f64() * 1000.0,
                true,
                false,
                canon_resp.finish_reason.clone(),
                Some(err_msg.clone()),
                Some(requested_model.as_str()),
                Some(stats.as_ref()),
            );
        }
        return Err(omni_common::classify_upstream(None, err_msg));
    }

    if let Some(stats) = &state.stats {
        record_response_stats(
            stats,
            &stats_key,
            &canon_resp,
            started,
            attribution_of(&key_attr),
        );
        log_nonstream_response_complete(
            &stats_key,
            &canon_resp,
            started.elapsed().as_secs_f64() * 1000.0,
            Some(requested_model.as_str()),
            Some(stats.as_ref()),
        );
    }

    if let Some(reason) = canon_resp.finish_reason.clone()
        && !is_allowed_chat_finish_reason(&reason)
    {
        warn!(
            finish_reason = %reason,
            "coercing unknown chat finish_reason to stop"
        );
        canon_resp.finish_reason = Some("stop".to_string());
    }

    // Echo the resolved canonical provider model, not shorthand aliases.
    let oai = from_canonical(canon_resp, stripped_model, chat_id, created);
    log_json(
        &state,
        &session_id,
        &short_request_id,
        "<<<",
        "Chat Completions response",
        &oai,
    );
    Ok(Json(oai).into_response())
}

/// Map a provider error to the OAI-shaped AppError. Shared by the stream and
/// non-stream completion paths so they classify errors identically.
fn map_provider_err(e: ProviderError) -> AppError {
    match e {
        ProviderError::Auth(msg) => AppError::Unauthorized(msg),
        ProviderError::BadRequest(msg) => AppError::BadRequest(msg),
        ProviderError::Upstream { status, message } => {
            omni_common::classify_upstream(status, message)
        }
        ProviderError::Other(a) => AppError::ServerError(a.to_string()),
    }
}

/// Attach process-scoped cumulative totals when stats is enabled. Call after
/// the adjacent `record_*` so the line includes the current request/tokens.
/// No stats-clear API exists; only since-launch is emitted.
fn with_since_launch(
    params: RequestCompleteParams,
    stats: Option<&Stats>,
) -> RequestCompleteParams {
    match stats {
        Some(s) => {
            let (req, tok) = s.since_launch_totals();
            params.with_since_launch(req, tok)
        }
        None => params,
    }
}

fn record_bad_request(state: &AppState, model: &str, msg: String) -> AppError {
    // Complete twin only when record_error actually ran (same gate as other sites).
    if let Some(stats) = &state.stats {
        stats.record_error(model, &msg);
        // Pre-body client error: never entered a finish-capable body path.
        let params = with_since_launch(
            RequestCompleteParams::error(
                model,
                FinishSite {
                    entered_body: false,
                    incomplete: false,
                    no_finish_concept: false,
                    finish_latch: None,
                },
                0.0,
            )
            .with_error(Some(msg.clone())),
            Some(stats.as_ref()),
        );
        log_request_complete(&params);
    }
    AppError::BadRequest(msg)
}

fn record_response_stats(
    stats: &Stats,
    model: &str,
    canon_resp: &CanonicalResponse,
    started: Instant,
    key: Option<KeyAttribution<'_>>,
) {
    let usage = TokenUsage {
        input_tokens: canon_resp.usage.input_tokens,
        output_tokens: canon_resp.usage.output_tokens,
        cache_read_input_tokens: canon_resp.usage.cache_read,
        cache_creation_input_tokens: canon_resp.usage.cache_creation,
    };
    let dur_ms = started.elapsed().as_secs_f64() * 1000.0;
    stats.record_response(model, usage, None, dur_ms, key);
}

/// Twin complete line for non-stream success next to `record_response_stats`.
/// Callers must only invoke when stats is Some (record_* actually ran).
fn log_nonstream_response_complete(
    model: &str,
    canon_resp: &CanonicalResponse,
    duration_ms: f64,
    requested_model: Option<&str>,
    stats: Option<&Stats>,
) {
    let finish = FinishSite {
        entered_body: true,
        incomplete: false,
        no_finish_concept: false,
        finish_latch: canon_resp.finish_reason.clone(),
    };
    // Plain u64 usage: all-zero may mean "missing" (CanonicalUsage default).
    // See tokens_from_plain_usage for the temporary presence heuristic.
    let (in_tok, out_tok) = tokens_from_plain_usage(
        canon_resp.usage.input_tokens,
        canon_resp.usage.output_tokens,
        canon_resp.usage.cache_read,
        canon_resp.usage.cache_creation,
    );
    let mut params =
        RequestCompleteParams::ok(model, finish, duration_ms).with_tokens(in_tok, out_tok);
    // Cache presence is plain u64 without Option in CanonicalUsage; omit rather
    // than invent zeros (plan temporary rule).
    if let Some(raw) = requested_model {
        params = params.with_requested_model(requested_model_if_differs(model, raw));
    }
    log_request_complete(&with_since_launch(params, stats));
}

/// Twin complete line for pre-send / transport errors (finish_reason=none).
#[allow(clippy::too_many_arguments)] // internal logging helper; args map 1:1 to FinishSite + context
fn log_terminal_error_complete(
    model: &str,
    duration_ms: f64,
    entered_body: bool,
    incomplete: bool,
    finish_latch: Option<String>,
    error: Option<String>,
    requested_model: Option<&str>,
    stats: Option<&Stats>,
) {
    let finish = FinishSite {
        entered_body,
        incomplete,
        no_finish_concept: false,
        finish_latch,
    };
    let mut params = RequestCompleteParams::error(model, finish, duration_ms).with_error(error);
    if let Some(raw) = requested_model {
        params = params.with_requested_model(requested_model_if_differs(model, raw));
    }
    log_request_complete(&with_since_launch(params, stats));
}

fn is_error_finish_reason(finish_reason: Option<&str>) -> bool {
    matches!(finish_reason, Some("error")) || finish_reason.is_some_and(|r| r.starts_with("error:"))
}

#[allow(clippy::too_many_arguments)] // stream wrapper carries independent stats/logging identity fields
fn wrap_stream_for_stats(
    mut stream: CanonicalStream,
    stats: Option<Arc<Stats>>,
    model: String,
    conversation_log: Option<Arc<ConversationLog>>,
    session_id: String,
    request_id: String,
    label: &'static str,
    requested_model: Option<String>,
    key_attr: Option<GatewayKeyAttribution>,
) -> CanonicalStream {
    // Capture the request span so operational logs emitted while polling the
    // provider stream (including provider-side warn!/error! mid-stream) keep the
    // request_id/session_id fields. The stream outlives the handler, so the span
    // must be entered inside the generator body, not relied upon ambiently.
    let span = tracing::Span::current();
    // Finish labels: "… stream finished" (plan D4).
    let finished_label = format!("{label} finished");
    // Precompute once: emit requested_model= only when client raw differs.
    let requested_model_field = requested_model
        .as_ref()
        .and_then(|raw| requested_model_if_differs(&model, raw));
    let inner = Box::pin(async_stream::stream! {
        let _active = stats.as_deref().map(ActiveRequestGuard::new);
        let started = Instant::now();
        let mut usage = TokenUsage::default();
        let mut usage_observed = false;
        let mut finished = false;
        // Latch last Finish reason synchronously in the Finish arm (before yield).
        let mut finish_latch: Option<String> = None;

        while let Some(item) = futures_util::StreamExt::next(&mut stream).await {
            match item {
                Ok(CanonicalStreamEvent::Usage(u)) => {
                    usage = TokenUsage {
                        input_tokens: u.input_tokens,
                        output_tokens: u.output_tokens,
                        cache_read_input_tokens: u.cache_read,
                        cache_creation_input_tokens: u.cache_creation,
                    };
                    usage_observed = true;
                    yield Ok(CanonicalStreamEvent::Usage(u));
                }
                Ok(CanonicalStreamEvent::Finish { finish_reason }) => {
                    finished = true;
                    // Latch before record_*/yield so twin sees the same value.
                    finish_latch = finish_reason.clone();
                    let dur_ms = started.elapsed().as_secs_f64() * 1000.0;
                    let is_err = is_error_finish_reason(finish_reason.as_deref());
                    // Complete + conv-log finish only with the same branch that
                    // calls record_* (stats present). stats=None → no twin.
                    if is_err {
                        let msg = finish_reason
                            .as_deref()
                            .unwrap_or("error")
                            .trim_start_matches("error:")
                            .trim()
                            .to_string();
                        if let Some(stats) = stats.as_ref() {
                            stats.record_error(&model, &msg);
                            let params = RequestCompleteParams::error(
                                model.clone(),
                                FinishSite {
                                    entered_body: true,
                                    incomplete: false,
                                    no_finish_concept: false,
                                    finish_latch: finish_latch.clone(),
                                },
                                dur_ms,
                            )
                            .with_error(Some(msg))
                            .with_requested_model(requested_model_field.clone());
                            let params = with_since_launch(params, Some(stats.as_ref()));
                            log_request_complete(&params);
                            if let Some(log) = conversation_log.as_ref() {
                                log.log(
                                    &session_id,
                                    &request_id,
                                    "<<<",
                                    &finished_label,
                                    &format_conv_log_finish_summary(&params),
                                );
                            }
                        }
                    } else if let Some(stats) = stats.as_ref() {
                        stats.record_response(
                            &model,
                            usage,
                            None,
                            dur_ms,
                            attribution_of(&key_attr),
                        );
                        let (in_tok, out_tok) = if usage_observed {
                            (Some(usage.input_tokens), Some(usage.output_tokens))
                        } else {
                            (None, None)
                        };
                        let params = RequestCompleteParams::ok(
                            model.clone(),
                            FinishSite {
                                entered_body: true,
                                incomplete: false,
                                no_finish_concept: false,
                                finish_latch: finish_latch.clone(),
                            },
                            dur_ms,
                        )
                        .with_tokens(in_tok, out_tok)
                        .with_requested_model(requested_model_field.clone());
                        let params = with_since_launch(params, Some(stats.as_ref()));
                        log_request_complete(&params);
                        if let Some(log) = conversation_log.as_ref() {
                            log.log(
                                &session_id,
                                &request_id,
                                "<<<",
                                &finished_label,
                                &format_conv_log_finish_summary(&params),
                            );
                        }
                    }
                    yield Ok(CanonicalStreamEvent::Finish { finish_reason });
                }
                Ok(other) => {
                    yield Ok(other);
                }
                Err(e) => {
                    finished = true;
                    let dur_ms = started.elapsed().as_secs_f64() * 1000.0;
                    let err_msg = e.to_string();
                    if let Some(stats) = stats.as_ref() {
                        stats.record_error(&model, &err_msg);
                        let params = RequestCompleteParams::error(
                            model.clone(),
                            FinishSite {
                                entered_body: true,
                                incomplete: false,
                                no_finish_concept: false,
                                finish_latch: finish_latch.clone(),
                            },
                            dur_ms,
                        )
                        .with_error(Some(err_msg))
                        .with_requested_model(requested_model_field.clone());
                        let params = with_since_launch(params, Some(stats.as_ref()));
                        log_request_complete(&params);
                        if let Some(log) = conversation_log.as_ref() {
                            log.log(
                                &session_id,
                                &request_id,
                                "<<<",
                                &finished_label,
                                &format_conv_log_finish_summary(&params),
                            );
                        }
                    }
                    yield Err(e);
                }
            }
        }

        if !finished {
            let dur_ms = started.elapsed().as_secs_f64() * 1000.0;
            if let Some(stats) = stats.as_ref() {
                stats.record_error(&model, "stream ended without Finish event");
                let params = RequestCompleteParams::error(
                    model.clone(),
                    FinishSite {
                        entered_body: true,
                        incomplete: true,
                        no_finish_concept: false,
                        finish_latch: finish_latch.clone(),
                    },
                    dur_ms,
                )
                .with_error(Some("stream ended without Finish event".into()))
                .with_requested_model(requested_model_field.clone());
                let params = with_since_launch(params, Some(stats.as_ref()));
                log_request_complete(&params);
                if let Some(log) = conversation_log.as_ref() {
                    log.log(
                        &session_id,
                        &request_id,
                        "<<<",
                        &finished_label,
                        &format_conv_log_finish_summary(&params),
                    );
                }
            }
        }
    });
    // Enter the request span per-poll (never across an await) so mid-stream logs
    // keep request_id/session_id/provider. Shared adapter lives in omni-common.
    Box::pin(omni_common::span_stream::SpannedStream::new(inner, span))
}

fn stats_model_key(provider: &str, model: &str) -> String {
    format!("{provider}:{model}")
}

fn session_header(headers: &HeaderMap) -> Option<&str> {
    headers.get("x-session-id").and_then(|v| v.to_str().ok())
}

fn chat_session_id(
    headers: &HeaderMap,
    body: &ChatCompletionRequest,
    api_key_id: Option<&str>,
) -> String {
    let user = body
        .extras
        .get("user")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty());
    omni_common::session::resolve_session_id(session_header(headers), user, api_key_id)
}

fn responses_session_id(
    headers: &HeaderMap,
    body: &omni_common::ResponsesRequest,
    api_key_id: Option<&str>,
) -> String {
    let user = body
        .extras
        .get("user")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty());
    omni_common::session::resolve_session_id(session_header(headers), user, api_key_id)
}

fn log_json<T: serde::Serialize>(
    state: &AppState,
    session_id: &str,
    request_id: &str,
    direction: &str,
    label: &str,
    value: &T,
) {
    if let Some(log) = state.conversation_log.as_ref() {
        match serde_json::to_string(value) {
            Ok(body) => log.log(session_id, request_id, direction, label, &body),
            Err(e) => log.log(
                session_id,
                request_id,
                direction,
                label,
                &format!("<json serialization failed: {e}>"),
            ),
        }
    }
}

fn log_text(
    state: &AppState,
    session_id: &str,
    request_id: &str,
    direction: &str,
    label: &str,
    content: &str,
) {
    if let Some(log) = state.conversation_log.as_ref() {
        log.log(session_id, request_id, direction, label, content);
    }
}

async fn anthropic_messages_handler(
    state: State<Arc<AppState>>,
    headers: HeaderMap,
    api_key: Option<Extension<ApiKeyId>>,
    key_attr: Option<Extension<GatewayKeyAttribution>>,
    request: Request<Body>,
) -> Response {
    finish_anthropic_response("/v1/messages", async move {
        match anthropic_messages_inner(
            state.0,
            headers,
            api_key,
            key_attr.map(|key| key.0),
            request,
        )
        .await
        {
            Ok(response) => response,
            Err(error) => anthropic_error_response(error),
        }
    })
    .await
}

async fn anthropic_messages_inner(
    state: Arc<AppState>,
    headers: HeaderMap,
    api_key: Option<Extension<ApiKeyId>>,
    key_attr: Option<GatewayKeyAttribution>,
    request: Request<Body>,
) -> Result<Response, AppError> {
    let request_id = request_id_from(&request);
    let short_request_id = request_id.chars().take(8).collect::<String>();
    // Retain original bytes for Claude native path (prepare from the client body,
    // not a canonical round-trip).
    let raw_bytes = read_anthropic_body_bytes(request).await?;
    let requested_model = peek_model_string(&raw_bytes).unwrap_or_else(|| "<missing>".into());

    // Peek-only parse for session/logging (Claude arm still prepares from original bytes).
    let peek_body: serde_json::Value =
        serde_json::from_slice(&raw_bytes).unwrap_or(serde_json::json!({}));
    let session_id = anthropic_session_id(
        &headers,
        peek_body
            .get("metadata")
            .and_then(|metadata| metadata.get("user_id"))
            .and_then(|value| value.as_str()),
        api_key.as_ref().map(|key| key.0.0.as_str()),
        &short_request_id,
    );

    // Shared model resolver (same as chat) — identity only.
    let catalogs = provider_catalogs(&state.providers);
    let (prov_key, stripped_model) =
        resolve_provider_and_model(&requested_model, &catalogs).map_err(AppError::BadRequest)?;

    let span = tracing::Span::current();
    span.record("session_id", session_id.as_str());
    span.record("provider", prov_key.as_str());
    log_json(
        &state,
        &session_id,
        &short_request_id,
        ">>>",
        "Inbound Anthropic Messages body",
        &peek_body,
    );

    // Capability-based dual-mode: optional native surface → raw path; else translated.
    let Some(entry) = state.providers.get(&prov_key) else {
        return Err(AppError::ServerError("provider disappeared".into()));
    };
    if entry.anthropic_native.is_some() {
        anthropic_messages_via_native(
            state,
            api_key,
            key_attr,
            raw_bytes,
            &prov_key,
            requested_model,
            stripped_model,
            session_id,
            short_request_id,
        )
        .await
    } else {
        anthropic_messages_translated(
            state,
            api_key,
            key_attr,
            &raw_bytes,
            &prov_key,
            requested_model,
            stripped_model,
            session_id,
            short_request_id,
        )
        .await
    }
}

/// Native Anthropic path via optional `AnthropicNativeSurface` capability.
/// Never runs `anthropic_to_canonical`.
#[allow(clippy::too_many_arguments)]
async fn anthropic_messages_via_native(
    state: Arc<AppState>,
    _api_key: Option<Extension<ApiKeyId>>,
    key_attr: Option<GatewayKeyAttribution>,
    raw_bytes: Vec<u8>,
    prov_key: &str,
    requested_model: String,
    stripped_model: String,
    session_id: String,
    short_request_id: String,
) -> Result<Response, AppError> {
    let Some(entry) = state.providers.get(prov_key) else {
        return Err(AppError::BadRequest(format!(
            "Anthropic /v1/messages: provider '{prov_key}' is not enabled"
        )));
    };
    let Some(native) = entry.anthropic_native.as_ref() else {
        return Err(AppError::ServerError(format!(
            "provider '{prov_key}' does not expose native Anthropic support"
        )));
    };

    // Parse once for prepare; strip `{provider}:` prefix only when present.
    let mut raw_body: serde_json::Value = serde_json::from_slice(&raw_bytes)
        .map_err(|e| AppError::BadRequest(format!("invalid JSON: {e}")))?;
    if let Some(model) = raw_body.get("model").and_then(|v| v.as_str()) {
        if let Some((prefix, rest)) = model.split_once(':') {
            if prefix.eq_ignore_ascii_case(prov_key) {
                if rest.trim().is_empty() {
                    return Err(AppError::BadRequest(format!(
                        "empty model after {prov_key} provider prefix"
                    )));
                }
                raw_body["model"] = serde_json::Value::String(rest.trim().to_string());
            }
        }
    }
    // Prefer catalog-stripped model when no prefix strip happened (aliases).
    if raw_body
        .get("model")
        .and_then(|v| v.as_str())
        .is_some_and(|m| m == requested_model && m != stripped_model && !m.contains(':'))
    {
        raw_body["model"] = serde_json::Value::String(stripped_model.clone());
    }

    let prepared = native
        .prepare_messages(raw_body, true)
        .map_err(map_anthropic_prepare_err)?;
    if !prepared.dropped_fields.is_empty() {
        warn!(
            dropped = ?prepared.dropped_fields,
            "anthropic request dropped non-forwarded client body fields"
        );
    }

    let stats_key = stats_model_key(prov_key, &prepared.model_canonical);
    if let Some(stats) = &state.stats {
        stats.record_request(&stats_key, attribution_of(&key_attr));
    }

    log_json(
        &state,
        &session_id,
        &short_request_id,
        ">>>",
        "Anthropic upstream body",
        prepared.body(),
    );

    if prepared.stream {
        let open_started = Instant::now();
        let stream = native
            .send_messages_stream(&prepared, &session_id)
            .await
            .map_err(|error| {
                let err_msg = error.to_string();
                if let Some(stats) = &state.stats {
                    stats.record_error(&stats_key, &err_msg);
                    log_terminal_error_complete(
                        &stats_key,
                        open_started.elapsed().as_secs_f64() * 1000.0,
                        false,
                        false,
                        None,
                        Some(err_msg),
                        Some(prepared.requested_model.as_str()),
                        Some(stats.as_ref()),
                    );
                }
                map_provider_err(error)
            })?;
        log_text(
            &state,
            &session_id,
            &short_request_id,
            "<<<",
            "Anthropic Messages stream opened",
            &format!("model={}", prepared.requested_model),
        );
        return Ok(anthropic_sse_response(
            stream,
            state.stats.clone(),
            state.conversation_log.clone(),
            stats_key,
            session_id,
            short_request_id,
            Some(prepared.requested_model.clone()),
            key_attr.clone(),
        ));
    }

    let _active = state.stats.as_deref().map(ActiveRequestGuard::new);
    let started = Instant::now();
    let value = native
        .send_messages_json(&prepared, &session_id)
        .await
        .map_err(|error| {
            let err_msg = error.to_string();
            if let Some(stats) = &state.stats {
                stats.record_error(&stats_key, &err_msg);
                log_terminal_error_complete(
                    &stats_key,
                    started.elapsed().as_secs_f64() * 1000.0,
                    false,
                    false,
                    None,
                    Some(err_msg),
                    Some(prepared.requested_model.as_str()),
                    Some(stats.as_ref()),
                );
            }
            map_provider_err(error)
        })?;
    let dur_ms = started.elapsed().as_secs_f64() * 1000.0;
    let usage = token_usage_from_anthropic_response(&value);
    if let Some(stats) = &state.stats {
        stats.record_response(&stats_key, usage, None, dur_ms, attribution_of(&key_attr));
        let stop_plain = value
            .get("stop_reason")
            .and_then(|v| v.as_str())
            .map(map_anthropic_stop_reason);
        let (in_tok, out_tok) = tokens_from_plain_usage(
            usage.input_tokens,
            usage.output_tokens,
            usage.cache_read_input_tokens,
            usage.cache_creation_input_tokens,
        );
        let params = RequestCompleteParams::ok(
            stats_key.clone(),
            FinishSite {
                entered_body: true,
                incomplete: false,
                no_finish_concept: false,
                finish_latch: stop_plain,
            },
            dur_ms,
        )
        .with_tokens(in_tok, out_tok)
        .with_requested_model(requested_model_if_differs(
            &stats_key,
            &prepared.requested_model,
        ));
        let params = with_since_launch(params, Some(stats.as_ref()));
        log_request_complete(&params);
    }
    log_json(
        &state,
        &session_id,
        &short_request_id,
        "<<<",
        "Anthropic Messages response",
        &value,
    );
    Ok((anthropic_request_id_header(&short_request_id), Json(value)).into_response())
}

/// Translated Anthropic path for Grok/Codex: Anthropic → Canonical → provider → Anthropic.
#[allow(clippy::too_many_arguments)]
async fn anthropic_messages_translated(
    state: Arc<AppState>,
    _api_key: Option<Extension<ApiKeyId>>,
    key_attr: Option<GatewayKeyAttribution>,
    raw_bytes: &[u8],
    prov_key: &str,
    requested_model: String,
    stripped_model: String,
    session_id: String,
    short_request_id: String,
) -> Result<Response, AppError> {
    let body = parse_anthropic_object_no_dup_keys(raw_bytes)
        .map_err(|e| AppError::BadRequest(e.to_string()))?;

    let mut canon =
        anthropic_to_canonical(&body, prov_key).map_err(|e| AppError::BadRequest(e.to_string()))?;
    // Provider sees stripped model (no client prefix).
    canon.model = stripped_model.clone();

    let stream = body
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let entry = state
        .providers
        .get(prov_key)
        .ok_or_else(|| AppError::ServerError("provider disappeared".into()))?;
    check_provider_extras(prov_key, entry, canon.provider_extras.as_ref())
        .map_err(AppError::BadRequest)?;
    let provider = &entry.provider;

    let stats_key = stats_model_key(prov_key, &stripped_model);
    if let Some(stats) = &state.stats {
        stats.record_request(&stats_key, attribution_of(&key_attr));
    }

    let message_id = format!("msg_{short_request_id}");

    if stream {
        // Open upstream BEFORE HTTP 200 + message_start (plan §4.3 stream open order).
        let open_started = Instant::now();
        let upstream = provider.send_stream(canon).await.map_err(|error| {
            let err_msg = error.to_string();
            if let Some(stats) = &state.stats {
                stats.record_error(&stats_key, &err_msg);
                log_terminal_error_complete(
                    &stats_key,
                    open_started.elapsed().as_secs_f64() * 1000.0,
                    false,
                    false,
                    None,
                    Some(err_msg),
                    Some(requested_model.as_str()),
                    Some(stats.as_ref()),
                );
            }
            map_anthropic_translated_provider_err(error)
        })?;
        log_text(
            &state,
            &session_id,
            &short_request_id,
            "<<<",
            "Anthropic Messages (translated) stream opened",
            &format!("model={requested_model} provider={prov_key}"),
        );
        // Wrap for stats then frame as Anthropic SSE.
        let stream = wrap_stream_for_stats(
            upstream,
            state.stats.clone(),
            stats_key.clone(),
            state.conversation_log.clone(),
            session_id.clone(),
            short_request_id.clone(),
            "Anthropic Messages translated stream",
            Some(requested_model.clone()),
            key_attr.clone(),
        );
        let sse = sse_from_canonical_stream_anthropic(stream, stripped_model, message_id);
        let mut response = sse.into_response();
        response.headers_mut().insert(
            header::HeaderName::from_static("x-request-id"),
            request_id_header(&short_request_id),
        );
        return Ok(response);
    }

    let _active = state.stats.as_deref().map(ActiveRequestGuard::new);
    let started = Instant::now();
    let canon_resp = provider.send(canon).await.map_err(|error| {
        let err_msg = error.to_string();
        if let Some(stats) = &state.stats {
            stats.record_error(&stats_key, &err_msg);
            log_terminal_error_complete(
                &stats_key,
                started.elapsed().as_secs_f64() * 1000.0,
                false,
                false,
                None,
                Some(err_msg),
                Some(requested_model.as_str()),
                Some(stats.as_ref()),
            );
        }
        map_anthropic_translated_provider_err(error)
    })?;

    if let Some(stats) = &state.stats {
        record_response_stats(
            stats,
            &stats_key,
            &canon_resp,
            started,
            attribution_of(&key_attr),
        );
        log_nonstream_response_complete(
            &stats_key,
            &canon_resp,
            started.elapsed().as_secs_f64() * 1000.0,
            Some(requested_model.as_str()),
            Some(stats.as_ref()),
        );
    }

    let value = canonical_to_anthropic(&canon_resp, &stripped_model).map_err(|e| {
        // Protocol/shape error after successful upstream → 502
        AppError::http(502, e.to_string())
    })?;
    log_json(
        &state,
        &session_id,
        &short_request_id,
        "<<<",
        "Anthropic Messages (translated) response",
        &value,
    );
    Ok((anthropic_request_id_header(&short_request_id), Json(value)).into_response())
}

async fn anthropic_count_tokens_handler(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    api_key: Option<Extension<ApiKeyId>>,
    key_attr: Option<Extension<GatewayKeyAttribution>>,
    request: Request<Body>,
) -> Response {
    finish_anthropic_response("/v1/messages/count_tokens", async move {
        match anthropic_count_tokens_inner(
            state,
            headers,
            api_key,
            key_attr.map(|key| key.0),
            request,
        )
        .await
        {
            Ok(response) => response,
            Err(error) => anthropic_error_response(error),
        }
    })
    .await
}

async fn anthropic_count_tokens_inner(
    state: Arc<AppState>,
    headers: HeaderMap,
    api_key: Option<Extension<ApiKeyId>>,
    key_attr: Option<GatewayKeyAttribution>,
    request: Request<Body>,
) -> Result<Response, AppError> {
    let request_id = request_id_from(&request);
    let short_request_id = request_id.chars().take(8).collect::<String>();
    let raw_bytes = read_anthropic_body_bytes(request).await?;
    let requested_model = peek_model_string(&raw_bytes).unwrap_or_else(|| "<missing>".into());
    let peek_body: serde_json::Value =
        serde_json::from_slice(&raw_bytes).unwrap_or(serde_json::json!({}));
    let session_id = anthropic_session_id(
        &headers,
        peek_body
            .get("metadata")
            .and_then(|metadata| metadata.get("user_id"))
            .and_then(|value| value.as_str()),
        api_key.as_ref().map(|key| key.0.0.as_str()),
        &short_request_id,
    );

    let catalogs = provider_catalogs(&state.providers);
    let (prov_key, stripped_model) =
        resolve_provider_and_model(&requested_model, &catalogs).map_err(AppError::BadRequest)?;

    let span = tracing::Span::current();
    span.record("session_id", session_id.as_str());
    span.record("provider", prov_key.as_str());

    // count_tokens is native-surface only (Claude today); others → 400.
    let Some(entry) = state.providers.get(&prov_key) else {
        return Err(AppError::ServerError("provider disappeared".into()));
    };
    let Some(native) = entry.anthropic_native.as_ref() else {
        return Err(AppError::BadRequest(format!(
            "token counting is not supported for provider '{prov_key}' on Anthropic /v1/messages/count_tokens"
        )));
    };

    let mut raw_body: serde_json::Value = serde_json::from_slice(&raw_bytes)
        .map_err(|e| AppError::BadRequest(format!("invalid JSON: {e}")))?;
    if let Some(model) = raw_body.get("model").and_then(|v| v.as_str()) {
        if let Some((prefix, rest)) = model.split_once(':') {
            if prefix.eq_ignore_ascii_case(&prov_key) {
                if rest.trim().is_empty() {
                    return Err(AppError::BadRequest(format!(
                        "empty model after {prov_key} provider prefix"
                    )));
                }
                raw_body["model"] = serde_json::Value::String(rest.trim().to_string());
            }
        }
    }
    if raw_body
        .get("model")
        .and_then(|v| v.as_str())
        .is_some_and(|m| m == requested_model && m != stripped_model && !m.contains(':'))
    {
        raw_body["model"] = serde_json::Value::String(stripped_model);
    }

    let prepared = native
        .prepare_count_tokens(raw_body)
        .map_err(map_anthropic_prepare_err)?;
    let stats_key = stats_model_key(&prov_key, &prepared.model_canonical);
    if let Some(stats) = &state.stats {
        // Request only. The count_tokens estimate is not generation usage.
        stats.record_request(&stats_key, attribution_of(&key_attr));
    }
    log_json(
        &state,
        &session_id,
        &short_request_id,
        ">>>",
        "Anthropic count_tokens upstream body",
        prepared.body(),
    );

    let started = Instant::now();
    let value = native
        .send_count_tokens(&prepared, &session_id)
        .await
        .map_err(|error| {
            let err_msg = error.to_string();
            if let Some(stats) = &state.stats {
                stats.record_error(&stats_key, &err_msg);
                log_terminal_error_complete(
                    &stats_key,
                    started.elapsed().as_secs_f64() * 1000.0,
                    false,
                    false,
                    None,
                    Some(err_msg),
                    Some(prepared.requested_model.as_str()),
                    Some(stats.as_ref()),
                );
            }
            map_provider_err(error)
        })?;
    Ok((anthropic_request_id_header(&short_request_id), Json(value)).into_response())
}

async fn read_anthropic_body_bytes(request: Request<Body>) -> Result<Vec<u8>, AppError> {
    let body = axum::body::to_bytes(request.into_body(), MAX_REQUEST_BODY_BYTES)
        .await
        .map_err(anthropic_body_read_error)?;
    Ok(body.to_vec())
}

/// Map a `to_bytes` failure on `/v1/messages` and `/v1/messages/count_tokens`.
/// A length-limit error is 413 `request_too_large`. Every other read failure
/// stays 400. Chat and Responses do not use this mapping.
fn anthropic_body_read_error(error: axum::Error) -> AppError {
    use std::error::Error as StdError;
    let length_limit = StdError::source(&error)
        .is_some_and(|source| source.is::<http_body_util::LengthLimitError>());
    let message = format!("failed to read body: {error}");
    if length_limit {
        AppError::Http(StatusCode::PAYLOAD_TOO_LARGE, message)
    } else {
        AppError::BadRequest(message)
    }
}

/// Status mapping for translated Anthropic path only (plan §4.3).
/// Never returns gateway 401 for upstream/provider credential failures.
fn map_anthropic_translated_provider_err(e: ProviderError) -> AppError {
    match e {
        ProviderError::Auth(msg) => AppError::http(502, format!("provider credentials: {msg}")),
        ProviderError::BadRequest(msg) => AppError::BadRequest(msg),
        ProviderError::Upstream { status, message } => {
            let msg = format!("upstream: {message}");
            match status {
                Some(429) => AppError::rate_limited(msg),
                Some(401 | 403) => AppError::http(502, msg),
                Some(413) => AppError::http(413, msg),
                Some(s) if (400..500).contains(&s) => AppError::BadRequest(msg),
                Some(s) if (500..600).contains(&s) => AppError::http(502, msg),
                _ => AppError::http(502, msg),
            }
        }
        ProviderError::Other(a) => AppError::http(502, a.to_string()),
    }
}

fn map_anthropic_prepare_err(error: ProviderError) -> AppError {
    match error {
        ProviderError::Auth(message) => AppError::Unauthorized(message),
        ProviderError::BadRequest(message) => AppError::BadRequest(message),
        ProviderError::Upstream { status, message } => {
            omni_common::classify_upstream(status, message)
        }
        ProviderError::Other(error) => AppError::ServerError(error.to_string()),
    }
}

fn anthropic_session_id(
    headers: &HeaderMap,
    metadata_user: Option<&str>,
    api_key_id: Option<&str>,
    request_id: &str,
) -> String {
    if let Some(session) = session_header(headers).filter(|value| !value.is_empty()) {
        return session.to_string();
    }
    if let Some(user) = metadata_user.filter(|value| !value.is_empty()) {
        return format!("user:{user}");
    }
    if let Some(key) = api_key_id.filter(|value| !value.is_empty()) {
        return format!("key:{key}");
    }
    format!("anth:{request_id}")
}

#[allow(clippy::too_many_arguments)] // SSE response factory; args are independent stream/session fields
fn anthropic_sse_response(
    mut upstream: NativeAnthropicSseStream,
    stats: Option<Arc<Stats>>,
    conversation_log: Option<Arc<ConversationLog>>,
    model: String,
    session_id: String,
    request_id: String,
    requested_model: Option<String>,
    key_attr: Option<GatewayKeyAttribution>,
) -> Response {
    let response_request_id = request_id.clone();
    // Keep the request span active across the SSE stream so provider-side logs
    // emitted while relaying Anthropic frames retain request_id/session_id.
    // Entered per-poll via SpannedStream (below), never held across an await.
    let span = tracing::Span::current();
    // Precompute once: emit requested_model= only when client raw differs.
    let requested_model_field = requested_model
        .as_ref()
        .and_then(|raw| requested_model_if_differs(&model, raw));
    let stream = async_stream::stream! {
        let _active = stats.as_deref().map(ActiveRequestGuard::new);
        let started = Instant::now();
        let mut usage = TokenUsage::default();
        let mut usage_observed = false;
        let mut ttft_ms: Option<f64> = None;
        let mut stream_failed = false;
        let mut saw_message_stop = false;
        // Logging-only latch of last terminal stop_reason from message_delta.
        let mut stop_reason_latch: Option<String> = None;
        // Exactly one request_complete even if multiple record_error fire.
        let mut complete_snapshot: Option<RequestCompleteParams> = None;

        yield Ok::<Event, Infallible>(Event::default().comment("ok"));

        while let Some(item) = upstream.next().await {
            match item {
                Ok(frame) => {
                    // Presence of usage on message_start / message_delta marks
                    // token fields as observed for the complete line.
                    let had_usage_fields = match frame.event.as_str() {
                        "message_start" => frame
                            .data
                            .get("message")
                            .and_then(|m| m.get("usage"))
                            .is_some(),
                        "message_delta" => frame.data.get("usage").is_some(),
                        _ => false,
                    };
                    accumulate_anthropic_stream_usage(&frame.event, &frame.data, &mut usage);
                    if had_usage_fields {
                        usage_observed = true;
                    }
                    // Latch terminal stop_reason from message_delta frames.
                    if frame.event == "message_delta"
                        || frame.data.get("type").and_then(|v| v.as_str()) == Some("message_delta")
                    {
                        if let Some(sr) = frame
                            .data
                            .pointer("/delta/stop_reason")
                            .and_then(|v| v.as_str())
                            .filter(|s| !s.is_empty())
                        {
                            stop_reason_latch = Some(map_anthropic_stop_reason(sr));
                        }
                    }
                    if ttft_ms.is_none()
                        && is_anthropic_content_delta(&frame.event, &frame.data)
                    {
                        ttft_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
                    }
                    let upstream_error_message = if frame.event == "error"
                        || frame.data.get("type").and_then(|v| v.as_str()) == Some("error")
                    {
                        Some(
                            frame
                                .data
                                .pointer("/error/message")
                                .and_then(|v| v.as_str())
                                .or_else(|| frame.data.get("message").and_then(|v| v.as_str()))
                                .unwrap_or("anthropic stream error")
                                .to_string(),
                        )
                    } else {
                        None
                    };
                    if let Some(message) = upstream_error_message {
                        stream_failed = true;
                        // Complete only when record_* ran (stats Some).
                        if let Some(stats) = stats.as_ref() {
                            stats.record_error(&model, &message);
                            if complete_snapshot.is_none() {
                                let dur_ms = started.elapsed().as_secs_f64() * 1000.0;
                                let params = RequestCompleteParams::error(
                                    model.clone(),
                                    FinishSite {
                                        entered_body: true,
                                        incomplete: false,
                                        no_finish_concept: false,
                                        finish_latch: stop_reason_latch.clone(),
                                    },
                                    dur_ms,
                                )
                                .with_error(Some(message))
                                .with_requested_model(requested_model_field.clone());
                                let params = with_since_launch(params, Some(stats.as_ref()));
                                log_request_complete(&params);
                                complete_snapshot = Some(params);
                            }
                        }
                    }
                    if frame.event == "message_stop"
                        || frame.data.get("type").and_then(|v| v.as_str()) == Some("message_stop")
                    {
                        saw_message_stop = true;
                    }
                    // Native surface owns response replacements; edge relays frames.
                    match anthropic_sse_event(&frame.event, &frame.data) {
                        Ok(event) => yield Ok(event),
                        Err(error) => {
                            stream_failed = true;
                            if let Some(stats) = stats.as_ref() {
                                stats.record_error(&model, &error);
                                if complete_snapshot.is_none() {
                                    let dur_ms = started.elapsed().as_secs_f64() * 1000.0;
                                    let params = RequestCompleteParams::error(
                                        model.clone(),
                                        FinishSite {
                                            entered_body: true,
                                            incomplete: false,
                                            no_finish_concept: false,
                                            finish_latch: stop_reason_latch.clone(),
                                        },
                                        dur_ms,
                                    )
                                    .with_error(Some(error.clone()))
                                    .with_requested_model(requested_model_field.clone());
                                    let params = with_since_launch(params, Some(stats.as_ref()));
                                    log_request_complete(&params);
                                    complete_snapshot = Some(params);
                                }
                            }
                            yield Ok(anthropic_error_event(&error));
                            break;
                        }
                    }
                }
                Err(error) => {
                    let message = truncate_for_sse(&error.to_string());
                    stream_failed = true;
                    if let Some(stats) = stats.as_ref() {
                        stats.record_error(&model, &message);
                        if complete_snapshot.is_none() {
                            let dur_ms = started.elapsed().as_secs_f64() * 1000.0;
                            let params = RequestCompleteParams::error(
                                model.clone(),
                                FinishSite {
                                    entered_body: true,
                                    incomplete: false,
                                    no_finish_concept: false,
                                    finish_latch: stop_reason_latch.clone(),
                                },
                                dur_ms,
                            )
                            .with_error(Some(message.clone()))
                            .with_requested_model(requested_model_field.clone());
                            let params = with_since_launch(params, Some(stats.as_ref()));
                            log_request_complete(&params);
                            complete_snapshot = Some(params);
                        }
                    }
                    yield Ok(anthropic_error_event(&message));
                    break;
                }
            }
        }

        if !stream_failed && !saw_message_stop {
            stream_failed = true;
            let message = "anthropic stream ended before message_stop";
            if let Some(stats) = stats.as_ref() {
                stats.record_error(&model, message);
                if complete_snapshot.is_none() {
                    let dur_ms = started.elapsed().as_secs_f64() * 1000.0;
                    let params = RequestCompleteParams::error(
                        model.clone(),
                        FinishSite {
                            entered_body: true,
                            incomplete: true,
                            no_finish_concept: false,
                            finish_latch: stop_reason_latch.clone(),
                        },
                        dur_ms,
                    )
                    .with_error(Some(message.into()))
                    .with_requested_model(requested_model_field.clone());
                    let params = with_since_launch(params, Some(stats.as_ref()));
                    log_request_complete(&params);
                    complete_snapshot = Some(params);
                }
            }
            yield Ok(anthropic_error_event(message));
        }
        if !stream_failed {
            let dur_ms = started.elapsed().as_secs_f64() * 1000.0;
            if let Some(stats) = stats.as_ref() {
                stats.record_response(
                    &model,
                    usage,
                    ttft_ms,
                    dur_ms,
                    attribution_of(&key_attr),
                );

                // Success twin only at AS5 (end-of-pump finalize), with record_*.
                let (in_tok, out_tok) = if usage_observed {
                    (Some(usage.input_tokens), Some(usage.output_tokens))
                } else {
                    (None, None)
                };
                let params = RequestCompleteParams::ok(
                    model.clone(),
                    FinishSite {
                        entered_body: true,
                        incomplete: false,
                        no_finish_concept: false,
                        finish_latch: stop_reason_latch.clone(),
                    },
                    dur_ms,
                )
                .with_tokens(in_tok, out_tok)
                .with_ttft_ms(ttft_ms)
                .with_requested_model(requested_model_field.clone());
                let params = with_since_launch(params, Some(stats.as_ref()));
                log_request_complete(&params);
                complete_snapshot = Some(params);
            }
        }
        // Conv-log finish only when a terminal twin exists (stats-aligned).
        if let (Some(log), Some(params)) = (conversation_log.as_ref(), complete_snapshot.as_ref()) {
            log.log(
                &session_id,
                &request_id,
                "<<<",
                "Anthropic Messages stream finished",
                &format_conv_log_finish_summary(params),
            );
        }
    };
    // Enter the request span per-poll rather than holding an Entered guard across
    // the stream's awaits. Shared adapter lives in omni-common.
    let stream = omni_common::span_stream::SpannedStream::new(Box::pin(stream), span);
    let sse = Sse::new(stream).keep_alive(KeepAlive::default());
    let mut response = sse.into_response();
    response.headers_mut().insert(
        header::HeaderName::from_static("x-request-id"),
        request_id_header(&response_request_id),
    );
    response
}

fn anthropic_sse_event(event: &str, data: &serde_json::Value) -> Result<Event, String> {
    let payload = serde_json::to_string(data)
        .map_err(|error| format!("failed to serialize Anthropic SSE frame: {error}"))?;
    Ok(Event::default().event(event).data(payload))
}

fn anthropic_error_event(message: &str) -> Event {
    Event::default().event("error").data(
        serde_json::json!({
            "type": "error",
            "error": {"type": "api_error", "message": message},
        })
        .to_string(),
    )
}

fn truncate_for_sse(message: &str) -> String {
    const MAX: usize = 500;
    if message.chars().count() <= MAX {
        return message.to_string();
    }
    let mut out = message.chars().take(MAX).collect::<String>();
    out.push_str("... (truncated)");
    out
}

fn anthropic_request_id_header(request_id: &str) -> [(header::HeaderName, header::HeaderValue); 1] {
    [(
        header::HeaderName::from_static("x-request-id"),
        request_id_header(request_id),
    )]
}

fn request_id_header(request_id: &str) -> header::HeaderValue {
    header::HeaderValue::from_str(request_id)
        .unwrap_or_else(|_| header::HeaderValue::from_static("unknown"))
}

/// Anthropic-flavored `error.type` for a translated HTTP status, for the
/// Anthropic-native (`/v1/messages`) error envelope. `classify_upstream` routes
/// 400 and 404 through the dedicated `AppError::BadRequest`/`NotFound` variants,
/// so the statuses that actually reach here via `AppError::Http` are
/// 409/422/413/429/502/503/504 (plus 408->504). 413 is Omni's own body-length
/// limit or an upstream 413. Everything else falls through to `api_error`.
fn anthropic_error_type_for_status(status: StatusCode) -> &'static str {
    match status.as_u16() {
        413 => "request_too_large",
        429 => "rate_limit_error",
        400 | 409 | 422 => "invalid_request_error",
        404 => "not_found_error",
        _ => "api_error",
    }
}

fn anthropic_error_response(error: AppError) -> Response {
    let (status, kind) = match &error {
        AppError::Unauthorized(_) => (StatusCode::UNAUTHORIZED, "authentication_error"),
        AppError::BadRequest(_) => (StatusCode::BAD_REQUEST, "invalid_request_error"),
        AppError::NotFound(_) => (StatusCode::NOT_FOUND, "not_found_error"),
        AppError::ServerError(_) => (StatusCode::INTERNAL_SERVER_ERROR, "api_error"),
        AppError::Http(s, _) => (*s, anthropic_error_type_for_status(*s)),
    };
    (
        status,
        Json(serde_json::json!({
            "type": "error",
            "error": {"type": kind, "message": error.to_string()},
        })),
    )
        .into_response()
}

/// Handler for POST /v1/responses (OpenAI Responses API protocol).
///
/// Contract (pinned by the responses tests below + omni-common::responses):
/// same prefix routing as chat completions; unsupported input shapes map to
/// BadRequest; non-stream returns the Responses envelope; stream:true returns
/// Responses SSE events (response.created ... response.completed, no [DONE]).
async fn responses_handler(
    state: State<Arc<AppState>>,
    headers: HeaderMap,
    api_key: Option<Extension<ApiKeyId>>,
    key_attr: Option<Extension<GatewayKeyAttribution>>,
    request_id: Extension<RequestId>,
    body: Json<omni_common::ResponsesRequest>,
) -> Result<axum::response::Response, AppError> {
    finish_with_dropped_output_cap("/v1/responses", async move {
        responses_inner(
            state,
            headers,
            api_key,
            key_attr.map(|key| key.0),
            request_id,
            body,
        )
        .await
    })
    .await
}

async fn responses_inner(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    api_key: Option<Extension<ApiKeyId>>,
    key_attr: Option<GatewayKeyAttribution>,
    Extension(RequestId(request_id)): Extension<RequestId>,
    Json(body): Json<omni_common::ResponsesRequest>,
) -> Result<axum::response::Response, AppError> {
    let short_request_id = request_id.chars().take(8).collect::<String>();
    let session_id =
        responses_session_id(&headers, &body, api_key.as_ref().map(|k| k.0.0.as_str()));
    tracing::Span::current().record("session_id", session_id.as_str());
    log_json(
        &state,
        &session_id,
        &short_request_id,
        ">>>",
        "Inbound Responses body",
        &body,
    );

    let requested_model = body.model.clone();
    let catalogs = provider_catalogs(&state.providers);
    let (prov_key, stripped_model) = resolve_provider_and_model(&requested_model, &catalogs)
        .map_err(|e| record_bad_request(&state, &requested_model, e))?;
    tracing::Span::current().record("provider", prov_key.as_str());
    let stats_key = stats_model_key(&prov_key, &stripped_model);

    let entry = state
        .providers
        .get(&prov_key)
        .ok_or_else(|| AppError::ServerError("provider disappeared".into()))?;
    let provider = &entry.provider;

    // Convert the Responses request to canonical, then swap in the stripped model
    // so the delegated provider sees the real backend model name. Unsupported
    // input shapes are rejected loudly as a 400 naming the offender.
    let mut canon = omni_common::responses_to_canonical(&body)
        .map_err(|e| record_bad_request(&state, &stats_key, e))?;
    canon.model = stripped_model.clone();
    check_provider_extras(&prov_key, entry, canon.provider_extras.as_ref())
        .map_err(|e| record_bad_request(&state, &stats_key, e))?;

    if let Some(stats) = &state.stats {
        stats.record_request(&stats_key, attribution_of(&key_attr));
    }

    let response_id = format!("resp_{request_id}");
    let created_at = omni_common::unix_now_secs();

    if body.stream {
        let open_started = Instant::now();
        let stream = provider.send_stream(canon).await.map_err(|e| {
            let err_msg = e.to_string();
            if let Some(stats) = &state.stats {
                stats.record_error(&stats_key, &err_msg);
                log_terminal_error_complete(
                    &stats_key,
                    open_started.elapsed().as_secs_f64() * 1000.0,
                    false,
                    false,
                    None,
                    Some(err_msg),
                    Some(requested_model.as_str()),
                    Some(stats.as_ref()),
                );
            }
            map_provider_err(e)
        })?;
        log_text(
            &state,
            &session_id,
            &short_request_id,
            "<<<",
            "Responses stream opened",
            &format!("model={requested_model}"),
        );
        let stream = wrap_stream_for_stats(
            stream,
            state.stats.clone(),
            stats_key.clone(),
            state.conversation_log.clone(),
            session_id.clone(),
            short_request_id.clone(),
            "Responses stream",
            Some(requested_model.clone()),
            key_attr.clone(),
        );
        // Echo the resolved canonical provider model, not shorthand aliases.
        let sse = omni_common::sse_from_canonical_stream_responses(
            stream,
            stripped_model,
            response_id,
            created_at,
        );
        return Ok(sse.into_response());
    }

    let _active = state.stats.as_deref().map(ActiveRequestGuard::new);
    let started = Instant::now();
    let canon_resp: CanonicalResponse = provider.send(canon).await.map_err(|e| {
        let err_msg = e.to_string();
        if let Some(stats) = &state.stats {
            stats.record_error(&stats_key, &err_msg);
            log_terminal_error_complete(
                &stats_key,
                started.elapsed().as_secs_f64() * 1000.0,
                false,
                false,
                None,
                Some(err_msg),
                Some(requested_model.as_str()),
                Some(stats.as_ref()),
            );
        }
        map_provider_err(e)
    })?;
    if let Some(stats) = &state.stats {
        record_response_stats(
            stats,
            &stats_key,
            &canon_resp,
            started,
            attribution_of(&key_attr),
        );
        log_nonstream_response_complete(
            &stats_key,
            &canon_resp,
            started.elapsed().as_secs_f64() * 1000.0,
            Some(requested_model.as_str()),
            Some(stats.as_ref()),
        );
    }
    let resp =
        omni_common::responses_from_canonical(canon_resp, stripped_model, response_id, created_at);
    log_json(
        &state,
        &session_id,
        &short_request_id,
        "<<<",
        "Responses response",
        &resp,
    );
    Ok(Json(resp).into_response())
}

#[cfg(test)]
mod tests {
    use super::*;
    use omni_common::ChatMessage; // test constructors build requests literally
    use omni_core::LlmProvider; // for the smoke
    use tracing_test::traced_test; // correlation-span assertions capture log output

    // A tracing Layer that records, for every event, the event's own `probe`
    // field alongside the `request_id` of the span the registry resolves as the
    // event's scope (`ctx.event_scope`). That scope follows the subscriber's
    // current-span stack, which is exactly what a `Span::enter` guard held across
    // an await corrupts: when request A's guard is still on the stack while
    // request B's event fires, B's resolved scope walks to A's span, so this
    // captures probe="B" with request_id="A". The isolation test asserts that
    // never happens.
    #[derive(Clone, Default)]
    struct SpanProbeLayer {
        // (probe_value, current_request_id) per captured event.
        seen: std::sync::Arc<std::sync::Mutex<Vec<(String, String)>>>,
    }

    // Typed value stashed in each request span's extensions at creation, read
    // back at event time. Avoids parsing formatted-field strings.
    struct CapturedRequestId(String);

    impl<S> tracing_subscriber::Layer<S> for SpanProbeLayer
    where
        S: tracing::Subscriber + for<'a> tracing_subscriber::registry::LookupSpan<'a>,
    {
        fn on_new_span(
            &self,
            attrs: &tracing::span::Attributes<'_>,
            id: &tracing::span::Id,
            ctx: tracing_subscriber::layer::Context<'_, S>,
        ) {
            struct GrabId(Option<String>);
            impl tracing::field::Visit for GrabId {
                fn record_debug(&mut self, f: &tracing::field::Field, v: &dyn std::fmt::Debug) {
                    if f.name() == "request_id" {
                        self.0 = Some(format!("{v:?}").trim_matches('"').to_string());
                    }
                }
            }
            let mut g = GrabId(None);
            attrs.record(&mut g);
            if let Some(rid) = g.0 {
                if let Some(span) = ctx.span(id) {
                    span.extensions_mut().insert(CapturedRequestId(rid));
                }
            }
        }

        fn on_event(
            &self,
            event: &tracing::Event<'_>,
            ctx: tracing_subscriber::layer::Context<'_, S>,
        ) {
            // Pull the `probe` field off the event.
            struct Grab(Option<String>);
            impl tracing::field::Visit for Grab {
                fn record_str(&mut self, f: &tracing::field::Field, v: &str) {
                    if f.name() == "probe" {
                        self.0 = Some(v.to_string());
                    }
                }
                fn record_debug(&mut self, f: &tracing::field::Field, v: &dyn std::fmt::Debug) {
                    if f.name() == "probe" && self.0.is_none() {
                        self.0 = Some(format!("{v:?}").trim_matches('"').to_string());
                    }
                }
            }
            let mut g = Grab(None);
            event.record(&mut g);
            let Some(probe) = g.0 else { return };

            // Collect EVERY request_id in the event's span scope, root-to-leaf.
            // Recording the whole set (not just the leaf) means a leaked ancestor
            // span shows up as an extra id, so the test can assert the scope is
            // EXACTLY the request's own id -- catching contamination that a
            // keep-last probe would hide.
            let mut ids = Vec::new();
            if let Some(scope) = ctx.event_scope(event) {
                for span in scope.from_root() {
                    if let Some(captured) = span.extensions().get::<CapturedRequestId>() {
                        ids.push(captured.0.clone());
                    }
                }
            }
            self.seen.lock().unwrap().push((probe, ids.join(",")));
        }
    }

    fn catalog_from_boot(boot: omni_core::BootstrappedProvider) -> ModelCatalog {
        let mut catalog = ModelCatalog::default();
        for (alias, canonical) in boot.aliases {
            catalog.insert(&alias, &canonical);
        }
        catalog
    }

    fn catalogs_claude_grok() -> HashMap<String, ModelCatalog> {
        let claude =
            provider_claude::from_provider(provider_claude::ClaudeProvider::new().expect("claude"))
                .expect("claude boot");
        let grok =
            provider_grok::from_provider(provider_grok::GrokProvider::new(None).expect("grok"))
                .expect("grok boot");
        HashMap::from([
            ("claude".to_string(), catalog_from_boot(claude)),
            ("grok".to_string(), catalog_from_boot(grok)),
        ])
    }

    fn catalogs_claude_grok_codex() -> HashMap<String, ModelCatalog> {
        let mut catalogs = catalogs_claude_grok();
        let codex =
            provider_codex::from_provider(provider_codex::CodexProvider::new().expect("codex"))
                .expect("codex boot");
        catalogs.insert("codex".to_string(), catalog_from_boot(codex));
        catalogs
    }

    fn catalogs_only_claude() -> HashMap<String, ModelCatalog> {
        let claude =
            provider_claude::from_provider(provider_claude::ClaudeProvider::new().expect("claude"))
                .expect("claude boot");
        HashMap::from([("claude".to_string(), catalog_from_boot(claude))])
    }

    /// Grok catalog + models for mock LlmProvider entries (StaticProvider tests).
    fn grok_models_and_catalog() -> (Vec<serde_json::Value>, ModelCatalog) {
        let boot =
            provider_grok::from_provider(provider_grok::GrokProvider::new(None).expect("grok"))
                .expect("grok boot");
        let models = stamp_owned_by("grok", boot.models).expect("stamp");
        let catalog = {
            let mut catalog = ModelCatalog::default();
            for (alias, canonical) in boot.aliases {
                catalog.insert(&alias, &canonical);
            }
            catalog
        };
        (models, catalog)
    }

    #[test]
    fn test_resolve_prefix_grok() {
        let catalogs = catalogs_claude_grok();
        let (k, m) = resolve_provider_and_model("grok:foo-bar", &catalogs).unwrap();
        assert_eq!(k, "grok");
        assert_eq!(m, "foo-bar");
    }

    #[test]
    fn test_resolve_prefix_claude() {
        let catalogs = catalogs_claude_grok();
        // WHY (pass-through): the substring matcher is deleted. A dated id that is
        // not an exact catalog canonical/alias (`claude-3-5-sonnet-20241022`) is no
        // longer rewritten to claude-sonnet-4-6; the explicit provider prefix pins
        // it to claude and forwards the model RAW so echo/stats match the wire.
        let (k, m) =
            resolve_provider_and_model("CLAUDE:claude-3-5-sonnet-20241022", &catalogs).unwrap();
        assert_eq!(k, "claude");
        assert_eq!(m, "claude-3-5-sonnet-20241022");

        // A model id matching no alias is likewise left raw.
        let (k, m) = resolve_provider_and_model("CLAUDE:claude-2.1", &catalogs).unwrap();
        assert_eq!(k, "claude");
        assert_eq!(m, "claude-2.1");
    }

    #[test]
    fn test_resolve_bare_single_provider() {
        let catalogs = catalogs_only_claude();
        let (k, m) = resolve_provider_and_model("my-model", &catalogs).unwrap();
        assert_eq!(k, "claude");
        assert_eq!(m, "my-model");
    }

    #[test]
    fn test_resolve_bare_multi_unknown_errors() {
        let catalogs = catalogs_claude_grok();
        let err = resolve_provider_and_model("bare-model", &catalogs).unwrap_err();
        assert!(err.contains("unknown model"));
    }

    #[test]
    fn test_token_routing_sends_unknown_id_to_its_provider_raw() {
        // WHY (id-token routing): every real model id starts with claude/grok/gpt,
        // so an unknown id's leading token IS its routing key. In a multi-provider
        // catalog an unmatched id must route to the provider its token names and
        // forward RAW (pass-through), not error and not get rewritten. This is what
        // lets an id outside the catalog (a retired one such as claude-sonnet-5, or
        // a future grok) route by its leading token, and is the fix for the
        // silent-remap bug's sibling:
        // OpenAI-door requests for unknown ids now have a defined destination.
        let catalogs = catalogs_claude_grok_codex();
        for (input, provider) in [
            ("claude-sonnet-5", "claude"),
            ("claude-future-9", "claude"),
            ("grok-9-future", "grok"),
            ("gpt-9-future", "codex"),
        ] {
            let (k, m) = resolve_provider_and_model(input, &catalogs).unwrap();
            assert_eq!(
                (k.as_str(), m.as_str()),
                (provider, input),
                "{input} must route to {provider} and forward raw"
            );
        }
    }

    #[test]
    fn test_token_routing_requires_the_provider_enabled() {
        // WHY (P4): token routing only fires for an ENABLED provider. With codex
        // disabled but >1 provider still enabled (so the single-provider fallback
        // does NOT catch it), a `gpt-`prefixed id has no destination and must 4xx.
        // Written in a multi-provider catalog on purpose: in single-provider mode
        // the fallback would route it to the sole provider instead of erroring.
        let catalogs = catalogs_claude_grok(); // codex intentionally absent
        assert!(!catalogs.contains_key("codex"));
        let err = resolve_provider_and_model("gpt-9-future", &catalogs).unwrap_err();
        assert!(
            err.contains("unknown model"),
            "gpt-* with codex disabled must be unroutable: {err}"
        );
    }

    #[test]
    fn test_unroutable_non_token_id_errors() {
        // WHY: an id whose leading token is none of claude/grok/gpt (e.g. a
        // mistral id) has no routing key and no single-provider fallback in a
        // multi-provider catalog -> it must 4xx with guidance to use a prefix.
        let catalogs = catalogs_claude_grok_codex();
        let err = resolve_provider_and_model("mistral-large", &catalogs).unwrap_err();
        assert!(
            err.contains("unknown model") || err.contains("provider prefix"),
            "unroutable id must error: {err}"
        );
    }

    #[test]
    fn test_resolve_bare_canonical_and_aliases_when_unique() {
        let catalogs = catalogs_claude_grok_codex();
        let (k, m) = resolve_provider_and_model("claude-sonnet-4-6", &catalogs).unwrap();
        assert_eq!((k.as_str(), m.as_str()), ("claude", "claude-sonnet-4-6"));

        let (k, m) = resolve_provider_and_model("fable", &catalogs).unwrap();
        assert_eq!((k.as_str(), m.as_str()), ("claude", "claude-fable-5-2"));

        let (k, m) = resolve_provider_and_model("sonnet", &catalogs).unwrap();
        assert_eq!((k.as_str(), m.as_str()), ("claude", "claude-sonnet-5-6"));

        let (k, m) = resolve_provider_and_model("claude-haiku-4-5", &catalogs).unwrap();
        assert_eq!((k.as_str(), m.as_str()), ("claude", "claude-haiku-4-5"));

        let (k, m) = resolve_provider_and_model("haiku", &catalogs).unwrap();
        assert_eq!((k.as_str(), m.as_str()), ("claude", "claude-haiku-5-5"));

        let (k, m) = resolve_provider_and_model("grok", &catalogs).unwrap();
        assert_eq!((k.as_str(), m.as_str()), ("grok", "grok-4.7"));

        // composer is no longer a Grok catalog alias (grok-shell 1.0.46).
        let err = resolve_provider_and_model("composer", &catalogs).unwrap_err();
        assert!(
            err.contains("unknown model"),
            "composer must be unroutable after catalog drop: {err}"
        );

        // WHY (Step 0 prune): the bare `codex` alias was removed. In a
        // multi-provider catalog it no longer matches any alias, and its leading
        // token `codex` is not a routing token (claude/grok/gpt), so it is now
        // unroutable -> error. Callers use `gpt` (below) or `codex:<model>`.
        let err = resolve_provider_and_model("codex", &catalogs).unwrap_err();
        assert!(
            err.contains("unknown model"),
            "bare codex must be unroutable: {err}"
        );

        let (k, m) = resolve_provider_and_model("gpt", &catalogs).unwrap();
        assert_eq!(k.as_str(), "codex");
        assert!(!m.is_empty());
    }

    #[test]
    fn test_claude_family_longforms_pass_through_raw() {
        // WHY (Rule 9; reverses commit e407bdb, owner-decided): family long-forms
        // (`claude-opus`, `claude-sonnet`, `claude-haiku`) and the retired dated id
        // `claude-opus-4-6` are NOT catalog aliases; they resolved only via the
        // now-deleted substring matcher. Under pure pass-through they forward RAW
        // (Anthropic will 400 the long-forms). Stats/billing therefore bucket under
        // the raw wire id - the intentional consequence of pass-through, not the
        // prior canonicalizing behavior.
        let catalogs = catalogs_claude_grok_codex();
        for input in [
            "claude:claude-opus",
            "claude:claude-opus-4-6",
            "claude:claude-sonnet",
            "claude:claude-haiku",
            "claude:totally-unknown-zzz",
        ] {
            let stripped = input.strip_prefix("claude:").unwrap();
            let (k, m) = resolve_provider_and_model(input, &catalogs).unwrap();
            assert_eq!(
                (k.as_str(), m.as_str()),
                ("claude", stripped),
                "{input} must forward raw (no substring normalization)"
            );
        }
    }

    #[test]
    fn test_startup_alias_log_lists_documented_shorthands() {
        let mut providers: HashMap<String, ProviderEntry> = HashMap::new();
        providers.insert("claude".into(), claude_entry());
        providers.insert("grok".into(), grok_entry("http://127.0.0.1:1"));
        providers.insert("codex".into(), codex_entry());

        let text = format_aliases_for_log(&providers).expect("aliases format");
        for expected in [
            "mythos=claude-mythos-5-2",
            "sonnet=claude-sonnet-5-6",
            "opus=claude-opus-5-6",
            "fable=claude-fable-5-2",
            "haiku=claude-haiku-5-5",
            "grok=grok-4.7",
            "gpt=",
        ] {
            assert!(
                text.contains(expected),
                "startup alias log missing {expected}: {text}"
            );
        }
        // WHY (Step 0 prune): the retired `codex` alias must no longer appear.
        assert!(
            !text.contains("codex="),
            "startup alias log must not advertise the pruned codex alias: {text}"
        );
        assert!(
            text.contains("fable=claude-fable-5-2"),
            "startup alias log must advertise live fable alias: {text}"
        );
        // composer dropped from grok-shell 1.0.46 advertised catalog.
        assert!(
            !text.contains("composer="),
            "startup alias log must not advertise retired composer alias: {text}"
        );
    }

    #[test]
    fn test_startup_model_log_lists_active_provider_models() {
        // WHY: startup should show the real model ids exposed by active
        // providers before it shows shorthand aliases.
        let mut providers: HashMap<String, ProviderEntry> = HashMap::new();
        providers.insert("claude".into(), claude_entry());
        providers.insert("grok".into(), grok_entry("http://127.0.0.1:1"));

        let text = format_models_for_log(&providers).expect("models format");
        assert!(text.contains("claude=["));
        assert!(text.contains("claude-sonnet-5-5"));
        assert!(text.contains("grok=["));
        assert!(text.contains("grok-4.7"));
        assert!(text.contains("grok-4.7-build-fast"));
        assert!(text.contains("grok-4.6"));
        assert!(text.contains("grok-4.5"));
        assert!(
            !text.contains("grok-composer-2.5-fast"),
            "composer is no longer advertised: {text}"
        );
        assert!(
            !text.contains("sonnet=") && !text.contains("composer="),
            "model log must list model ids, not alias mappings: {text}"
        );
    }

    #[test]
    fn test_completions_example_uses_enabled_provider_aliases() {
        // WHY: the launch completions tip must not advertise disabled providers.
        let mut providers: HashMap<String, ProviderEntry> = HashMap::new();
        providers.insert("codex".into(), codex_entry());
        let text = format_completions_example(&providers);
        assert!(
            text.contains("gpt") || text.contains("model="),
            "codex-only example should name a codex route: {text}"
        );
        assert!(
            !text.contains("grok") && !text.contains("sonnet") && !text.contains("claude-sonnet"),
            "codex-only example must not advertise claude/grok: {text}"
        );
    }

    #[test]
    fn test_startup_summary_lists_models_aliases_and_endpoints_left_aligned() {
        // WHY: the launch screen is operator-facing. Active provider models
        // must appear before aliases, the HTTP entrypoints should be visible in
        // the same cluster, and summary lines must not be padded with leading
        // spaces.
        let mut providers: HashMap<String, ProviderEntry> = HashMap::new();
        providers.insert("claude".into(), claude_entry());
        providers.insert("grok".into(), grok_entry("http://127.0.0.1:1"));
        let addr: SocketAddr = "127.0.0.1:18321".parse().unwrap();
        let lines = startup_summary_lines(&providers, &["claude".into(), "grok".into()], addr);

        let models_pos = lines
            .iter()
            .position(|line| line.starts_with("models: "))
            .expect("models line present");
        let aliases_pos = lines
            .iter()
            .position(|line| line.starts_with("aliases: "))
            .expect("aliases line present");
        let oauth_pos = lines
            .iter()
            .position(|line| line.starts_with("oauth refresh: "))
            .expect("oauth refresh line present");
        let endpoints_pos = lines
            .iter()
            .position(|line| line.starts_with("endpoints: "))
            .expect("endpoints line present");
        assert!(models_pos < aliases_pos, "models line must precede aliases");
        assert!(
            aliases_pos < oauth_pos,
            "oauth refresh line must follow aliases"
        );
        assert!(
            oauth_pos < endpoints_pos,
            "endpoints line must follow oauth refresh"
        );
        assert!(
            lines[oauth_pos].contains("claude=")
                && lines[oauth_pos].contains("codex=")
                && lines[oauth_pos].contains("grok="),
            "oauth refresh line must list effective per-provider state: {}",
            lines[oauth_pos]
        );
        let endpoints = &lines[endpoints_pos];
        assert!(endpoints.contains("OpenAI Responses POST /v1/responses"));
        assert!(endpoints.contains("OpenAI Chat Completions POST /v1/chat/completions"));
        assert!(endpoints.contains("Anthropic Messages POST /v1/messages"));
        assert!(
            lines.iter().all(|line| !line.starts_with(' ')),
            "startup summary lines must be left-aligned: {lines:?}"
        );
    }

    #[test]
    fn test_verbose_flag_maps_to_log_levels() {
        // WHY: default must stay quiet (warn); each -v steps through info/debug/trace.
        assert_eq!(default_log_filter(0), "warn");
        assert_eq!(default_log_filter(1), "info");
        assert_eq!(default_log_filter(2), "debug");
        assert_eq!(default_log_filter(3), "trace");
        assert_eq!(default_log_filter(9), "trace");

        let none = Cli::try_parse_from(["omni", "--no-auth"]).unwrap();
        assert_eq!(none.verbose, 0);
        let v = Cli::try_parse_from(["omni", "-v", "--no-auth"]).unwrap();
        assert_eq!(v.verbose, 1);
        let vv = Cli::try_parse_from(["omni", "-vv", "--no-auth"]).unwrap();
        assert_eq!(vv.verbose, 2);
        let vvv = Cli::try_parse_from(["omni", "-vvv", "--no-auth"]).unwrap();
        assert_eq!(vvv.verbose, 3);
        let long = Cli::try_parse_from(["omni", "--verbose", "--verbose", "--no-auth"]).unwrap();
        assert_eq!(long.verbose, 2);
    }

    #[test]
    fn test_cli_version_switch_reports_package_version() {
        // WHY: release artifacts must expose the same version Cargo embeds in
        // startup logs and package metadata.
        let err = Cli::try_parse_from(["omni", "--version"]).expect_err("--version exits early");
        assert_eq!(err.kind(), clap::error::ErrorKind::DisplayVersion);
        assert!(
            err.to_string().contains(env!("CARGO_PKG_VERSION")),
            "--version output must include package version"
        );
    }

    #[test]
    fn test_cli_no_oauth_refresh_flag_parses() {
        // WHY: operators need a CLI switch matching env disable for OAuth refresh.
        // Clear env so clap's env = "OMNI_NO_OAUTH_REFRESH" does not bleed in.
        let _guard = PROVIDER_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let old_no = std::env::var_os("OMNI_NO_OAUTH_REFRESH");
        unsafe {
            std::env::remove_var("OMNI_NO_OAUTH_REFRESH");
        }
        let cli = Cli::try_parse_from(["omni", "--no-oauth-refresh", "--no-auth"]).unwrap();
        assert!(cli.no_oauth_refresh);
        let cli_default = Cli::try_parse_from(["omni", "--no-auth"]).unwrap();
        assert!(!cli_default.no_oauth_refresh);
        assert!(!cli_default.oauth_refresh);
        assert!(!cli_default.oauth_refresh_codex);
        assert!(!cli_default.no_oauth_refresh_codex);
        unsafe {
            match old_no {
                Some(v) => std::env::set_var("OMNI_NO_OAUTH_REFRESH", v),
                None => std::env::remove_var("OMNI_NO_OAUTH_REFRESH"),
            }
        }
    }

    #[test]
    fn test_cli_oauth_refresh_provider_flags_parse_and_conflict() {
        // WHY: full CLI duals (on/off global + per provider) must parse; same-scope
        // opposites must fail so operators cannot set ambiguous refresh policy.
        let _guard = PROVIDER_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let old_no = std::env::var_os("OMNI_NO_OAUTH_REFRESH");
        unsafe {
            std::env::remove_var("OMNI_NO_OAUTH_REFRESH");
        }

        let only_codex = Cli::try_parse_from([
            "omni",
            "--no-auth",
            "--no-oauth-refresh",
            "--oauth-refresh-codex",
        ])
        .unwrap();
        assert!(only_codex.no_oauth_refresh);
        assert!(only_codex.oauth_refresh_codex);
        assert!(!only_codex.oauth_refresh_claude);

        let disable_one = Cli::try_parse_from([
            "omni",
            "--no-auth",
            "--no-oauth-refresh-claude",
            "--no-oauth-refresh-grok",
        ])
        .unwrap();
        assert!(disable_one.no_oauth_refresh_claude);
        assert!(disable_one.no_oauth_refresh_grok);
        assert!(!disable_one.no_oauth_refresh_codex);

        let conflict = Cli::try_parse_from([
            "omni",
            "--no-auth",
            "--oauth-refresh-codex",
            "--no-oauth-refresh-codex",
        ]);
        assert!(conflict.is_err());

        let global_conflict =
            Cli::try_parse_from(["omni", "--no-auth", "--oauth-refresh", "--no-oauth-refresh"]);
        assert!(global_conflict.is_err());

        unsafe {
            match old_no {
                Some(v) => std::env::set_var("OMNI_NO_OAUTH_REFRESH", v),
                None => std::env::remove_var("OMNI_NO_OAUTH_REFRESH"),
            }
        }
    }

    #[test]
    fn test_cli_strict_cloud_fidelity_flags_parse() {
        // WHY: operators need opt-in fidelity flags with stable defaults and env names.
        let _guard = PROVIDER_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let old_strict = std::env::var_os("OMNI_STRICT_CLOUD_FIDELITY");
        let old_scheme = std::env::var_os("OMNI_ANTHROPIC_AUTH_SCHEME");
        unsafe {
            std::env::remove_var("OMNI_STRICT_CLOUD_FIDELITY");
            std::env::remove_var("OMNI_ANTHROPIC_AUTH_SCHEME");
        }
        let defaults = Cli::try_parse_from(["omni", "--no-auth"]).unwrap();
        assert!(!defaults.strict_cloud_fidelity);
        assert_eq!(defaults.anthropic_auth_scheme, AnthropicAuthScheme::ApiKey);

        let on = Cli::try_parse_from([
            "omni",
            "--no-auth",
            "--strict-cloud-fidelity",
            "--anthropic-auth-scheme",
            "oauth",
        ])
        .unwrap();
        assert!(on.strict_cloud_fidelity);
        assert_eq!(on.anthropic_auth_scheme, AnthropicAuthScheme::Oauth);

        let api_key =
            Cli::try_parse_from(["omni", "--no-auth", "--anthropic-auth-scheme", "api-key"])
                .unwrap();
        assert_eq!(api_key.anthropic_auth_scheme, AnthropicAuthScheme::ApiKey);

        unsafe {
            match old_strict {
                Some(v) => std::env::set_var("OMNI_STRICT_CLOUD_FIDELITY", v),
                None => std::env::remove_var("OMNI_STRICT_CLOUD_FIDELITY"),
            }
            match old_scheme {
                Some(v) => std::env::set_var("OMNI_ANTHROPIC_AUTH_SCHEME", v),
                None => std::env::remove_var("OMNI_ANTHROPIC_AUTH_SCHEME"),
            }
        }
    }

    #[test]
    fn test_apply_cli_env_overrides_disables_oauth_refresh() {
        // WHY: providers read process env; CLI flag must land there before init.
        let _guard = PROVIDER_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let old_refresh = std::env::var_os("OMNI_OAUTH_REFRESH");
        let old_no = std::env::var_os("OMNI_NO_OAUTH_REFRESH");
        let old_codex = std::env::var_os("OMNI_CODEX_OAUTH_REFRESH");
        let old_claude = std::env::var_os("OMNI_CLAUDE_OAUTH_REFRESH");
        let old_grok = std::env::var_os("OMNI_GROK_OAUTH_REFRESH");
        unsafe {
            std::env::remove_var("OMNI_OAUTH_REFRESH");
            std::env::remove_var("OMNI_NO_OAUTH_REFRESH");
            std::env::remove_var("OMNI_CODEX_OAUTH_REFRESH");
            std::env::remove_var("OMNI_CLAUDE_OAUTH_REFRESH");
            std::env::remove_var("OMNI_GROK_OAUTH_REFRESH");
        }
        let cli = Cli::try_parse_from(["omni", "--no-oauth-refresh"]).unwrap();
        apply_cli_env_overrides(&cli);
        assert_eq!(
            std::env::var("OMNI_OAUTH_REFRESH").ok().as_deref(),
            Some("0")
        );
        assert_eq!(
            std::env::var("OMNI_NO_OAUTH_REFRESH").ok().as_deref(),
            Some("1")
        );
        assert!(!omni_common::oauth_refresh_enabled_for(
            omni_common::OAuthRefreshProvider::Codex
        ));

        // Global off + codex on → only codex refreshes (CLI dual of env).
        let cli =
            Cli::try_parse_from(["omni", "--no-oauth-refresh", "--oauth-refresh-codex"]).unwrap();
        apply_cli_env_overrides(&cli);
        assert_eq!(
            std::env::var("OMNI_CODEX_OAUTH_REFRESH").ok().as_deref(),
            Some("1")
        );
        assert!(omni_common::oauth_refresh_enabled_for(
            omni_common::OAuthRefreshProvider::Codex
        ));
        assert!(!omni_common::oauth_refresh_enabled_for(
            omni_common::OAuthRefreshProvider::Claude
        ));
        assert!(!omni_common::oauth_refresh_enabled_for(
            omni_common::OAuthRefreshProvider::Grok
        ));

        // Per-provider off without global off.
        unsafe {
            std::env::remove_var("OMNI_OAUTH_REFRESH");
            std::env::remove_var("OMNI_NO_OAUTH_REFRESH");
            std::env::remove_var("OMNI_CODEX_OAUTH_REFRESH");
        }
        let cli = Cli::try_parse_from(["omni", "--no-oauth-refresh-codex"]).unwrap();
        apply_cli_env_overrides(&cli);
        assert_eq!(
            std::env::var("OMNI_CODEX_OAUTH_REFRESH").ok().as_deref(),
            Some("0")
        );
        assert!(!omni_common::oauth_refresh_enabled_for(
            omni_common::OAuthRefreshProvider::Codex
        ));
        assert!(omni_common::oauth_refresh_enabled_for(
            omni_common::OAuthRefreshProvider::Claude
        ));

        unsafe {
            match old_refresh {
                Some(v) => std::env::set_var("OMNI_OAUTH_REFRESH", v),
                None => std::env::remove_var("OMNI_OAUTH_REFRESH"),
            }
            match old_no {
                Some(v) => std::env::set_var("OMNI_NO_OAUTH_REFRESH", v),
                None => std::env::remove_var("OMNI_NO_OAUTH_REFRESH"),
            }
            match old_codex {
                Some(v) => std::env::set_var("OMNI_CODEX_OAUTH_REFRESH", v),
                None => std::env::remove_var("OMNI_CODEX_OAUTH_REFRESH"),
            }
            match old_claude {
                Some(v) => std::env::set_var("OMNI_CLAUDE_OAUTH_REFRESH", v),
                None => std::env::remove_var("OMNI_CLAUDE_OAUTH_REFRESH"),
            }
            match old_grok {
                Some(v) => std::env::set_var("OMNI_GROK_OAUTH_REFRESH", v),
                None => std::env::remove_var("OMNI_GROK_OAUTH_REFRESH"),
            }
        }
    }

    #[test]
    fn test_resolve_bare_ambiguous_alias_errors() {
        let mut left = ModelCatalog::default();
        left.insert("same", "left-model");
        let mut right = ModelCatalog::default();
        right.insert("same", "right-model");
        let catalogs = HashMap::from([("left".to_string(), left), ("right".to_string(), right)]);

        let err = resolve_provider_and_model("same", &catalogs).unwrap_err();
        assert!(err.contains("ambiguous"));
    }

    #[test]
    fn test_resolve_unknown_prefix_errors() {
        let catalogs = catalogs_claude_grok();
        let err = resolve_provider_and_model("codex:foo", &catalogs).unwrap_err();
        assert!(err.contains("not enabled"));
    }

    #[test]
    fn test_resolve_prefix_codex_when_enabled() {
        let catalogs = catalogs_claude_grok_codex();
        let (k, m) = resolve_provider_and_model("CODEX:gpt-5.5", &catalogs).unwrap();
        assert_eq!((k.as_str(), m.as_str()), ("codex", "gpt-5.5"));
    }

    #[test]
    fn test_normalize_providers() {
        let n = normalize_providers(&[
            " claude ".into(),
            "GROK".into(),
            "codex".into(),
            "claude".into(),
        ])
        .unwrap();
        assert_eq!(
            n,
            vec![
                "claude".to_string(),
                "grok".to_string(),
                "codex".to_string()
            ]
        );
    }

    #[test]
    fn test_select_enabled_providers_configured_list_wins() {
        let (providers, source) =
            select_enabled_providers(&[" grok ".into(), "codex".into()]).unwrap();
        assert_eq!(providers, vec!["grok".to_string(), "codex".to_string()]);
        assert_eq!(source, "configured");
    }

    #[test]
    fn test_resolve_bind_host_default_loopback() {
        assert_eq!(resolve_bind_host(false, None).unwrap(), "127.0.0.1");
    }

    #[test]
    fn test_resolve_bind_host_explicit_bind() {
        assert_eq!(
            resolve_bind_host(false, Some("192.168.1.25")).unwrap(),
            "192.168.1.25"
        );
    }

    #[test]
    fn test_resolve_bind_host_public_all_interfaces() {
        assert_eq!(resolve_bind_host(true, None).unwrap(), "0.0.0.0");
    }

    #[test]
    fn test_resolve_bind_host_public_conflicts_with_bind() {
        let err = resolve_bind_host(true, Some("127.0.0.1")).unwrap_err();
        assert!(err.to_string().contains("cannot be used with --bind"));
    }

    #[tokio::test]
    async fn smoke_routing_and_delegate_claude() {
        // Verifies the full path resolve + to_canonical + delegate + from_canonical
        // against the real Claude upstream. Live-conditional: skips cleanly when no
        // Claude credentials are present so the suite stays green offline (the
        // routing + conversion logic without the live send is covered by the
        // hermetic handler tests below).
        if !has_claude_creds() {
            eprintln!("skipping smoke_routing_and_delegate_claude: no claude creds");
            return;
        }
        let claude = Arc::new(
            provider_claude::ClaudeProvider::new().expect("claude provider for omni router test"),
        );

        let catalogs = catalogs_only_claude();
        let (key, stripped) = resolve_provider_and_model("claude:sonnet", &catalogs).unwrap();
        assert_eq!(key, "claude");
        assert_eq!(stripped, "claude-sonnet-4-6");

        let oai_req = ChatCompletionRequest {
            model: "claude:sonnet".into(),
            messages: vec![ChatMessage {
                role: "user".into(),
                content: Some("tell me a joke".into()),
                tool_calls: None,
                tool_call_id: None,
            }],
            stream: false,
            max_tokens: Some(64),
            max_completion_tokens: None,
            temperature: Some(0.7),
            top_p: None,
            tools: None,
            tool_choice: None,
            extras: serde_json::Value::Null,
        };

        let mut canon = to_canonical(&oai_req).unwrap();
        canon.model = stripped;

        let provider = claude;
        let canon_resp = provider.send(canon).await.unwrap();

        assert_eq!(canon_resp.model, "claude-sonnet-4-6");
        // real response (live creds) or auth/upstream error would have failed .unwrap; content from canonical
        assert!(!canon_resp.content.is_empty() || !canon_resp.tool_calls.is_empty());

        let oai_resp = from_canonical(
            canon_resp,
            oai_req.model,
            "chatcmpl-test".into(),
            1234567890,
        );
        assert_eq!(oai_resp.model, "claude:sonnet");
        let has_content = oai_resp.choices[0]
            .message
            .content
            .as_deref()
            .is_some_and(|c| !c.is_empty());
        let has_tools = !oai_resp.choices[0].message.tool_calls.is_empty();
        assert!(has_content || has_tools);
        let _ = oai_resp.usage.prompt_tokens; // u64 always >=0 by type; shape covered by other asserts + CCP mirror
        assert_eq!(oai_resp.choices[0].finish_reason.as_deref(), Some("stop"));
    }

    #[tokio::test]
    async fn smoke_routing_selects_grok() {
        // Grok-specific send smoke is in the provider-grok crate (uses its own new_for_test).
        // Here we prove:
        // 1. Routing logic selects "grok" for "grok:..." prefix (even in multi-provider mode).
        // 2. The GrokProvider type satisfies LlmProvider (compile-time), so the dyn map + delegation
        //    code paths in main are valid for it. (Routing only; no runtime construction or network.)
        let catalogs = catalogs_claude_grok();
        let (key, stripped) = resolve_provider_and_model("grok:grok-4.3", &catalogs).unwrap();
        assert_eq!(key, "grok");
        assert_eq!(stripped, "grok-4.3");

        // Compile-time assertion that the real grok type can be used exactly as the omni router does
        // (stored in HashMap<String, ProviderEntry> and delegated to).
        fn assert_impls_dyn<P: LlmProvider + 'static>() {
            // If this compiles, GrokProvider (and Claude) can be the pointee for the thin router.
        }
        assert_impls_dyn::<provider_grok::GrokProvider>();
        assert_impls_dyn::<provider_claude::ClaudeProvider>();
    }

    // --- comprehensive http/integration tests added per task (using direct handler calls for router surfaces
    // + subprocess HTTP checks for full binary stack incl auth mw, random port, live creds conditional) ---

    use axum::http::StatusCode;
    use omni_core::CanonicalResponse;
    use serde_json::Value;
    use std::collections::HashSet;
    use std::ffi::OsString;
    use std::path::{Path, PathBuf};
    use std::process::{Command, Stdio};
    use std::sync::Arc;
    use std::sync::Mutex as StdMutex;
    use std::time::{Duration, Instant};
    use wiremock::matchers::{body_partial_json, header, method, path, query_param};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    static PROVIDER_ENV_LOCK: StdMutex<()> = StdMutex::new(());

    struct TempEnvVars {
        old: Vec<(&'static str, Option<OsString>)>,
    }

    impl TempEnvVars {
        fn set(vars: &[(&'static str, Option<&str>)]) -> Self {
            let old = vars
                .iter()
                .map(|(name, _)| (*name, std::env::var_os(name)))
                .collect();
            for (name, value) in vars {
                unsafe {
                    match value {
                        Some(value) => std::env::set_var(name, value),
                        None => std::env::remove_var(name),
                    }
                }
            }
            Self { old }
        }
    }

    impl Drop for TempEnvVars {
        fn drop(&mut self) {
            for (name, value) in &self.old {
                unsafe {
                    match value {
                        Some(value) => std::env::set_var(name, value),
                        None => std::env::remove_var(name),
                    }
                }
            }
        }
    }

    struct TempClaudeCreds {
        path: PathBuf,
        prev: Option<std::ffi::OsString>,
    }

    impl TempClaudeCreds {
        fn dummy_token() -> &'static str {
            "sk-ant-oat01-omni-dummy"
        }

        fn install(tag: &str) -> Self {
            let body = format!(
                r#"{{"claudeAiOauth":{{"accessToken":"{}","expiresAt":3000000000000,"subscriptionType":"max"}}}}"#,
                Self::dummy_token()
            );
            let path = std::env::temp_dir().join(format!(
                "omni-claude-creds-{}-{}.json",
                tag,
                Uuid::new_v4()
            ));
            std::fs::write(&path, body).expect("write temp Claude creds");
            let prev = std::env::var_os("CLAUDE_CREDENTIALS_PATH");
            unsafe {
                std::env::set_var("CLAUDE_CREDENTIALS_PATH", &path);
            }
            Self { path, prev }
        }
    }

    impl Drop for TempClaudeCreds {
        fn drop(&mut self) {
            unsafe {
                match &self.prev {
                    Some(value) => std::env::set_var("CLAUDE_CREDENTIALS_PATH", value),
                    None => std::env::remove_var("CLAUDE_CREDENTIALS_PATH"),
                }
            }
            let _ = std::fs::remove_file(&self.path);
        }
    }

    fn free_port() -> u16 {
        std::net::TcpListener::bind("127.0.0.1:0")
            .expect("bind for free port")
            .local_addr()
            .unwrap()
            .port()
    }

    fn live_tests_enabled() -> bool {
        omni_common::test_support::live_tests_enabled()
    }

    fn has_claude_creds() -> bool {
        if !live_tests_enabled() {
            return false;
        }
        // Honor the same override the provider uses (CLAUDE_CREDENTIALS_PATH), so
        // this guard agrees with what ClaudeProvider::send actually reads. Without
        // this, pointing the override at a missing file would pass the guard yet
        // fail the live send.
        if let Ok(p) = std::env::var("CLAUDE_CREDENTIALS_PATH") {
            return Path::new(&p).exists();
        }
        let home = std::env::var("HOME").unwrap_or_default();
        Path::new(&(home + "/.claude/.credentials.json")).exists()
    }

    fn has_grok_creds() -> bool {
        if !live_tests_enabled() {
            return false;
        }
        // Mirror the Grok provider's fresh-load source precedence: when XAI_CREDENTIALS_PATH
        // is set, treat creds as present only if that file exists (a test may point it at a
        // dummy/missing path); otherwise creds are present if EITHER the static-key file
        // ~/.xai/.credentials.json OR the Grok CLI login ~/.grok/auth.json exists. Files are
        // the only credential source (no env key), matching the provider.
        if let Ok(p) = std::env::var("XAI_CREDENTIALS_PATH") {
            return Path::new(&p).exists();
        }
        let home = std::env::var("HOME").unwrap_or_default();
        Path::new(&format!("{home}/.xai/.credentials.json")).exists()
            || Path::new(&format!("{home}/.grok/auth.json")).exists()
    }

    fn claude_entry() -> ProviderEntry {
        entry_from_bootstrap(
            "claude",
            provider_claude::from_provider(provider_claude::ClaudeProvider::new().expect("claude"))
                .expect("claude bootstrap"),
        )
        .expect("claude entry")
    }

    fn claude_entry_with_base(base_url: &str) -> ProviderEntry {
        let provider = provider_claude::ClaudeProvider::new_for_test_with_base(
            provider_claude::default_profile(),
            base_url,
        )
        .expect("claude test provider");
        entry_from_bootstrap(
            "claude",
            provider_claude::from_provider(provider).expect("claude bootstrap"),
        )
        .expect("claude entry")
    }

    fn claude_custom_entry_with_base(base_url: &str) -> ProviderEntry {
        let provider = provider_claude::ClaudeProvider::new_for_custom_gateway(
            provider_claude::default_profile(),
            base_url,
            Some("test-token".into()),
            Vec::new(),
        )
        .expect("claude test provider");
        entry_from_bootstrap(
            "claude",
            provider_claude::from_provider(provider).expect("claude bootstrap"),
        )
        .expect("claude entry")
    }

    fn grok_entry(base_url: &str) -> ProviderEntry {
        // Custom auth so hermetic tests mock OpenAI-compatible /chat/completions
        // without requiring the CLI Responses wire.
        let provider = provider_grok::GrokProvider::new(None)
            .expect("grok provider")
            .with_base_url(base_url)
            .with_custom_auth(Some("k".into()), None, vec![]);
        entry_from_bootstrap(
            "grok",
            provider_grok::from_provider(provider).expect("grok bootstrap"),
        )
        .expect("grok entry")
    }

    fn codex_entry() -> ProviderEntry {
        let provider = provider_codex::CodexProvider::new().expect("codex provider");
        entry_from_bootstrap(
            "codex",
            provider_codex::from_provider(provider).expect("codex bootstrap"),
        )
        .expect("codex entry")
    }

    fn codex_entry_with_chatgpt_hosts(base_url: &str, ws_base_url: &str) -> ProviderEntry {
        let provider = provider_codex::CodexProvider::new()
            .expect("codex provider")
            .with_chatgpt_hosts_for_test(base_url, ws_base_url);
        entry_from_bootstrap(
            "codex",
            provider_codex::from_provider(provider).expect("codex bootstrap"),
        )
        .expect("codex entry")
    }

    fn live_grok_entry() -> ProviderEntry {
        entry_from_bootstrap(
            "grok",
            provider_grok::from_provider(
                provider_grok::GrokProvider::new(None).expect("grok provider with creds"),
            )
            .expect("grok bootstrap"),
        )
        .expect("live grok entry")
    }

    struct TempCodexHome {
        path: PathBuf,
        prev: Option<std::ffi::OsString>,
        prev_auth_env: Vec<(&'static str, Option<std::ffi::OsString>)>,
    }

    impl TempCodexHome {
        fn install_for_mock(base_url: &str) -> Self {
            Self::install_with(
                &format!(
                    r#"
model = "gpt-codex-test"
model_provider = "proxy"
[model_providers.proxy]
base_url = "{base_url}"
wire_api = "responses"
requires_openai_auth = false
"#
                ),
                None,
            )
        }

        fn install_with(config: &str, auth: Option<&str>) -> Self {
            let dir = std::env::temp_dir().join(format!("omni-codex-home-{}", Uuid::new_v4()));
            std::fs::create_dir_all(&dir).expect("create codex test home");
            std::fs::write(dir.join("config.toml"), config).expect("write codex config");
            if let Some(auth) = auth {
                std::fs::write(dir.join("auth.json"), auth).expect("write codex auth");
            }
            let old = std::env::var_os("CODEX_HOME");
            // Clear ambient auth env so routing does not depend on the host.
            // `install_for_mock` passes no auth file, so those tests also send
            // no Authorization header. Callers that need a file credential pass
            // `auth`.
            let auth_keys = ["CODEX_API_KEY", "OPENAI_API_KEY", "CODEX_ACCESS_TOKEN"];
            let prev_auth_env = auth_keys
                .iter()
                .map(|k| (*k, std::env::var_os(k)))
                .collect();
            unsafe {
                std::env::set_var("CODEX_HOME", &dir);
                for k in auth_keys {
                    std::env::remove_var(k);
                }
            }
            Self {
                path: dir,
                prev: old,
                prev_auth_env,
            }
        }
    }

    impl Drop for TempCodexHome {
        fn drop(&mut self) {
            unsafe {
                match &self.prev {
                    Some(value) => std::env::set_var("CODEX_HOME", value),
                    None => std::env::remove_var("CODEX_HOME"),
                }
                for (k, v) in &self.prev_auth_env {
                    match v {
                        Some(value) => std::env::set_var(k, value),
                        None => std::env::remove_var(k),
                    }
                }
            }
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    struct TempDetectedProviderHomes {
        root: PathBuf,
    }

    impl TempDetectedProviderHomes {
        fn install() -> Self {
            let root = std::env::temp_dir().join(format!("omni-detected-homes-{}", Uuid::new_v4()));
            std::fs::create_dir_all(root.join(".claude")).expect("create claude dir");
            std::fs::create_dir_all(root.join(".xai")).expect("create xai dir");
            std::fs::create_dir_all(root.join(".codex")).expect("create codex dir");
            std::fs::write(
                root.join(".claude/.credentials.json"),
                r#"{"claudeAiOauth":{"accessToken":"sk-ant-oat01-detected","expiresAt":3000000000000,"subscriptionType":"max"}}"#,
            )
            .expect("write claude creds");
            std::fs::write(
                root.join(".xai/.credentials.json"),
                r#"{"apiKey":"xai-detected"}"#,
            )
            .expect("write grok creds");
            std::fs::write(root.join(".codex/config.toml"), r#"model = "gpt-detected""#)
                .expect("write codex config");

            Self { root }
        }

        fn child_env(&self) -> Vec<(String, Option<String>)> {
            let mut envs = vec![
                (
                    "CLAUDE_CREDENTIALS_PATH".to_string(),
                    Some(
                        self.root
                            .join(".claude/.credentials.json")
                            .display()
                            .to_string(),
                    ),
                ),
                (
                    "XAI_CREDENTIALS_PATH".to_string(),
                    Some(
                        self.root
                            .join(".xai/.credentials.json")
                            .display()
                            .to_string(),
                    ),
                ),
                (
                    "CODEX_HOME".to_string(),
                    Some(self.root.join(".codex").display().to_string()),
                ),
                ("OMNI_PROVIDERS".to_string(), Some(String::new())),
            ];
            for key in [
                "OMNI_CLAUDE_BASE_URL",
                "OMNI_CLAUDE_AUTH_TOKEN",
                "OMNI_CLAUDE_API_KEY",
                "OMNI_CLAUDE_CUSTOM_HEADERS",
                "ANTHROPIC_BASE_URL",
                "ANTHROPIC_AUTH_TOKEN",
                "ANTHROPIC_API_KEY",
                "ANTHROPIC_CUSTOM_HEADERS",
                "OMNI_GROK_BASE_URL",
                "OMNI_GROK_AUTH_TOKEN",
                "OMNI_GROK_API_KEY",
                "OMNI_GROK_CUSTOM_HEADERS",
                "GROK_MODELS_BASE_URL",
                "XAI_API_KEY",
                "OMNI_CODEX_BASE_URL",
                "OMNI_CODEX_MODEL",
                "OMNI_CODEX_WIRE_API",
                "OMNI_CODEX_AUTH_TOKEN",
                "OMNI_CODEX_API_KEY",
                "OMNI_CODEX_CUSTOM_HEADERS",
                "CODEX_API_KEY",
                "OPENAI_API_KEY",
                "CODEX_ACCESS_TOKEN",
            ] {
                envs.push((key.to_string(), None));
            }
            envs
        }
    }

    impl Drop for TempDetectedProviderHomes {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.root);
        }
    }

    fn state_with(providers: HashMap<String, ProviderEntry>) -> Arc<AppState> {
        Arc::new(AppState {
            providers,
            stats: None,
            conversation_log: None,
            strict_cloud_fidelity: false,
            anthropic_auth_scheme: AnthropicAuthScheme::ApiKey,
        })
    }

    fn state_with_stats(providers: HashMap<String, ProviderEntry>) -> (Arc<AppState>, TempStats) {
        let path = temp_stats_path();
        let stats = Stats::open(&path).expect("open temp stats");
        (
            Arc::new(AppState {
                providers,
                stats: Some(Arc::new(stats)),
                conversation_log: None,
                strict_cloud_fidelity: false,
                anthropic_auth_scheme: AnthropicAuthScheme::ApiKey,
            }),
            TempStats(path),
        )
    }

    fn state_with_conversation_log(
        providers: HashMap<String, ProviderEntry>,
        dir: &Path,
    ) -> Arc<AppState> {
        Arc::new(AppState {
            providers,
            stats: None,
            conversation_log: Some(Arc::new(
                ConversationLog::to_dir(dir).expect("open temp conversation log dir"),
            )),
            strict_cloud_fidelity: false,
            anthropic_auth_scheme: AnthropicAuthScheme::ApiKey,
        })
    }

    fn state_with_strict(
        providers: HashMap<String, ProviderEntry>,
        scheme: AnthropicAuthScheme,
    ) -> Arc<AppState> {
        Arc::new(AppState {
            providers,
            stats: None,
            conversation_log: None,
            strict_cloud_fidelity: true,
            anthropic_auth_scheme: scheme,
        })
    }

    fn mk_app_strict(
        providers: HashMap<String, ProviderEntry>,
        auth_keys: Arc<HashSet<String>>,
        scheme: AnthropicAuthScheme,
    ) -> axum::Router {
        build_router(state_with_strict(providers, scheme), auth_keys)
    }

    fn temp_stats_path() -> PathBuf {
        std::env::temp_dir().join(format!("omni-stats-TEST-{}.redb", Uuid::new_v4()))
    }

    struct TempStats(PathBuf);
    impl Drop for TempStats {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn wait_for_200_health(port: u16, timeout: Duration) -> bool {
        omni_common::test_support::wait_for_http_body(
            format!("http://127.0.0.1:{}/health", port),
            "ok",
            timeout,
        )
    }

    fn subprocess_health_timeout() -> Duration {
        if cfg!(target_os = "linux") {
            Duration::from_secs(15)
        } else {
            Duration::from_secs(6)
        }
    }

    fn omni_bin_path() -> std::path::PathBuf {
        // Runtime lookup so this compiles even when CARGO_BIN_EXE_* is absent at
        // compile time. Prefer the cargo-injected path when present (integration
        // tests get it; unit tests in a bin crate do not).
        if let Ok(p) = std::env::var("CARGO_BIN_EXE_omni") {
            return std::path::PathBuf::from(p);
        }
        // Otherwise build the binary on demand and locate the real artifact (honors
        // CARGO_TARGET_DIR; builds the dev profile). Cache so the build runs once per
        // test process; see omni_common::test_support::build_workspace_bin for the
        // full rationale.
        static BIN: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();
        BIN.get_or_init(|| omni_common::test_support::build_workspace_bin("omni"))
            .clone()
    }

    fn mk_app_with(
        providers: HashMap<String, ProviderEntry>,
        auth_keys: Arc<HashSet<String>>,
    ) -> axum::Router {
        build_router(state_with(providers), auth_keys)
    }

    fn spawn_omni(args: &[&str], envs: &[(&str, &str)]) -> omni_common::test_support::ChildGuard {
        spawn_omni_owned(
            args,
            envs.iter()
                .map(|(key, value)| ((*key).to_string(), Some((*value).to_string())))
                .collect(),
        )
    }

    fn spawn_omni_owned(
        args: &[&str],
        envs: Vec<(String, Option<String>)>,
    ) -> omni_common::test_support::ChildGuard {
        let mut cmd = Command::new(omni_bin_path());
        cmd.args(args).stdout(Stdio::null()).stderr(Stdio::null());
        for (key, value) in envs {
            match value {
                Some(value) => {
                    cmd.env(key, value);
                }
                None => {
                    cmd.env_remove(key);
                }
            }
        }
        omni_common::test_support::ChildGuard::new(cmd.spawn().expect("spawn omni"))
    }

    /// Env for a subprocess that names providers but must boot with no real login.
    /// GitHub has no credential files, and Claude and Grok exit when those files
    /// are missing. The fixture only satisfies that startup check. `child_env`
    /// clears `OMNI_PROVIDERS` for the auto-detect test, so this puts the list
    /// under test back and keeps any caller keys.
    fn hermetic_provider_env(
        homes: &TempDetectedProviderHomes,
        providers: &str,
        extra: &[(&str, &str)],
    ) -> Vec<(String, Option<String>)> {
        let mut envs = homes.child_env();
        envs.retain(|(key, _)| key != "OMNI_PROVIDERS");
        envs.push(("OMNI_PROVIDERS".to_string(), Some(providers.to_string())));
        for (key, value) in extra {
            envs.retain(|(existing, _)| existing != *key);
            envs.push(((*key).to_string(), Some((*value).to_string())));
        }
        envs
    }

    fn get(port: u16, path: &str) -> omni_common::test_support::HttpResponse {
        omni_common::test_support::http_get(format!("http://127.0.0.1:{port}{path}"))
    }

    fn post_json(port: u16, path: &str, body: &str) -> omni_common::test_support::HttpResponse {
        omni_common::test_support::http_post_json(format!("http://127.0.0.1:{port}{path}"), body)
    }

    // Handlers now take a RequestId extension (normally injected by
    // request_span_layer). These helpers call handlers directly, bypassing the
    // layer, so they supply a fixed test id.
    fn test_request_id() -> Extension<RequestId> {
        Extension(RequestId("test-request-0000".to_string()))
    }

    async fn call_chat_handler(
        state: Arc<AppState>,
        req: ChatCompletionRequest,
    ) -> Result<axum::response::Response, AppError> {
        chat_completions_handler(
            State(state),
            HeaderMap::new(),
            None,
            None,
            test_request_id(),
            Json(req),
        )
        .await
    }

    async fn call_chat_handler_with_session(
        state: Arc<AppState>,
        req: ChatCompletionRequest,
        session_id: &str,
    ) -> Result<axum::response::Response, AppError> {
        let mut headers = HeaderMap::new();
        headers.insert("x-session-id", session_id.parse().unwrap());
        chat_completions_handler(
            State(state),
            headers,
            None,
            None,
            test_request_id(),
            Json(req),
        )
        .await
    }

    async fn call_responses_handler(
        state: Arc<AppState>,
        req: omni_common::ResponsesRequest,
    ) -> Result<axum::response::Response, AppError> {
        responses_handler(
            State(state),
            HeaderMap::new(),
            None,
            None,
            test_request_id(),
            Json(req),
        )
        .await
    }

    async fn call_anthropic_messages_handler(
        state: Arc<AppState>,
        body: &str,
    ) -> axum::response::Response {
        anthropic_messages_handler(
            State(state),
            HeaderMap::new(),
            None,
            None,
            Request::builder()
                .uri("/v1/messages")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
    }

    async fn call_anthropic_count_tokens_handler(
        state: Arc<AppState>,
        body: &str,
    ) -> axum::response::Response {
        anthropic_count_tokens_handler(
            State(state),
            HeaderMap::new(),
            None,
            None,
            Request::builder()
                .uri("/v1/messages/count_tokens")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
    }

    #[tokio::test]
    async fn test_issue_51_invalid_tools_return_400_before_provider_call() {
        let mut providers = HashMap::new();
        providers.insert("grok".into(), grok_entry("http://127.0.0.1:1"));
        let state = state_with(providers);
        let schema = serde_json::json!({"type":"object","properties":{"x":{"anyOf":[]}}});
        let chat: ChatCompletionRequest = serde_json::from_value(serde_json::json!({"model":"grok:grok-4.6","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f","parameters":schema}}]})).unwrap();
        assert!(matches!(
            call_chat_handler(state.clone(), chat).await,
            Err(AppError::BadRequest(_))
        ));
        let responses: omni_common::ResponsesRequest = serde_json::from_value(serde_json::json!({"model":"grok:grok-4.6","input":"hi","tools":[{"type":"function","name":"f","parameters":schema}]})).unwrap();
        assert!(matches!(
            call_responses_handler(state.clone(), responses).await,
            Err(AppError::BadRequest(_))
        ));
        let anthropic = serde_json::json!({"model":"grok:grok-4.6","max_tokens":100,"messages":[{"role":"user","content":"hi"}],"tools":[{"name":"f","input_schema":schema}]}).to_string();
        assert_eq!(
            call_anthropic_messages_handler(state, &anthropic)
                .await
                .status(),
            StatusCode::BAD_REQUEST
        );
    }

    #[test]
    fn test_mk_app_with_and_router_surfaces() {
        // WHY: build_router must register all production surfaces with the auth
        // layer. Rendering a known route proves construction was not just a type
        // check over an unused Router value.
        let mut map: HashMap<String, ProviderEntry> = HashMap::new();
        map.insert("claude".into(), claude_entry());
        let app = mk_app_with(map, Arc::new(HashSet::new()));
        let rt = tokio::runtime::Runtime::new().expect("runtime");
        rt.block_on(async {
            use axum::body::Body;
            use axum::http::{Request, StatusCode};
            use tower::ServiceExt;

            let resp = app
                .oneshot(
                    Request::builder()
                        .uri("/health")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .expect("router responds");
            assert_eq!(resp.status(), StatusCode::OK);

            for path in ["/v1/messages", "/v1/messages/count_tokens"] {
                let app = mk_app_with(
                    HashMap::from([("claude".to_string(), claude_entry())]),
                    Arc::new(HashSet::new()),
                );
                let resp = app
                    .oneshot(
                        Request::builder()
                            .method("POST")
                            .uri(path)
                            .header("content-type", "application/json")
                            .body(Body::from("not json"))
                            .unwrap(),
                    )
                    .await
                    .expect("router responds");
                assert_eq!(
                    resp.status(),
                    StatusCode::BAD_REQUEST,
                    "{path} must be registered; 404 means build_router missed it"
                );
            }
        });
    }

    #[tokio::test]
    async fn test_http_health_handler() {
        let resp = health_handler().await;
        let (parts, _body) = resp.into_response().into_parts();
        assert_eq!(parts.status, StatusCode::OK);
        // body would be "ok"
    }

    #[tokio::test]
    async fn test_http_models_handler_single_and_multi() {
        let mut m1: HashMap<String, ProviderEntry> = HashMap::new();
        m1.insert("claude".into(), claude_entry());
        let state1 = state_with(m1);
        let r1 = models_handler(State(state1)).await.into_response();
        let b1 = axum::body::to_bytes(r1.into_body(), 1 << 20).await.unwrap();
        let v1: Value = serde_json::from_slice(&b1).unwrap();
        let ids1: Vec<_> = v1["data"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|m| m["id"].as_str())
            .collect();
        assert!(ids1.iter().all(|id| id.starts_with("claude-")));

        let mut m2: HashMap<String, ProviderEntry> = HashMap::new();
        m2.insert("claude".into(), claude_entry());
        m2.insert("grok".into(), grok_entry("http://127.0.0.1:9"));
        let state2 = state_with(m2);
        let r2 = models_handler(State(state2)).await.into_response();
        let b2 = axum::body::to_bytes(r2.into_body(), 1 << 20).await.unwrap();
        let v2: Value = serde_json::from_slice(&b2).unwrap();
        let ids2: Vec<_> = v2["data"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|m| m["id"].as_str())
            .collect();
        assert!(ids2.iter().any(|id| id.starts_with("claude-")));
        assert!(ids2.iter().any(|id| id.starts_with("grok-")));
        assert!(
            ids2.iter().all(|id| !id.contains(':')),
            "model ids must be canonical upstream ids, not provider-prefixed: {ids2:?}"
        );
    }

    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn test_init_claude_custom_gateway_uses_anthropic_auth_token() {
        let _guard = PROVIDER_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let creds = TempClaudeCreds::install("omni-claude-env-token");
        let server = MockServer::start().await;
        let _env = TempEnvVars::set(&[
            ("ANTHROPIC_BASE_URL", Some(&server.uri())),
            ("ANTHROPIC_AUTH_TOKEN", Some("custom-claude-token")),
            ("ANTHROPIC_API_KEY", Some("must-not-win")),
            ("ANTHROPIC_CUSTOM_HEADERS", Some("X-Test-Gateway: yes")),
        ]);
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(query_param("beta", "true"))
            .and(header("authorization", "Bearer custom-claude-token"))
            .and(header("x-test-gateway", "yes"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "msg_env",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-6",
                "content": [{"type":"text","text":"env ok"}],
                "stop_reason": "end_turn",
                "stop_sequence": null,
                "usage": {"input_tokens": 1, "output_tokens": 1}
            })))
            .expect(1)
            .mount(&server)
            .await;

        let boot = provider_claude::bootstrap().expect("custom Claude provider from env");
        let provider = boot.provider;
        drop(creds);
        let response = provider
            .send(omni_core::CanonicalRequest {
                model: "sonnet".into(),
                messages: vec![omni_core::CanonicalMessage {
                    role: "user".into(),
                    content: omni_core::CanonicalContent::Text("hi".into()),
                }],
                ..Default::default()
            })
            .await
            .expect("custom Claude send");

        assert_eq!(response.content, "env ok");
        let requests = server.received_requests().await.unwrap();
        assert_eq!(requests.len(), 1);
        let auth = requests[0]
            .headers
            .get("authorization")
            .and_then(|value| value.to_str().ok())
            .unwrap_or_default();
        assert_eq!(auth, "Bearer custom-claude-token");
        assert!(
            !auth.contains(TempClaudeCreds::dummy_token()),
            "custom Claude gateway must not receive default OAuth token"
        );
    }

    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn test_init_claude_custom_gateway_uses_api_key_for_anthropic_native() {
        let _guard = PROVIDER_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let creds = TempClaudeCreds::install("omni-claude-env-api-key");
        let server = MockServer::start().await;
        let _env = TempEnvVars::set(&[
            ("ANTHROPIC_BASE_URL", Some(&server.uri())),
            ("ANTHROPIC_AUTH_TOKEN", None),
            ("ANTHROPIC_API_KEY", Some("custom-api-key")),
            ("ANTHROPIC_CUSTOM_HEADERS", None),
        ]);
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(query_param("beta", "true"))
            .and(header("x-api-key", "custom-api-key"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "msg_native_custom",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-6",
                "content": [{"type":"text","text":"native ok"}],
                "stop_reason": "end_turn",
                "stop_sequence": null,
                "usage": {"input_tokens": 1, "output_tokens": 1}
            })))
            .expect(1)
            .mount(&server)
            .await;

        let boot = provider_claude::bootstrap().expect("custom Claude provider from env");
        drop(creds);
        let mut providers = HashMap::new();
        providers.insert(
            "claude".into(),
            entry_from_bootstrap("claude", boot).expect("claude entry"),
        );

        let resp = call_anthropic_messages_handler(
            state_with(providers),
            r#"{"model":"sonnet","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}"#,
        )
        .await;

        assert_eq!(resp.status(), StatusCode::OK);
        let body = axum::body::to_bytes(resp.into_body(), 1 << 20)
            .await
            .unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["content"][0]["text"], "native ok");
        let requests = server.received_requests().await.unwrap();
        assert_eq!(requests.len(), 1);
        assert!(
            !requests[0].headers.contains_key("authorization"),
            "x-api-key custom Claude gateway must not receive default OAuth Authorization"
        );
    }

    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn test_init_claude_custom_gateway_reads_auth_env_per_request() {
        let _guard = PROVIDER_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let creds = TempClaudeCreds::install("omni-claude-env-rotate");
        let server = MockServer::start().await;
        let _env = TempEnvVars::set(&[
            ("ANTHROPIC_BASE_URL", Some(&server.uri())),
            ("ANTHROPIC_AUTH_TOKEN", Some("first-claude-token")),
            ("ANTHROPIC_API_KEY", None),
            ("ANTHROPIC_CUSTOM_HEADERS", Some("X-Rotate: first")),
        ]);
        for (token, marker, text) in [
            ("first-claude-token", "first", "first ok"),
            ("second-claude-token", "second", "second ok"),
        ] {
            Mock::given(method("POST"))
                .and(path("/v1/messages"))
                .and(query_param("beta", "true"))
                .and(header("authorization", format!("Bearer {token}").as_str()))
                .and(header("x-rotate", marker))
                .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                    "id": "msg_rotate",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-4-6",
                    "content": [{"type":"text","text": text}],
                    "stop_reason": "end_turn",
                    "stop_sequence": null,
                    "usage": {"input_tokens": 1, "output_tokens": 1}
                })))
                .expect(1)
                .mount(&server)
                .await;
        }

        let boot = provider_claude::bootstrap().expect("custom Claude provider from env");
        let provider = boot.provider;
        drop(creds);
        let request = || omni_core::CanonicalRequest {
            model: "sonnet".into(),
            messages: vec![omni_core::CanonicalMessage {
                role: "user".into(),
                content: omni_core::CanonicalContent::Text("hi".into()),
            }],
            ..Default::default()
        };

        let first = provider.send(request()).await.expect("first send");
        assert_eq!(first.content, "first ok");
        unsafe {
            std::env::set_var("ANTHROPIC_AUTH_TOKEN", "second-claude-token");
            std::env::set_var("ANTHROPIC_CUSTOM_HEADERS", "X-Rotate: second");
        }
        let second = provider.send(request()).await.expect("second send");
        assert_eq!(second.content, "second ok");
    }

    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn test_init_claude_custom_gateway_rejects_invalid_custom_headers_per_request() {
        let _guard = PROVIDER_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let server = MockServer::start().await;
        let _env = TempEnvVars::set(&[
            ("ANTHROPIC_BASE_URL", Some(&server.uri())),
            ("ANTHROPIC_AUTH_TOKEN", Some("custom-claude-token")),
            ("ANTHROPIC_API_KEY", None),
            ("ANTHROPIC_CUSTOM_HEADERS", Some("X-Valid: yes")),
        ]);
        let boot = provider_claude::bootstrap().expect("custom Claude provider from env");
        let provider = boot.provider;
        unsafe {
            std::env::set_var("ANTHROPIC_CUSTOM_HEADERS", "bad header");
        }
        let err = provider
            .send(omni_core::CanonicalRequest {
                model: "sonnet".into(),
                messages: vec![omni_core::CanonicalMessage {
                    role: "user".into(),
                    content: omni_core::CanonicalContent::Text("hi".into()),
                }],
                ..Default::default()
            })
            .await
            .expect_err("invalid custom header env must fail loudly");
        assert!(
            err.to_string().contains("custom header"),
            "invalid ANTHROPIC_CUSTOM_HEADERS must not be silently ignored: {err}"
        );
    }

    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn test_init_claude_omni_custom_gateway_wins_over_anthropic_env() {
        let _guard = PROVIDER_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let creds = TempClaudeCreds::install("omni-claude-override");
        let omni_server = MockServer::start().await;
        let legacy_server = MockServer::start().await;
        let _env = TempEnvVars::set(&[
            ("OMNI_CLAUDE_BASE_URL", Some(&omni_server.uri())),
            ("OMNI_CLAUDE_AUTH_TOKEN", Some("omni-claude-token")),
            ("OMNI_CLAUDE_API_KEY", Some("omni-api-key-must-not-win")),
            ("OMNI_CLAUDE_CUSTOM_HEADERS", Some("X-Omni-Claude: yes")),
            ("ANTHROPIC_BASE_URL", Some(&legacy_server.uri())),
            ("ANTHROPIC_AUTH_TOKEN", Some("legacy-token-must-not-win")),
            ("ANTHROPIC_API_KEY", Some("legacy-api-key-must-not-win")),
            ("ANTHROPIC_CUSTOM_HEADERS", Some("X-Legacy: no")),
        ]);
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(query_param("beta", "true"))
            .and(header("authorization", "Bearer omni-claude-token"))
            .and(header("x-omni-claude", "yes"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "msg_omni",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-6",
                "content": [{"type":"text","text":"omni claude ok"}],
                "stop_reason": "end_turn",
                "stop_sequence": null,
                "usage": {"input_tokens": 1, "output_tokens": 1}
            })))
            .expect(1)
            .mount(&omni_server)
            .await;

        let boot = provider_claude::bootstrap().expect("OMNI Claude provider from env");
        drop(creds);
        let response = boot
            .provider
            .send(omni_core::CanonicalRequest {
                model: "sonnet".into(),
                messages: vec![omni_core::CanonicalMessage {
                    role: "user".into(),
                    content: omni_core::CanonicalContent::Text("hi".into()),
                }],
                ..Default::default()
            })
            .await
            .expect("OMNI Claude send");

        assert_eq!(response.content, "omni claude ok");
        assert_eq!(omni_server.received_requests().await.unwrap().len(), 1);
        assert_eq!(
            legacy_server.received_requests().await.unwrap().len(),
            0,
            "OMNI_CLAUDE_BASE_URL must win over ANTHROPIC_BASE_URL"
        );
    }

    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn test_init_grok_custom_endpoint_uses_xai_api_key_not_default_credentials() {
        let _guard = PROVIDER_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let creds =
            std::env::temp_dir().join(format!("omni-grok-omni-env-{}.json", Uuid::new_v4()));
        std::fs::write(&creds, r#"{"apiKey":"xai-must-not-leak"}"#).expect("write temp xAI creds");
        let server = MockServer::start().await;
        let _env = TempEnvVars::set(&[
            ("GROK_MODELS_BASE_URL", Some(&server.uri())),
            ("XAI_API_KEY", Some("custom-grok-key")),
            ("XAI_CREDENTIALS_PATH", Some(creds.to_str().unwrap())),
        ]);
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(header("authorization", "Bearer custom-grok-key"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "model": "grok-4.3",
                "choices": [{"message": {"content": "grok ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1}
            })))
            .expect(1)
            .mount(&server)
            .await;

        let boot = provider_grok::bootstrap().expect("custom Grok provider from env");
        let response = boot
            .provider
            .send(omni_core::CanonicalRequest {
                model: "grok".into(),
                messages: vec![omni_core::CanonicalMessage {
                    role: "user".into(),
                    content: omni_core::CanonicalContent::Text("hi".into()),
                }],
                ..Default::default()
            })
            .await
            .expect("custom Grok send");

        assert_eq!(response.content, "grok ok");
        let requests = server.received_requests().await.unwrap();
        assert_eq!(requests.len(), 1);
        let auth = requests[0]
            .headers
            .get("authorization")
            .and_then(|value| value.to_str().ok())
            .unwrap_or_default();
        assert_eq!(auth, "Bearer custom-grok-key");
        assert!(
            !auth.contains("xai-must-not-leak"),
            "custom Grok endpoint must not receive default xAI credential"
        );
        let _ = std::fs::remove_file(creds);
    }

    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn test_init_grok_omni_custom_endpoint_wins_over_legacy_env() {
        let _guard = PROVIDER_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let creds =
            std::env::temp_dir().join(format!("omni-grok-omni-precedence-{}.json", Uuid::new_v4()));
        std::fs::write(&creds, r#"{"apiKey":"xai-must-not-leak"}"#).expect("write temp xAI creds");
        let omni_server = MockServer::start().await;
        let legacy_server = MockServer::start().await;
        let _env = TempEnvVars::set(&[
            ("OMNI_GROK_BASE_URL", Some(&omni_server.uri())),
            ("OMNI_GROK_AUTH_TOKEN", Some("omni-grok-token")),
            ("OMNI_GROK_API_KEY", Some("omni-api-key-must-not-win")),
            ("OMNI_GROK_CUSTOM_HEADERS", Some("X-Omni-Grok: yes")),
            ("GROK_MODELS_BASE_URL", Some(&legacy_server.uri())),
            ("XAI_API_KEY", Some("legacy-grok-token-must-not-win")),
            ("XAI_CREDENTIALS_PATH", Some(creds.to_str().unwrap())),
        ]);
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(header("authorization", "Bearer omni-grok-token"))
            .and(header("x-omni-grok", "yes"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "model": "grok-4.3",
                "choices": [{"message": {"content": "omni grok ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1}
            })))
            .expect(1)
            .mount(&omni_server)
            .await;

        let boot = provider_grok::bootstrap().expect("OMNI Grok provider from env");
        let response = boot
            .provider
            .send(omni_core::CanonicalRequest {
                model: "grok".into(),
                messages: vec![omni_core::CanonicalMessage {
                    role: "user".into(),
                    content: omni_core::CanonicalContent::Text("hi".into()),
                }],
                ..Default::default()
            })
            .await
            .expect("OMNI Grok send");

        assert_eq!(response.content, "omni grok ok");
        assert_eq!(omni_server.received_requests().await.unwrap().len(), 1);
        assert_eq!(
            legacy_server.received_requests().await.unwrap().len(),
            0,
            "OMNI_GROK_BASE_URL must win over GROK_MODELS_BASE_URL"
        );
        let _ = std::fs::remove_file(creds);
    }

    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn test_init_grok_custom_endpoint_reads_xai_api_key_per_request() {
        let _guard = PROVIDER_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let creds =
            std::env::temp_dir().join(format!("omni-grok-omni-rotate-{}.json", Uuid::new_v4()));
        std::fs::write(&creds, r#"{"apiKey":"xai-must-not-leak"}"#).expect("write temp xAI creds");
        let server = MockServer::start().await;
        let _env = TempEnvVars::set(&[
            ("GROK_MODELS_BASE_URL", Some(&server.uri())),
            ("XAI_API_KEY", Some("first-grok-key")),
            ("XAI_CREDENTIALS_PATH", Some(creds.to_str().unwrap())),
        ]);
        for (token, text) in [
            ("first-grok-key", "first grok ok"),
            ("second-grok-key", "second grok ok"),
        ] {
            Mock::given(method("POST"))
                .and(path("/chat/completions"))
                .and(header("authorization", format!("Bearer {token}").as_str()))
                .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                    "model": "grok-4.3",
                    "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1}
                })))
                .expect(1)
                .mount(&server)
                .await;
        }

        let boot = provider_grok::bootstrap().expect("custom Grok provider from env");
        let provider = boot.provider;
        let request = || omni_core::CanonicalRequest {
            model: "grok".into(),
            messages: vec![omni_core::CanonicalMessage {
                role: "user".into(),
                content: omni_core::CanonicalContent::Text("hi".into()),
            }],
            ..Default::default()
        };

        let first = provider.send(request()).await.expect("first send");
        assert_eq!(first.content, "first grok ok");
        unsafe {
            std::env::set_var("XAI_API_KEY", "second-grok-key");
        }
        let second = provider.send(request()).await.expect("second send");
        assert_eq!(second.content, "second grok ok");
        let _ = std::fs::remove_file(creds);
    }

    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn test_init_grok_custom_endpoint_without_key_sends_no_authorization() {
        let _guard = PROVIDER_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let creds =
            std::env::temp_dir().join(format!("omni-grok-omni-noauth-{}.json", Uuid::new_v4()));
        std::fs::write(&creds, r#"{"apiKey":"xai-must-not-leak"}"#).expect("write temp xAI creds");
        let server = MockServer::start().await;
        let _env = TempEnvVars::set(&[
            ("GROK_MODELS_BASE_URL", Some(&server.uri())),
            ("XAI_API_KEY", None),
            ("XAI_CREDENTIALS_PATH", Some(creds.to_str().unwrap())),
        ]);
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "model": "grok-4.3",
                "choices": [{"message": {"content": "grok no auth ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1}
            })))
            .expect(1)
            .mount(&server)
            .await;

        let boot = provider_grok::bootstrap().expect("custom Grok provider from env");
        let response = boot
            .provider
            .send(omni_core::CanonicalRequest {
                model: "grok".into(),
                messages: vec![omni_core::CanonicalMessage {
                    role: "user".into(),
                    content: omni_core::CanonicalContent::Text("hi".into()),
                }],
                ..Default::default()
            })
            .await
            .expect("custom Grok send");

        assert_eq!(response.content, "grok no auth ok");
        let requests = server.received_requests().await.unwrap();
        assert_eq!(requests.len(), 1);
        assert!(
            !requests[0].headers.contains_key("authorization"),
            "custom Grok no-auth endpoint must not receive ambient xAI Authorization"
        );
        let _ = std::fs::remove_file(creds);
    }

    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn test_chat_completions_routes_to_codex_provider() {
        let _guard = PROVIDER_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let server = MockServer::start().await;
        let _codex_home = TempCodexHome::install_for_mock(&server.uri());
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .and(body_partial_json(serde_json::json!({
                "model": "gpt-5.5",
                "input": [{"type":"message","role":"user","content":"hi"}],
                "stream": false
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "model": "gpt-5.5",
                "status": "completed",
                "output": [{"type":"message","content":[{"type":"output_text","text":"codex ok"}]}],
                "usage": {"input_tokens": 2, "output_tokens": 3}
            })))
            .expect(1)
            .mount(&server)
            .await;

        let mut map = HashMap::new();
        map.insert("codex".into(), codex_entry());
        let req = ChatCompletionRequest {
            model: "codex:gpt-5.5".into(),
            messages: vec![ChatMessage {
                role: "user".into(),
                content: Some("hi".into()),
                tool_calls: None,
                tool_call_id: None,
            }],
            stream: false,
            max_tokens: None,
            max_completion_tokens: None,
            temperature: None,
            top_p: None,
            tools: None,
            tool_choice: None,
            extras: serde_json::Value::Null,
        };
        let resp = call_chat_handler(state_with(map), req)
            .await
            .expect("chat routed to codex");
        let body = axum::body::to_bytes(resp.into_body(), 1 << 20)
            .await
            .unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["choices"][0]["message"]["content"], "codex ok");
        let requests = server.received_requests().await.unwrap();
        assert_eq!(requests.len(), 1);
        assert!(
            !requests[0].headers.contains_key("authorization"),
            "codex no-auth custom provider must not receive default Authorization"
        );
    }

    fn tool_choice_warning_lines<'a>(lines: &[&'a str]) -> Vec<&'a str> {
        lines
            .iter()
            .copied()
            .filter(|line| line.contains("claude forced tool_choice sent as auto"))
            .collect()
    }

    async fn mount_claude_tool_choice_upstream(server: &MockServer) {
        let sse = concat!(
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_tc\",\"model\":\"claude-sonnet-5-5\",\"usage\":{\"input_tokens\":1,\"output_tokens\":0}}}\n\n",
            "event: content_block_start\n",
            "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"ok\"}}\n\n",
            "event: content_block_stop\n",
            "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
            "event: message_delta\n",
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":1}}\n\n",
            "event: message_stop\n",
            "data: {\"type\":\"message_stop\"}\n\n",
        );
        // A body whose text holds "fail" gets a non-retried 400 after send.
        let fails = |req: &wiremock::Request| String::from_utf8_lossy(&req.body).contains("fail");
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(move |req: &wiremock::Request| {
                if fails(req) {
                    return ResponseTemplate::new(400).set_body_json(serde_json::json!({
                        "type":"error",
                        "error":{"type":"invalid_request_error","message":"stub rejection"}
                    }));
                }
                let body: Value = serde_json::from_slice(&req.body).unwrap_or(Value::Null);
                if body["stream"] == true {
                    ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream")
                } else {
                    ResponseTemplate::new(200).set_body_json(serde_json::json!({
                        "id":"msg_tc", "type":"message", "role":"assistant",
                        "model":"claude-sonnet-5-5",
                        "content":[{"type":"text","text":"ok"}],
                        "stop_reason":"end_turn", "stop_sequence":null,
                        "usage":{"input_tokens":1,"output_tokens":1}
                    }))
                }
            })
            .mount(server)
            .await;
        Mock::given(method("POST"))
            .and(path("/v1/messages/count_tokens"))
            .respond_with(move |req: &wiremock::Request| {
                if fails(req) {
                    ResponseTemplate::new(400).set_body_json(serde_json::json!({
                        "type":"error",
                        "error":{"type":"invalid_request_error","message":"stub rejection"}
                    }))
                } else {
                    ResponseTemplate::new(200).set_body_json(serde_json::json!({"input_tokens":7}))
                }
            })
            .mount(server)
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    #[traced_test]
    #[allow(clippy::await_holding_lock)]
    async fn test_claude_relaxed_tool_choice_warns_and_sets_header() {
        // WHY: issue #63. Current Claude models 400 on forced tool choice. Every
        // Claude input must send it as auto, keep the parallel flag, tell the
        // client with `x-omni-dropped: tool_choice` (success, upstream error
        // after send, and streaming before the body), and log exactly one
        // warning without tool names or prompt text. Requests that never reach
        // upstream and requests with nothing relaxed get neither signal.
        let _guard = PROVIDER_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let _creds = TempClaudeCreds::install("tool-choice");
        let server = MockServer::start().await;
        mount_claude_tool_choice_upstream(&server).await;
        let mut providers = HashMap::new();
        providers.insert("claude".into(), claude_entry_with_base(&server.uri()));
        let state = state_with(providers);

        const TOOL: &str = "lookup_secret_tool";
        const PROMPT: &str = "SECRET-PROMPT-TEXT";
        let chat_tools = serde_json::json!([{"type":"function","function":{"name":TOOL,"parameters":{"type":"object"}}}]);
        let flat_tools =
            serde_json::json!([{"type":"function","name":TOOL,"parameters":{"type":"object"}}]);
        let native_tools = serde_json::json!([{"name":TOOL,"input_schema":{"type":"object"}}]);
        let chat = |choice: Value, text: &str, stream: bool, parallel: Option<bool>| {
            let mut body = serde_json::json!({
                "model":"claude-sonnet-5-5", "stream":stream,
                "messages":[{"role":"user","content":format!("{PROMPT} {text}")}],
                "tools":chat_tools, "tool_choice":choice
            });
            if let Some(parallel) = parallel {
                body["parallel_tool_calls"] = serde_json::json!(parallel);
            }
            serde_json::from_value::<ChatCompletionRequest>(body).unwrap()
        };
        let responses = |choice: Value, text: &str, stream: bool| {
            serde_json::from_value::<omni_common::ResponsesRequest>(serde_json::json!({
                "model":"claude-sonnet-5-5", "stream":stream,
                "input":format!("{PROMPT} {text}"),
                "tools":flat_tools, "tool_choice":choice
            }))
            .unwrap()
        };
        let native = |choice: Value, text: &str, stream: bool| {
            serde_json::json!({
                "model":"claude-sonnet-5-5", "max_tokens":16, "stream":stream,
                "messages":[{"role":"user","content":format!("{PROMPT} {text}")}],
                "tools":native_tools, "tool_choice":choice
            })
            .to_string()
        };
        let required = || serde_json::json!("required");
        let named_chat = || serde_json::json!({"type":"function","function":{"name":TOOL}});
        let named_flat = || serde_json::json!({"type":"function","name":TOOL});
        let any = || serde_json::json!({"type":"any","disable_parallel_tool_use":true});
        let tool = || serde_json::json!({"type":"tool","name":TOOL});

        let mut warnings = 0usize;
        let mut sent = 0usize;
        let expect = async |label: &str,
                            route: &str,
                            kind: &str,
                            ok: bool,
                            resp: Response,
                            warnings: &mut usize,
                            sent: &mut usize| {
            assert_eq!(resp.status() == StatusCode::OK, ok, "{label} status");
            // Header is set before the (possibly streaming) body is read.
            assert_eq!(output_cap_header(&resp), "tool_choice", "{label} header");
            let _ = axum::body::to_bytes(resp.into_body(), 1 << 20)
                .await
                .expect("drain body");
            *warnings += 1;
            *sent += 1;
            let expected = *warnings;
            logs_assert(|lines| {
                let all = tool_choice_warning_lines(lines);
                let last = all.last().copied().unwrap_or("");
                if all.len() != expected {
                    return Err(format!(
                        "{label}: expected {expected} warnings, got {}",
                        all.len()
                    ));
                }
                if !(last.contains(&format!("route={route} "))
                    && last.contains("claude-sonnet-5-5")
                    && last.contains(&format!("kind={kind}")))
                {
                    return Err(format!("{label}: bad warning {last}"));
                }
                Ok(())
            });
            let requests = server.received_requests().await.unwrap();
            assert_eq!(requests.len(), *sent, "{label} upstream count");
            let body: Value = serde_json::from_slice(&requests.last().unwrap().body).unwrap();
            assert_eq!(
                body["tool_choice"]["type"], "auto",
                "{label} upstream choice"
            );
            assert!(body["tool_choice"].get("name").is_none(), "{label}");
            assert_eq!(body["tools"][0]["name"], TOOL, "{label} tools kept");
            body
        };

        // Success on every input, non-stream, stream, and count_tokens.
        let body = expect(
            "chat",
            "/v1/chat/completions",
            "any",
            true,
            call_chat_handler(state.clone(), chat(required(), "ok", false, Some(false)))
                .await
                .expect("chat"),
            &mut warnings,
            &mut sent,
        )
        .await;
        assert_eq!(
            body["tool_choice"],
            serde_json::json!({"type":"auto","disable_parallel_tool_use":true})
        );
        expect(
            "chat stream",
            "/v1/chat/completions",
            "tool",
            true,
            call_chat_handler(state.clone(), chat(named_chat(), "ok", true, None))
                .await
                .expect("chat stream"),
            &mut warnings,
            &mut sent,
        )
        .await;
        expect(
            "responses",
            "/v1/responses",
            "any",
            true,
            call_responses_handler(state.clone(), responses(required(), "ok", false))
                .await
                .expect("responses"),
            &mut warnings,
            &mut sent,
        )
        .await;
        expect(
            "responses stream",
            "/v1/responses",
            "tool",
            true,
            call_responses_handler(state.clone(), responses(named_flat(), "ok", true))
                .await
                .expect("responses stream"),
            &mut warnings,
            &mut sent,
        )
        .await;
        let body = expect(
            "messages",
            "/v1/messages",
            "any",
            true,
            call_anthropic_messages_handler(state.clone(), &native(any(), "ok", false)).await,
            &mut warnings,
            &mut sent,
        )
        .await;
        assert_eq!(
            body["tool_choice"],
            serde_json::json!({"type":"auto","disable_parallel_tool_use":true})
        );
        let body = expect(
            "messages stream",
            "/v1/messages",
            "tool",
            true,
            call_anthropic_messages_handler(state.clone(), &native(tool(), "ok", true)).await,
            &mut warnings,
            &mut sent,
        )
        .await;
        assert_eq!(body["tool_choice"], serde_json::json!({"type":"auto"}));
        expect(
            "count_tokens",
            "/v1/messages/count_tokens",
            "tool",
            true,
            call_anthropic_count_tokens_handler(state.clone(), &native(tool(), "ok", false)).await,
            &mut warnings,
            &mut sent,
        )
        .await;

        // Upstream error after send still reports.
        let chat_err =
            match call_chat_handler(state.clone(), chat(required(), "fail", false, None)).await {
                Ok(resp) => resp,
                Err(error) => panic!("relaxed chat error must become a response: {error}"),
            };
        expect(
            "chat error",
            "/v1/chat/completions",
            "any",
            false,
            chat_err,
            &mut warnings,
            &mut sent,
        )
        .await;
        let responses_err = match call_responses_handler(
            state.clone(),
            responses(named_flat(), "fail", true),
        )
        .await
        {
            Ok(resp) => resp,
            Err(error) => panic!("relaxed responses error must become a response: {error}"),
        };
        expect(
            "responses stream error",
            "/v1/responses",
            "tool",
            false,
            responses_err,
            &mut warnings,
            &mut sent,
        )
        .await;
        expect(
            "messages stream error",
            "/v1/messages",
            "any",
            false,
            call_anthropic_messages_handler(state.clone(), &native(any(), "fail", true)).await,
            &mut warnings,
            &mut sent,
        )
        .await;
        expect(
            "messages error",
            "/v1/messages",
            "tool",
            false,
            call_anthropic_messages_handler(state.clone(), &native(tool(), "fail", false)).await,
            &mut warnings,
            &mut sent,
        )
        .await;
        let chat_stream_err =
            match call_chat_handler(state.clone(), chat(named_chat(), "fail", true, None)).await {
                Ok(resp) => resp,
                Err(error) => panic!("relaxed chat stream error must become a response: {error}"),
            };
        expect(
            "chat stream error",
            "/v1/chat/completions",
            "tool",
            false,
            chat_stream_err,
            &mut warnings,
            &mut sent,
        )
        .await;
        let responses_nonstream_err =
            match call_responses_handler(state.clone(), responses(required(), "fail", false)).await
            {
                Ok(resp) => resp,
                Err(error) => panic!("relaxed responses error must become a response: {error}"),
            };
        expect(
            "responses error",
            "/v1/responses",
            "any",
            false,
            responses_nonstream_err,
            &mut warnings,
            &mut sent,
        )
        .await;
        expect(
            "count_tokens error",
            "/v1/messages/count_tokens",
            "tool",
            false,
            call_anthropic_count_tokens_handler(state.clone(), &native(tool(), "fail", false))
                .await,
            &mut warnings,
            &mut sent,
        )
        .await;

        // Nothing relaxed: no header, no warning, choice forwarded as given.
        let quiet = call_chat_handler(
            state.clone(),
            chat(serde_json::json!("auto"), "ok", false, None),
        )
        .await
        .expect("auto chat");
        assert_eq!(quiet.status(), StatusCode::OK);
        assert_no_output_cap_header(&quiet);
        let quiet = call_anthropic_messages_handler(
            state.clone(),
            &native(serde_json::json!({"type":"none"}), "ok", false),
        )
        .await;
        assert_eq!(quiet.status(), StatusCode::OK);
        assert_no_output_cap_header(&quiet);
        sent += 2;
        let requests = server.received_requests().await.unwrap();
        assert_eq!(requests.len(), sent);
        let auto: Value = serde_json::from_slice(&requests[sent - 2].body).unwrap();
        assert_eq!(auto["tool_choice"], serde_json::json!({"type":"auto"}));
        let none: Value = serde_json::from_slice(&requests[sent - 1].body).unwrap();
        assert_eq!(none["tool_choice"], serde_json::json!({"type":"none"}));

        // Never submitted: local validation and credential failures.
        let no_tools: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model":"claude-sonnet-5-5", "tool_choice":"required",
            "messages":[{"role":"user","content":"hi"}]
        }))
        .unwrap();
        match call_chat_handler(state.clone(), no_tools).await {
            Err(AppError::BadRequest(message)) => {
                assert!(message.contains("no tools were provided"), "{message}")
            }
            other => panic!("forced choice without tools must stay a 400: {other:?}"),
        }
        let bad_schema = serde_json::json!({
            "model":"claude-sonnet-5-5", "max_tokens":16,
            "messages":[{"role":"user","content":"hi"}],
            "tools":[{"name":TOOL,"input_schema":{"type":"object","properties":{"x":{"anyOf":[]}}}}],
            "tool_choice":{"type":"tool","name":TOOL}
        })
        .to_string();
        let resp = call_anthropic_messages_handler(state.clone(), &bad_schema).await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        assert_no_output_cap_header(&resp);
        {
            let missing =
                std::env::temp_dir().join(format!("omni-missing-{}.json", Uuid::new_v4()));
            let _env = TempEnvVars::set(&[("CLAUDE_CREDENTIALS_PATH", missing.to_str())]);
            match call_chat_handler(state.clone(), chat(required(), "ok", false, None)).await {
                Err(_) => {}
                Ok(resp) => panic!("missing creds must fail before send: {resp:?}"),
            }
            let resp =
                call_anthropic_messages_handler(state.clone(), &native(tool(), "ok", true)).await;
            assert_ne!(resp.status(), StatusCode::OK);
            assert_no_output_cap_header(&resp);
            let resp =
                call_anthropic_count_tokens_handler(state.clone(), &native(any(), "ok", false))
                    .await;
            assert_ne!(resp.status(), StatusCode::OK);
            assert_no_output_cap_header(&resp);
        }
        assert_eq!(server.received_requests().await.unwrap().len(), sent);

        logs_assert(|lines| {
            let all = tool_choice_warning_lines(lines);
            if all.len() != warnings {
                return Err(format!("expected {warnings} warnings, got {}", all.len()));
            }
            if let Some(leak) = all
                .iter()
                .find(|line| line.contains(TOOL) || line.contains(PROMPT))
            {
                return Err(format!("warning leaked a tool name or prompt: {leak}"));
            }
            Ok(())
        });
    }

    #[tokio::test(flavor = "current_thread")]
    #[traced_test]
    #[allow(clippy::await_holding_lock)]
    async fn test_claude_relaxed_tool_choice_not_reported_when_request_is_never_built() {
        // WHY: the relaxed choice is reported only when the request is about to
        // leave the process. An unusable base URL fails while the request is
        // built, so no input may get the header or the warning.
        let _guard = PROVIDER_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let _creds = TempClaudeCreds::install("tool-choice-unbuilt");
        let mut providers = HashMap::new();
        providers.insert("claude".into(), claude_entry_with_base("not a url"));
        let state = state_with(providers);
        let chat: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model":"claude-sonnet-5-5", "tool_choice":"required",
            "messages":[{"role":"user","content":"hi"}],
            "tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}}]
        }))
        .unwrap();
        match call_chat_handler(state.clone(), chat).await {
            Err(_) => {}
            Ok(resp) => panic!("unbuildable request must fail without a header: {resp:?}"),
        }
        let native = |stream: bool| {
            serde_json::json!({
                "model":"claude-sonnet-5-5", "max_tokens":16, "stream":stream,
                "messages":[{"role":"user","content":"hi"}],
                "tools":[{"name":"lookup","input_schema":{"type":"object"}}],
                "tool_choice":{"type":"tool","name":"lookup"}
            })
            .to_string()
        };
        for resp in [
            call_anthropic_messages_handler(state.clone(), &native(false)).await,
            call_anthropic_messages_handler(state.clone(), &native(true)).await,
            call_anthropic_count_tokens_handler(state.clone(), &native(false)).await,
        ] {
            assert_ne!(resp.status(), StatusCode::OK);
            assert_no_output_cap_header(&resp);
        }
        logs_assert(|lines| match tool_choice_warning_lines(lines).len() {
            0 => Ok(()),
            n => Err(format!("expected no relaxation warning, got {n}")),
        });
    }

    #[tokio::test(flavor = "current_thread")]
    #[traced_test]
    #[allow(clippy::await_holding_lock)]
    async fn test_claude_relaxed_tool_choice_reports_once_across_retries() {
        // WHY: the upstream client records the relaxed choice on every send
        // attempt. A retried 5xx must still give one warning and one header
        // token for the client request.
        let _guard = PROVIDER_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let _creds = TempClaudeCreds::install("tool-choice-retry");
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(500).set_body_string("try again"))
            .up_to_n_times(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id":"msg_retry", "type":"message", "role":"assistant",
                "model":"claude-sonnet-5-5",
                "content":[{"type":"text","text":"ok"}],
                "stop_reason":"end_turn", "stop_sequence":null,
                "usage":{"input_tokens":1,"output_tokens":1}
            })))
            .mount(&server)
            .await;
        let mut providers = HashMap::new();
        providers.insert("claude".into(), claude_entry_with_base(&server.uri()));
        let chat: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model":"claude-sonnet-5-5", "tool_choice":"required",
            "messages":[{"role":"user","content":"hi"}],
            "tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}}]
        }))
        .unwrap();
        let resp = call_chat_handler(state_with(providers), chat)
            .await
            .expect("retried chat");
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(output_cap_header(&resp), "tool_choice");
        let requests = server.received_requests().await.unwrap();
        assert_eq!(requests.len(), 2, "one 500 then one retry");
        for request in &requests {
            let body: Value = serde_json::from_slice(&request.body).unwrap();
            assert_eq!(body["tool_choice"], serde_json::json!({"type":"auto"}));
        }
        logs_assert(|lines| match tool_choice_warning_lines(lines).len() {
            1 => Ok(()),
            n => Err(format!("expected one relaxation warning, got {n}")),
        });
    }

    #[tokio::test(flavor = "current_thread")]
    #[traced_test]
    #[allow(clippy::await_holding_lock)]
    async fn test_claude_relaxed_tool_choice_stream_retry_and_transport_error() {
        // WHY: the stream-open path also records the relaxed choice on every
        // attempt, and a transport failure after the send attempt must still
        // carry the header. Each client request gets one warning.
        let _guard = PROVIDER_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let _creds = TempClaudeCreds::install("tool-choice-stream-retry");
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(503).set_body_string("busy"))
            .up_to_n_times(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(
                concat!(
                    "event: message_start\n",
                    "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_r\",\"model\":\"claude-sonnet-5-5\",\"usage\":{\"input_tokens\":1,\"output_tokens\":0}}}\n\n",
                    "event: message_delta\n",
                    "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":1}}\n\n",
                    "event: message_stop\n",
                    "data: {\"type\":\"message_stop\"}\n\n",
                ),
                "text/event-stream",
            ))
            .mount(&server)
            .await;
        let body = serde_json::json!({
            "model":"claude-sonnet-5-5", "max_tokens":16, "stream":true,
            "messages":[{"role":"user","content":"hi"}],
            "tools":[{"name":"lookup","input_schema":{"type":"object"}}],
            "tool_choice":{"type":"any"}
        })
        .to_string();
        let mut providers = HashMap::new();
        providers.insert("claude".into(), claude_entry_with_base(&server.uri()));
        let resp = call_anthropic_messages_handler(state_with(providers), &body).await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(output_cap_header(&resp), "tool_choice");
        let _ = axum::body::to_bytes(resp.into_body(), 1 << 20)
            .await
            .expect("drain stream");
        assert_eq!(server.received_requests().await.unwrap().len(), 2);
        logs_assert(|lines| match tool_choice_warning_lines(lines).len() {
            1 => Ok(()),
            n => Err(format!("expected one warning after stream retry, got {n}")),
        });

        // Nothing listens on the port: connect fails after the send attempt.
        let closed = format!("http://127.0.0.1:{}", free_port());
        let mut providers = HashMap::new();
        providers.insert("claude".into(), claude_entry_with_base(&closed));
        let resp = call_anthropic_count_tokens_handler(state_with(providers), &body).await;
        assert_ne!(resp.status(), StatusCode::OK);
        assert_eq!(output_cap_header(&resp), "tool_choice");
        logs_assert(|lines| match tool_choice_warning_lines(lines).len() {
            2 => Ok(()),
            n => Err(format!(
                "expected one more warning after transport error, got {n}"
            )),
        });
    }

    fn image_detail_warning_lines<'a>(lines: &[&'a str]) -> Vec<&'a str> {
        lines
            .iter()
            .copied()
            .filter(|line| {
                line.contains("claude dropped image detail")
                    && line.split_whitespace().any(|token| token == "WARN")
            })
            .collect()
    }

    fn image_source_urls(value: &Value) -> Vec<String> {
        fn walk(value: &Value, urls: &mut Vec<String>) {
            match value {
                Value::Object(map) => {
                    if map.get("type").and_then(|kind| kind.as_str()) == Some("image") {
                        if let Some(url) = map
                            .get("source")
                            .and_then(|source| source.get("url"))
                            .and_then(|url| url.as_str())
                        {
                            urls.push(url.to_string());
                        }
                    }
                    for child in map.values() {
                        walk(child, urls);
                    }
                }
                Value::Array(items) => {
                    for child in items {
                        walk(child, urls);
                    }
                }
                _ => {}
            }
        }
        let mut urls = Vec::new();
        walk(value, &mut urls);
        urls
    }

    fn assert_json_has_no_detail_key(label: &str, value: &Value) {
        match value {
            Value::Object(map) => {
                assert!(
                    !map.contains_key("detail"),
                    "{label} must omit image detail: {value}"
                );
                for child in map.values() {
                    assert_json_has_no_detail_key(label, child);
                }
            }
            Value::Array(items) => {
                for child in items {
                    assert_json_has_no_detail_key(label, child);
                }
            }
            _ => {}
        }
    }

    #[tokio::test(flavor = "current_thread")]
    #[allow(clippy::await_holding_lock)]
    async fn image_detail_bad_strings_are_400_before_dispatch() {
        // WHY: issue #67. Empty, unknown, and wrong-case image detail is a
        // client error. Chat and Responses, including tool-result images,
        // reject it before any provider request.
        let _guard = PROVIDER_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let server = MockServer::start().await;
        let mut providers = HashMap::new();
        providers.insert("claude".into(), claude_entry_with_base(&server.uri()));
        let state = state_with(providers);
        let chat = |detail: &str, tool: bool| {
            let image = serde_json::json!({
                "type": "image_url",
                "image_url": {"url": "https://example.com/a.png", "detail": detail}
            });
            let messages = if tool {
                serde_json::json!([{"role": "tool", "tool_call_id": "c1", "content": [image]}])
            } else {
                serde_json::json!([{"role": "user", "content": [image]}])
            };
            serde_json::from_value::<ChatCompletionRequest>(serde_json::json!({
                "model": "claude-sonnet-5-5",
                "messages": messages
            }))
            .unwrap()
        };
        let responses = |detail: &str, tool: bool| {
            let part = serde_json::json!({
                "type": "input_image",
                "image_url": "https://example.com/a.png",
                "detail": detail
            });
            let input = if tool {
                serde_json::json!([{
                    "type": "function_call_output",
                    "call_id": "c1",
                    "output": [part]
                }])
            } else {
                serde_json::json!([{"role": "user", "content": [part]}])
            };
            serde_json::from_value::<omni_common::ResponsesRequest>(serde_json::json!({
                "model": "claude-sonnet-5-5",
                "input": input
            }))
            .unwrap()
        };
        for bad in ["", "HIGH", "ultra"] {
            for tool in [false, true] {
                match call_chat_handler(state.clone(), chat(bad, tool)).await {
                    Err(AppError::BadRequest(message)) => assert!(
                        message.contains("unsupported image detail"),
                        "chat {bad} tool={tool}: {message}"
                    ),
                    other => panic!("chat {bad} tool={tool} must be 400: {other:?}"),
                }
                match call_responses_handler(state.clone(), responses(bad, tool)).await {
                    Err(AppError::BadRequest(message)) => assert!(
                        message.contains("unsupported image detail"),
                        "responses {bad} tool={tool}: {message}"
                    ),
                    other => panic!("responses {bad} tool={tool} must be 400: {other:?}"),
                }
            }
        }
        assert_eq!(
            server.received_requests().await.unwrap().len(),
            0,
            "invalid image detail must not be dispatched"
        );
    }

    #[tokio::test]
    async fn image_detail_non_string_keeps_body_parser_status() {
        // WHY: issue #67. A non-string detail stays the JSON extractor's
        // rejection. New validation must not remap it to the string-detail 400.
        use tower::ServiceExt;
        let post = |path: &'static str, body: String| async move {
            let app = mk_app_with(HashMap::new(), Arc::new(HashSet::new()));
            let resp = app
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri(path)
                        .header("content-type", "application/json")
                        .body(Body::from(body))
                        .unwrap(),
                )
                .await
                .expect("router responds");
            let status = resp.status();
            let bytes = axum::body::to_bytes(resp.into_body(), 1 << 20)
                .await
                .unwrap();
            (status, String::from_utf8_lossy(&bytes).into_owned())
        };
        let cases = [
            (
                "/v1/chat/completions",
                serde_json::json!({
                    "model": "claude-sonnet-5-5",
                    "messages": [{"role": "user", "content": [{
                        "type": "image_url",
                        "image_url": {"url": "https://example.com/a.png", "detail": 1}
                    }]}]
                }),
            ),
            (
                "/v1/responses",
                serde_json::json!({
                    "model": "claude-sonnet-5-5",
                    "input": [{"role": "user", "content": [{
                        "type": "input_image",
                        "image_url": "https://example.com/a.png",
                        "detail": true
                    }]}]
                }),
            ),
        ];
        for (path, body) in cases {
            let (status, text) = post(path, body.to_string()).await;
            assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{path}: {text}");
            assert!(
                !text.contains("unsupported image detail"),
                "{path} remapped a non-string: {text}"
            );
        }
    }

    #[tokio::test(flavor = "current_thread")]
    #[traced_test]
    #[allow(clippy::await_holding_lock)]
    async fn test_claude_image_detail_loss_header_on_success_error_and_stream() {
        // WHY: issue #67. Explicit low, high, or original sent to Claude sets
        // x-omni-dropped: image.detail once and logs one warning, on success,
        // upstream error, and stream. The image is still sent. auto, absent,
        // native Anthropic detail, count_tokens, and a local 400 record nothing.
        let _guard = PROVIDER_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let _creds = TempClaudeCreds::install("image-detail");
        let server = MockServer::start().await;
        mount_claude_tool_choice_upstream(&server).await;
        let mut providers = HashMap::new();
        providers.insert("claude".into(), claude_entry_with_base(&server.uri()));
        let state = state_with(providers);
        const SECRET_URL: &str = "https://example.com/secret-image.png";
        const SECRET_TOOL_URL: &str = "https://example.com/secret-tool.png";

        let chat =
            |user_detail: Option<&str>, text: &str, stream: bool, tool_detail: Option<&str>| {
                let mut image_url = serde_json::json!({"url": SECRET_URL});
                if let Some(detail) = user_detail {
                    image_url["detail"] = Value::String(detail.to_string());
                }
                let mut messages = vec![serde_json::json!({
                    "role": "user",
                    "content": [
                        {"type": "text", "text": text},
                        {"type": "image_url", "image_url": image_url}
                    ]
                })];
                let mut body = serde_json::json!({
                    "model": "claude-sonnet-5-5",
                    "stream": stream
                });
                if let Some(detail) = tool_detail {
                    let mut tool_image = serde_json::json!({"url": SECRET_TOOL_URL});
                    tool_image["detail"] = Value::String(detail.to_string());
                    messages.push(serde_json::json!({
                        "role": "assistant",
                        "tool_calls": [{
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "shot", "arguments": "{}"}
                        }]
                    }));
                    messages.push(serde_json::json!({
                        "role": "tool",
                        "tool_call_id": "c1",
                        "content": [{"type": "image_url", "image_url": tool_image}]
                    }));
                    body["tools"] = serde_json::json!([{
                        "type": "function",
                        "function": {"name": "shot", "parameters": {"type": "object"}}
                    }]);
                }
                body["messages"] = serde_json::Value::Array(messages);
                serde_json::from_value::<ChatCompletionRequest>(body).unwrap()
            };
        let responses = |detail: Option<&str>, text: &str, stream: bool| {
            let mut part = serde_json::json!({
                "type": "input_image",
                "image_url": SECRET_URL
            });
            if let Some(detail) = detail {
                part["detail"] = Value::String(detail.to_string());
            }
            serde_json::from_value::<omni_common::ResponsesRequest>(serde_json::json!({
                "model": "claude-sonnet-5-5",
                "stream": stream,
                "input": [{"role": "user", "content": [
                    {"type": "input_text", "text": text},
                    part
                ]}]
            }))
            .unwrap()
        };
        let native = |detail: &str| {
            serde_json::json!({
                "model": "claude-sonnet-5-5",
                "max_tokens": 16,
                "messages": [{"role": "user", "content": [{
                    "type": "image",
                    "source": {"type": "url", "url": SECRET_URL},
                    "detail": detail
                }]}]
            })
            .to_string()
        };

        let mut warnings = 0usize;
        let mut sent = 0usize;
        let expect_loss = async |label: &str,
                                 route: &str,
                                 ok: bool,
                                 tool_url: bool,
                                 upstream_stream: bool,
                                 resp: Response,
                                 warnings: &mut usize,
                                 sent: &mut usize| {
            assert_eq!(resp.status().is_success(), ok, "{label} status");
            assert_eq!(output_cap_header(&resp), "image.detail", "{label} header");
            let bytes = axum::body::to_bytes(resp.into_body(), 1 << 20)
                .await
                .expect("drain body");
            if upstream_stream {
                let text = String::from_utf8_lossy(&bytes);
                assert!(
                    text.contains("event: response.created"),
                    "{label} stream body: {text}"
                );
            }
            *warnings += 1;
            *sent += 1;
            let expected = *warnings;
            let sent_now = *sent;
            logs_assert(|lines| {
                let all = image_detail_warning_lines(lines);
                let last = all.last().copied().unwrap_or("");
                if all.len() != expected {
                    let hints: Vec<_> = lines
                        .iter()
                        .copied()
                        .filter(|line| line.contains("image detail") || line.contains("WARN"))
                        .collect();
                    return Err(format!(
                        "{label}: expected {expected} warnings, got {}. hints: {hints:?}",
                        all.len()
                    ));
                }
                if !(last.contains(&format!("route={route}")) && last.contains("claude-sonnet-5-5"))
                {
                    return Err(format!("{label}: bad warning {last}"));
                }
                if last.contains(SECRET_URL) || last.contains(SECRET_TOOL_URL) {
                    return Err(format!("{label}: warning leaked an image url: {last}"));
                }
                Ok(())
            });
            let requests = server.received_requests().await.unwrap();
            assert_eq!(requests.len(), sent_now, "{label} upstream count");
            let body: Value = serde_json::from_slice(&requests.last().unwrap().body).unwrap();
            assert_json_has_no_detail_key(label, &body);
            assert_eq!(
                body["stream"].as_bool(),
                Some(upstream_stream),
                "{label} upstream stream"
            );
            let urls = image_source_urls(&body);
            assert!(
                urls.iter().any(|url| url == SECRET_URL),
                "{label} sent the url outside an image block: {body}"
            );
            if tool_url {
                assert!(
                    urls.iter().any(|url| url == SECRET_TOOL_URL),
                    "{label} sent the tool url outside an image block: {body}"
                );
            }
        };
        let expect_quiet =
            async |label: &str, resp: Response, warnings: &mut usize, sent: &mut usize| {
                assert!(resp.status().is_success(), "{label} status");
                assert_no_output_cap_header(&resp);
                let _ = axum::body::to_bytes(resp.into_body(), 1 << 20)
                    .await
                    .expect("drain body");
                *sent += 1;
                let expected = *warnings;
                let sent_now = *sent;
                logs_assert(|lines| match image_detail_warning_lines(lines).len() {
                    n if n == expected => Ok(()),
                    n => {
                        let hints: Vec<_> = lines
                            .iter()
                            .copied()
                            .filter(|line| line.contains("image detail") || line.contains("WARN"))
                            .collect();
                        Err(format!(
                            "{label}: expected {expected} warnings, got {n}. hints: {hints:?}"
                        ))
                    }
                });
                let requests = server.received_requests().await.unwrap();
                assert_eq!(requests.len(), sent_now, "{label} upstream count");
                let body: Value = serde_json::from_slice(&requests.last().unwrap().body).unwrap();
                assert_json_has_no_detail_key(label, &body);
                let urls = image_source_urls(&body);
                assert!(
                    urls.iter().any(|url| url == SECRET_URL),
                    "{label} sent the url outside an image block: {body}"
                );
            };

        expect_loss(
            "chat low",
            "/v1/chat/completions",
            true,
            false,
            false,
            call_chat_handler(state.clone(), chat(Some("low"), "ok", false, None))
                .await
                .expect("chat low"),
            &mut warnings,
            &mut sent,
        )
        .await;
        expect_loss(
            "responses stream high",
            "/v1/responses",
            true,
            false,
            true,
            call_responses_handler(state.clone(), responses(Some("high"), "ok", true))
                .await
                .expect("responses stream"),
            &mut warnings,
            &mut sent,
        )
        .await;
        expect_loss(
            "tool image original",
            "/v1/chat/completions",
            true,
            true,
            false,
            call_chat_handler(
                state.clone(),
                chat(Some("auto"), "ok", false, Some("original")),
            )
            .await
            .expect("tool image"),
            &mut warnings,
            &mut sent,
        )
        .await;
        expect_loss(
            "two lossy images",
            "/v1/chat/completions",
            true,
            true,
            false,
            call_chat_handler(state.clone(), chat(Some("low"), "ok", false, Some("high")))
                .await
                .expect("two lossy images"),
            &mut warnings,
            &mut sent,
        )
        .await;
        let chat_err =
            match call_chat_handler(state.clone(), chat(Some("low"), "fail", false, None)).await {
                Ok(resp) => resp,
                Err(error) => panic!("upstream error must still carry the header: {error}"),
            };
        expect_loss(
            "chat error",
            "/v1/chat/completions",
            false,
            false,
            false,
            chat_err,
            &mut warnings,
            &mut sent,
        )
        .await;

        expect_quiet(
            "chat auto",
            call_chat_handler(state.clone(), chat(Some("auto"), "ok", false, None))
                .await
                .expect("chat auto"),
            &mut warnings,
            &mut sent,
        )
        .await;
        expect_quiet(
            "responses absent",
            call_responses_handler(state.clone(), responses(None, "ok", false))
                .await
                .expect("responses absent"),
            &mut warnings,
            &mut sent,
        )
        .await;
        expect_quiet(
            "native detail",
            call_anthropic_messages_handler(state.clone(), &native("HIGH")).await,
            &mut warnings,
            &mut sent,
        )
        .await;
        expect_quiet(
            "count_tokens detail",
            call_anthropic_count_tokens_handler(state.clone(), &native("original")).await,
            &mut warnings,
            &mut sent,
        )
        .await;

        // Valid detail, rejected while Claude builds the request. A parser
        // 400 cannot catch a loss recorded before that rejection.
        let local_reject = serde_json::from_value::<ChatCompletionRequest>(serde_json::json!({
            "model": "claude-sonnet-5-5",
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "ok"},
                {"type": "image_url", "image_url": {
                    "url": "http://example.com/secret-image.png",
                    "detail": "high"
                }}
            ]}]
        }))
        .unwrap();
        match call_chat_handler(state.clone(), local_reject).await {
            Err(AppError::BadRequest(message)) => {
                assert!(message.contains("https://"), "{message}")
            }
            other => panic!("local prepare rejection must stay an error: {other:?}"),
        }
        assert_eq!(server.received_requests().await.unwrap().len(), sent);
        logs_assert(|lines| {
            let all = image_detail_warning_lines(lines);
            if all.len() != warnings {
                return Err(format!(
                    "expected {warnings} warnings after local 400, got {}",
                    all.len()
                ));
            }
            if let Some(leak) = all
                .iter()
                .find(|line| line.contains(SECRET_URL) || line.contains(SECRET_TOOL_URL))
            {
                return Err(format!("warning leaked an image url: {leak}"));
            }
            Ok(())
        });
    }

    #[tokio::test]
    async fn test_dropped_header_merges_tool_choice_with_existing_value() {
        // WHY: one request can hit several notes, and a response may already
        // carry the header. Each token must appear once, in order.
        let merged = omni_common::with_inbound_route("/v1/chat/completions", async {
            omni_common::note_dropped_output_cap("m", 5);
            omni_common::note_relaxed_tool_choice("m", "any");
            omni_common::note_dropped_image_detail("m");
            let mut response = StatusCode::OK.into_response();
            observe_dropped_output_cap(Some(&mut response));
            output_cap_header(&response)
        })
        .await;
        assert_eq!(merged, "max_output_tokens, tool_choice, image.detail");

        let existing = omni_common::with_inbound_route("/v1/messages", async {
            omni_common::note_relaxed_tool_choice("m", "tool");
            omni_common::note_dropped_image_detail("m");
            omni_common::note_dropped_image_detail("other");
            let mut response = StatusCode::OK.into_response();
            response.headers_mut().insert(
                "x-omni-dropped",
                header::HeaderValue::from_static("max_output_tokens"),
            );
            observe_dropped_output_cap(Some(&mut response));
            let once = output_cap_header(&response);
            observe_dropped_output_cap(Some(&mut response));
            (once, output_cap_header(&response))
        })
        .await;
        assert_eq!(existing.0, "max_output_tokens, tool_choice, image.detail");
        assert_eq!(existing.1, "max_output_tokens, tool_choice, image.detail");
    }

    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn test_grok_and_codex_forward_forced_tool_choice_unchanged() {
        // WHY: issue #63 relaxes forced choice on Claude only. Grok and Codex
        // accept it, so their upstream bodies keep `required` and the named
        // function, streaming or not, with no x-omni-dropped header.
        let _guard = PROVIDER_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(|req: &wiremock::Request| {
                let body: Value = serde_json::from_slice(&req.body).unwrap_or(Value::Null);
                if body["stream"] == true {
                    ResponseTemplate::new(200).set_body_raw(
                        "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":null}]}\n\n\
data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":1}}\n\n\
data: [DONE]\n\n",
                        "text/event-stream",
                    )
                } else {
                    ResponseTemplate::new(200).set_body_json(serde_json::json!({
                        "model":"grok-4.7",
                        "choices":[{"message":{"content":"ok"},"finish_reason":"stop"}],
                        "usage":{"prompt_tokens":1,"completion_tokens":1}
                    }))
                }
            })
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(|req: &wiremock::Request| {
                let body: Value = serde_json::from_slice(&req.body).unwrap_or(Value::Null);
                if body["stream"] == true {
                    ResponseTemplate::new(200).set_body_raw(
                        "event: response.output_text.delta\n\
data: {\"type\":\"response.output_text.delta\",\"delta\":\"ok\"}\n\n\
event: response.completed\n\
data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_tc\",\"status\":\"completed\",\"model\":\"gpt-5.5\",\"usage\":{\"input_tokens\":1,\"output_tokens\":1}}}\n\n",
                        "text/event-stream",
                    )
                } else {
                    ResponseTemplate::new(200).set_body_json(serde_json::json!({
                        "model":"gpt-5.5", "status":"completed",
                        "output":[{"type":"message","content":[{"type":"output_text","text":"ok"}]}],
                        "usage":{"input_tokens":1,"output_tokens":1}
                    }))
                }
            })
            .mount(&server)
            .await;
        let _codex_home = TempCodexHome::install_for_mock(&format!("{}/v1", server.uri()));
        let mut map = HashMap::new();
        map.insert("grok".into(), grok_entry(&server.uri()));
        map.insert("codex".into(), codex_entry());
        let state = state_with(map);
        let mut seen = 0;
        for model in ["grok:grok-4.7", "codex:gpt-5.5"] {
            let named_upstream = if model.starts_with("grok:") {
                serde_json::json!({"type":"function","function":{"name":"lookup"}})
            } else {
                serde_json::json!({"type":"function","name":"lookup"})
            };
            for (route, required, stream) in [
                ("chat", true, false),
                ("chat", false, true),
                ("responses", true, true),
                ("responses", false, false),
                ("messages", true, false),
                ("messages", false, true),
            ] {
                let expected = if required {
                    serde_json::json!("required")
                } else {
                    named_upstream.clone()
                };
                let resp = match route {
                    "chat" => {
                        let choice = if required {
                            serde_json::json!("required")
                        } else {
                            serde_json::json!({"type":"function","function":{"name":"lookup"}})
                        };
                        let req: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
                            "model":model, "stream":stream,
                            "messages":[{"role":"user","content":"hi"}],
                            "tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}}],
                            "tool_choice":choice
                        }))
                        .unwrap();
                        call_chat_handler(state.clone(), req).await.expect(model)
                    }
                    "responses" => {
                        let choice = if required {
                            serde_json::json!("required")
                        } else {
                            serde_json::json!({"type":"function","name":"lookup"})
                        };
                        let req: omni_common::ResponsesRequest =
                            serde_json::from_value(serde_json::json!({
                                "model":model, "input":"hi", "stream":stream,
                                "tools":[{"type":"function","name":"lookup","parameters":{"type":"object"}}],
                                "tool_choice":choice
                            }))
                            .unwrap();
                        call_responses_handler(state.clone(), req)
                            .await
                            .expect(model)
                    }
                    _ => {
                        let choice = if required {
                            serde_json::json!({"type":"any"})
                        } else {
                            serde_json::json!({"type":"tool","name":"lookup"})
                        };
                        let body = serde_json::json!({
                            "model":model, "max_tokens":16, "stream":stream,
                            "messages":[{"role":"user","content":"hi"}],
                            "tools":[{"name":"lookup","input_schema":{"type":"object"}}],
                            "tool_choice":choice
                        });
                        call_anthropic_messages_handler(state.clone(), &body.to_string()).await
                    }
                };
                assert_eq!(resp.status(), StatusCode::OK, "{model} {route}");
                assert_no_output_cap_header(&resp);
                let _ = axum::body::to_bytes(resp.into_body(), 1 << 20)
                    .await
                    .expect("drain body");
                seen += 1;
                let requests = server.received_requests().await.unwrap();
                assert_eq!(requests.len(), seen, "{model} {route}");
                let body: Value = serde_json::from_slice(&requests.last().unwrap().body).unwrap();
                assert_eq!(body["tool_choice"], expected, "{model} {route}");
                assert_eq!(body["stream"], stream, "{model} {route} stream");
            }
        }
    }

    fn assert_no_output_cap_header(resp: &Response) {
        assert!(
            resp.headers().get("x-omni-dropped").is_none(),
            "REST or no-cap response must not set x-omni-dropped: {resp:?}"
        );
    }

    fn output_cap_header(resp: &Response) -> String {
        resp.headers()
            .get("x-omni-dropped")
            .and_then(|value| value.to_str().ok())
            .unwrap_or("")
            .to_string()
    }

    fn cap_warning_lines<'a>(lines: &[&'a str]) -> Vec<&'a str> {
        lines
            .iter()
            .copied()
            .filter(|line| line.contains("chatgpt websocket dropped caller output cap"))
            .collect()
    }

    async fn spawn_cap_ws_server() -> (String, std::sync::Arc<StdMutex<Vec<Value>>>) {
        use futures_util::SinkExt as _;
        use tokio_tungstenite::accept_async;
        use tokio_tungstenite::tungstenite::Message;

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let bodies = std::sync::Arc::new(StdMutex::new(Vec::new()));
        let stored = bodies.clone();
        tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    break;
                };
                let stored = stored.clone();
                tokio::spawn(async move {
                    let mut ws = accept_async(stream).await.expect("ws accept");
                    let frame = ws.next().await.expect("ws frame").expect("ws frame ok");
                    let body: Value =
                        serde_json::from_str(frame.to_text().expect("text frame")).expect("json");
                    stored.lock().unwrap_or_else(|p| p.into_inner()).push(body);
                    for frame in [
                        r#"{"type":"response.created","response":{"id":"resp_ws","status":"in_progress","model":"gpt-5.5"}}"#,
                        r#"{"type":"response.output_text.delta","delta":"ok","output_index":0,"content_index":0}"#,
                        r#"{"type":"response.completed","response":{"id":"resp_ws","status":"completed","model":"gpt-5.5","usage":{"input_tokens":1,"output_tokens":1}}}"#,
                    ] {
                        ws.send(Message::Text(frame.to_string().into()))
                            .await
                            .expect("ws send");
                    }
                });
            }
        });
        (format!("http://{addr}"), bodies)
    }

    #[tokio::test(flavor = "current_thread")]
    #[traced_test]
    #[allow(clippy::await_holding_lock)]
    async fn test_codex_ws_dropped_output_cap_warns_and_sets_header() {
        // WHY: issue #53. The ChatGPT WebSocket path drops a caller output cap.
        // The shipped handlers must warn once and set x-omni-dropped, including
        // on upstream errors. REST must forward the cap and emit neither signal.
        // A request with no cap, on Chat and on Responses, emits neither.
        // Issue #54: this test injects the fake ChatGPT hosts into the provider.
        // The split is the transport.
        let _guard = PROVIDER_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let (ws_base, ws_bodies) = spawn_cap_ws_server().await;
        let models = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/backend-api/codex/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "models": [{"slug": "gpt-5.5"}]
            })))
            .mount(&models)
            .await;
        let rest = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(|req: &wiremock::Request| {
                let body: Value = serde_json::from_slice(&req.body).unwrap_or(Value::Null);
                if body.get("max_output_tokens") == Some(&serde_json::json!(27)) {
                    return ResponseTemplate::new(500).set_body_string("upstream down");
                }
                if body.get("stream") == Some(&Value::Bool(true)) {
                    ResponseTemplate::new(200).set_body_raw(
                        "event: response.output_text.delta\n\
data: {\"type\":\"response.output_text.delta\",\"delta\":\"ok\"}\n\n\
event: response.completed\n\
data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_rest\",\"status\":\"completed\",\"model\":\"gpt-5.5\",\"usage\":{\"input_tokens\":1,\"output_tokens\":1}}}\n\n",
                        "text/event-stream",
                    )
                } else {
                    ResponseTemplate::new(200).set_body_json(serde_json::json!({
                        "id": "resp_rest",
                        "model": "gpt-5.5",
                        "status": "completed",
                        "output": [{"type":"message","content":[{"type":"output_text","text":"ok"}]}],
                        "usage": {"input_tokens": 1, "output_tokens": 1}
                    }))
                }
            })
            .mount(&rest)
            .await;
        let _env = TempEnvVars::set(&[
            ("OMNI_CODEX_BASE_URL", None),
            ("OMNI_CODEX_MODEL", None),
            ("OMNI_CODEX_WIRE_API", None),
            ("OMNI_CODEX_AUTH_TOKEN", None),
            ("OMNI_CODEX_API_KEY", None),
            ("OMNI_CODEX_CUSTOM_HEADERS", None),
            ("CODEX_API_KEY", None),
            ("OPENAI_API_KEY", None),
            ("CODEX_ACCESS_TOKEN", None),
        ]);
        let _ws_home = TempCodexHome::install_with(
            r#"model = "gpt-5.5""#,
            Some(r#"{"tokens":{"access_token":"eyJ-test-oauth","account_id":"acct-test"}}"#),
        );
        let mut map = HashMap::new();
        map.insert(
            "codex".into(),
            codex_entry_with_chatgpt_hosts(models.uri().as_str(), ws_base.as_str()),
        );
        let mut state = state_with(map);

        let expect_drop = async |route: &str, requested: u32, resp: Response| {
            assert_eq!(resp.status(), StatusCode::OK, "{route} status");
            assert_eq!(
                output_cap_header(&resp),
                "max_output_tokens",
                "{route} header"
            );
            let _ = axum::body::to_bytes(resp.into_body(), 1 << 20)
                .await
                .expect("drain body");
            logs_assert(|lines| {
                let hits: Vec<_> = cap_warning_lines(lines)
                    .into_iter()
                    .filter(|line| {
                        line.contains(route)
                            && line.contains("gpt-5.5")
                            && line.contains(&format!("requested={requested}"))
                    })
                    .collect();
                if hits.len() == 1 {
                    Ok(())
                } else {
                    Err(format!(
                        "expected one warning for {route} requested={requested}, got {}: {lines:?}",
                        hits.len()
                    ))
                }
            });
        };

        let chat = |cap: Option<u32>, field: &str, stream: bool| {
            let mut body = serde_json::json!({
                "model": "gpt-5.5",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": stream
            });
            if let Some(cap) = cap {
                body[field] = serde_json::json!(cap);
            }
            serde_json::from_value::<ChatCompletionRequest>(body).unwrap()
        };
        let responses = |cap: Option<u32>, stream: bool| {
            let mut body = serde_json::json!({
                "model": "gpt-5.5",
                "input": "hi",
                "stream": stream
            });
            if let Some(cap) = cap {
                body["max_output_tokens"] = serde_json::json!(cap);
            }
            serde_json::from_value::<omni_common::ResponsesRequest>(body).unwrap()
        };
        let messages = |cap: u32, stream: bool| {
            serde_json::json!({
                "model": "gpt-5.5",
                "max_tokens": cap,
                "stream": stream,
                "messages": [{"role": "user", "content": "hi"}]
            })
            .to_string()
        };

        expect_drop(
            "/v1/chat/completions",
            5,
            call_chat_handler(state.clone(), chat(Some(5), "max_completion_tokens", false))
                .await
                .expect("ws chat"),
        )
        .await;
        expect_drop(
            "/v1/chat/completions",
            7,
            call_chat_handler(state.clone(), chat(Some(7), "max_tokens", true))
                .await
                .expect("ws chat stream"),
        )
        .await;
        expect_drop(
            "/v1/responses",
            9,
            call_responses_handler(state.clone(), responses(Some(9), false))
                .await
                .expect("ws responses"),
        )
        .await;
        expect_drop(
            "/v1/responses",
            11,
            call_responses_handler(state.clone(), responses(Some(11), true))
                .await
                .expect("ws responses stream"),
        )
        .await;
        expect_drop(
            "/v1/messages",
            13,
            call_anthropic_messages_handler(state.clone(), &messages(13, false)).await,
        )
        .await;
        expect_drop(
            "/v1/messages",
            15,
            call_anthropic_messages_handler(state.clone(), &messages(15, true)).await,
        )
        .await;

        let quiet = call_chat_handler(state.clone(), chat(None, "max_tokens", false))
            .await
            .expect("ws chat without cap");
        assert_eq!(quiet.status(), StatusCode::OK);
        assert_no_output_cap_header(&quiet);
        let _ = axum::body::to_bytes(quiet.into_body(), 1 << 20)
            .await
            .unwrap();
        let quiet_responses = call_responses_handler(state.clone(), responses(None, false))
            .await
            .expect("ws responses without cap");
        assert_eq!(quiet_responses.status(), StatusCode::OK);
        assert_no_output_cap_header(&quiet_responses);
        let _ = axum::body::to_bytes(quiet_responses.into_body(), 1 << 20)
            .await
            .unwrap();
        logs_assert(|lines| {
            let n = cap_warning_lines(lines).len();
            if n == 6 {
                Ok(())
            } else {
                Err(format!(
                    "expected 6 drop warnings before REST, got {n}: {lines:?}"
                ))
            }
        });

        let frames = ws_bodies.lock().unwrap_or_else(|p| p.into_inner());
        assert_eq!(frames.len(), 8, "one websocket frame per ws request");
        for frame in frames.iter() {
            assert!(frame.get("max_output_tokens").is_none(), "{frame}");
            assert!(frame.get("max_completion_tokens").is_none(), "{frame}");
            assert!(frame.get("max_tokens").is_none(), "{frame}");
        }
        drop(frames);

        // Connect fails after the cap is removed. Rebuild the provider with a
        // dead WebSocket host. Chat and Responses must still warn and set the
        // header on the error response.
        let mut map = HashMap::new();
        map.insert(
            "codex".into(),
            codex_entry_with_chatgpt_hosts(models.uri().as_str(), "http://127.0.0.1:1"),
        );
        state = state_with(map);
        let expect_drop_error = async |route: &str, requested: u32, resp: Response| {
            assert_eq!(
                resp.status(),
                StatusCode::BAD_GATEWAY,
                "{route} error status"
            );
            assert_eq!(
                output_cap_header(&resp),
                "max_output_tokens",
                "{route} error header"
            );
            let _ = axum::body::to_bytes(resp.into_body(), 1 << 20)
                .await
                .expect("drain error body");
            logs_assert(|lines| {
                let hits: Vec<_> = cap_warning_lines(lines)
                    .into_iter()
                    .filter(|line| {
                        line.contains(route)
                            && line.contains("gpt-5.5")
                            && line.contains(&format!("requested={requested}"))
                    })
                    .collect();
                if hits.len() == 1 {
                    Ok(())
                } else {
                    Err(format!(
                        "expected one error warning for {route} requested={requested}, got {}: {lines:?}",
                        hits.len()
                    ))
                }
            });
        };
        expect_drop_error(
            "/v1/chat/completions",
            17,
            call_chat_handler(
                state.clone(),
                chat(Some(17), "max_completion_tokens", false),
            )
            .await
            .expect("ws chat error"),
        )
        .await;
        expect_drop_error(
            "/v1/chat/completions",
            19,
            call_chat_handler(state.clone(), chat(Some(19), "max_tokens", true))
                .await
                .expect("ws chat stream error"),
        )
        .await;
        expect_drop_error(
            "/v1/responses",
            23,
            call_responses_handler(state.clone(), responses(Some(23), false))
                .await
                .expect("ws responses error"),
        )
        .await;
        expect_drop_error(
            "/v1/responses",
            25,
            call_responses_handler(state.clone(), responses(Some(25), true))
                .await
                .expect("ws responses stream error"),
        )
        .await;
        logs_assert(|lines| {
            let n = cap_warning_lines(lines).len();
            if n == 10 {
                Ok(())
            } else {
                Err(format!(
                    "expected 10 drop warnings after upstream errors, got {n}: {lines:?}"
                ))
            }
        });
        drop(_ws_home);

        // A mistaken ChatGPT path must fail on this dead host, not on chatgpt.com.
        let mut map = HashMap::new();
        map.insert(
            "codex".into(),
            codex_entry_with_chatgpt_hosts("http://127.0.0.1:1", "http://127.0.0.1:1"),
        );
        state = state_with(map);
        let _rest_home = TempCodexHome::install_with(
            &format!(
                r#"
model = "gpt-5.5"
model_provider = "proxy"
[model_providers.proxy]
base_url = "{}"
wire_api = "responses"
requires_openai_auth = false
"#,
                rest.uri()
            ),
            None,
        );

        let mut rest_caps = Vec::new();
        let rest_chat =
            call_chat_handler(state.clone(), chat(Some(5), "max_completion_tokens", false))
                .await
                .expect("rest chat");
        assert_eq!(rest_chat.status(), StatusCode::OK);
        assert_no_output_cap_header(&rest_chat);
        let _ = axum::body::to_bytes(rest_chat.into_body(), 1 << 20)
            .await
            .unwrap();
        rest_caps.push(5u32);
        let rest_chat_stream = call_chat_handler(state.clone(), chat(Some(7), "max_tokens", true))
            .await
            .expect("rest chat stream");
        assert_eq!(rest_chat_stream.status(), StatusCode::OK);
        assert_no_output_cap_header(&rest_chat_stream);
        let _ = axum::body::to_bytes(rest_chat_stream.into_body(), 1 << 20)
            .await
            .unwrap();
        rest_caps.push(7);
        let rest_responses = call_responses_handler(state.clone(), responses(Some(9), false))
            .await
            .expect("rest responses");
        assert_eq!(rest_responses.status(), StatusCode::OK);
        assert_no_output_cap_header(&rest_responses);
        let _ = axum::body::to_bytes(rest_responses.into_body(), 1 << 20)
            .await
            .unwrap();
        rest_caps.push(9);
        let rest_responses_stream =
            call_responses_handler(state.clone(), responses(Some(11), true))
                .await
                .expect("rest responses stream");
        assert_eq!(rest_responses_stream.status(), StatusCode::OK);
        assert_no_output_cap_header(&rest_responses_stream);
        let _ = axum::body::to_bytes(rest_responses_stream.into_body(), 1 << 20)
            .await
            .unwrap();
        rest_caps.push(11);
        let rest_messages =
            call_anthropic_messages_handler(state.clone(), &messages(13, false)).await;
        assert_eq!(rest_messages.status(), StatusCode::OK);
        assert_no_output_cap_header(&rest_messages);
        let _ = axum::body::to_bytes(rest_messages.into_body(), 1 << 20)
            .await
            .unwrap();
        rest_caps.push(13);
        let rest_messages_stream =
            call_anthropic_messages_handler(state.clone(), &messages(15, true)).await;
        assert_eq!(rest_messages_stream.status(), StatusCode::OK);
        assert_no_output_cap_header(&rest_messages_stream);
        let _ = axum::body::to_bytes(rest_messages_stream.into_body(), 1 << 20)
            .await
            .unwrap();
        rest_caps.push(15);
        let rest_err = call_chat_handler(
            state.clone(),
            chat(Some(27), "max_completion_tokens", false),
        )
        .await
        .expect_err("REST error must stay Err");
        let rest_err = rest_err.into_response();
        assert_eq!(rest_err.status(), StatusCode::BAD_GATEWAY);
        assert_no_output_cap_header(&rest_err);
        let _ = axum::body::to_bytes(rest_err.into_body(), 1 << 20)
            .await
            .unwrap();
        rest_caps.push(27);
        drop(_rest_home);

        let _api_key_home = TempCodexHome::install_with(
            &format!(
                r#"
model = "gpt-5.5"
openai_base_url = "{}"
"#,
                rest.uri()
            ),
            Some(r#"{"OPENAI_API_KEY":"sk-rest-test"}"#),
        );
        let api_key = call_chat_handler(state, chat(Some(21), "max_completion_tokens", false))
            .await
            .expect("api key rest chat");
        assert_eq!(api_key.status(), StatusCode::OK);
        assert_no_output_cap_header(&api_key);
        let _ = axum::body::to_bytes(api_key.into_body(), 1 << 20)
            .await
            .unwrap();
        rest_caps.push(21);

        let requests = rest.received_requests().await.unwrap();
        assert_eq!(requests.len(), rest_caps.len());
        let mut forwarded = requests
            .iter()
            .map(|req| {
                let body: Value = serde_json::from_slice(&req.body).unwrap();
                assert!(body.get("max_completion_tokens").is_none(), "{body}");
                assert!(body.get("max_tokens").is_none(), "{body}");
                body["max_output_tokens"]
                    .as_u64()
                    .expect("REST forwarded max_output_tokens") as u32
            })
            .collect::<Vec<_>>();
        forwarded.sort();
        rest_caps.sort();
        assert_eq!(forwarded, rest_caps);

        logs_assert(|lines| {
            let n = cap_warning_lines(lines).len();
            if n == 10 {
                Ok(())
            } else {
                Err(format!(
                    "REST must not add drop warnings, got {n}: {lines:?}"
                ))
            }
        });
    }

    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn test_responses_routes_to_codex_provider() {
        let _guard = PROVIDER_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let server = MockServer::start().await;
        let _codex_home = TempCodexHome::install_for_mock(&server.uri());
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "model": "gpt-5.5",
                "status": "completed",
                "output": [{"type":"message","content":[{"type":"output_text","text":"response ok"}]}],
                "usage": {"input_tokens": 2, "output_tokens": 3}
            })))
            .expect(1)
            .mount(&server)
            .await;

        let mut map = HashMap::new();
        map.insert("codex".into(), codex_entry());
        let req: omni_common::ResponsesRequest = serde_json::from_value(serde_json::json!({
            "model": "codex:gpt-5.5",
            "input": "hi",
            "store": false
        }))
        .unwrap();
        let resp = call_responses_handler(state_with(map), req)
            .await
            .expect("responses routed to codex");
        let body = axum::body::to_bytes(resp.into_body(), 1 << 20)
            .await
            .unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["output"][0]["content"][0]["text"], "response ok");
        let requests = server.received_requests().await.unwrap();
        assert_eq!(requests.len(), 1);
        assert!(
            !requests[0].headers.contains_key("authorization"),
            "codex no-auth custom provider must not receive default Authorization"
        );
    }

    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn test_chat_completions_codex_stream_routes_to_native_sse() {
        let _guard = PROVIDER_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let server = MockServer::start().await;
        let _codex_home = TempCodexHome::install_for_mock(&server.uri());
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .and(body_partial_json(serde_json::json!({
                "model": "gpt-5.5",
                "stream": true
            })))
            .respond_with(
                ResponseTemplate::new(200).set_body_raw(
                    "event: response.output_text.delta\n\
data: {\"type\":\"response.output_text.delta\",\"delta\":\"Codex\"}\n\n\
event: response.output_text.delta\n\
data: {\"type\":\"response.output_text.delta\",\"delta\":\" stream\"}\n\n\
event: response.completed\n\
data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"usage\":{\"input_tokens\":2,\"output_tokens\":3}}}\n\n",
                    "text/event-stream",
                ),
            )
            .expect(1)
            .mount(&server)
            .await;
        let mut map = HashMap::new();
        map.insert("codex".into(), codex_entry());
        let req = ChatCompletionRequest {
            model: "codex:gpt-5.5".into(),
            messages: vec![ChatMessage {
                role: "user".into(),
                content: Some("hi".into()),
                tool_calls: None,
                tool_call_id: None,
            }],
            stream: true,
            max_tokens: None,
            max_completion_tokens: None,
            temperature: None,
            top_p: None,
            tools: None,
            tool_choice: None,
            extras: serde_json::Value::Null,
        };

        let resp = call_chat_handler(state_with(map), req)
            .await
            .expect("Codex stream:true should route to native SSE");
        let body = axum::body::to_bytes(resp.into_body(), 1 << 20)
            .await
            .unwrap();
        let body = String::from_utf8(body.to_vec()).unwrap();
        assert!(
            body.contains(r#""object":"chat.completion.chunk""#),
            "{body}"
        );
        assert!(body.contains(r#""content":"Codex""#), "{body}");
        assert!(body.contains(r#""content":" stream""#), "{body}");
        assert!(body.contains(r#""finish_reason":"stop""#), "{body}");
        assert!(body.contains("data: [DONE]"), "{body}");
    }

    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn test_responses_codex_stream_routes_to_native_sse() {
        let _guard = PROVIDER_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let server = MockServer::start().await;
        let _codex_home = TempCodexHome::install_for_mock(&server.uri());
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .and(body_partial_json(serde_json::json!({
                "model": "gpt-5.5",
                "stream": true
            })))
            .respond_with(
                ResponseTemplate::new(200).set_body_raw(
                    "event: response.output_text.delta\n\
data: {\"type\":\"response.output_text.delta\",\"delta\":\"Response\"}\n\n\
event: response.completed\n\
data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"usage\":{\"input_tokens\":4,\"output_tokens\":5}}}\n\n",
                    "text/event-stream",
                ),
            )
            .expect(1)
            .mount(&server)
            .await;
        let mut map = HashMap::new();
        map.insert("codex".into(), codex_entry());
        let req: omni_common::ResponsesRequest = serde_json::from_value(serde_json::json!({
            "model": "codex:gpt-5.5",
            "input": "hi",
            "stream": true
        }))
        .unwrap();

        let resp = call_responses_handler(state_with(map), req)
            .await
            .expect("Codex Responses stream:true should route to native SSE");
        let body = axum::body::to_bytes(resp.into_body(), 1 << 20)
            .await
            .unwrap();
        let body = String::from_utf8(body.to_vec()).unwrap();
        assert!(body.contains("event: response.created"), "{body}");
        assert!(body.contains("event: response.output_text.delta"), "{body}");
        assert!(body.contains(r#""delta":"Response""#), "{body}");
        assert!(body.contains("event: response.completed"), "{body}");
        assert!(body.contains(r#""input_tokens":4"#), "{body}");
        assert!(!body.contains("[DONE]"), "{body}");
    }

    #[tokio::test]
    async fn test_models_handler_uses_real_canonical_provider_catalogs() {
        // WHY: omni is the only server binary, so /v1/models must expose the
        // provider-owned upstream ids, not aliases or prefixed routing ids.
        let mut providers: HashMap<String, ProviderEntry> = HashMap::new();
        providers.insert("claude".into(), claude_entry());
        providers.insert("grok".into(), grok_entry("http://127.0.0.1:9"));
        let resp = models_handler(State(state_with(providers)))
            .await
            .into_response();
        let body = axum::body::to_bytes(resp.into_body(), 1 << 20)
            .await
            .unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap();
        let ids: Vec<String> = v["data"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|m| m["id"].as_str().map(str::to_string))
            .collect();
        assert!(
            ids.iter().any(|id| id == "grok-4.7"),
            "grok default catalog entry missing: {ids:?}"
        );
        for present in ["grok-4.7-build-fast", "grok-4.6", "grok-4.5"] {
            assert!(
                ids.iter().any(|id| id == present),
                "listed Grok model missing: {ids:?}"
            );
        }
        for added in [
            "claude-mythos-5-2",
            "claude-fable-5-2",
            "claude-opus-5-6",
            "claude-sonnet-5-6",
        ] {
            assert!(
                ids.iter().any(|id| id == added),
                "new Claude model missing: {ids:?}"
            );
        }
        assert!(
            !ids.iter().any(|id| id == "grok-composer-2.5-fast"),
            "composer is no longer in the grok-shell 1.0.46 catalog: {ids:?}"
        );
        assert!(
            ids.iter().any(|id| id == "claude-fable-5-1"),
            "claude fable catalog entry missing: {ids:?}"
        );
        assert!(
            ids.iter().any(|id| id == "claude-opus-5-5"),
            "claude opus catalog entry missing: {ids:?}"
        );
        assert!(
            ids.iter().any(|id| id == "claude-sonnet-5-5"),
            "claude sonnet catalog entry missing: {ids:?}"
        );
        assert!(
            ids.iter().any(|id| id == "claude-haiku-5-5"),
            "claude haiku catalog entry missing: {ids:?}"
        );
        assert!(
            !ids.iter()
                .any(|id| id == "grok" || id == "composer" || id.contains(':')),
            "catalog must not expose aliases or provider-prefixed ids: {ids:?}"
        );
        assert!(
            !ids.iter().any(|id| id == "default"),
            "old placeholder default entries must not remain: {ids:?}"
        );
    }

    #[tokio::test]
    async fn test_anthropic_messages_translated_routes_when_claude_disabled() {
        // Dual-mode: Grok-only server accepts Anthropic /v1/messages for grok models.
        // Upstream will fail (bad port / no creds) but must not be the old
        // "claude provider required" reject.
        let mut providers = HashMap::new();
        providers.insert("grok".into(), grok_entry("http://127.0.0.1:9"));
        let resp = call_anthropic_messages_handler(
            state_with(providers),
            r#"{"model":"grok-4.3","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}"#,
        )
        .await;
        let status = resp.status();
        let body = axum::body::to_bytes(resp.into_body(), 1 << 20)
            .await
            .unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap();
        let msg = v["error"]["message"].as_str().unwrap_or("");
        assert!(
            !msg.contains("claude provider") && !msg.contains("only claude models"),
            "translated path must not require claude: status={status} msg={msg}"
        );
        // Missing credentials / upstream failure → 502 api_error (never 401).
        assert!(
            status == StatusCode::BAD_GATEWAY
                || status == StatusCode::BAD_REQUEST
                || status == StatusCode::INTERNAL_SERVER_ERROR,
            "unexpected status {status}: {msg}"
        );
        if status == StatusCode::BAD_GATEWAY {
            assert_eq!(v["error"]["type"], "api_error");
        }
    }

    #[tokio::test]
    async fn test_anthropic_messages_accepts_grok_prefix() {
        // Dual-mode: grok: prefix must resolve to translated path, not reject.
        let mut providers = HashMap::new();
        providers.insert("claude".into(), claude_entry());
        providers.insert("grok".into(), grok_entry("http://127.0.0.1:9"));
        let resp = call_anthropic_messages_handler(
            state_with(providers),
            r#"{"model":"grok:grok-4.3","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}"#,
        )
        .await;
        let status = resp.status();
        let body = axum::body::to_bytes(resp.into_body(), 1 << 20)
            .await
            .unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap();
        let msg = v["error"]["message"].as_str().unwrap_or("");
        assert!(
            !msg.contains("only claude models"),
            "grok: prefix must be accepted on dual-mode Anthropic: {msg}"
        );
        assert_ne!(status, StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn test_anthropic_count_tokens_rejects_non_claude() {
        let mut providers = HashMap::new();
        providers.insert("claude".into(), claude_entry());
        providers.insert("grok".into(), grok_entry("http://127.0.0.1:9"));
        let resp = call_anthropic_count_tokens_handler(
            state_with(providers),
            r#"{"model":"grok:grok-4.3","messages":[{"role":"user","content":"hi"}]}"#,
        )
        .await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let body = axum::body::to_bytes(resp.into_body(), 1 << 20)
            .await
            .unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["error"]["type"], "invalid_request_error");
        assert!(
            v["error"]["message"]
                .as_str()
                .unwrap_or("")
                .contains("token counting")
                || v["error"]["message"]
                    .as_str()
                    .unwrap_or("")
                    .contains("not supported"),
            "{}",
            v["error"]["message"]
        );
    }

    #[tokio::test]
    async fn test_anthropic_messages_translated_nonstream_mock_grok() {
        // Hermetic: Anthropic request → Grok mock (custom auth) → Anthropic response.
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "chatcmpl_test",
                "object": "chat.completion",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "pong"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6}
            })))
            .mount(&server)
            .await;

        let mut providers = HashMap::new();
        // grok_entry uses with_custom_auth — no XAI_CREDENTIALS_PATH needed.
        providers.insert("grok".into(), grok_entry(server.uri().as_str()));
        let resp = call_anthropic_messages_handler(
            state_with(providers),
            r#"{"model":"grok:grok-4.3","max_tokens":16,"messages":[{"role":"user","content":"hi"}]}"#,
        )
        .await;

        let status = resp.status();
        let body = axum::body::to_bytes(resp.into_body(), 1 << 20)
            .await
            .unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(status, StatusCode::OK, "translated nonstream: {v}");
        assert_eq!(v["type"], "message");
        assert_eq!(v["role"], "assistant");
        assert_eq!(v["stop_reason"], "end_turn");
        assert_eq!(v["content"][0]["type"], "text");
        assert_eq!(v["content"][0]["text"], "pong");
        assert!(v["stop_sequence"].is_null());
    }

    #[tokio::test]
    async fn test_inference_routes_share_the_32_mb_body_limit() {
        // WHY (issue #57): clients resend the whole history on each turn, so a
        // few screenshots pass axum's 2 MB `Json` default (413 on Chat and
        // Responses) and the old 10 MB Anthropic read. All three routes share
        // one 32 MB limit, and a larger body is still refused.
        use tower::ServiceExt;
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "chatcmpl_test",
                "object": "chat.completion",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "red"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6}
            })))
            .mount(&server)
            .await;
        let post = |path: &'static str, body: String| {
            let app = mk_app_with(
                HashMap::from([("grok".to_string(), grok_entry(&server.uri()))]),
                Arc::new(HashSet::new()),
            );
            async move {
                app.oneshot(
                    Request::builder()
                        .method("POST")
                        .uri(path)
                        .header("content-type", "application/json")
                        .body(Body::from(body))
                        .unwrap(),
                )
                .await
                .expect("router responds")
                .status()
            }
        };
        let data = "A".repeat(11 * 1024 * 1024);
        let url = format!("data:image/png;base64,{data}");
        let bodies = [
            (
                "/v1/chat/completions",
                serde_json::json!({"model": "grok:grok-4.6", "messages": [{"role": "user",
                    "content": [{"type": "image_url", "image_url": {"url": url}}]}]}),
            ),
            (
                "/v1/responses",
                serde_json::json!({"model": "grok:grok-4.6", "input": [{"role": "user",
                    "content": [{"type": "input_image", "image_url": url}]}]}),
            ),
            (
                "/v1/messages",
                serde_json::json!({"model": "grok:grok-4.6", "max_tokens": 16, "messages": [
                    {"role": "user", "content": [{"type": "image", "source":
                        {"type": "base64", "media_type": "image/png", "data": data}}]}]}),
            ),
        ];
        for (path, body) in bodies {
            assert_eq!(post(path, body.to_string()).await, StatusCode::OK, "{path}");
        }

        let too_big = serde_json::json!({"model": "grok:grok-4.6", "messages": [{"role": "user",
            "content": "A".repeat(MAX_REQUEST_BODY_BYTES)}]});
        assert_eq!(
            post("/v1/chat/completions", too_big.to_string()).await,
            StatusCode::PAYLOAD_TOO_LARGE
        );
    }

    #[tokio::test]
    async fn test_anthropic_body_length_limit_is_413_request_too_large() {
        // WHY (issue #61): Anthropic clients expect 413 request_too_large when
        // the body exceeds the limit. Any other read failure stays 400.
        // Expected status and type are the contract, not a second mapper.
        use tower::ServiceExt;

        async fn error_fields(resp: axum::response::Response) -> (StatusCode, String, String) {
            let status = resp.status();
            let bytes = axum::body::to_bytes(resp.into_body(), 1 << 20)
                .await
                .unwrap();
            let value: Value = serde_json::from_slice(&bytes).expect("anthropic error json");
            assert_eq!(value["type"], "error", "{value}");
            let kind = value["error"]["type"].as_str().unwrap_or("").to_string();
            let message = value["error"]["message"].as_str().unwrap_or("").to_string();
            (status, kind, message)
        }

        fn failing_body() -> Body {
            Body::from_stream(futures_util::stream::once(async {
                Err::<axum::body::Bytes, std::io::Error>(std::io::Error::other("read failed"))
            }))
        }

        async fn post_route(path: &'static str, body: Body) -> axum::response::Response {
            let app = mk_app_with(HashMap::new(), Arc::new(HashSet::new()));
            app.oneshot(
                Request::builder()
                    .method("POST")
                    .uri(path)
                    .header("content-type", "application/json")
                    .body(body)
                    .unwrap(),
            )
            .await
            .expect("router responds")
        }

        let limited = axum::body::to_bytes(Body::from("too-big"), 1)
            .await
            .expect_err("body over the to_bytes limit");
        let (status, kind, message) =
            error_fields(anthropic_error_response(anthropic_body_read_error(limited))).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
        assert_eq!(kind, "request_too_large");
        assert!(
            message.contains("failed to read body"),
            "length-limit message: {message}"
        );

        let broken = axum::body::to_bytes(failing_body(), usize::MAX)
            .await
            .expect_err("non-limit body read failure");
        let (status, kind, message) =
            error_fields(anthropic_error_response(anthropic_body_read_error(broken))).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(kind, "invalid_request_error");
        assert!(
            message.contains("failed to read body") && message.contains("read failed"),
            "other read failure: {message}"
        );

        for path in ["/v1/messages", "/v1/messages/count_tokens"] {
            let (status, kind, message) = error_fields(
                post_route(path, Body::from(vec![b'x'; MAX_REQUEST_BODY_BYTES + 1])).await,
            )
            .await;
            assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{path}");
            assert_eq!(kind, "request_too_large", "{path}");
            assert!(
                message.contains("failed to read body"),
                "{path} length-limit message: {message}"
            );

            let (status, kind, message) =
                error_fields(post_route(path, failing_body()).await).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{path}");
            assert_eq!(kind, "invalid_request_error", "{path}");
            assert!(
                message.contains("failed to read body") && message.contains("read failed"),
                "{path} other read failure: {message}"
            );
        }
    }

    #[tokio::test]
    async fn test_anthropic_upstream_413_is_request_too_large() {
        // WHY (issue #71): a client that sees 502 or a plain 400 can resend the
        // same oversized request. The native and translated routes have separate
        // status mappers, so both are driven.
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(413).set_body_string("too large"))
            .mount(&server)
            .await;
        for (provider, entry, model) in [
            (
                "claude",
                claude_custom_entry_with_base(&server.uri()),
                "claude:sonnet",
            ),
            ("grok", grok_entry(&server.uri()), "grok:grok-4.6"),
        ] {
            let resp = call_anthropic_messages_handler(
                state_with(HashMap::from([(provider.to_string(), entry)])),
                &serde_json::json!({
                    "model": model,
                    "max_tokens": 16,
                    "messages": [{"role": "user", "content": "hi"}]
                })
                .to_string(),
            )
            .await;
            let status = resp.status();
            let body = axum::body::to_bytes(resp.into_body(), 1 << 20)
                .await
                .unwrap();
            let v: Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{provider}: {v}");
            assert_eq!(v["error"]["type"], "request_too_large", "{provider}: {v}");
        }
    }

    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn test_anthropic_tool_result_image_reaches_codex() {
        // WHY (issue #57): an Anthropic client sends a screenshot inside
        // tool_result.content. Routed to Codex, it was a 400 before any
        // upstream call. It must now reach the Responses wire as the
        // function_call_output input-part array.
        let _guard = PROVIDER_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let server = MockServer::start().await;
        let _codex_home = TempCodexHome::install_for_mock(&server.uri());
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "model": "gpt-5.5",
                "status": "completed",
                "output": [{"type":"message","content":[{"type":"output_text","text":"red"}]}],
                "usage": {"input_tokens": 2, "output_tokens": 1}
            })))
            .expect(1)
            .mount(&server)
            .await;

        let mut map = HashMap::new();
        map.insert("codex".into(), codex_entry());
        let resp = call_anthropic_messages_handler(
            state_with(map),
            &serde_json::json!({
                "model": "codex:gpt-5.5",
                "max_tokens": 64,
                "tools": [{"name": "screenshot", "input_schema": {"type": "object"}}],
                "messages": [
                    {"role": "user", "content": "What color is the screen?"},
                    {"role": "assistant", "content": [
                        {"type": "tool_use", "id": "toolu_1", "name": "screenshot", "input": {}}
                    ]},
                    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1",
                        "content": [
                            {"type": "text", "text": "Screenshot captured."},
                            {"type": "image", "source": {
                                "type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="
                            }}
                        ]}]}
                ]
            })
            .to_string(),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);

        let requests = server.received_requests().await.unwrap();
        let sent: Value = serde_json::from_slice(&requests[0].body).unwrap();
        let output = sent["input"]
            .as_array()
            .unwrap()
            .iter()
            .find(|item| item["type"] == "function_call_output")
            .expect("tool result must reach Codex");
        assert_eq!(
            output,
            &serde_json::json!({"type": "function_call_output", "call_id": "toolu_1", "output": [
                {"type": "input_text", "text": "Screenshot captured."},
                {"type": "input_image", "image_url": "data:image/png;base64,iVBORw0KGgo="}
            ]})
        );
    }

    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn test_anthropic_messages_nonstream_passthrough_and_prefix_strip() {
        let _guard = PROVIDER_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let _creds = TempClaudeCreds::install("anth-nonstream");

        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(query_param("beta", "true"))
            .and(header(
                "authorization",
                format!("Bearer {}", TempClaudeCreds::dummy_token()).as_str(),
            ))
            .and(body_partial_json(serde_json::json!({
                "model": "claude-sonnet-5-6",
                "stream": false
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "msg_native",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-5-6",
                "content": [{"type":"text","text":"hello"}],
                "stop_reason": "end_turn",
                "stop_sequence": null,
                "usage": {
                    "input_tokens": 11,
                    "output_tokens": 3,
                    "cache_read_input_tokens": 2,
                    "cache_creation_input_tokens": 1
                },
                "future_field": {"kept": true}
            })))
            .expect(1)
            .mount(&server)
            .await;

        let mut providers = HashMap::new();
        providers.insert("claude".into(), claude_entry_with_base(&server.uri()));
        let (state, _stats_guard) = state_with_stats(providers);
        let resp = call_anthropic_messages_handler(
            state.clone(),
            r#"{"model":"claude:sonnet","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}"#,
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        let body = axum::body::to_bytes(resp.into_body(), 1 << 20)
            .await
            .unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["id"], "msg_native");
        assert_eq!(v["future_field"]["kept"], true);
        let snap = state.stats.as_ref().unwrap().snapshot();
        let model = &snap.models["claude:claude-sonnet-5-6"];
        assert_eq!(model.requests, 1);
        assert_eq!(model.input_tokens, 11);
        assert_eq!(model.output_tokens, 3);
        assert_eq!(model.cache_read_input_tokens, 2);
        assert_eq!(model.cache_creation_input_tokens, 1);
    }

    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn test_anthropic_count_tokens_proxies_native_shape() {
        let _guard = PROVIDER_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let _creds = TempClaudeCreds::install("anth-count");

        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages/count_tokens"))
            .and(query_param("beta", "true"))
            .and(header(
                "authorization",
                format!("Bearer {}", TempClaudeCreds::dummy_token()).as_str(),
            ))
            .and(body_partial_json(serde_json::json!({
                "model": "claude-sonnet-5-6",
                "messages": [{"role":"user","content":"hi"}]
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "input_tokens": 7
            })))
            .expect(1)
            .mount(&server)
            .await;

        let mut providers = HashMap::new();
        providers.insert("claude".into(), claude_entry_with_base(&server.uri()));
        let resp = call_anthropic_count_tokens_handler(
            state_with(providers),
            r#"{"model":"sonnet","max_tokens":99,"temperature":0.2,"messages":[{"role":"user","content":"hi"}]}"#,
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        let body = axum::body::to_bytes(resp.into_body(), 1 << 20)
            .await
            .unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["input_tokens"], 7);
    }

    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn test_anthropic_messages_stream_preserves_raw_events() {
        let _guard = PROVIDER_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let _creds = TempClaudeCreds::install("anth-stream");

        let sse_body = concat!(
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_s\",\"model\":\"claude-sonnet-5-6\",\"usage\":{\"input_tokens\":5,\"output_tokens\":0,\"cache_read_input_tokens\":1}}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hi\"}}\n\n",
            "event: message_delta\n",
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":2}}\n\n",
            "event: message_stop\n",
            "data: {\"type\":\"message_stop\"}\n\n",
        );
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(query_param("beta", "true"))
            .and(body_partial_json(serde_json::json!({"stream": true})))
            .respond_with(ResponseTemplate::new(200).set_body_raw(sse_body, "text/event-stream"))
            .expect(1)
            .mount(&server)
            .await;

        let mut providers = HashMap::new();
        providers.insert("claude".into(), claude_entry_with_base(&server.uri()));
        let (state, _stats_guard) = state_with_stats(providers);
        let resp = call_anthropic_messages_handler(
            state.clone(),
            r#"{"model":"sonnet","max_tokens":8,"stream":true,"messages":[{"role":"user","content":"hi"}]}"#,
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        let body = axum::body::to_bytes(resp.into_body(), 1 << 20)
            .await
            .unwrap();
        let text = String::from_utf8(body.to_vec()).unwrap();
        assert!(text.contains("event: message_start"), "{text}");
        assert!(text.contains("event: content_block_delta"), "{text}");
        assert!(text.contains("\"text\":\"hi\""), "{text}");
        assert!(text.contains("event: message_stop"), "{text}");
        assert!(
            !text.contains("[DONE]"),
            "Anthropic SSE must not use OpenAI sentinels: {text}"
        );
        let snap = state.stats.as_ref().unwrap().snapshot();
        let model = &snap.models["claude:claude-sonnet-5-6"];
        assert_eq!(model.requests, 1);
        assert_eq!(model.input_tokens, 5);
        assert_eq!(model.output_tokens, 2);
        assert_eq!(model.cache_read_input_tokens, 1);
    }

    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn test_anthropic_messages_stream_error_does_not_record_success_response() {
        // WHY: the Anthropic passthrough stream is raw SSE, but its stats must
        // still agree with canonical stream stats: an upstream body error is an
        // error only, not also a successful response sample.
        let stats_path = temp_stats_path();
        let _stats_guard = TempStats(stats_path.clone());
        let stats = Arc::new(Stats::open(&stats_path).unwrap());
        stats.record_request("claude:claude-sonnet-4-6", None);
        let upstream = futures_util::stream::iter(vec![Err(ProviderError::upstream("raw boom"))]);
        let resp = anthropic_sse_response(
            Box::pin(upstream),
            Some(stats.clone()),
            None,
            "claude:claude-sonnet-4-6".into(),
            "sess".into(),
            "req".into(),
            None,
            None,
        );
        assert_eq!(resp.status(), StatusCode::OK);
        let body = axum::body::to_bytes(resp.into_body(), 1 << 20)
            .await
            .unwrap();
        let text = String::from_utf8_lossy(&body);
        assert!(text.contains("event: error"), "{text}");

        let snap = stats.snapshot();
        let model = &snap.models["claude:claude-sonnet-4-6"];
        assert_eq!(model.requests, 1);
        assert_eq!(model.input_tokens, 0);
        assert_eq!(model.output_tokens, 0);
        assert_eq!(model.avg_duration_ms, 0.0);
        assert_eq!(snap.errors, 1);
    }

    #[tokio::test]
    async fn test_anthropic_messages_stream_error_frame_does_not_record_success_response() {
        // WHY: Anthropic reports some upstream streaming failures as valid SSE
        // `event: error` frames. Those must still block success stats.
        let stats_path = temp_stats_path();
        let _stats_guard = TempStats(stats_path.clone());
        let stats = Arc::new(Stats::open(&stats_path).unwrap());
        stats.record_request("claude:claude-sonnet-4-6", None);
        let upstream = futures_util::stream::iter(vec![
            Ok(omni_core::NativeAnthropicSseFrame {
                event: "message_start".into(),
                data: serde_json::json!({
                    "type": "message_start",
                    "message": {
                        "id": "msg_s",
                        "model": "claude-sonnet-4-6",
                        "usage": {"input_tokens": 5, "output_tokens": 0}
                    }
                }),
            }),
            Ok(omni_core::NativeAnthropicSseFrame {
                event: "content_block_delta".into(),
                data: serde_json::json!({
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": "partial"}
                }),
            }),
            Ok(omni_core::NativeAnthropicSseFrame {
                event: "message_delta".into(),
                data: serde_json::json!({
                    "type": "message_delta",
                    "delta": {"stop_reason": null},
                    "usage": {"output_tokens": 7}
                }),
            }),
            Ok(omni_core::NativeAnthropicSseFrame {
                event: "error".into(),
                data: serde_json::json!({
                    "type": "error",
                    "error": {"type": "overloaded_error", "message": "try later"}
                }),
            }),
        ]);
        let resp = anthropic_sse_response(
            Box::pin(upstream),
            Some(stats.clone()),
            None,
            "claude:claude-sonnet-4-6".into(),
            "sess".into(),
            "req".into(),
            None,
            None,
        );
        assert_eq!(resp.status(), StatusCode::OK);
        let body = axum::body::to_bytes(resp.into_body(), 1 << 20)
            .await
            .unwrap();
        let text = String::from_utf8_lossy(&body);
        assert!(text.contains("event: error"), "{text}");

        let snap = stats.snapshot();
        let model = &snap.models["claude:claude-sonnet-4-6"];
        assert_eq!(model.requests, 1);
        assert_eq!(model.input_tokens, 0);
        assert_eq!(model.output_tokens, 0);
        assert_eq!(model.avg_duration_ms, 0.0);
        assert_eq!(snap.errors, 1);
        assert_eq!(snap.recent_errors.len(), 1);
        assert!(snap.recent_errors[0].message.contains("try later"));
    }

    #[tokio::test]
    async fn test_anthropic_messages_stream_missing_stop_records_error_not_success_response() {
        // WHY: a raw Anthropic stream that ends before message_stop is
        // truncated. It must not record accumulated tokens as a success.
        let stats_path = temp_stats_path();
        let _stats_guard = TempStats(stats_path.clone());
        let stats = Arc::new(Stats::open(&stats_path).unwrap());
        stats.record_request("claude:claude-sonnet-4-6", None);
        let upstream = futures_util::stream::iter(vec![
            Ok(omni_core::NativeAnthropicSseFrame {
                event: "message_start".into(),
                data: serde_json::json!({
                    "type": "message_start",
                    "message": {
                        "id": "msg_s",
                        "model": "claude-sonnet-4-6",
                        "usage": {"input_tokens": 5, "output_tokens": 0}
                    }
                }),
            }),
            Ok(omni_core::NativeAnthropicSseFrame {
                event: "content_block_delta".into(),
                data: serde_json::json!({
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": "partial"}
                }),
            }),
            Ok(omni_core::NativeAnthropicSseFrame {
                event: "message_delta".into(),
                data: serde_json::json!({
                    "type": "message_delta",
                    "delta": {"stop_reason": null},
                    "usage": {"output_tokens": 7}
                }),
            }),
        ]);
        let resp = anthropic_sse_response(
            Box::pin(upstream),
            Some(stats.clone()),
            None,
            "claude:claude-sonnet-4-6".into(),
            "sess".into(),
            "req".into(),
            None,
            None,
        );
        assert_eq!(resp.status(), StatusCode::OK);
        let body = axum::body::to_bytes(resp.into_body(), 1 << 20)
            .await
            .unwrap();
        let text = String::from_utf8_lossy(&body);
        assert!(text.contains("event: error"), "{text}");
        assert!(text.contains("message_stop"), "{text}");

        let snap = stats.snapshot();
        let model = &snap.models["claude:claude-sonnet-4-6"];
        assert_eq!(model.requests, 1);
        assert_eq!(model.input_tokens, 0);
        assert_eq!(model.output_tokens, 0);
        assert_eq!(model.avg_duration_ms, 0.0);
        assert_eq!(snap.errors, 1);
        assert!(
            snap.recent_errors[0]
                .message
                .contains("before message_stop")
        );
    }

    #[tokio::test]
    async fn test_stats_records_request_response_and_error() {
        // WHY: /stats replaces the provider-specific binary stats endpoints.
        // It must count routed requests, token usage on successful non-stream
        // responses, and errors on failed provider calls.
        #[derive(Debug)]
        struct StaticProvider;
        #[async_trait::async_trait]
        impl LlmProvider for StaticProvider {
            fn id(&self) -> &'static str {
                "static"
            }

            async fn send(
                &self,
                req: omni_core::CanonicalRequest,
            ) -> Result<CanonicalResponse, ProviderError> {
                Ok(CanonicalResponse {
                    model: req.model,
                    content: "ok".into(),
                    tool_calls: vec![],
                    finish_reason: Some("stop".into()),
                    usage: omni_core::CanonicalUsage {
                        input_tokens: 3,
                        output_tokens: 2,
                        cache_read: 1,
                        cache_creation: 0,
                        ..Default::default()
                    },
                    id: None,
                    refusal: None,
                    ..Default::default()
                })
            }
        }

        let mut providers: HashMap<String, ProviderEntry> = HashMap::new();
        providers.insert(
            "grok".into(),
            ProviderEntry {
                provider: Arc::new(StaticProvider),
                anthropic_native: None,
                models: {
                    let (m, _) = grok_models_and_catalog();
                    m
                },
                catalog: {
                    let (_, c) = grok_models_and_catalog();
                    c
                },
                extras_allowed: provider_grok::extras_allowed,
            },
        );
        let (state, _guard) = state_with_stats(providers);
        let req = ChatCompletionRequest {
            model: "grok:grok-4.3".into(),
            messages: vec![ChatMessage {
                role: "user".into(),
                content: Some("hi".into()),
                tool_calls: None,
                tool_call_id: None,
            }],
            stream: false,
            max_tokens: None,
            max_completion_tokens: None,
            temperature: None,
            top_p: None,
            tools: None,
            tool_choice: None,
            extras: serde_json::Value::Null,
        };
        let ok = call_chat_handler(state.clone(), req)
            .await
            .expect("static provider succeeds");
        assert_eq!(ok.status(), StatusCode::OK);

        let bad_req = ChatCompletionRequest {
            model: "claude:sonnet".into(),
            messages: vec![ChatMessage {
                role: "user".into(),
                content: Some("hi".into()),
                tool_calls: None,
                tool_call_id: None,
            }],
            stream: false,
            max_tokens: None,
            max_completion_tokens: None,
            temperature: None,
            top_p: None,
            tools: None,
            tool_choice: None,
            extras: serde_json::Value::Null,
        };
        let err = call_chat_handler(state.clone(), bad_req).await.unwrap_err();
        assert!(matches!(err, AppError::BadRequest(_)));

        let resp = stats_handler(
            State(state),
            Query(StatsQuery {
                format: Some("json".into()),
            }),
        )
        .await
        .into_response();
        let body = axum::body::to_bytes(resp.into_body(), 1 << 20)
            .await
            .unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["total_requests"], 1);
        assert_eq!(v["errors"], 1);
        assert_eq!(v["models"]["grok:grok-4.3"]["requests"], 1);
        assert_eq!(v["models"]["grok:grok-4.3"]["input_tokens"], 3);
        assert_eq!(v["models"]["grok:grok-4.3"]["output_tokens"], 2);
    }

    #[tokio::test]
    async fn test_stats_human_response_sends_browser_refresh_headers() {
        // WHY: human /stats is a browser dashboard. Refresh reloads without JS;
        // Cache-Control: no-store prevents a frozen intermediate cache. JSON
        // must not get Refresh (clients are not browsers watching a page).
        let (state, _guard) = state_with_stats(HashMap::new());

        let human = stats_handler(State(state.clone()), Query(StatsQuery { format: None }))
            .await
            .into_response();
        assert_eq!(human.status(), StatusCode::OK);
        assert_eq!(
            human
                .headers()
                .get(header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok()),
            Some("text/plain; charset=utf-8")
        );
        assert_eq!(
            human
                .headers()
                .get(header::CACHE_CONTROL)
                .and_then(|v| v.to_str().ok()),
            Some("no-store")
        );
        assert_eq!(
            human.headers().get("refresh").and_then(|v| v.to_str().ok()),
            Some("5")
        );

        let json = stats_handler(
            State(state),
            Query(StatsQuery {
                format: Some("json".into()),
            }),
        )
        .await
        .into_response();
        assert!(
            json.headers().get("refresh").is_none(),
            "JSON /stats must not send Refresh"
        );
        assert!(
            json.headers().get(header::CACHE_CONTROL).is_none(),
            "JSON /stats must not send Cache-Control: no-store"
        );
    }

    /// A provider stub that emits a `warn!` from deep inside the request path:
    /// during `send` (non-stream) and mid-stream (after the handler has already
    /// returned the SSE body). The message is a fixed sentinel so the correlation
    /// test can find exactly that line and inspect its span fields.
    #[derive(Debug)]
    struct WarningProvider;
    #[async_trait::async_trait]
    impl LlmProvider for WarningProvider {
        fn id(&self) -> &'static str {
            "warning"
        }

        async fn send(
            &self,
            req: omni_core::CanonicalRequest,
        ) -> Result<CanonicalResponse, ProviderError> {
            warn!("correlation-sentinel-nonstream");
            Ok(CanonicalResponse {
                model: req.model,
                content: "ok".into(),
                tool_calls: vec![],
                finish_reason: Some("stop".into()),
                usage: omni_core::CanonicalUsage::default(),
                id: None,
                refusal: None,
                ..Default::default()
            })
        }

        async fn send_stream(
            &self,
            _req: omni_core::CanonicalRequest,
        ) -> Result<CanonicalStream, ProviderError> {
            Ok(Box::pin(async_stream::stream! {
                // Emitted while wrap_stream_for_stats polls this stream, i.e.
                // after the handler future has returned. Proves the span is
                // carried into the streamed body, not just the handler.
                warn!("correlation-sentinel-stream");
                yield Ok(CanonicalStreamEvent::TextDelta("hi".into()));
                yield Ok(CanonicalStreamEvent::Finish {
                    finish_reason: Some("stop".into()),
                });
            }))
        }
    }

    fn warning_provider_app() -> axum::Router {
        let mut providers: HashMap<String, ProviderEntry> = HashMap::new();
        providers.insert(
            "grok".into(),
            ProviderEntry {
                provider: Arc::new(WarningProvider),
                anthropic_native: None,
                models: {
                    let (m, _) = grok_models_and_catalog();
                    m
                },
                catalog: {
                    let (_, c) = grok_models_and_catalog();
                    c
                },
                extras_allowed: provider_grok::extras_allowed,
            },
        );
        mk_app_with(providers, Arc::new(HashSet::new()))
    }

    fn chat_request_json(stream: bool) -> String {
        serde_json::json!({
            "model": "grok:grok-4.3",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": stream,
        })
        .to_string()
    }

    /// Match the event message, not the test function name (which also contains
    /// the substring `request_complete` under #[traced_test] spans).
    fn is_request_complete_line(line: &str) -> bool {
        line.contains("request_status") && line.contains("request_complete")
            || line.contains(": request_complete ")
            || line.contains(": request_complete{")
            || (line.contains(" INFO ") && line.contains("request_complete model="))
            || (line.contains(" INFO ")
                && line.contains("request_complete")
                && line.contains("finish_reason="))
    }

    fn count_request_complete_lines(lines: &[&str]) -> usize {
        lines.iter().filter(|l| is_request_complete_line(l)).count()
    }

    fn request_complete_lines<'a>(lines: &'a [&str]) -> Vec<&'a str> {
        lines
            .iter()
            .copied()
            .filter(|l| is_request_complete_line(l))
            .collect()
    }

    fn assert_no_some_debug(lines: &[&str]) -> Result<(), String> {
        for line in request_complete_lines(lines) {
            if line.contains("Some(") {
                return Err(format!("Debug Option in complete line: {line}"));
            }
        }
        Ok(())
    }

    #[tokio::test]
    #[traced_test]
    async fn test_request_complete_chat_nonstream_success() {
        // WHY: operators need one info complete line per terminal non-stream
        // success with plain finish_reason and outcome=ok (not Debug Option).
        #[derive(Debug)]
        struct StaticProvider;
        #[async_trait::async_trait]
        impl LlmProvider for StaticProvider {
            fn id(&self) -> &'static str {
                "static"
            }
            async fn send(
                &self,
                req: omni_core::CanonicalRequest,
            ) -> Result<CanonicalResponse, ProviderError> {
                Ok(CanonicalResponse {
                    model: req.model,
                    content: "ok".into(),
                    tool_calls: vec![],
                    finish_reason: Some("stop".into()),
                    usage: omni_core::CanonicalUsage {
                        input_tokens: 3,
                        output_tokens: 5,
                        ..Default::default()
                    },
                    id: None,
                    refusal: None,
                    ..Default::default()
                })
            }
        }
        let mut providers: HashMap<String, ProviderEntry> = HashMap::new();
        providers.insert(
            "grok".into(),
            ProviderEntry {
                provider: Arc::new(StaticProvider),
                anthropic_native: None,
                models: {
                    let (m, _) = grok_models_and_catalog();
                    m
                },
                catalog: {
                    let (_, c) = grok_models_and_catalog();
                    c
                },
                extras_allowed: provider_grok::extras_allowed,
            },
        );
        let (state, _guard) = state_with_stats(providers);
        let req = ChatCompletionRequest {
            model: "grok:grok-4.3".into(),
            messages: vec![ChatMessage {
                role: "user".into(),
                content: Some("hi".into()),
                tool_calls: None,
                tool_call_id: None,
            }],
            stream: false,
            max_tokens: None,
            max_completion_tokens: None,
            temperature: None,
            top_p: None,
            tools: None,
            tool_choice: None,
            extras: serde_json::Value::Null,
        };
        let resp = call_chat_handler(state, req).await.expect("ok");
        assert_eq!(resp.status(), StatusCode::OK);

        logs_assert(|lines: &[&str]| {
            assert_no_some_debug(lines)?;
            let completes = request_complete_lines(lines);
            if completes.len() != 1 {
                return Err(format!(
                    "expected exactly one request_complete, got {}: {completes:?}",
                    completes.len()
                ));
            }
            let line = completes[0];
            if !line.contains("finish_reason=stop") && !line.contains("finish_reason=\"stop\"") {
                return Err(format!("missing plain finish_reason=stop: {line}"));
            }
            if !line.contains("outcome=ok") && !line.contains("outcome=\"ok\"") {
                return Err(format!("missing outcome=ok: {line}"));
            }
            if !line.contains("input_tokens=3") {
                return Err(format!("missing observed input_tokens: {line}"));
            }
            if !line.contains("output_tokens=5") {
                return Err(format!("missing observed output_tokens: {line}"));
            }
            if line.contains("cache_read") || line.contains("cache_creation") {
                return Err(format!(
                    "cache keys must be omitted when presence unknown: {line}"
                ));
            }
            Ok(())
        });
    }

    #[tokio::test]
    #[traced_test]
    async fn test_request_complete_chat_stream_once_after_drain() {
        // WHY: complete must fire once at Finish (not stream open), with plain
        // finish_reason and outcome=ok after the body is drained.
        #[derive(Debug)]
        struct StreamingProvider;
        #[async_trait::async_trait]
        impl LlmProvider for StreamingProvider {
            fn id(&self) -> &'static str {
                "streaming"
            }
            async fn send(
                &self,
                _req: omni_core::CanonicalRequest,
            ) -> Result<CanonicalResponse, ProviderError> {
                unreachable!("stream test uses send_stream")
            }
            async fn send_stream(
                &self,
                _req: omni_core::CanonicalRequest,
            ) -> Result<CanonicalStream, ProviderError> {
                Ok(Box::pin(futures_util::stream::iter(vec![
                    Ok(CanonicalStreamEvent::TextDelta("hi".into())),
                    Ok(CanonicalStreamEvent::Usage(omni_core::CanonicalUsage {
                        input_tokens: 11,
                        output_tokens: 7,
                        ..Default::default()
                    })),
                    Ok(CanonicalStreamEvent::Finish {
                        finish_reason: Some("stop".into()),
                    }),
                ])))
            }
        }
        let mut providers: HashMap<String, ProviderEntry> = HashMap::new();
        providers.insert(
            "grok".into(),
            ProviderEntry {
                provider: Arc::new(StreamingProvider),
                anthropic_native: None,
                models: {
                    let (m, _) = grok_models_and_catalog();
                    m
                },
                catalog: {
                    let (_, c) = grok_models_and_catalog();
                    c
                },
                extras_allowed: provider_grok::extras_allowed,
            },
        );
        let (state, _guard) = state_with_stats(providers);
        let req = ChatCompletionRequest {
            model: "grok:grok-4.3".into(),
            messages: vec![ChatMessage {
                role: "user".into(),
                content: Some("hi".into()),
                tool_calls: None,
                tool_call_id: None,
            }],
            stream: true,
            max_tokens: None,
            max_completion_tokens: None,
            temperature: None,
            top_p: None,
            tools: None,
            tool_choice: None,
            extras: serde_json::Value::Null,
        };
        let resp = call_chat_handler(state, req).await.expect("stream opens");
        // Before drain there must be no complete (stream open is not terminal).
        logs_assert(|lines: &[&str]| {
            if count_request_complete_lines(lines) != 0 {
                return Err("request_complete must not fire on stream open".into());
            }
            Ok(())
        });
        let _ = axum::body::to_bytes(resp.into_body(), 1 << 20)
            .await
            .unwrap();
        logs_assert(|lines: &[&str]| {
            assert_no_some_debug(lines)?;
            let completes = request_complete_lines(lines);
            if completes.len() != 1 {
                return Err(format!(
                    "expected exactly one complete after drain, got {}: {completes:?}",
                    completes.len()
                ));
            }
            let line = completes[0];
            if !line.contains("finish_reason=stop") && !line.contains("finish_reason=\"stop\"") {
                return Err(format!("missing plain finish_reason: {line}"));
            }
            if !line.contains("outcome=ok") && !line.contains("outcome=\"ok\"") {
                return Err(format!("missing outcome=ok: {line}"));
            }
            if !line.contains("input_tokens=11") || !line.contains("output_tokens=7") {
                return Err(format!("missing usage tokens after Usage event: {line}"));
            }
            Ok(())
        });
    }

    #[tokio::test]
    #[traced_test]
    async fn test_request_complete_stream_error_outcome() {
        // WHY: mid-stream Err must emit one complete with outcome=error and
        // finish_reason=none (empty latch after body entry).
        #[derive(Debug)]
        struct FailingStreamProvider;
        #[async_trait::async_trait]
        impl LlmProvider for FailingStreamProvider {
            fn id(&self) -> &'static str {
                "failing-stream"
            }
            async fn send(
                &self,
                _req: omni_core::CanonicalRequest,
            ) -> Result<CanonicalResponse, ProviderError> {
                unreachable!("stream test uses send_stream")
            }
            async fn send_stream(
                &self,
                _req: omni_core::CanonicalRequest,
            ) -> Result<CanonicalStream, ProviderError> {
                Ok(Box::pin(futures_util::stream::iter(vec![
                    Ok(CanonicalStreamEvent::TextDelta("partial".into())),
                    Err(ProviderError::upstream("boom")),
                ])))
            }
        }
        let mut providers: HashMap<String, ProviderEntry> = HashMap::new();
        providers.insert(
            "grok".into(),
            ProviderEntry {
                provider: Arc::new(FailingStreamProvider),
                anthropic_native: None,
                models: {
                    let (m, _) = grok_models_and_catalog();
                    m
                },
                catalog: {
                    let (_, c) = grok_models_and_catalog();
                    c
                },
                extras_allowed: provider_grok::extras_allowed,
            },
        );
        let (state, _guard) = state_with_stats(providers);
        let req = ChatCompletionRequest {
            model: "grok:grok-4.3".into(),
            messages: vec![ChatMessage {
                role: "user".into(),
                content: Some("hi".into()),
                tool_calls: None,
                tool_call_id: None,
            }],
            stream: true,
            max_tokens: None,
            max_completion_tokens: None,
            temperature: None,
            top_p: None,
            tools: None,
            tool_choice: None,
            extras: serde_json::Value::Null,
        };
        let resp = call_chat_handler(state, req).await.expect("stream opens");
        let _ = axum::body::to_bytes(resp.into_body(), 1 << 20)
            .await
            .unwrap();
        logs_assert(|lines: &[&str]| {
            assert_no_some_debug(lines)?;
            let completes = request_complete_lines(lines);
            if completes.len() != 1 {
                return Err(format!(
                    "expected one complete on stream error, got {}: {completes:?}",
                    completes.len()
                ));
            }
            let line = completes[0];
            if !line.contains("outcome=error") && !line.contains("outcome=\"error\"") {
                return Err(format!("missing outcome=error: {line}"));
            }
            if !line.contains("finish_reason=none") && !line.contains("finish_reason=\"none\"") {
                return Err(format!(
                    "expected finish_reason=none on empty latch: {line}"
                ));
            }
            if line.contains("input_tokens") || line.contains("output_tokens") {
                return Err(format!(
                    "token keys must be omitted when usage missing: {line}"
                ));
            }
            Ok(())
        });
    }

    #[tokio::test]
    #[traced_test]
    async fn test_request_complete_stream_incomplete() {
        // WHY: missing Finish is the incomplete control-flow arm; complete must
        // say finish_reason=incomplete + outcome=error, not invent from emptiness.
        #[derive(Debug)]
        struct MissingFinishStreamProvider;
        #[async_trait::async_trait]
        impl LlmProvider for MissingFinishStreamProvider {
            fn id(&self) -> &'static str {
                "missing-finish-stream"
            }
            async fn send(
                &self,
                _req: omni_core::CanonicalRequest,
            ) -> Result<CanonicalResponse, ProviderError> {
                unreachable!("stream test uses send_stream")
            }
            async fn send_stream(
                &self,
                _req: omni_core::CanonicalRequest,
            ) -> Result<CanonicalStream, ProviderError> {
                Ok(Box::pin(futures_util::stream::iter(vec![Ok(
                    CanonicalStreamEvent::TextDelta("partial".into()),
                )])))
            }
        }
        let mut providers: HashMap<String, ProviderEntry> = HashMap::new();
        providers.insert(
            "grok".into(),
            ProviderEntry {
                provider: Arc::new(MissingFinishStreamProvider),
                anthropic_native: None,
                models: {
                    let (m, _) = grok_models_and_catalog();
                    m
                },
                catalog: {
                    let (_, c) = grok_models_and_catalog();
                    c
                },
                extras_allowed: provider_grok::extras_allowed,
            },
        );
        let (state, _guard) = state_with_stats(providers);
        let req = ChatCompletionRequest {
            model: "grok:grok-4.3".into(),
            messages: vec![ChatMessage {
                role: "user".into(),
                content: Some("hi".into()),
                tool_calls: None,
                tool_call_id: None,
            }],
            stream: true,
            max_tokens: None,
            max_completion_tokens: None,
            temperature: None,
            top_p: None,
            tools: None,
            tool_choice: None,
            extras: serde_json::Value::Null,
        };
        let resp = call_chat_handler(state, req).await.expect("stream opens");
        let _ = axum::body::to_bytes(resp.into_body(), 1 << 20)
            .await
            .unwrap();
        logs_assert(|lines: &[&str]| {
            let completes = request_complete_lines(lines);
            if completes.len() != 1 {
                return Err(format!(
                    "expected one incomplete complete, got {}: {completes:?}",
                    completes.len()
                ));
            }
            let line = completes[0];
            if !line.contains("finish_reason=incomplete")
                && !line.contains("finish_reason=\"incomplete\"")
            {
                return Err(format!("expected finish_reason=incomplete: {line}"));
            }
            if !line.contains("outcome=error") && !line.contains("outcome=\"error\"") {
                return Err(format!("missing outcome=error: {line}"));
            }
            Ok(())
        });
    }

    #[tokio::test]
    #[traced_test]
    async fn test_request_complete_success_empty_latch_is_unknown() {
        // WHY: finish-capable success without finish_reason must read unknown,
        // not none (none is for pre-body / transport errors).
        #[derive(Debug)]
        struct NoFinishReasonProvider;
        #[async_trait::async_trait]
        impl LlmProvider for NoFinishReasonProvider {
            fn id(&self) -> &'static str {
                "no-finish"
            }
            async fn send(
                &self,
                req: omni_core::CanonicalRequest,
            ) -> Result<CanonicalResponse, ProviderError> {
                Ok(CanonicalResponse {
                    model: req.model,
                    content: "ok".into(),
                    tool_calls: vec![],
                    finish_reason: None,
                    usage: Default::default(),
                    id: None,
                    refusal: None,
                    ..Default::default()
                })
            }
        }
        let mut providers: HashMap<String, ProviderEntry> = HashMap::new();
        providers.insert(
            "grok".into(),
            ProviderEntry {
                provider: Arc::new(NoFinishReasonProvider),
                anthropic_native: None,
                models: {
                    let (m, _) = grok_models_and_catalog();
                    m
                },
                catalog: {
                    let (_, c) = grok_models_and_catalog();
                    c
                },
                extras_allowed: provider_grok::extras_allowed,
            },
        );
        let (state, _guard) = state_with_stats(providers);
        let req = ChatCompletionRequest {
            model: "grok:grok-4.3".into(),
            messages: vec![ChatMessage {
                role: "user".into(),
                content: Some("hi".into()),
                tool_calls: None,
                tool_call_id: None,
            }],
            stream: false,
            max_tokens: None,
            max_completion_tokens: None,
            temperature: None,
            top_p: None,
            tools: None,
            tool_choice: None,
            extras: serde_json::Value::Null,
        };
        let _ = call_chat_handler(state, req).await.expect("ok");
        logs_assert(|lines: &[&str]| {
            let completes = request_complete_lines(lines);
            let line = completes
                .first()
                .copied()
                .ok_or_else(|| "missing request_complete".to_string())?;
            if !line.contains("finish_reason=unknown")
                && !line.contains("finish_reason=\"unknown\"")
            {
                return Err(format!("expected finish_reason=unknown: {line}"));
            }
            if !line.contains("outcome=ok") && !line.contains("outcome=\"ok\"") {
                return Err(format!("missing outcome=ok: {line}"));
            }
            Ok(())
        });
    }

    #[tokio::test]
    #[traced_test]
    async fn test_request_complete_redacts_secret_shaped_errors() {
        // WHY: optional error= is fail-closed; secret-shaped transport errors
        // must never leak raw credentials into the complete line.
        #[derive(Debug)]
        struct SecretErrorProvider;
        #[async_trait::async_trait]
        impl LlmProvider for SecretErrorProvider {
            fn id(&self) -> &'static str {
                "secret-err"
            }
            async fn send(
                &self,
                _req: omni_core::CanonicalRequest,
            ) -> Result<CanonicalResponse, ProviderError> {
                Err(ProviderError::upstream(
                    "upstream https://api.example.com/v1?api_key=supersecretTOKEN failed",
                ))
            }
        }
        let mut providers: HashMap<String, ProviderEntry> = HashMap::new();
        providers.insert(
            "grok".into(),
            ProviderEntry {
                provider: Arc::new(SecretErrorProvider),
                anthropic_native: None,
                models: {
                    let (m, _) = grok_models_and_catalog();
                    m
                },
                catalog: {
                    let (_, c) = grok_models_and_catalog();
                    c
                },
                extras_allowed: provider_grok::extras_allowed,
            },
        );
        let (state, _guard) = state_with_stats(providers);
        let req = ChatCompletionRequest {
            model: "grok:grok-4.3".into(),
            messages: vec![ChatMessage {
                role: "user".into(),
                content: Some("hi".into()),
                tool_calls: None,
                tool_call_id: None,
            }],
            stream: false,
            max_tokens: None,
            max_completion_tokens: None,
            temperature: None,
            top_p: None,
            tools: None,
            tool_choice: None,
            extras: serde_json::Value::Null,
        };
        let err = call_chat_handler(state, req)
            .await
            .expect_err("provider fails");
        let _ = err;
        logs_assert(|lines: &[&str]| {
            let completes = request_complete_lines(lines);
            for line in &completes {
                if line.contains("supersecretTOKEN") {
                    return Err(format!("secret leaked in complete line: {line}"));
                }
                if !line.contains("outcome=error") && !line.contains("outcome=\"error\"") {
                    return Err(format!("missing outcome=error: {line}"));
                }
                if !line.contains("finish_reason=none") && !line.contains("finish_reason=\"none\"")
                {
                    return Err(format!("pre-body error must be finish_reason=none: {line}"));
                }
            }
            if completes.len() != 1 {
                return Err(format!(
                    "expected exactly one complete on non-stream error, got {}",
                    completes.len()
                ));
            }
            Ok(())
        });
    }

    #[tokio::test]
    #[traced_test]
    async fn test_request_complete_anthropic_stream_success() {
        // WHY: Anthropic SSE success must emit one complete at AS5 with mapped
        // stop_reason (end_turn → stop), not a multi-fire error twin.
        let stats_path = temp_stats_path();
        let _stats_guard = TempStats(stats_path.clone());
        let stats = Arc::new(Stats::open(&stats_path).unwrap());
        stats.record_request("claude:claude-sonnet-4-6", None);
        let upstream = futures_util::stream::iter(vec![
            Ok(omni_core::NativeAnthropicSseFrame {
                event: "message_start".into(),
                data: serde_json::json!({
                    "type": "message_start",
                    "message": {
                        "id": "msg_s",
                        "model": "claude-sonnet-4-6",
                        "usage": {"input_tokens": 5, "output_tokens": 0}
                    }
                }),
            }),
            Ok(omni_core::NativeAnthropicSseFrame {
                event: "content_block_delta".into(),
                data: serde_json::json!({
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": "hi"}
                }),
            }),
            Ok(omni_core::NativeAnthropicSseFrame {
                event: "message_delta".into(),
                data: serde_json::json!({
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn"},
                    "usage": {"output_tokens": 2}
                }),
            }),
            Ok(omni_core::NativeAnthropicSseFrame {
                event: "message_stop".into(),
                data: serde_json::json!({"type": "message_stop"}),
            }),
        ]);
        let resp = anthropic_sse_response(
            Box::pin(upstream),
            Some(stats),
            None,
            "claude:claude-sonnet-4-6".into(),
            "sess".into(),
            "req".into(),
            None,
            None,
        );
        let _ = axum::body::to_bytes(resp.into_body(), 1 << 20)
            .await
            .unwrap();
        logs_assert(|lines: &[&str]| {
            let completes = request_complete_lines(lines);
            if completes.len() != 1 {
                return Err(format!(
                    "expected one Anthropic stream complete, got {}: {completes:?}",
                    completes.len()
                ));
            }
            let line = completes[0];
            if !line.contains("finish_reason=stop") && !line.contains("finish_reason=\"stop\"") {
                return Err(format!("expected mapped stop_reason→stop: {line}"));
            }
            if !line.contains("outcome=ok") && !line.contains("outcome=\"ok\"") {
                return Err(format!("missing outcome=ok: {line}"));
            }
            if !line.contains("input_tokens=5") || !line.contains("output_tokens=2") {
                return Err(format!("missing Anthropic usage tokens: {line}"));
            }
            Ok(())
        });
    }

    #[tokio::test]
    #[traced_test]
    async fn test_correlation_fields_on_nonstream_log_line() {
        // WHY: the regression this fixes is that operational logs emitted deep in
        // the request path (here, inside the provider's `send`) lost the request
        // and session correlation. Driving a real request THROUGH THE ROUTER
        // exercises request_span_layer; a direct handler call would bypass it and
        // prove nothing. x-session-id makes the derived session deterministic.
        use tower::ServiceExt;
        let app = warning_provider_app();
        let resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .header("x-session-id", "sess-nonstream")
                    .body(Body::from(chat_request_json(false)))
                    .unwrap(),
            )
            .await
            .expect("router responds");
        assert_eq!(resp.status(), StatusCode::OK);

        // The sentinel warn! must carry request_id (set at span open) and the
        // session_id recorded late by the handler.
        logs_assert(|lines: &[&str]| {
            let sentinel: Vec<&&str> = lines
                .iter()
                .filter(|l| l.contains("correlation-sentinel-nonstream"))
                .collect();
            if sentinel.is_empty() {
                return Err("sentinel log line was never captured".into());
            }
            for line in &sentinel {
                if !line.contains("request_id=") {
                    return Err(format!("line missing request_id: {line}"));
                }
                if !line.contains("session_id=") {
                    return Err(format!("line missing session_id: {line}"));
                }
            }
            Ok(())
        });
    }

    #[tokio::test]
    #[traced_test]
    async fn test_correlation_fields_on_streamed_log_line() {
        // WHY: SSE streams outlive the handler. Without instrumenting the stream
        // body in wrap_stream_for_stats, a provider warn! emitted mid-stream would
        // lose the correlation fields. This drives a streaming request through the
        // router and consumes the body so the mid-stream warn! actually fires.
        use tower::ServiceExt;
        let app = warning_provider_app();
        let resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .header("x-session-id", "sess-stream")
                    .body(Body::from(chat_request_json(true)))
                    .unwrap(),
            )
            .await
            .expect("router responds");
        assert_eq!(resp.status(), StatusCode::OK);
        // Drain the SSE body: the mid-stream warn! only fires when the stream is
        // polled, which happens as the body is read.
        let _ = axum::body::to_bytes(resp.into_body(), 1 << 20)
            .await
            .unwrap();

        logs_assert(|lines: &[&str]| {
            let sentinel: Vec<&&str> = lines
                .iter()
                .filter(|l| l.contains("correlation-sentinel-stream"))
                .collect();
            if sentinel.is_empty() {
                return Err("streamed sentinel log line was never captured".into());
            }
            for line in &sentinel {
                if !line.contains("request_id=") {
                    return Err(format!("streamed line missing request_id: {line}"));
                }
                if !line.contains("session_id=") {
                    return Err(format!("streamed line missing session_id: {line}"));
                }
            }
            Ok(())
        });
    }

    #[test]
    fn test_streamed_spans_do_not_bleed_across_concurrent_requests() {
        // WHY: the stream wrappers must NOT hold a `Span::enter` guard across an
        // `.await` — doing so leaves the span entered on the worker thread while
        // the task is suspended, so an event from a DIFFERENT concurrent request
        // resuming on that thread would render with THIS request's request_id.
        // That silently corrupts the very correlation this feature adds. This
        // test drives two streams under distinct request spans concurrently and
        // asserts each mid-stream event sees only its own request_id. It fails on
        // a `span.enter()`-across-await wrapper and passes on SpannedStream.
        //
        // Built as a sync test owning a CURRENT-THREAD runtime so the subscriber
        // installed via with_default is the one both streams' events see: on a
        // single thread with join!, when stream A suspends at .await the executor
        // polls stream B on that same thread, which is exactly when a
        // guard-across-await wrapper would bleed A's span into B. (A multi-thread
        // runtime would run the spawned work on threads with no default subscriber
        // set, capturing nothing.) A #[tokio::test] is avoided because block_on
        // inside it would nest runtimes.
        use futures_util::StreamExt as _;
        use tracing_subscriber::layer::SubscriberExt as _;

        let probe = SpanProbeLayer::default();
        let subscriber = tracing_subscriber::registry()
            .with(tracing_subscriber::filter::LevelFilter::TRACE)
            .with(tracing_subscriber::fmt::layer())
            .with(probe.clone());

        // A provider stream that yields between two awaits and emits a
        // `probe`-tagged event in the gap, so the event fires while the stream
        // is mid-flight and subject to interleaving with the other task.
        fn probe_stream(tag: &'static str) -> CanonicalStream {
            Box::pin(async_stream::stream! {
                for _ in 0..8 {
                    tokio::task::yield_now().await;
                    tracing::info!(probe = tag, "mid-stream");
                    tokio::task::yield_now().await;
                    yield Ok(CanonicalStreamEvent::TextDelta("x".into()));
                }
                yield Ok(CanonicalStreamEvent::Finish { finish_reason: Some("stop".into()) });
            })
        }

        async fn drive(tag: &'static str, id: &'static str) {
            let span = tracing::info_span!("request", request_id = %id);
            // Construct the wrapper INSIDE the span so it captures this span,
            // exactly as a handler does before returning the streamed body.
            let mut wrapped = span.in_scope(|| {
                wrap_stream_for_stats(
                    probe_stream(tag),
                    None,
                    "m".into(),
                    None,
                    format!("s-{id}"),
                    id.into(),
                    "L",
                    None,
                    None,
                )
            });
            while wrapped.next().await.is_some() {}
        }

        // Drive both streams CONCURRENTLY on a single-thread runtime via join!,
        // with the subscriber set as the current-thread default. This is the
        // decisive setup: a span guard held across `.await` stays entered while
        // stream A is suspended, so when the executor polls stream B on THIS SAME
        // thread, B's mid-stream event renders under A's request_id. join! on one
        // thread guarantees they interleave on the subscriber's thread; spawning
        // onto other worker threads would run events where no default subscriber
        // is set and capture nothing.
        let seen = probe.seen.clone();
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        tracing::subscriber::with_default(subscriber, || {
            rt.block_on(async {
                tokio::join!(drive("A", "aaaaaaaa"), drive("B", "bbbbbbbb"));
            });
        });

        let events = seen.lock().unwrap();
        assert!(
            !events.is_empty(),
            "probe layer captured no events; test would be vacuous"
        );
        for (probe_tag, scope_ids) in events.iter() {
            // scope_ids is the comma-joined set of request_ids in the event's
            // span scope. Correct behavior => EXACTLY the request's own id; any
            // extra id means another request's span bled onto this thread.
            let expected = match probe_tag.as_str() {
                "A" => "aaaaaaaa",
                "B" => "bbbbbbbb",
                other => panic!("unexpected probe tag {other:?}"),
            };
            assert_eq!(
                scope_ids, expected,
                "event probe={probe_tag} saw span scope ids [{scope_ids}], expected exactly \
                 [{expected}]: a concurrent request's span bled onto this thread"
            );
        }
    }

    // A provider whose stream yields an Err mid-flight, so the SSE serializers in
    // omni-common hit their `canonical stream error mid-flight` warn! path.
    #[derive(Debug)]
    struct ErrMidStreamProvider;
    #[async_trait::async_trait]
    impl LlmProvider for ErrMidStreamProvider {
        fn id(&self) -> &'static str {
            "errmid"
        }
        async fn send(
            &self,
            _req: omni_core::CanonicalRequest,
        ) -> Result<CanonicalResponse, ProviderError> {
            unreachable!("error-stream test uses send_stream")
        }
        async fn send_stream(
            &self,
            _req: omni_core::CanonicalRequest,
        ) -> Result<CanonicalStream, ProviderError> {
            Ok(Box::pin(async_stream::stream! {
                yield Ok(CanonicalStreamEvent::TextDelta("partial".into()));
                yield Err(ProviderError::Other(anyhow::anyhow!("boom")));
            }))
        }
    }

    fn err_mid_stream_app() -> axum::Router {
        let mut providers: HashMap<String, ProviderEntry> = HashMap::new();
        providers.insert(
            "grok".into(),
            ProviderEntry {
                provider: Arc::new(ErrMidStreamProvider),
                anthropic_native: None,
                models: {
                    let (m, _) = grok_models_and_catalog();
                    m
                },
                catalog: {
                    let (_, c) = grok_models_and_catalog();
                    c
                },
                extras_allowed: provider_grok::extras_allowed,
            },
        );
        mk_app_with(providers, Arc::new(HashSet::new()))
    }

    #[tokio::test]
    #[traced_test]
    async fn test_serializer_mid_stream_error_log_is_correlated() {
        // WHY: the SSE serializers (sse_from_canonical_stream /
        // _responses) re-wrap the span-aware canonical stream in their OWN
        // generator, which emits a `canonical stream error mid-flight` warn! after
        // the inner poll returns. Without spanning that outer generator, the warn
        // loses request_id/session_id -- the exact regression this feature fixes.
        // Drive an error stream through BOTH the chat and responses SSE paths and
        // assert the serializer's warn line carries request_id.
        use tower::ServiceExt;

        for (path, body) in [
            ("/v1/chat/completions", chat_request_json(true)),
            (
                "/v1/responses",
                serde_json::json!({
                    "model": "grok:grok-4.3",
                    "input": "hi",
                    "stream": true,
                })
                .to_string(),
            ),
        ] {
            let app = err_mid_stream_app();
            let resp = app
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri(path)
                        .header("content-type", "application/json")
                        .header("x-session-id", "sess-err")
                        .body(Body::from(body))
                        .unwrap(),
                )
                .await
                .expect("router responds");
            assert_eq!(resp.status(), StatusCode::OK);
            // Drain the body so the serializer generator runs to the Err item.
            let _ = axum::body::to_bytes(resp.into_body(), 1 << 20)
                .await
                .unwrap();
        }

        // BOTH serializers must be independently proven correlated. The chat
        // serializer (omni_common::http) logs "canonical stream error mid-flight";
        // the responses serializer logs the same with a "(responses)" suffix. We
        // require a line from EACH, and each must carry the full correlation set
        // (request_id + session_id + provider). Merely "some matching line has the
        // fields" would pass even if one path dropped its warning entirely.
        logs_assert(|lines: &[&str]| {
            let has_all_fields = |l: &str| {
                ["request_id=", "session_id=", "provider="]
                    .iter()
                    .all(|f| l.contains(f))
            };
            let chat_ok = lines.iter().any(|l| {
                l.contains("canonical stream error mid-flight")
                    && !l.contains("(responses)")
                    && has_all_fields(l)
            });
            let responses_ok = lines.iter().any(|l| {
                l.contains("canonical stream error mid-flight (responses)") && has_all_fields(l)
            });
            if !chat_ok {
                return Err("no correlated chat serializer error line".into());
            }
            if !responses_ok {
                return Err("no correlated responses serializer error line".into());
            }
            Ok(())
        });
    }

    #[tokio::test]
    async fn test_conversation_log_records_chat_request_and_response() {
        // WHY: conversation_log and session are shared production modules, not
        // dead scaffolding. When enabled, Omni must log the request and response
        // under a stable session derived from x-session-id.
        #[derive(Debug)]
        struct StaticProvider;
        #[async_trait::async_trait]
        impl LlmProvider for StaticProvider {
            fn id(&self) -> &'static str {
                "static"
            }

            async fn send(
                &self,
                req: omni_core::CanonicalRequest,
            ) -> Result<CanonicalResponse, ProviderError> {
                Ok(CanonicalResponse {
                    model: req.model,
                    content: "logged response".into(),
                    tool_calls: vec![],
                    finish_reason: Some("stop".into()),
                    usage: Default::default(),
                    id: None,
                    refusal: None,
                    ..Default::default()
                })
            }
        }

        let dir = std::env::temp_dir().join(format!("omni-conv-log-TEST-{}", Uuid::new_v4()));
        let mut providers: HashMap<String, ProviderEntry> = HashMap::new();
        providers.insert(
            "grok".into(),
            ProviderEntry {
                provider: Arc::new(StaticProvider),
                anthropic_native: None,
                models: {
                    let (m, _) = grok_models_and_catalog();
                    m
                },
                catalog: {
                    let (_, c) = grok_models_and_catalog();
                    c
                },
                extras_allowed: provider_grok::extras_allowed,
            },
        );
        let state = state_with_conversation_log(providers, &dir);
        let req = ChatCompletionRequest {
            model: "grok:grok-4.3".into(),
            messages: vec![ChatMessage {
                role: "user".into(),
                content: Some("logged request".into()),
                tool_calls: None,
                tool_call_id: None,
            }],
            stream: false,
            max_tokens: None,
            max_completion_tokens: None,
            temperature: None,
            top_p: None,
            tools: None,
            tool_choice: None,
            extras: serde_json::Value::Null,
        };
        let resp = call_chat_handler_with_session(state.clone(), req, "session alpha")
            .await
            .expect("static provider succeeds");
        assert_eq!(resp.status(), StatusCode::OK);
        drop(state);

        let log = std::fs::read_to_string(dir.join("session_alpha.log")).unwrap();
        assert!(log.contains("session=session alpha"));
        assert!(log.contains("Inbound Chat Completions body"));
        assert!(log.contains("logged request"));
        assert!(log.contains("Chat Completions response"));
        assert!(log.contains("logged response"));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn test_stats_records_stream_usage_after_body_consumed() {
        // WHY: stats active_requests must track the streamed body lifetime, not
        // just the handler future, and streamed Usage events must feed /stats.
        #[derive(Debug)]
        struct StreamingProvider;
        #[async_trait::async_trait]
        impl LlmProvider for StreamingProvider {
            fn id(&self) -> &'static str {
                "streaming"
            }

            async fn send(
                &self,
                _req: omni_core::CanonicalRequest,
            ) -> Result<CanonicalResponse, ProviderError> {
                unreachable!("stream test uses send_stream")
            }

            async fn send_stream(
                &self,
                _req: omni_core::CanonicalRequest,
            ) -> Result<CanonicalStream, ProviderError> {
                Ok(Box::pin(futures_util::stream::iter(vec![
                    Ok(CanonicalStreamEvent::TextDelta("hi".into())),
                    Ok(CanonicalStreamEvent::Usage(omni_core::CanonicalUsage {
                        input_tokens: 11,
                        output_tokens: 7,
                        cache_read: 3,
                        cache_creation: 2,
                        ..Default::default()
                    })),
                    Ok(CanonicalStreamEvent::Finish {
                        finish_reason: Some("stop".into()),
                    }),
                ])))
            }
        }

        let mut providers: HashMap<String, ProviderEntry> = HashMap::new();
        providers.insert(
            "grok".into(),
            ProviderEntry {
                provider: Arc::new(StreamingProvider),
                anthropic_native: None,
                models: {
                    let (m, _) = grok_models_and_catalog();
                    m
                },
                catalog: {
                    let (_, c) = grok_models_and_catalog();
                    c
                },
                extras_allowed: provider_grok::extras_allowed,
            },
        );
        let (state, _guard) = state_with_stats(providers);
        let req = ChatCompletionRequest {
            model: "grok:grok-4.3".into(),
            messages: vec![ChatMessage {
                role: "user".into(),
                content: Some("hi".into()),
                tool_calls: None,
                tool_call_id: None,
            }],
            stream: true,
            max_tokens: None,
            max_completion_tokens: None,
            temperature: None,
            top_p: None,
            tools: None,
            tool_choice: None,
            extras: serde_json::Value::Null,
        };
        let resp = call_chat_handler(state.clone(), req)
            .await
            .expect("stream opens");
        assert_eq!(
            state.stats.as_ref().unwrap().snapshot().active_requests,
            0,
            "SSE body has not been polled before into_body"
        );
        let body = axum::body::to_bytes(resp.into_body(), 1 << 20)
            .await
            .unwrap();
        let sse_body = String::from_utf8_lossy(&body);
        assert!(sse_body.contains("[DONE]"));

        let snap = state.stats.as_ref().unwrap().snapshot();
        assert_eq!(snap.active_requests, 0);
        assert_eq!(snap.total_requests, 1);
        assert_eq!(snap.models["grok:grok-4.3"].requests, 1);
        assert_eq!(snap.models["grok:grok-4.3"].input_tokens, 11);
        assert_eq!(snap.models["grok:grok-4.3"].output_tokens, 7);
        assert_eq!(snap.models["grok:grok-4.3"].cache_read_input_tokens, 3);
        assert_eq!(snap.models["grok:grok-4.3"].cache_creation_input_tokens, 2);
    }

    #[tokio::test]
    async fn test_stats_failed_stream_does_not_record_success_response() {
        // WHY: a stream that errors after emitting partial data must count as
        // an error only. Recording both error and response corrupts /stats.
        #[derive(Debug)]
        struct FailingStreamProvider;
        #[async_trait::async_trait]
        impl LlmProvider for FailingStreamProvider {
            fn id(&self) -> &'static str {
                "failing-stream"
            }

            async fn send(
                &self,
                _req: omni_core::CanonicalRequest,
            ) -> Result<CanonicalResponse, ProviderError> {
                unreachable!("stream test uses send_stream")
            }

            async fn send_stream(
                &self,
                _req: omni_core::CanonicalRequest,
            ) -> Result<CanonicalStream, ProviderError> {
                Ok(Box::pin(futures_util::stream::iter(vec![
                    Ok(CanonicalStreamEvent::TextDelta("partial".into())),
                    Err(ProviderError::upstream("boom")),
                ])))
            }
        }

        let mut providers: HashMap<String, ProviderEntry> = HashMap::new();
        providers.insert(
            "grok".into(),
            ProviderEntry {
                provider: Arc::new(FailingStreamProvider),
                anthropic_native: None,
                models: {
                    let (m, _) = grok_models_and_catalog();
                    m
                },
                catalog: {
                    let (_, c) = grok_models_and_catalog();
                    c
                },
                extras_allowed: provider_grok::extras_allowed,
            },
        );
        let (state, _guard) = state_with_stats(providers);
        let req = ChatCompletionRequest {
            model: "grok:grok-4.3".into(),
            messages: vec![ChatMessage {
                role: "user".into(),
                content: Some("hi".into()),
                tool_calls: None,
                tool_call_id: None,
            }],
            stream: true,
            max_tokens: None,
            max_completion_tokens: None,
            temperature: None,
            top_p: None,
            tools: None,
            tool_choice: None,
            extras: serde_json::Value::Null,
        };
        let resp = call_chat_handler(state.clone(), req)
            .await
            .expect("stream opens");
        let body = axum::body::to_bytes(resp.into_body(), 1 << 20)
            .await
            .unwrap();
        let sse_body = String::from_utf8_lossy(&body);
        assert!(sse_body.contains("event: error"), "{sse_body}");
        assert!(sse_body.contains("upstream stream error"), "{sse_body}");
        assert!(sse_body.contains("[DONE]"), "{sse_body}");
        assert!(!sse_body.contains("finish_reason\":\"error"), "{sse_body}");
        assert!(!sse_body.contains("boom"), "{sse_body}");

        let snap = state.stats.as_ref().unwrap().snapshot();
        let model = &snap.models["grok:grok-4.3"];
        assert_eq!(model.requests, 1);
        assert_eq!(model.output_tokens, 0);
        assert_eq!(model.avg_duration_ms, 0.0);
        assert_eq!(snap.total_requests, 1);
        assert_eq!(snap.errors, 1);
        assert_eq!(snap.recent_errors.len(), 1);
        assert!(snap.recent_errors[0].message.contains("boom"));
    }

    #[tokio::test]
    async fn test_stats_error_finish_stream_does_not_record_success_response() {
        // WHY: some provider adapters encode upstream stream errors as a
        // terminal Finish reason instead of an Err item. Stats must classify
        // those the same way clients do.
        #[derive(Debug)]
        struct ErrorFinishStreamProvider;
        #[async_trait::async_trait]
        impl LlmProvider for ErrorFinishStreamProvider {
            fn id(&self) -> &'static str {
                "error-finish-stream"
            }

            async fn send(
                &self,
                _req: omni_core::CanonicalRequest,
            ) -> Result<CanonicalResponse, ProviderError> {
                unreachable!("stream test uses send_stream")
            }

            async fn send_stream(
                &self,
                _req: omni_core::CanonicalRequest,
            ) -> Result<CanonicalStream, ProviderError> {
                Ok(Box::pin(futures_util::stream::iter(vec![
                    Ok(CanonicalStreamEvent::TextDelta("partial".into())),
                    Ok(CanonicalStreamEvent::Usage(omni_core::CanonicalUsage {
                        input_tokens: 11,
                        output_tokens: 7,
                        cache_read: 0,
                        cache_creation: 0,
                        ..Default::default()
                    })),
                    Ok(CanonicalStreamEvent::Finish {
                        finish_reason: Some("error: overloaded".into()),
                    }),
                ])))
            }
        }

        let mut providers: HashMap<String, ProviderEntry> = HashMap::new();
        providers.insert(
            "grok".into(),
            ProviderEntry {
                provider: Arc::new(ErrorFinishStreamProvider),
                anthropic_native: None,
                models: {
                    let (m, _) = grok_models_and_catalog();
                    m
                },
                catalog: {
                    let (_, c) = grok_models_and_catalog();
                    c
                },
                extras_allowed: provider_grok::extras_allowed,
            },
        );
        let (state, _guard) = state_with_stats(providers);
        let req = ChatCompletionRequest {
            model: "grok:grok-4.3".into(),
            messages: vec![ChatMessage {
                role: "user".into(),
                content: Some("hi".into()),
                tool_calls: None,
                tool_call_id: None,
            }],
            stream: true,
            max_tokens: None,
            max_completion_tokens: None,
            temperature: None,
            top_p: None,
            tools: None,
            tool_choice: None,
            extras: serde_json::Value::Null,
        };
        let resp = call_chat_handler(state.clone(), req)
            .await
            .expect("stream opens");
        let body = axum::body::to_bytes(resp.into_body(), 1 << 20)
            .await
            .unwrap();
        let sse_body = String::from_utf8_lossy(&body);
        assert!(sse_body.contains("event: error"), "{sse_body}");
        assert!(sse_body.contains("upstream stream error"), "{sse_body}");
        assert!(
            !sse_body.contains("overloaded"),
            "client event must not copy the finish label: {sse_body}"
        );
        assert!(!sse_body.contains("finish_reason\":\"error"), "{sse_body}");

        let snap = state.stats.as_ref().unwrap().snapshot();
        let model = &snap.models["grok:grok-4.3"];
        assert_eq!(model.requests, 1);
        assert_eq!(model.input_tokens, 0);
        assert_eq!(model.output_tokens, 0);
        assert_eq!(model.avg_duration_ms, 0.0);
        assert_eq!(snap.total_requests, 1);
        assert_eq!(snap.errors, 1);
        assert_eq!(snap.recent_errors.len(), 1);
        assert!(snap.recent_errors[0].message.contains("overloaded"));
    }

    #[tokio::test]
    async fn test_stats_missing_finish_stream_records_error_not_success_response() {
        // WHY: a canonical stream without Finish is malformed. Chat SSE emits
        // event: error, not a synthesized stop, and stats must not record a
        // successful response.
        #[derive(Debug)]
        struct MissingFinishStreamProvider;
        #[async_trait::async_trait]
        impl LlmProvider for MissingFinishStreamProvider {
            fn id(&self) -> &'static str {
                "missing-finish-stream"
            }

            async fn send(
                &self,
                _req: omni_core::CanonicalRequest,
            ) -> Result<CanonicalResponse, ProviderError> {
                unreachable!("stream test uses send_stream")
            }

            async fn send_stream(
                &self,
                _req: omni_core::CanonicalRequest,
            ) -> Result<CanonicalStream, ProviderError> {
                Ok(Box::pin(futures_util::stream::iter(vec![
                    Ok(CanonicalStreamEvent::TextDelta("partial".into())),
                    Ok(CanonicalStreamEvent::Usage(omni_core::CanonicalUsage {
                        input_tokens: 11,
                        output_tokens: 7,
                        cache_read: 0,
                        cache_creation: 0,
                        ..Default::default()
                    })),
                ])))
            }
        }

        let mut providers: HashMap<String, ProviderEntry> = HashMap::new();
        providers.insert(
            "grok".into(),
            ProviderEntry {
                provider: Arc::new(MissingFinishStreamProvider),
                anthropic_native: None,
                models: {
                    let (m, _) = grok_models_and_catalog();
                    m
                },
                catalog: {
                    let (_, c) = grok_models_and_catalog();
                    c
                },
                extras_allowed: provider_grok::extras_allowed,
            },
        );
        let (state, _guard) = state_with_stats(providers);
        let req = ChatCompletionRequest {
            model: "grok:grok-4.3".into(),
            messages: vec![ChatMessage {
                role: "user".into(),
                content: Some("hi".into()),
                tool_calls: None,
                tool_call_id: None,
            }],
            stream: true,
            max_tokens: None,
            max_completion_tokens: None,
            temperature: None,
            top_p: None,
            tools: None,
            tool_choice: None,
            extras: serde_json::Value::Null,
        };
        let resp = call_chat_handler(state.clone(), req)
            .await
            .expect("stream opens");
        let body = axum::body::to_bytes(resp.into_body(), 1 << 20)
            .await
            .unwrap();
        let sse_body = String::from_utf8_lossy(&body);
        assert!(sse_body.contains("event: error"), "{sse_body}");
        assert!(
            !sse_body.contains("\"finish_reason\":\"stop\""),
            "{sse_body}"
        );

        let snap = state.stats.as_ref().unwrap().snapshot();
        let model = &snap.models["grok:grok-4.3"];
        assert_eq!(model.requests, 1);
        assert_eq!(model.input_tokens, 0);
        assert_eq!(model.output_tokens, 0);
        assert_eq!(model.avg_duration_ms, 0.0);
        assert_eq!(snap.total_requests, 1);
        assert_eq!(snap.errors, 1);
        assert_eq!(snap.recent_errors.len(), 1);
        assert!(
            snap.recent_errors[0]
                .message
                .contains("without Finish event")
        );
    }

    #[tokio::test]
    async fn test_http_completions_stream_is_routed_not_rejected() {
        // WHY: streaming is a first-class path, but a dead open is classified
        // JSON, not HTTP 200 SSE. Routing must still reach the provider (not a
        // BadRequest "streaming not supported" rejection).
        let mut map: HashMap<String, ProviderEntry> = HashMap::new();
        map.insert("grok".into(), grok_entry("http://127.0.0.1:1"));
        let state = state_with(map);
        let req = ChatCompletionRequest {
            model: "grok:grok-4.3".into(),
            messages: vec![ChatMessage {
                role: "user".into(),
                content: Some("hi".into()),
                tool_calls: None,
                tool_call_id: None,
            }],
            stream: true,
            max_tokens: None,
            max_completion_tokens: None,
            temperature: None,
            top_p: None,
            tools: None,
            tool_choice: None,
            extras: serde_json::Value::Null,
        };
        let res = call_chat_handler(state, req).await;
        match res {
            Err(AppError::BadRequest(msg)) => {
                panic!("stream must not be rejected as bad request: {msg}")
            }
            Err(err) => {
                assert_classified_json(err, 502).await;
            }
            Ok(resp) => panic!("dead upstream must not be HTTP 200 SSE, got {resp:?}"),
        }
    }

    #[tokio::test]
    async fn test_http_completions_stream_returns_sse_when_backend_reachable() {
        // WHY: pins that a successfully-opened stream is framed as an SSE response
        // (text/event-stream), live-conditional on explicit opt-in + Grok creds.
        // The byte-level [DONE] framing is pinned in omni-common::http.
        if !has_grok_creds() {
            eprintln!("skipping SSE-reachable test: set OMNI_LIVE_TESTS=1 with Grok creds");
            return;
        }
        let mut map: HashMap<String, ProviderEntry> = HashMap::new();
        map.insert("grok".into(), live_grok_entry());
        let state = state_with(map);
        let req = ChatCompletionRequest {
            model: "grok:grok-4.3".into(),
            messages: vec![ChatMessage {
                role: "user".into(),
                content: Some("Reply with the single word PONG".into()),
                tool_calls: None,
                tool_call_id: None,
            }],
            stream: true,
            max_tokens: Some(16),
            max_completion_tokens: None,
            temperature: Some(0.0),
            top_p: None,
            tools: None,
            tool_choice: None,
            extras: serde_json::Value::Null,
        };
        let res = call_chat_handler(state, req).await;
        let resp = res.expect("stream should open with creds").into_response();
        let ct = resp
            .headers()
            .get(axum::http::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        assert!(
            ct.contains("text/event-stream"),
            "live stream must be SSE, got {ct:?}"
        );
    }

    #[tokio::test]
    async fn test_http_completions_unknown_provider_prefix_error() {
        let mut map: HashMap<String, ProviderEntry> = HashMap::new();
        map.insert(
            "claude".into(),
            claude_custom_entry_with_base("http://127.0.0.1:1"),
        );
        let state = state_with(map);
        let req = ChatCompletionRequest {
            model: "codex:bar".into(),
            messages: vec![ChatMessage {
                role: "user".into(),
                content: Some("hi".into()),
                tool_calls: None,
                tool_call_id: None,
            }],
            stream: false,
            max_tokens: None,
            max_completion_tokens: None,
            temperature: None,
            top_p: None,
            tools: None,
            tool_choice: None,
            extras: serde_json::Value::Null,
        };
        let res = call_chat_handler(state, req).await;
        let err = match res {
            Err(e) => e,
            Ok(_) => panic!("expected err for unknown prov"),
        };
        match err {
            AppError::BadRequest(msg) => assert!(msg.contains("not enabled")),
            _ => panic!("expected badrequest for unknown prov"),
        }
    }

    #[tokio::test]
    async fn test_http_completions_disabled_provider_error() {
        // only claude enabled; grok: prefix should 400
        let mut map: HashMap<String, ProviderEntry> = HashMap::new();
        map.insert("claude".into(), claude_entry());
        let state = state_with(map);
        let req = ChatCompletionRequest {
            model: "grok:bar".into(),
            messages: vec![ChatMessage {
                role: "user".into(),
                content: Some("hi".into()),
                tool_calls: None,
                tool_call_id: None,
            }],
            stream: false,
            max_tokens: None,
            max_completion_tokens: None,
            temperature: None,
            top_p: None,
            tools: None,
            tool_choice: None,
            extras: serde_json::Value::Null,
        };
        let res = call_chat_handler(state, req).await;
        let m = match res {
            Err(e) => e,
            Ok(_) => panic!("want badreq"),
        };
        match m {
            AppError::BadRequest(mm) => assert!(mm.contains("not enabled")),
            _ => panic!("want badreq"),
        }
    }

    #[tokio::test]
    async fn test_http_completions_unknown_bare_model_errors_when_multi() {
        let mut map: HashMap<String, ProviderEntry> = HashMap::new();
        map.insert("claude".into(), claude_entry());
        map.insert("grok".into(), grok_entry("http://127.0.0.1:9"));
        let state = state_with(map);
        let req = ChatCompletionRequest {
            model: "bare-model".into(),
            messages: vec![ChatMessage {
                role: "user".into(),
                content: Some("hi".into()),
                tool_calls: None,
                tool_call_id: None,
            }],
            stream: false,
            max_tokens: None,
            max_completion_tokens: None,
            temperature: None,
            top_p: None,
            tools: None,
            tool_choice: None,
            extras: serde_json::Value::Null,
        };
        let res = call_chat_handler(state, req).await;
        let m = match res {
            Err(e) => e,
            Ok(_) => panic!("want prefix error"),
        };
        match m {
            AppError::BadRequest(mm) => assert!(mm.contains("unknown model")),
            _ => panic!("want prefix error"),
        }
    }

    #[tokio::test]
    async fn test_http_completions_bare_alias_routes_when_multi() {
        // WHY: Omni advertises real model ids and documented aliases. A known
        // bare alias must route even when multiple providers are enabled.
        let mut map: HashMap<String, ProviderEntry> = HashMap::new();
        map.insert("claude".into(), claude_entry());
        map.insert("grok".into(), grok_entry("http://127.0.0.1:1"));
        let state = state_with(map);
        let req = ChatCompletionRequest {
            model: "grok".into(),
            messages: vec![ChatMessage {
                role: "user".into(),
                content: Some("ping".into()),
                tool_calls: None,
                tool_call_id: None,
            }],
            stream: false,
            max_tokens: None,
            max_completion_tokens: None,
            temperature: None,
            top_p: None,
            tools: None,
            tool_choice: None,
            extras: serde_json::Value::Null,
        };
        let res = call_chat_handler(state, req).await;
        match res {
            // A dead upstream is a transport error (no HTTP status): #3 maps it
            // to a 502 Bad Gateway, not an omni-internal 500.
            Err(AppError::Http(status, msg)) if status.as_u16() == 502 => {
                assert!(msg.contains("upstream") || msg.contains("network"))
            }
            other => panic!("bare grok alias must route to provider, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn test_http_completions_bare_alias_echoes_canonical_model() {
        // WHY: shorthand aliases are request conveniences. Responses should
        // identify the resolved canonical provider model.
        #[derive(Debug)]
        struct StaticProvider;
        #[async_trait::async_trait]
        impl LlmProvider for StaticProvider {
            fn id(&self) -> &'static str {
                "static"
            }

            async fn send(
                &self,
                req: omni_core::CanonicalRequest,
            ) -> Result<CanonicalResponse, ProviderError> {
                Ok(CanonicalResponse {
                    model: req.model,
                    content: "ok".into(),
                    tool_calls: vec![],
                    finish_reason: Some("stop".into()),
                    usage: Default::default(),
                    id: None,
                    refusal: None,
                    ..Default::default()
                })
            }
        }

        let mut map: HashMap<String, ProviderEntry> = HashMap::new();
        map.insert(
            "grok".into(),
            ProviderEntry {
                provider: Arc::new(StaticProvider),
                anthropic_native: None,
                models: {
                    let (m, _) = grok_models_and_catalog();
                    m
                },
                catalog: {
                    let (_, c) = grok_models_and_catalog();
                    c
                },
                extras_allowed: provider_grok::extras_allowed,
            },
        );
        let state = state_with(map);
        let req = ChatCompletionRequest {
            model: "grok".into(),
            messages: vec![ChatMessage {
                role: "user".into(),
                content: Some("hi".into()),
                tool_calls: None,
                tool_call_id: None,
            }],
            stream: false,
            max_tokens: None,
            max_completion_tokens: None,
            temperature: None,
            top_p: None,
            tools: None,
            tool_choice: None,
            extras: serde_json::Value::Null,
        };
        let resp = call_chat_handler(state, req)
            .await
            .expect("static provider succeeds");
        let body = axum::body::to_bytes(resp.into_body(), 1 << 20)
            .await
            .unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap();
        // Bare alias "grok" resolves to the catalog default (currently grok-4.7).
        assert_eq!(v["model"], "grok-4.7");
    }

    #[tokio::test]
    async fn test_stats_keys_normalize_aliases_and_prefixes_to_canonical() {
        // WHY: aliases are request conveniences. Equivalent traffic must not
        // split metrics across bare alias, canonical id, and `provider:id`.
        #[derive(Debug)]
        struct StaticProvider;
        #[async_trait::async_trait]
        impl LlmProvider for StaticProvider {
            fn id(&self) -> &'static str {
                "static"
            }

            async fn send(
                &self,
                req: omni_core::CanonicalRequest,
            ) -> Result<CanonicalResponse, ProviderError> {
                Ok(CanonicalResponse {
                    model: req.model,
                    content: "ok".into(),
                    tool_calls: vec![],
                    finish_reason: Some("stop".into()),
                    usage: Default::default(),
                    id: None,
                    refusal: None,
                    ..Default::default()
                })
            }
        }

        let mut providers: HashMap<String, ProviderEntry> = HashMap::new();
        providers.insert(
            "grok".into(),
            ProviderEntry {
                provider: Arc::new(StaticProvider),
                anthropic_native: None,
                models: {
                    let (m, _) = grok_models_and_catalog();
                    m
                },
                catalog: {
                    let (_, c) = grok_models_and_catalog();
                    c
                },
                extras_allowed: provider_grok::extras_allowed,
            },
        );
        let (state, _guard) = state_with_stats(providers);
        // Use the current default-model triple (alias → grok-4.7).
        for model in ["grok", "grok-4.7", "grok:grok-4.7"] {
            let req = ChatCompletionRequest {
                model: model.into(),
                messages: vec![ChatMessage {
                    role: "user".into(),
                    content: Some("hi".into()),
                    tool_calls: None,
                    tool_call_id: None,
                }],
                stream: false,
                max_tokens: None,
                max_completion_tokens: None,
                temperature: None,
                top_p: None,
                tools: None,
                tool_choice: None,
                extras: serde_json::Value::Null,
            };
            call_chat_handler(state.clone(), req)
                .await
                .expect("static provider succeeds");
        }

        let snap = state.stats.as_ref().unwrap().snapshot();
        assert_eq!(snap.models["grok:grok-4.7"].requests, 3);
        assert_eq!(snap.models.len(), 1);
    }

    #[tokio::test]
    async fn test_http_completions_routes_via_prefix_to_grok_test_provider() {
        // grok test ctor points to bad port -> upstream err mapped to 5xx server err (delegation exercised)
        let mut map: HashMap<String, ProviderEntry> = HashMap::new();
        map.insert("grok".into(), grok_entry("http://127.0.0.1:1"));
        let state = state_with(map);
        let req = ChatCompletionRequest {
            model: "grok:grok-4.3".into(),
            messages: vec![ChatMessage {
                role: "user".into(),
                content: Some("ping".into()),
                tool_calls: None,
                tool_call_id: None,
            }],
            stream: false,
            max_tokens: None,
            max_completion_tokens: None,
            temperature: None,
            top_p: None,
            tools: None,
            tool_choice: None,
            extras: serde_json::Value::Null,
        };
        let res = call_chat_handler(state, req).await;
        let err = match res {
            Err(e) => e,
            Ok(_) => panic!("expected err from grok test"),
        };
        match &err {
            // Dead upstream -> transport error -> 502 Bad Gateway (#3).
            AppError::Http(status, msg) if status.as_u16() == 502 => {
                assert!(msg.contains("upstream") || msg.contains("network"))
            }
            _ => panic!(
                "expected server/upstream error from grok test dispatch, got {:?}",
                err
            ),
        }
    }

    #[tokio::test]
    async fn test_http_completions_routes_via_prefix_to_claude() {
        // WHY: prefix routing into the Claude provider must delegate with the
        // stripped backend model. A dead test upstream then surfaces as a server
        // error, proving dispatch reached the provider instead of failing routing.
        let mut map: HashMap<String, ProviderEntry> = HashMap::new();
        map.insert(
            "claude".into(),
            claude_custom_entry_with_base("http://127.0.0.1:1"),
        );
        let state = state_with(map);
        let req = ChatCompletionRequest {
            model: "claude:sonnet".into(),
            messages: vec![ChatMessage {
                role: "user".into(),
                content: Some("Reply with the word PONG only.".into()),
                tool_calls: None,
                tool_call_id: None,
            }],
            stream: false,
            max_tokens: Some(16),
            max_completion_tokens: None,
            temperature: Some(0.0),
            top_p: None,
            tools: None,
            tool_choice: None,
            extras: serde_json::Value::Null,
        };
        let res = call_chat_handler(state, req).await;
        match res {
            // Dead upstream -> transport error -> 502 Bad Gateway (#3).
            Err(AppError::Http(status, msg)) if status.as_u16() == 502 => {
                assert!(msg.contains("upstream") || msg.contains("network"))
            }
            other => panic!("expected provider upstream error, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn test_http_completions_unified_oai_response_shape() {
        // Use grok test provider (always errors upstream but proves from_canonical + oai shape on err path? no, err before)
        // Instead construct a direct canonical resp and from_ to pin the surface (unified for both backends)
        let canon = CanonicalResponse {
            model: "grok-4.3".into(),
            content: "hello from backend".into(),
            tool_calls: vec![],
            finish_reason: Some("stop".into()),
            usage: omni_core::CanonicalUsage {
                input_tokens: 5,
                output_tokens: 2,
                cache_read: 0,
                cache_creation: 0,
                ..Default::default()
            },
            id: None,
            refusal: None,
            ..Default::default()
        };
        let oai = from_canonical(canon, "grok:grok-4.3".into(), "chatcmpl-xyz".into(), 123);
        assert_eq!(oai.id, "chatcmpl-xyz");
        assert_eq!(oai.object, "chat.completion");
        assert_eq!(oai.model, "grok:grok-4.3");
        assert_eq!(
            oai.choices[0].message.content.as_deref(),
            Some("hello from backend")
        );
        assert_eq!(oai.usage.prompt_tokens, 5);
        assert_eq!(oai.usage.completion_tokens, 2);
    }

    #[test]
    fn test_replacements_e2e_config_toml_rule_for_prompt() {
        // Config rule in TOML (as would be loaded for real bins); verifies parse + apply (used by both backends inside send)
        let toml = r#"rule = [ { scope = "prompt", search = "foo", replace = "bar" } ]"#;
        let r = omni_common::Replacements::parse(toml).expect("parse config toml");
        assert_eq!(r.count(), 1);
        assert_eq!(r.apply_prompt("foo baz"), "bar baz");
        assert_eq!(r.apply_prompt("no match"), "no match");
    }

    #[test]
    fn test_replacements_e2e_config_toml_rule_for_response_and_both() {
        let toml = r#"
rule = [
  { scope = "response", search = "old", replace = "new" },
  { scope = "both", search = "x", replace = "y" }
]
"#;
        let r = omni_common::Replacements::parse(toml).expect("valid response+both toml config");
        assert_eq!(r.count(), 2);
        assert_eq!(r.apply_response("old x resp"), "new y resp");
        assert_eq!(r.apply_prompt("x in prompt"), "y in prompt"); // both applies to prompt too
    }

    #[tokio::test]
    async fn test_replacements_applied_in_provider_paths_for_both_backends() {
        // WHY: both provider crates must still share the same replacement engine
        // contract even though provider-specific protocol logic is isolated.
        let r = omni_common::Replacements::parse(
            r#"rule = [{scope="both", search="ping", replace="pong"}]"#,
        )
        .unwrap();
        assert_eq!(r.apply_prompt("ping"), "pong");
        assert_eq!(r.apply_response("ping"), "pong");
        // grok path (test ctor, no net)
        let pg = provider_grok::GrokProvider::new_for_test("k", "http://127.0.0.1:9");
        assert_eq!(pg.id(), "grok");
        // claude path
        let pc = provider_claude::ClaudeProvider::new().expect("claude");
        assert_eq!(pc.id(), "claude");
        let canon = omni_core::CanonicalResponse {
            model: "m".into(),
            content: "c".into(),
            tool_calls: vec![],
            finish_reason: None,
            usage: Default::default(),
            id: None,
            refusal: None,
            ..Default::default()
        };
        let oai = from_canonical(canon, "grok:m".into(), "chatcmpl-test".into(), 1);
        assert_eq!(oai.choices[0].message.content.as_deref(), Some("c"));
    }

    #[tokio::test]
    async fn test_multi_backend_enable_both_and_route_each() {
        // Multi backend (enable both, test both in one test)
        let mut map: HashMap<String, ProviderEntry> = HashMap::new();
        map.insert("grok".to_string(), grok_entry("http://127.0.0.1:1"));
        map.insert("claude".to_string(), claude_entry());
        let catalogs = provider_catalogs(&map);
        assert_eq!(catalogs.len(), 2);
        let (kg, mg) = resolve_provider_and_model("grok:x", &catalogs).unwrap();
        assert_eq!(kg, "grok");
        assert_eq!(mg, "x");
        let (kc, mc) = resolve_provider_and_model("claude:y", &catalogs).unwrap();
        assert_eq!(kc, "claude");
        assert_eq!(mc, "y");
        let (kg, mg) = resolve_provider_and_model("grok", &catalogs).unwrap();
        assert_eq!((kg.as_str(), mg.as_str()), ("grok", "grok-4.7"));
        assert!(resolve_provider_and_model("bare", &catalogs).is_err());
    }

    #[tokio::test]
    async fn test_credential_loading_in_omni_delegation_context() {
        // WHY: omni delegation must leave credential loading inside the
        // provider. A dead upstream should therefore surface after the provider's
        // fresh credential-resolution path, not be swallowed by router logic.
        let mut map: HashMap<String, ProviderEntry> = HashMap::new();
        map.insert("grok".into(), grok_entry("http://127.0.0.1:1"));
        let state = state_with(map);
        let req = ChatCompletionRequest {
            model: "grok:grok-4.3".into(),
            messages: vec![ChatMessage {
                role: "user".into(),
                content: Some("c".into()),
                tool_calls: None,
                tool_call_id: None,
            }],
            stream: false,
            max_tokens: None,
            max_completion_tokens: None,
            temperature: None,
            top_p: None,
            tools: None,
            tool_choice: None,
            extras: serde_json::Value::Null,
        };
        let err = call_chat_handler(state, req)
            .await
            .expect_err("dead upstream must fail after provider delegation");
        match err {
            // Dead upstream -> transport error -> 502 Bad Gateway (#3).
            AppError::Http(status, msg) if status.as_u16() == 502 => {
                assert!(msg.contains("upstream") || msg.contains("network"))
            }
            other => panic!("expected provider upstream error, got {other:?}"),
        }
    }

    // --- subprocess binary HTTP tests (full stack, random port, kill, live conditional for real calls) ---

    #[test]
    fn test_subprocess_omni_binary_health_and_root() {
        let port = free_port();
        let homes = TempDetectedProviderHomes::install();
        let _child = spawn_omni_owned(
            &["--no-auth", "--port", &port.to_string()],
            hermetic_provider_env(&homes, "claude", &[]),
        );
        assert!(
            wait_for_200_health(port, subprocess_health_timeout()),
            "omni did not become healthy on {}",
            port
        );
        let resp = get(port, "/");
        assert_eq!(resp.status, 200);
        assert!(resp.body.contains("omni - multi-backend"));
    }

    #[test]
    fn test_subprocess_omni_binary_models() {
        let port = free_port();
        let homes = TempDetectedProviderHomes::install();
        let _child = spawn_omni_owned(
            &["--no-auth", "--port", &port.to_string()],
            hermetic_provider_env(&homes, "claude,grok", &[]),
        );
        assert!(wait_for_200_health(port, subprocess_health_timeout()));
        let resp = get(port, "/v1/models");
        assert_eq!(resp.status, 200);
        let v = omni_common::test_support::parse_json(&resp.body);
        assert_eq!(v["object"], "list");
        let ids = omni_common::test_support::model_ids(&v);
        assert!(
            ids.iter().any(|id| id.starts_with("claude-")),
            "default catalog must include claude models: {ids:?}"
        );
        assert!(
            ids.iter().any(|id| id.starts_with("grok-")),
            "default catalog must include grok models: {ids:?}"
        );
        assert!(
            ids.iter().all(|id| !id.contains(':')),
            "default catalog must expose canonical model ids: {ids:?}"
        );
    }

    #[test]
    fn test_subprocess_default_providers_are_all_detected() {
        // WHY: with no explicit --providers/OMNI_PROVIDERS, Omni should enable
        // every locally detected provider, not a hard-coded subset.
        let homes = TempDetectedProviderHomes::install();
        let port = free_port();
        let _child = spawn_omni_owned(
            &["--no-auth", "--port", &port.to_string()],
            homes.child_env(),
        );
        assert!(wait_for_200_health(port, subprocess_health_timeout()));
        let resp = get(port, "/v1/models");
        assert_eq!(resp.status, 200);
        let v = omni_common::test_support::parse_json(&resp.body);
        let ids = omni_common::test_support::model_ids(&v);
        assert!(ids.iter().any(|id| id.starts_with("claude-")), "{ids:?}");
        assert!(ids.iter().any(|id| id.starts_with("grok-")), "{ids:?}");
        assert!(ids.iter().any(|id| id == "gpt-detected"), "{ids:?}");
    }

    #[test]
    fn test_subprocess_omni_binary_stats_route_exists() {
        // WHY: /stats is the replacement for the removed provider-specific
        // binaries' stats endpoints. Default is human text; JSON via query or
        // /stats/json.
        let port = free_port();
        let stats_path = temp_stats_path();
        let _guard = TempStats(stats_path.clone());
        let homes = TempDetectedProviderHomes::install();
        let _child = spawn_omni_owned(
            &[
                "--no-auth",
                "--port",
                &port.to_string(),
                "--stats-db",
                stats_path.to_str().unwrap(),
            ],
            hermetic_provider_env(&homes, "claude", &[]),
        );
        assert!(wait_for_200_health(port, subprocess_health_timeout()));

        let text = get(port, "/stats");
        assert_eq!(text.status, 200);
        assert!(
            text.body.contains("Omni LLM Provider Stats"),
            "default /stats should be human text: {}",
            text.body
        );
        assert!(
            text.body.contains("Since launch"),
            "human stats should include since-launch window: {}",
            text.body
        );

        let json_q = get(port, "/stats?format=json");
        assert_eq!(json_q.status, 200);
        let v = omni_common::test_support::parse_json(&json_q.body);
        assert!(v["uptime_seconds"].is_u64(), "stats shape missing: {v}");
        assert!(v["models"].is_object(), "stats models missing: {v}");
        assert!(
            v["requests_since_launch"].is_u64(),
            "since-launch missing: {v}"
        );

        let json_path = get(port, "/stats/json");
        assert_eq!(json_path.status, 200);
        let v2 = omni_common::test_support::parse_json(&json_path.body);
        assert_eq!(v2["uptime_seconds"], v["uptime_seconds"]);
    }

    #[test]
    fn test_subprocess_omni_binary_auth_mw_401_vs_200() {
        // Auth mw (with/without keys, 401 vs 200) - full layered router via binary
        let port = free_port();
        let homes = TempDetectedProviderHomes::install();
        // with keys set (no --no-auth): unauthed requests 401, authed 200. Wait must auth.
        let child = spawn_omni_owned(
            &["--port", &port.to_string()],
            hermetic_provider_env(&homes, "claude", &[("OMNI_API_KEYS", "secret123,other")]),
        );
        // wait using proper header (keys case requires it for any surface incl health)
        let start = Instant::now();
        let mut ready = false;
        while start.elapsed() < subprocess_health_timeout() {
            if omni_common::test_support::wait_for_http_body_with_headers(
                format!("http://127.0.0.1:{}/health", port),
                &[("Authorization", "Bearer secret123")],
                "ok",
                Duration::from_millis(250),
            ) {
                ready = true;
                break;
            }
        }
        assert!(ready, "protected server did not become ready");
        // no header -> 401
        let out1 = get(port, "/health");
        assert_eq!(out1.status, 401);
        // with good key -> 200
        let out2 = omni_common::test_support::http_get_with_headers(
            format!("http://127.0.0.1:{}/health", port),
            &[("Authorization", "Bearer secret123")],
        );
        assert_eq!(out2.status, 200);
        // bad key -> 401
        let out3 = omni_common::test_support::http_get_with_headers(
            format!("http://127.0.0.1:{}/health", port),
            &[("Authorization", "Bearer wrong")],
        );
        assert_eq!(out3.status, 401);
        let out_anth = post_json(
            port,
            "/v1/messages",
            r#"{"model":"sonnet","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}"#,
        );
        assert_eq!(out_anth.status, 401);
        let v = omni_common::test_support::parse_json(&out_anth.body);
        assert_eq!(v["type"], "error");
        assert_eq!(v["error"]["type"], "authentication_error");
        // Anthropic's official SDKs authenticate with `x-api-key`, so the gateway
        // key supplied that way MUST pass auth on /v1/messages (else stock
        // Anthropic clients cannot use the proxy). The request then proceeds to
        // the handler; we only assert it is NOT the auth failure above.
        let out_anth_xapikey = omni_common::test_support::http_post_json_with_headers(
            format!("http://127.0.0.1:{}/v1/messages", port),
            &[("x-api-key", "secret123")],
            r#"{"model":"sonnet","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}"#,
        );
        assert_ne!(
            out_anth_xapikey.status, 401,
            "valid x-api-key must not be rejected as unauthorized on /v1/messages"
        );
        let vx = omni_common::test_support::parse_json(&out_anth_xapikey.body);
        assert_ne!(
            vx["error"]["type"], "authentication_error",
            "x-api-key auth must pass the gateway, not surface an authentication_error"
        );
        drop(child);

        // without keys (empty or --no-auth) -> 200 even no header
        let port2 = free_port();
        let _child2 = spawn_omni_owned(
            &["--no-auth", "--port", &port2.to_string()],
            hermetic_provider_env(&homes, "claude", &[]),
        );
        assert!(wait_for_200_health(port2, Duration::from_secs(6)));
        let out4 = get(port2, "/health");
        assert_eq!(out4.status, 200);
    }

    /// Drive `/v1/messages` through the full router (auth + span layers).
    /// Body is intentionally invalid JSON so successful auth never reaches the
    /// provider network path; auth rejections still run before body parse.
    async fn oneshot_messages(app: axum::Router, headers: &[(&str, &str)]) -> (StatusCode, Value) {
        use tower::ServiceExt;
        let mut builder = Request::builder()
            .method("POST")
            .uri("/v1/messages")
            .header("content-type", "application/json");
        for (k, v) in headers {
            builder = builder.header(*k, *v);
        }
        let resp = app
            .oneshot(builder.body(Body::from("not json")).unwrap())
            .await
            .expect("router responds");
        let status = resp.status();
        let bytes = axum::body::to_bytes(resp.into_body(), 1 << 20)
            .await
            .unwrap();
        let body: Value = serde_json::from_slice(&bytes).unwrap_or_else(|_| {
            // Axum rejection bodies may be plain text.
            Value::String(String::from_utf8_lossy(&bytes).into_owned())
        });
        (status, body)
    }

    #[tokio::test]
    async fn test_dual_anthropic_credentials_rejected_open_and_keyed() {
        // WHY: dual non-empty Anthropic gateway credentials are always ambiguous,
        // even with open auth (empty key set) and independent of strict mode.
        let body_msg = "ambiguous";
        for keys in [
            Arc::new(HashSet::new()),
            Arc::new(HashSet::from(["secret123".to_string()])),
        ] {
            let app = mk_app_with(
                HashMap::from([("claude".to_string(), claude_entry())]),
                keys,
            );
            let (status, body) = oneshot_messages(
                app,
                &[
                    ("x-api-key", "secret123"),
                    ("authorization", "Bearer secret123"),
                ],
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "body={body}");
            assert_eq!(body["type"], "error");
            assert_eq!(body["error"]["type"], "invalid_request_error");
            let msg = body["error"]["message"].as_str().unwrap_or("");
            assert!(
                msg.to_lowercase().contains(body_msg),
                "expected dual-cred message, got {msg}"
            );
        }
    }

    fn anthropic_err_message(body: &Value) -> String {
        body["error"]["message"]
            .as_str()
            .or_else(|| body.as_str())
            .unwrap_or("")
            .to_string()
    }

    fn assert_auth_passed(status: StatusCode, body: &Value) {
        assert_ne!(status, StatusCode::UNAUTHORIZED, "body={body}");
        assert_ne!(body["error"]["type"], "authentication_error", "body={body}");
        let msg = anthropic_err_message(body).to_lowercase();
        assert!(
            !msg.contains("ambiguous") && !msg.contains("strict cloud fidelity"),
            "auth success must not look like dual/scheme rejection: {msg}"
        );
    }

    #[tokio::test]
    async fn test_single_anthropic_credential_headers_not_dual_400() {
        // WHY: stock Anthropic SDKs use x-api-key alone; Bearer alone remains valid
        // in default mode. Neither path may look like the dual-credential 400.
        let keys = Arc::new(HashSet::from(["secret123".to_string()]));
        let app_x = mk_app_with(
            HashMap::from([("claude".to_string(), claude_entry())]),
            keys.clone(),
        );
        let (status_x, body_x) = oneshot_messages(app_x, &[("x-api-key", "secret123")]).await;
        assert_auth_passed(status_x, &body_x);

        let app_b = mk_app_with(
            HashMap::from([("claude".to_string(), claude_entry())]),
            keys,
        );
        let (status_b, body_b) =
            oneshot_messages(app_b, &[("authorization", "Bearer secret123")]).await;
        assert_auth_passed(status_b, &body_b);
    }

    #[tokio::test]
    async fn test_strict_anthropic_api_key_scheme() {
        // WHY: strict api-key rejects Bearer-only and accepts x-api-key (with keys).
        let keys = Arc::new(HashSet::from(["secret123".to_string()]));
        let providers = HashMap::from([("claude".to_string(), claude_entry())]);

        let (status_bad, body_bad) = oneshot_messages(
            mk_app_strict(providers.clone(), keys.clone(), AnthropicAuthScheme::ApiKey),
            &[("authorization", "Bearer secret123")],
        )
        .await;
        assert_eq!(status_bad, StatusCode::BAD_REQUEST, "body={body_bad}");
        assert_eq!(body_bad["error"]["type"], "invalid_request_error");
        assert!(
            body_bad["error"]["message"]
                .as_str()
                .unwrap_or("")
                .contains("api-key"),
            "body={body_bad}"
        );

        let (status_ok, body_ok) = oneshot_messages(
            mk_app_strict(providers, keys, AnthropicAuthScheme::ApiKey),
            &[("x-api-key", "secret123")],
        )
        .await;
        assert_auth_passed(status_ok, &body_ok);
    }

    #[tokio::test]
    async fn test_strict_anthropic_oauth_scheme() {
        // WHY: strict oauth rejects x-api-key-only and accepts Bearer (with keys).
        let keys = Arc::new(HashSet::from(["secret123".to_string()]));
        let providers = HashMap::from([("claude".to_string(), claude_entry())]);

        let (status_bad, body_bad) = oneshot_messages(
            mk_app_strict(providers.clone(), keys.clone(), AnthropicAuthScheme::Oauth),
            &[("x-api-key", "secret123")],
        )
        .await;
        assert_eq!(status_bad, StatusCode::BAD_REQUEST, "body={body_bad}");
        assert!(
            body_bad["error"]["message"]
                .as_str()
                .unwrap_or("")
                .contains("oauth"),
            "body={body_bad}"
        );

        let (status_ok, body_ok) = oneshot_messages(
            mk_app_strict(providers, keys, AnthropicAuthScheme::Oauth),
            &[("authorization", "Bearer secret123")],
        )
        .await;
        assert_auth_passed(status_ok, &body_ok);
    }

    #[tokio::test]
    async fn test_strict_anthropic_open_auth_scheme_shape_only() {
        // WHY: with empty keys, missing credentials still pass; wrong scheme
        // header alone is still a 400 under strict mode.
        let empty = Arc::new(HashSet::new());
        let providers = HashMap::from([("claude".to_string(), claude_entry())]);

        let (status_none, body_none) = oneshot_messages(
            mk_app_strict(
                providers.clone(),
                empty.clone(),
                AnthropicAuthScheme::ApiKey,
            ),
            &[],
        )
        .await;
        // Open auth + no headers: auth must allow through (handler may still error later).
        assert_ne!(status_none, StatusCode::UNAUTHORIZED, "body={body_none}");
        if status_none == StatusCode::BAD_REQUEST {
            let msg = body_none["error"]["message"]
                .as_str()
                .unwrap_or("")
                .to_lowercase();
            assert!(
                !msg.contains("ambiguous") && !msg.contains("strict cloud fidelity"),
                "no-header open auth must not be scheme-rejected: {msg}"
            );
        }

        let (status_wrong, body_wrong) = oneshot_messages(
            mk_app_strict(
                providers.clone(),
                empty.clone(),
                AnthropicAuthScheme::ApiKey,
            ),
            &[("authorization", "Bearer anything")],
        )
        .await;
        assert_eq!(status_wrong, StatusCode::BAD_REQUEST, "body={body_wrong}");
        assert!(
            body_wrong["error"]["message"]
                .as_str()
                .unwrap_or("")
                .contains("api-key"),
            "body={body_wrong}"
        );

        // Unsupported Authorization scheme alone (open auth + strict) is still shape-invalid.
        let (status_basic, body_basic) = oneshot_messages(
            mk_app_strict(providers, empty, AnthropicAuthScheme::ApiKey),
            &[("authorization", "Basic dXNlcjpwYXNz")],
        )
        .await;
        assert_eq!(status_basic, StatusCode::BAD_REQUEST, "body={body_basic}");
        let basic_msg = body_basic["error"]["message"]
            .as_str()
            .unwrap_or("")
            .to_lowercase();
        assert!(
            basic_msg.contains("bearer") || basic_msg.contains("strict"),
            "body={body_basic}"
        );
    }

    #[tokio::test]
    async fn test_dual_anthropic_credentials_case_insensitive_bearer_and_multi_value() {
        // WHY: HTTP auth schemes are case-insensitive; HeaderMap::get-only would
        // miss Bearer when a non-Bearer Authorization value appears first.
        let keys = Arc::new(HashSet::from(["secret123".to_string()]));
        let providers = HashMap::from([("claude".to_string(), claude_entry())]);

        let (status_lc, body_lc) = oneshot_messages(
            mk_app_with(providers.clone(), keys.clone()),
            &[
                ("x-api-key", "secret123"),
                ("authorization", "bearer secret123"),
            ],
        )
        .await;
        assert_eq!(status_lc, StatusCode::BAD_REQUEST, "body={body_lc}");
        assert!(
            anthropic_err_message(&body_lc)
                .to_lowercase()
                .contains("ambiguous"),
            "body={body_lc}"
        );

        let (status_multi, body_multi) = oneshot_messages(
            mk_app_with(providers, keys),
            &[
                ("authorization", "Basic abc"),
                ("authorization", "Bearer secret123"),
                ("x-api-key", "secret123"),
            ],
        )
        .await;
        assert_eq!(status_multi, StatusCode::BAD_REQUEST, "body={body_multi}");
        assert!(
            anthropic_err_message(&body_multi)
                .to_lowercase()
                .contains("ambiguous"),
            "body={body_multi}"
        );
    }

    #[tokio::test]
    async fn test_strict_chat_token_cap_body_rules() {
        // WHY: strict mode enforces OpenAI token-cap field shape for known families
        // after model resolve and before to_canonical; unknown families fail open.
        #[derive(Debug)]
        struct StaticProvider;
        #[async_trait::async_trait]
        impl LlmProvider for StaticProvider {
            fn id(&self) -> &'static str {
                "static"
            }
            async fn send(
                &self,
                req: omni_core::CanonicalRequest,
            ) -> Result<CanonicalResponse, ProviderError> {
                Ok(CanonicalResponse {
                    model: req.model,
                    content: "ok".into(),
                    tool_calls: vec![],
                    finish_reason: Some("stop".into()),
                    usage: omni_core::CanonicalUsage::default(),
                    id: None,
                    refusal: None,
                    ..Default::default()
                })
            }
        }

        let mut catalog = ModelCatalog::default();
        catalog.insert("o1-mini", "o1-mini");
        catalog.insert("gpt-4o", "gpt-4o");
        let mut providers: HashMap<String, ProviderEntry> = HashMap::new();
        providers.insert(
            "grok".into(),
            ProviderEntry {
                provider: Arc::new(StaticProvider),
                anthropic_native: None,
                models: vec![
                    serde_json::json!({"id":"o1-mini","owned_by":"grok"}),
                    serde_json::json!({"id":"gpt-4o","owned_by":"grok"}),
                ],
                catalog,
                extras_allowed: provider_grok::extras_allowed,
            },
        );
        let state = state_with_strict(providers, AnthropicAuthScheme::ApiKey);

        // Reasoning + max_tokens only -> 400
        let err = call_chat_handler(
            state.clone(),
            ChatCompletionRequest {
                model: "grok:o1-mini".into(),
                messages: vec![ChatMessage {
                    role: "user".into(),
                    content: Some("hi".into()),
                    tool_calls: None,
                    tool_call_id: None,
                }],
                stream: false,
                max_tokens: Some(16),
                max_completion_tokens: None,
                temperature: None,
                top_p: None,
                tools: None,
                tool_choice: None,
                extras: serde_json::Value::Null,
            },
        )
        .await
        .expect_err("o1-mini + max_tokens must fail strict validation");
        match err {
            AppError::BadRequest(msg) => {
                assert!(
                    msg.contains("max_completion_tokens") || msg.contains("max_tokens"),
                    "{msg}"
                );
            }
            other => panic!("expected BadRequest, got {other:?}"),
        }

        // Reasoning + max_completion_tokens only -> past token-cap validation
        let ok = call_chat_handler(
            state.clone(),
            ChatCompletionRequest {
                model: "grok:o1-mini".into(),
                messages: vec![ChatMessage {
                    role: "user".into(),
                    content: Some("hi".into()),
                    tool_calls: None,
                    tool_call_id: None,
                }],
                stream: false,
                max_tokens: None,
                max_completion_tokens: Some(16),
                temperature: None,
                top_p: None,
                tools: None,
                tool_choice: None,
                extras: serde_json::Value::Null,
            },
        )
        .await
        .expect("o1-mini + max_completion_tokens should pass strict validation");
        assert_eq!(ok.status(), StatusCode::OK);

        // Plain + max_completion_tokens only -> 400
        let err = call_chat_handler(
            state.clone(),
            ChatCompletionRequest {
                model: "grok:gpt-4o".into(),
                messages: vec![ChatMessage {
                    role: "user".into(),
                    content: Some("hi".into()),
                    tool_calls: None,
                    tool_call_id: None,
                }],
                stream: false,
                max_tokens: None,
                max_completion_tokens: Some(16),
                temperature: None,
                top_p: None,
                tools: None,
                tool_choice: None,
                extras: serde_json::Value::Null,
            },
        )
        .await
        .expect_err("gpt-4o + max_completion_tokens must fail strict validation");
        match err {
            AppError::BadRequest(msg) => {
                assert!(
                    msg.contains("max_tokens") || msg.contains("max_completion_tokens"),
                    "{msg}"
                );
            }
            other => panic!("expected BadRequest, got {other:?}"),
        }

        // Plain + max_tokens -> ok past validation
        let ok = call_chat_handler(
            state,
            ChatCompletionRequest {
                model: "grok:gpt-4o".into(),
                messages: vec![ChatMessage {
                    role: "user".into(),
                    content: Some("hi".into()),
                    tool_calls: None,
                    tool_call_id: None,
                }],
                stream: false,
                max_tokens: Some(16),
                max_completion_tokens: None,
                temperature: None,
                top_p: None,
                tools: None,
                tool_choice: None,
                extras: serde_json::Value::Null,
            },
        )
        .await
        .expect("gpt-4o + max_tokens should pass strict validation");
        assert_eq!(ok.status(), StatusCode::OK);
    }

    #[test]
    fn test_subprocess_omni_binary_completions_routing_errors() {
        // errors (unknown provider, disabled, bad model) via full http
        let port = free_port();
        let homes = TempDetectedProviderHomes::install();
        let _child = spawn_omni_owned(
            &["--no-auth", "--port", &port.to_string()],
            hermetic_provider_env(&homes, "claude,grok", &[]),
        );
        assert!(wait_for_200_health(port, subprocess_health_timeout()));
        // unknown prefix
        let out = post_json(
            port,
            "/v1/chat/completions",
            r#"{"model":"nope:xx","messages":[{"role":"user","content":"hi"}]}"#,
        );
        assert_eq!(out.status, 400);
        let v = omni_common::test_support::parse_json(&out.body);
        assert!(
            v["error"]["message"]
                .as_str()
                .unwrap_or("")
                .contains("not enabled")
        );
        // bare in multi
        let out2 = post_json(
            port,
            "/v1/chat/completions",
            r#"{"model":"bare","messages":[{"role":"user","content":"hi"}]}"#,
        );
        assert_eq!(out2.status, 400);
        let v2 = omni_common::test_support::parse_json(&out2.body);
        assert!(
            v2["error"]["message"]
                .as_str()
                .unwrap_or("")
                .contains("unknown model")
        );
    }

    #[test]
    fn test_subprocess_omni_binary_completions_live_conditional_both_backends() {
        // Live opt-in proof for real calls to both backends; unified surfaces.
        if !has_grok_creds() && !has_claude_creds() {
            eprintln!("skipping live completions: set OMNI_LIVE_TESTS=1 with provider creds");
            return;
        }
        let port = free_port();
        let _child = spawn_omni(
            &["--no-auth", "--port", &port.to_string()],
            &[("OMNI_PROVIDERS", "claude,grok")],
        );
        assert!(wait_for_200_health(port, subprocess_health_timeout()));
        if has_grok_creds() {
            let out = post_json(
                port,
                "/v1/chat/completions",
                r#"{"model":"grok:grok-4.7","messages":[{"role":"user","content":"Reply PONG"}]}"#,
            );
            let v = omni_common::test_support::parse_json(&out.body);
            if v.get("choices").is_some() {
                assert!(
                    !v["choices"][0]["message"]["content"]
                        .as_str()
                        .unwrap_or("")
                        .is_empty()
                        || v["choices"][0]["message"].get("tool_calls").is_some()
                );
            } else {
                let err_msg = v["error"]["message"].as_str().unwrap_or("");
                assert!(
                    !err_msg.contains("not enabled") && !err_msg.contains("unknown model"),
                    "routing should have succeeded for grok request: {err_msg}"
                );
            }
        }
        if has_claude_creds() {
            let out = post_json(
                port,
                "/v1/chat/completions",
                r#"{"model":"claude:haiku","messages":[{"role":"user","content":"Reply PONG"}]}"#,
            );
            let v = omni_common::test_support::parse_json(&out.body);
            let err_msg = v["error"]["message"].as_str().unwrap_or("");
            assert!(
                !err_msg.contains("not enabled"),
                "claude route: {}",
                err_msg
            );
            if v.get("choices").is_some() {
                let c = v["choices"][0]["message"]["content"].as_str().unwrap_or("");
                assert!(!c.is_empty());
            }
        }
    }

    #[test]
    fn test_subprocess_omni_binary_multi_provider_config() {
        // enable both via OMNI_PROVIDERS, test routing to each (prefix)
        let port = free_port();
        let homes = TempDetectedProviderHomes::install();
        let _child = spawn_omni_owned(
            &["--no-auth", "--port", &port.to_string()],
            hermetic_provider_env(&homes, "claude,grok", &[]),
        );
        assert!(wait_for_200_health(port, subprocess_health_timeout()));
        // models should list for both
        let out = get(port, "/models");
        assert_eq!(out.status, 200);
        let v = omni_common::test_support::parse_json(&out.body);
        let ids = omni_common::test_support::model_ids(&v);
        assert!(ids.iter().any(|id| id.starts_with("claude-")));
        assert!(ids.iter().any(|id| id.starts_with("grok-")));
        assert!(ids.iter().all(|id| !id.contains(':')));
    }

    #[test]
    fn test_subprocess_omni_binary_streaming_sse_done_terminator() {
        // WHY: full-stack proof that stream:true over real HTTP yields an SSE
        // body terminated by `data: [DONE]` (the OpenAI streaming contract).
        // Live-conditional on explicit opt-in + grok creds; the hermetic framing
        // is already pinned by omni-common::http unit tests.
        if !has_grok_creds() {
            eprintln!("skipping streaming subprocess test: set OMNI_LIVE_TESTS=1 with Grok creds");
            return;
        }
        let port = free_port();
        let _child = spawn_omni(
            &["--no-auth", "--port", &port.to_string()],
            &[("OMNI_PROVIDERS", "grok")],
        );
        assert!(wait_for_200_health(port, subprocess_health_timeout()));
        let out = post_json(
            port,
            "/v1/chat/completions",
            r#"{"model":"grok:grok-4.7","stream":true,"max_tokens":16,"messages":[{"role":"user","content":"Reply PONG"}]}"#,
        );
        assert_eq!(out.status, 200);
        let body = out.body;
        assert!(
            body.contains("chat.completion.chunk"),
            "expected SSE chunks, got: {body}"
        );
        assert!(body.contains("[DONE]"), "stream must terminate with [DONE]");
    }

    // ---- OpenAI Responses protocol (/v1/responses): TDD contract tests ----

    fn responses_req(body: &str) -> omni_common::ResponsesRequest {
        serde_json::from_str(body).expect("responses request json")
    }

    #[tokio::test]
    async fn test_chat_reasoning_effort_not_rejected_as_extra_for_all_providers() {
        // WHY (issue #16): chat top-level reasoning_effort must map to canonical
        // reasoning and never 400 as an unsupported provider extra for Grok,
        // Claude, or Codex. Stubs isolate the edge allowlist path.
        use async_trait::async_trait;
        struct StubOk {
            id: &'static str,
        }
        #[async_trait]
        impl LlmProvider for StubOk {
            fn id(&self) -> &'static str {
                self.id
            }
            async fn send(
                &self,
                req: omni_core::CanonicalRequest,
            ) -> Result<CanonicalResponse, ProviderError> {
                // Prove the edge path delivered first-class reasoning, not an extra.
                assert_eq!(
                    req.reasoning.as_ref().and_then(|r| r.effort.as_deref()),
                    Some("high"),
                    "chat reasoning_effort must reach provider as CanonicalReasoning"
                );
                if let Some(extras) = &req.provider_extras {
                    assert!(
                        extras.get("reasoning_effort").is_none(),
                        "reasoning_effort must not be in provider_extras: {extras}"
                    );
                }
                Ok(CanonicalResponse {
                    model: req.model,
                    content: "ok".into(),
                    tool_calls: vec![],
                    finish_reason: Some("stop".into()),
                    usage: Default::default(),
                    id: None,
                    refusal: None,
                    ..Default::default()
                })
            }
        }

        fn stub_entry(base: ProviderEntry, id: &'static str) -> ProviderEntry {
            ProviderEntry {
                provider: Arc::new(StubOk { id }),
                anthropic_native: None,
                models: base.models,
                catalog: base.catalog,
                extras_allowed: base.extras_allowed,
            }
        }

        let cases: [(&str, ProviderEntry, &str); 3] = [
            (
                "grok",
                stub_entry(grok_entry("http://127.0.0.1:1"), "grok"),
                "grok:grok-4.3",
            ),
            (
                "claude",
                stub_entry(claude_entry(), "claude"),
                "claude:sonnet",
            ),
            ("codex", stub_entry(codex_entry(), "codex"), "codex:gpt-5.5"),
        ];

        for (name, entry, model) in cases {
            let mut map: HashMap<String, ProviderEntry> = HashMap::new();
            map.insert(name.into(), entry);
            let state = state_with(map);
            let req: ChatCompletionRequest = serde_json::from_str(&format!(
                r#"{{"model":"{model}","messages":[{{"role":"user","content":"hi"}}],
                    "reasoning_effort":"high"}}"#
            ))
            .unwrap();
            call_chat_handler(state, req).await.unwrap_or_else(|e| {
                panic!("{name}: reasoning_effort must not 400 as extra: {e:?}")
            });
        }
    }

    #[tokio::test]
    async fn test_chat_prompt_cache_key_not_rejected_as_extra_for_all_providers() {
        // WHY: prompt_cache_key used to land in extras and 400 on every
        // allowlist. It must reach the provider as CanonicalRequest, not extra.
        use async_trait::async_trait;
        struct StubOk {
            id: &'static str,
        }
        #[async_trait]
        impl LlmProvider for StubOk {
            fn id(&self) -> &'static str {
                self.id
            }
            async fn send(
                &self,
                req: omni_core::CanonicalRequest,
            ) -> Result<CanonicalResponse, ProviderError> {
                assert_eq!(
                    req.cache_routing_identity(),
                    Some("sess-1"),
                    "chat prompt_cache_key must reach provider as a canonical field"
                );
                if let Some(extras) = &req.provider_extras {
                    assert!(
                        extras.get("prompt_cache_key").is_none(),
                        "prompt_cache_key must not be in provider_extras: {extras}"
                    );
                }
                Ok(CanonicalResponse {
                    model: req.model,
                    content: "ok".into(),
                    tool_calls: vec![],
                    finish_reason: Some("stop".into()),
                    usage: Default::default(),
                    id: None,
                    refusal: None,
                    ..Default::default()
                })
            }
        }

        fn stub_entry(base: ProviderEntry, id: &'static str) -> ProviderEntry {
            ProviderEntry {
                provider: Arc::new(StubOk { id }),
                anthropic_native: None,
                models: base.models,
                catalog: base.catalog,
                extras_allowed: base.extras_allowed,
            }
        }

        let cases: [(&str, ProviderEntry, &str); 3] = [
            (
                "grok",
                stub_entry(grok_entry("http://127.0.0.1:1"), "grok"),
                "grok:grok-4.3",
            ),
            (
                "claude",
                stub_entry(claude_entry(), "claude"),
                "claude:sonnet",
            ),
            ("codex", stub_entry(codex_entry(), "codex"), "codex:gpt-5.5"),
        ];

        for (name, entry, model) in cases {
            let mut map: HashMap<String, ProviderEntry> = HashMap::new();
            map.insert(name.into(), entry);
            let state = state_with(map);
            let req: ChatCompletionRequest = serde_json::from_str(&format!(
                r#"{{"model":"{model}","messages":[{{"role":"user","content":"hi"}}],
                    "prompt_cache_key":"sess-1"}}"#
            ))
            .unwrap();
            call_chat_handler(state, req).await.unwrap_or_else(|e| {
                panic!("{name}: prompt_cache_key must not 400 as extra: {e:?}")
            });
        }
    }

    #[tokio::test]
    async fn test_chat_codex_accepts_response_format_extra() {
        // WHY (issue #32): chat response_format must pass the Codex extras
        // allowlist so the adapter can translate it. A gateway 400 here would
        // block mapping in codex_responses_body.
        use async_trait::async_trait;
        struct StubOk;
        #[async_trait]
        impl LlmProvider for StubOk {
            fn id(&self) -> &'static str {
                "codex"
            }
            async fn send(
                &self,
                req: omni_core::CanonicalRequest,
            ) -> Result<CanonicalResponse, ProviderError> {
                assert_eq!(
                    req.provider_extras
                        .as_ref()
                        .and_then(|extras| extras.get("response_format"))
                        .and_then(|value| value.get("type"))
                        .and_then(|value| value.as_str()),
                    Some("json_object"),
                    "edge must deliver response_format to the Codex adapter"
                );
                Ok(CanonicalResponse {
                    model: req.model,
                    content: "ok".into(),
                    tool_calls: vec![],
                    finish_reason: Some("stop".into()),
                    usage: Default::default(),
                    id: None,
                    refusal: None,
                    ..Default::default()
                })
            }
        }

        let mut entry = codex_entry();
        entry.provider = Arc::new(StubOk);
        let mut map: HashMap<String, ProviderEntry> = HashMap::new();
        map.insert("codex".into(), entry);
        let req: ChatCompletionRequest = serde_json::from_str(
            r#"{"model":"codex:gpt-5.5","messages":[{"role":"user","content":"hi"}],
                "response_format":{"type":"json_object"}}"#,
        )
        .unwrap();
        call_chat_handler(state_with(map), req)
            .await
            .unwrap_or_else(|e| {
                panic!("Codex must accept chat response_format at the edge: {e:?}")
            });
    }

    #[tokio::test]
    async fn test_chat_provider_extras_reject_for_unsupported_provider() {
        // WHY: OpenAI-compatible top-level provider extras must not disappear
        // when the selected provider cannot forward them. The handler should
        // reject before dispatch and name the unsupported field.
        let mut map: HashMap<String, ProviderEntry> = HashMap::new();
        map.insert("claude".into(), claude_entry());
        let state = state_with(map);
        let req: ChatCompletionRequest = serde_json::from_str(
            r#"{"model":"claude:sonnet","messages":[{"role":"user","content":"hi"}],
                "response_format":{"type":"json_object"}}"#,
        )
        .unwrap();
        let res = call_chat_handler(state, req).await;
        match res {
            Err(AppError::BadRequest(msg)) => assert!(
                msg.contains("response_format") && msg.contains("claude"),
                "400 must name provider and unsupported extra: {msg}"
            ),
            other => panic!("expected provider-extra BadRequest, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn test_chat_reasoning_effort_still_rejects_unrelated_unsupported_extras() {
        // WHY: lifting reasoning_effort must not weaken extras policy. Real
        // unsupported extras (e.g. response_format on Claude) still fail loud.
        let mut map: HashMap<String, ProviderEntry> = HashMap::new();
        map.insert("claude".into(), claude_entry());
        let state = state_with(map);
        let req: ChatCompletionRequest = serde_json::from_str(
            r#"{"model":"claude:sonnet","messages":[{"role":"user","content":"hi"}],
                "reasoning_effort":"high","response_format":{"type":"json_object"}}"#,
        )
        .unwrap();
        let res = call_chat_handler(state, req).await;
        match res {
            Err(AppError::BadRequest(msg)) => assert!(
                msg.contains("response_format") && msg.contains("claude"),
                "unrelated unsupported extras must still 400: {msg}"
            ),
            other => panic!("expected response_format BadRequest, got {other:?}"),
        }
    }

    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn test_chat_reasoning_effort_reaches_grok_upstream_body() {
        // WHY: the edge stub proves allowlist acceptance; this hermetic mock
        // proves the real Grok adapter emits chat reasoning_effort from the
        // lifted canonical field (not as a passthrough extra).
        let _guard = PROVIDER_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(body_partial_json(serde_json::json!({
                "reasoning_effort": "high"
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "model": "grok-4.3",
                "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1}
            })))
            .expect(1)
            .mount(&server)
            .await;

        let mut map: HashMap<String, ProviderEntry> = HashMap::new();
        map.insert("grok".into(), grok_entry(&server.uri()));
        let req: ChatCompletionRequest = serde_json::from_str(
            r#"{"model":"grok:grok-4.3","messages":[{"role":"user","content":"hi"}],
                "reasoning_effort":"high"}"#,
        )
        .unwrap();
        call_chat_handler(state_with(map), req)
            .await
            .expect("lifted reasoning_effort must reach Grok body");
    }

    #[tokio::test]
    async fn test_chat_extras_policy_follows_entry_not_provider_id() {
        // WHY: extras allowlist must live on the entry (provider-owned bootstrap
        // policy). If the binary re-hardcoded match arms by provider name, a
        // synthetic entry whose policy contradicts its id would still pass or
        // fail for the wrong reason. This would fail if policy lived only in
        // binary name-matching.
        //
        // Use a stub LlmProvider so the test isolates edge policy (Claude's own
        // wire layer rejects all extras after edge allow).
        use async_trait::async_trait;
        struct StubOk;
        #[async_trait]
        impl LlmProvider for StubOk {
            fn id(&self) -> &'static str {
                "claude"
            }
            async fn send(
                &self,
                req: omni_core::CanonicalRequest,
            ) -> Result<CanonicalResponse, ProviderError> {
                Ok(CanonicalResponse {
                    model: req.model,
                    content: "ok".into(),
                    tool_calls: vec![],
                    finish_reason: Some("stop".into()),
                    usage: Default::default(),
                    id: None,
                    refusal: None,
                    ..Default::default()
                })
            }
        }
        fn allow_only_seed(key: &str) -> bool {
            key == "seed"
        }
        let mut entry = claude_entry();
        // Keep Claude catalog/aliases for routing; replace provider + policy.
        entry.provider = Arc::new(StubOk);
        entry.anthropic_native = None;
        entry.extras_allowed = allow_only_seed;
        let mut map: HashMap<String, ProviderEntry> = HashMap::new();
        map.insert("claude".into(), entry);
        let state = state_with(map);

        // seed is not on Claude's real allowlist (Claude allows nothing), but
        // our injected policy permits it — must succeed.
        let ok_req: ChatCompletionRequest = serde_json::from_str(
            r#"{"model":"claude:sonnet","messages":[{"role":"user","content":"hi"}],
                "seed":7}"#,
        )
        .unwrap();
        call_chat_handler(state.clone(), ok_req)
            .await
            .expect("injected entry policy must allow seed through the edge");

        // response_format is not in allow_only_seed — must 400 from entry policy.
        let bad_req: ChatCompletionRequest = serde_json::from_str(
            r#"{"model":"claude:sonnet","messages":[{"role":"user","content":"hi"}],
                "response_format":{"type":"json_object"}}"#,
        )
        .unwrap();
        match call_chat_handler(state, bad_req).await {
            Err(AppError::BadRequest(msg)) => assert!(
                msg.contains("response_format"),
                "entry policy must reject response_format: {msg}"
            ),
            other => panic!("expected BadRequest from entry extras policy, got {other:?}"),
        }
    }

    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn test_anthropic_messages_dispatches_via_native_capability_not_provider_id() {
        // WHY: /v1/messages must choose native vs translated from the entry's
        // anthropic_native capability. A native-only field (`top_k`) must reach
        // upstream prepare/send without anthropic_to_canonical (which drops it).
        // Would fail if Claude were forced through the lossy canonical door.
        let _guard = PROVIDER_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(query_param("beta", "true"))
            .and(body_partial_json(serde_json::json!({ "top_k": 7 })))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "msg_native_cap",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-6",
                "content": [{"type":"text","text":"native top_k ok"}],
                "stop_reason": "end_turn",
                "stop_sequence": null,
                "usage": {"input_tokens": 1, "output_tokens": 1}
            })))
            .expect(1)
            .mount(&server)
            .await;

        let mut map: HashMap<String, ProviderEntry> = HashMap::new();
        map.insert(
            "claude".into(),
            claude_custom_entry_with_base(&server.uri()),
        );
        let resp = call_anthropic_messages_handler(
            state_with(map),
            r#"{"model":"sonnet","max_tokens":8,"top_k":7,"messages":[{"role":"user","content":"hi"}]}"#,
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        let body = axum::body::to_bytes(resp.into_body(), 1 << 20)
            .await
            .unwrap();
        let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["content"][0]["text"], "native top_k ok");
        let requests = server.received_requests().await.unwrap();
        assert_eq!(
            requests.len(),
            1,
            "native path must hit Anthropic upstream once"
        );
        let sent: serde_json::Value = serde_json::from_slice(&requests[0].body).unwrap();
        assert_eq!(
            sent.get("top_k").and_then(|t| t.as_u64()),
            Some(7),
            "top_k must survive native prepare (not lost via anthropic_to_canonical)"
        );
    }

    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn test_chat_provider_extras_forward_for_supported_provider() {
        // WHY: supported provider extras should reach the selected provider, so
        // clients can use provider-native request fields without a silent drop.
        let _guard = PROVIDER_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(body_partial_json(serde_json::json!({
                "response_format": {"type": "json_object"}
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "model": "grok-4.3",
                "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1}
            })))
            .expect(1)
            .mount(&server)
            .await;

        let mut map: HashMap<String, ProviderEntry> = HashMap::new();
        map.insert("grok".into(), grok_entry(&server.uri()));
        let state = state_with(map);
        let req: ChatCompletionRequest = serde_json::from_str(
            r#"{"model":"grok:grok-4.3","messages":[{"role":"user","content":"json"}],
                "response_format":{"type":"json_object"}}"#,
        )
        .unwrap();
        call_chat_handler(state, req)
            .await
            .expect("supported Grok extra should forward");
    }

    #[tokio::test]
    async fn test_chat_user_extra_remains_gateway_metadata() {
        // WHY: `user` feeds Omni session derivation. It must not start failing
        // as an unsupported provider extra for providers that do not forward it.
        let mut map: HashMap<String, ProviderEntry> = HashMap::new();
        map.insert(
            "claude".into(),
            claude_custom_entry_with_base("http://127.0.0.1:1"),
        );
        let state = state_with(map);
        let req: ChatCompletionRequest = serde_json::from_str(
            r#"{"model":"claude:sonnet","messages":[{"role":"user","content":"hi"}],
                "user":"session-user"}"#,
        )
        .unwrap();
        let res = call_chat_handler(state, req).await;
        match res {
            // Reaching the (dead) upstream proves `user` was accepted as gateway
            // metadata and dispatched; the transport failure maps to 502 (#3).
            Err(AppError::Http(status, _)) if status.as_u16() == 502 => {}
            Err(AppError::BadRequest(msg)) => {
                panic!("user must not be rejected as an extra: {msg}")
            }
            other => {
                panic!("expected provider dispatch after gateway user filtering, got {other:?}")
            }
        }
    }

    #[tokio::test]
    async fn test_responses_provider_extras_reject_for_grok() {
        // WHY: Responses-native fields that Grok chat completions cannot
        // forward must fail loudly instead of being silently filtered.
        let mut map: HashMap<String, ProviderEntry> = HashMap::new();
        map.insert("grok".into(), grok_entry("http://127.0.0.1:1"));
        let state = state_with(map);
        let req = responses_req(
            r#"{"model":"grok:grok-4.3","input":"hi",
                "previous_response_id":"resp_prev","service_tier":"priority"}"#,
        );
        let res = call_responses_handler(state, req).await;
        match res {
            Err(AppError::BadRequest(msg)) => assert!(
                msg.contains("previous_response_id") && msg.contains("grok"),
                "400 must name provider and unsupported extra: {msg}"
            ),
            other => panic!("expected provider-extra BadRequest, got {other:?}"),
        }
    }

    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn test_responses_provider_extras_forward_for_codex() {
        // WHY: Codex owns Responses-wire continuation fields. When supported,
        // they must be forwarded to upstream rather than rejected or dropped.
        let _guard = PROVIDER_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let server = MockServer::start().await;
        let _codex_home = TempCodexHome::install_for_mock(&server.uri());
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .and(body_partial_json(serde_json::json!({
                "previous_response_id": "resp_prev",
                "store": false
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "model": "gpt-5.5",
                "status": "completed",
                "output": [{"type":"message","content":[{"type":"output_text","text":"ok"}]}],
                "usage": {"input_tokens": 1, "output_tokens": 1}
            })))
            .expect(1)
            .mount(&server)
            .await;

        let mut map = HashMap::new();
        map.insert("codex".into(), codex_entry());
        let req = responses_req(
            r#"{"model":"codex:gpt-5.5","input":"hi",
                "previous_response_id":"resp_prev","store":false}"#,
        );
        call_responses_handler(state_with(map), req)
            .await
            .expect("supported Codex extras should forward");
    }

    #[tokio::test]
    async fn test_responses_unsupported_input_is_bad_request() {
        // WHY: input shapes the canonical layer still cannot represent (an
        // `input_audio` content part) are rejected LOUDLY as an OAI-shaped 400
        // naming the offender, BEFORE any provider call; a 500 or silent
        // mangling would corrupt the request. (Tool-conversation items like
        // function_call / function_call_output ARE now supported and round-trip
        // through canonical blocks, so they are no longer the rejection case.)
        let mut map: HashMap<String, ProviderEntry> = HashMap::new();
        map.insert("claude".into(), claude_entry());
        let state = state_with(map);
        let req = responses_req(
            r#"{"model":"claude:sonnet","input":[{"type":"message","role":"user","content":[{"type":"input_audio","input_audio":{"data":"x"}}]}]}"#,
        );
        let res = call_responses_handler(state, req).await;
        match res {
            Err(AppError::BadRequest(msg)) => assert!(
                msg.contains("input_audio"),
                "400 must name the unsupported content part type: {msg}"
            ),
            other => panic!("expected BadRequest for unsupported input, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn test_responses_unknown_bare_model_multi_errors() {
        // WHY: the aggregator's routing contract applies to EVERY inbound
        // protocol; unknown bare model ids must fail before provider dispatch.
        let mut map: HashMap<String, ProviderEntry> = HashMap::new();
        map.insert("claude".into(), claude_entry());
        map.insert("grok".into(), grok_entry("http://127.0.0.1:9"));
        let state = state_with(map);
        let req = responses_req(r#"{"model":"bare-model","input":"hi"}"#);
        let res = call_responses_handler(state, req).await;
        match res {
            Err(AppError::BadRequest(msg)) => assert!(msg.contains("unknown model")),
            other => panic!("expected unknown-model BadRequest, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn test_responses_nonstream_routes_via_prefix_to_grok() {
        // WHY: proves the Responses handler delegates through the same provider
        // map: a dead grok upstream surfaces as ServerError (delegation reached
        // the provider), never as a routing-level BadRequest.
        let mut map: HashMap<String, ProviderEntry> = HashMap::new();
        map.insert("grok".into(), grok_entry("http://127.0.0.1:1"));
        let state = state_with(map);
        let req = responses_req(r#"{"model":"grok:grok-4.3","input":"ping"}"#);
        let res = call_responses_handler(state, req).await;
        match res {
            // Dead upstream -> transport error -> 502 Bad Gateway (#3).
            Err(AppError::Http(status, msg)) if status.as_u16() == 502 => {
                assert!(msg.contains("upstream") || msg.contains("network"))
            }
            other => panic!("expected upstream 502 via grok route, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn test_responses_stream_is_routed_to_sse_with_failed_event_on_dead_upstream() {
        // WHY: a dead upstream is a pre-body failure. stream:true is still
        // routed to the provider, and the client gets classified JSON, not
        // HTTP 200 SSE with response.failed.
        let mut map: HashMap<String, ProviderEntry> = HashMap::new();
        map.insert("grok".into(), grok_entry("http://127.0.0.1:1"));
        let state = state_with(map);
        let req = responses_req(r#"{"model":"grok:grok-4.3","input":"ping","stream":true}"#);
        let res = call_responses_handler(state, req).await;
        match res {
            Err(AppError::BadRequest(msg)) => {
                panic!("stream must not be rejected as bad request: {msg}")
            }
            Err(err) => {
                assert_classified_json(err, 502).await;
            }
            Ok(resp) => panic!("dead upstream must not be HTTP 200 SSE, got {resp:?}"),
        }
    }

    async fn assert_classified_json(err: AppError, status: u16) -> String {
        use axum::response::IntoResponse;
        let resp = err.into_response();
        assert_eq!(resp.status().as_u16(), status, "classified status");
        let ct = resp
            .headers()
            .get(axum::http::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        assert!(
            ct.starts_with("application/json"),
            "classified JSON content-type, got {ct}"
        );
        assert!(
            !ct.contains("text/event-stream"),
            "pre-body failure must not be SSE: {ct}"
        );
        let bytes = axum::body::to_bytes(resp.into_body(), 1 << 20)
            .await
            .unwrap();
        let text = String::from_utf8(bytes.to_vec()).unwrap();
        let v: Value = serde_json::from_str(&text).expect("error body is JSON");
        assert!(v["error"]["message"].is_string(), "{text}");
        text
    }

    fn simple_chat(model: &str, stream: bool) -> ChatCompletionRequest {
        ChatCompletionRequest {
            model: model.into(),
            messages: vec![ChatMessage {
                role: "user".into(),
                content: Some("hi".into()),
                tool_calls: None,
                tool_call_id: None,
            }],
            stream,
            max_tokens: None,
            max_completion_tokens: None,
            temperature: None,
            top_p: None,
            tools: None,
            tool_choice: None,
            extras: serde_json::Value::Null,
        }
    }

    fn grok_arc_entry(provider: Arc<dyn LlmProvider>) -> ProviderEntry {
        ProviderEntry {
            provider,
            anthropic_native: None,
            models: {
                let (m, _) = grok_models_and_catalog();
                m
            },
            catalog: {
                let (_, c) = grok_models_and_catalog();
                c
            },
            extras_allowed: provider_grok::extras_allowed,
        }
    }

    async fn serve_http_once(status_line: &str, extra_headers: &str, body: &str) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let raw = format!(
            "HTTP/1.1 {status_line}\r\nContent-Length: {}\r\nConnection: close\r\n{extra_headers}\r\n{body}",
            body.len()
        );
        tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            let mut buf = [0u8; 8192];
            let _ = sock.read(&mut buf).await;
            let _ = sock.write_all(raw.as_bytes()).await;
        });
        format!("http://{addr}")
    }

    #[tokio::test]
    async fn test_chat_pre_body_503_is_classified_json_for_each_opener() {
        // Grok custom-chat.
        let custom = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(503).set_body_string("overloaded-custom"))
            .expect(1)
            .mount(&custom)
            .await;
        let mut map = HashMap::new();
        map.insert("grok".into(), grok_entry(&custom.uri()));
        let body =
            match call_chat_handler(state_with(map), simple_chat("grok:grok-4.3", true)).await {
                Err(err) => assert_classified_json(err, 503).await,
                Ok(resp) => panic!("custom-chat 503 must not be 200 SSE: {resp:?}"),
            };
        assert!(body.contains("overloaded-custom"), "{body}");

        // Grok CLI.
        let cli = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(ResponseTemplate::new(503).set_body_string("overloaded-cli"))
            .expect(1)
            .mount(&cli)
            .await;
        let provider = provider_grok::GrokProvider::new_for_test("k", cli.uri());
        let mut map = HashMap::new();
        map.insert(
            "grok".into(),
            entry_from_bootstrap(
                "grok",
                provider_grok::from_provider(provider).expect("grok bootstrap"),
            )
            .expect("grok entry"),
        );
        let body =
            match call_chat_handler(state_with(map), simple_chat("grok:grok-4.3", true)).await {
                Err(err) => assert_classified_json(err, 503).await,
                Ok(resp) => panic!("CLI 503 must not be 200 SSE: {resp:?}"),
            };
        assert!(body.contains("overloaded-cli"), "{body}");
    }

    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn test_chat_codex_rest_503_is_classified_json() {
        let _guard = PROVIDER_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let server = MockServer::start().await;
        let _home = TempCodexHome::install_for_mock(&server.uri());
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(ResponseTemplate::new(503).set_body_string("overloaded-codex"))
            .expect(1)
            .mount(&server)
            .await;
        let mut map = HashMap::new();
        map.insert("codex".into(), codex_entry());
        let body =
            match call_chat_handler(state_with(map), simple_chat("codex:gpt-5.5", true)).await {
                Err(err) => assert_classified_json(err, 503).await,
                Ok(resp) => panic!("Codex REST 503 must not be 200 SSE: {resp:?}"),
            };
        assert!(body.contains("overloaded-codex"), "{body}");
    }

    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn test_chat_codex_401_retry_then_503_is_classified_json() {
        let _guard = PROVIDER_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let token_server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/oauth/token"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "access_token": "codex-after-401",
                "refresh_token": "rt-after-401",
                "id_token": "id-after-401",
                "expires_in": 864000
            })))
            .expect(1)
            .mount(&token_server)
            .await;
        let infer = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .and(header("authorization", "Bearer codex-stale"))
            .respond_with(ResponseTemplate::new(401).set_body_string("stale"))
            .expect(1)
            .mount(&infer)
            .await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .and(header("authorization", "Bearer codex-after-401"))
            .respond_with(ResponseTemplate::new(503).set_body_string("overloaded-after-401"))
            .expect(1)
            .mount(&infer)
            .await;

        let dir = std::env::temp_dir().join(format!("omni-codex-401-503-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("config.toml"),
            format!(
                "model = \"gpt-5.5\"\nopenai_base_url = \"{}\"\n",
                infer.uri()
            ),
        )
        .unwrap();
        std::fs::write(
            dir.join("auth.json"),
            r#"{"tokens":{"access_token":"codex-stale","refresh_token":"rt-old","account_id":"acct-1"}}"#,
        )
        .unwrap();
        let _env = TempEnvVars::set(&[
            ("CODEX_HOME", Some(dir.to_str().unwrap())),
            ("OMNI_OAUTH_REFRESH", Some("1")),
            (
                "OMNI_CODEX_OAUTH_TOKEN_URL",
                Some(&format!("{}/oauth/token", token_server.uri())),
            ),
            ("CODEX_API_KEY", None),
            ("OPENAI_API_KEY", None),
            ("CODEX_ACCESS_TOKEN", None),
            ("OMNI_CODEX_BASE_URL", None),
        ]);
        let mut map = HashMap::new();
        map.insert("codex".into(), codex_entry());
        let body =
            match call_chat_handler(state_with(map), simple_chat("codex:gpt-5.5", true)).await {
                Err(err) => assert_classified_json(err, 503).await,
                Ok(resp) => panic!("401-then-503 must not be 200 SSE: {resp:?}"),
            };
        assert!(body.contains("overloaded-after-401"), "{body}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn test_chat_missing_and_non_sse_content_type_are_not_200_sse() {
        let missing = serve_http_once("200 OK", "", "{}").await;
        let mut map = HashMap::new();
        map.insert("grok".into(), grok_entry(&missing));
        match call_chat_handler(state_with(map), simple_chat("grok:grok-4.3", true)).await {
            Err(err) => {
                let body = assert_classified_json(err, 502).await;
                assert!(body.contains("text/event-stream"), "{body}");
            }
            Ok(resp) => panic!("missing content-type must not be 200 SSE: {resp:?}"),
        }

        let json = serve_http_once("200 OK", "Content-Type: application/json\r\n", "{}").await;
        let mut map = HashMap::new();
        map.insert("grok".into(), grok_entry(&json));
        match call_chat_handler(state_with(map), simple_chat("grok:grok-4.3", true)).await {
            Err(err) => {
                let body = assert_classified_json(err, 502).await;
                assert!(body.contains("application/json"), "{body}");
            }
            Ok(resp) => panic!("non-SSE content-type must not be 200 SSE: {resp:?}"),
        }
    }

    struct UpstreamStatusProvider;

    #[async_trait::async_trait]
    impl LlmProvider for UpstreamStatusProvider {
        fn id(&self) -> &'static str {
            "status-504"
        }

        async fn send(
            &self,
            _req: omni_core::CanonicalRequest,
        ) -> Result<CanonicalResponse, ProviderError> {
            Err(ProviderError::upstream_status(
                504,
                "upstream headers timeout",
            ))
        }

        async fn send_stream(
            &self,
            _req: omni_core::CanonicalRequest,
        ) -> Result<CanonicalStream, ProviderError> {
            Err(ProviderError::upstream_status(
                504,
                "upstream headers timeout",
            ))
        }
    }

    #[tokio::test]
    async fn test_chat_and_responses_mirror_504() {
        let mut map = HashMap::new();
        map.insert(
            "grok".into(),
            grok_arc_entry(Arc::new(UpstreamStatusProvider)),
        );
        let state = state_with(map);
        match call_chat_handler(state.clone(), simple_chat("grok:grok-4.3", true)).await {
            Err(err) => assert_classified_json(err, 504).await,
            Ok(resp) => panic!("chat stream 504 must not be SSE: {resp:?}"),
        };
        match call_chat_handler(state.clone(), simple_chat("grok:grok-4.3", false)).await {
            Err(err) => assert_classified_json(err, 504).await,
            Ok(resp) => panic!("chat 504 must not be 200: {resp:?}"),
        };
        let req = responses_req(r#"{"model":"grok:grok-4.3","input":"ping","stream":true}"#);
        match call_responses_handler(state.clone(), req).await {
            Err(err) => assert_classified_json(err, 504).await,
            Ok(resp) => panic!("responses stream 504 must not be SSE: {resp:?}"),
        };
        let req = responses_req(r#"{"model":"grok:grok-4.3","input":"ping"}"#);
        match call_responses_handler(state, req).await {
            Err(err) => assert_classified_json(err, 504).await,
            Ok(resp) => panic!("responses 504 must not be 200: {resp:?}"),
        };
    }

    #[derive(Clone, Copy)]
    enum ChatFinishMode {
        Error,
        ErrorPrefix,
        None,
        Unknown,
        Tools,
    }

    struct ChatFinishProvider(ChatFinishMode);

    #[async_trait::async_trait]
    impl LlmProvider for ChatFinishProvider {
        fn id(&self) -> &'static str {
            "chat-finish"
        }

        async fn send(
            &self,
            req: omni_core::CanonicalRequest,
        ) -> Result<CanonicalResponse, ProviderError> {
            let (finish_reason, tool_calls) = match self.0 {
                ChatFinishMode::Error => (Some("error".into()), vec![]),
                ChatFinishMode::ErrorPrefix => (Some("error: overloaded".into()), vec![]),
                ChatFinishMode::None => (None, vec![]),
                ChatFinishMode::Unknown => (Some("model_context_window_exceeded".into()), vec![]),
                ChatFinishMode::Tools => (
                    None,
                    vec![omni_core::CanonicalToolCall {
                        id: "call_1".into(),
                        name: "f".into(),
                        arguments: "{}".into(),
                    }],
                ),
            };
            Ok(CanonicalResponse {
                model: req.model,
                content: "ok".into(),
                tool_calls,
                finish_reason,
                usage: omni_core::CanonicalUsage {
                    output_tokens: 9,
                    ..Default::default()
                },
                ..Default::default()
            })
        }

        async fn send_stream(
            &self,
            _req: omni_core::CanonicalRequest,
        ) -> Result<CanonicalStream, ProviderError> {
            Ok(Box::pin(futures_util::stream::iter(vec![
                Ok(CanonicalStreamEvent::Usage(omni_core::CanonicalUsage {
                    output_tokens: 4,
                    ..Default::default()
                })),
                Ok(CanonicalStreamEvent::Finish {
                    finish_reason: Some("model_context_window_exceeded".into()),
                }),
            ])))
        }
    }

    #[tokio::test]
    async fn test_chat_nonstream_error_prefix_is_502_not_success() {
        for mode in [ChatFinishMode::Error, ChatFinishMode::ErrorPrefix] {
            let mut map = HashMap::new();
            map.insert(
                "grok".into(),
                grok_arc_entry(Arc::new(ChatFinishProvider(mode))),
            );
            let (state, _guard) = state_with_stats(map);
            match call_chat_handler(state.clone(), simple_chat("grok:grok-4.3", false)).await {
                Err(err) => {
                    let body = assert_classified_json(err, 502).await;
                    assert!(!body.contains("\"finish_reason\""), "{body}");
                }
                Ok(resp) => panic!("error finish must not be 200: {resp:?}"),
            }
            let snap = state.stats.as_ref().unwrap().snapshot();
            assert_eq!(snap.errors, 1);
            assert_eq!(snap.models["grok:grok-4.3"].output_tokens, 0);
        }
    }

    #[tokio::test]
    async fn test_chat_nonstream_none_and_unknown_coerce_to_stop() {
        let mut map = HashMap::new();
        map.insert(
            "grok".into(),
            grok_arc_entry(Arc::new(ChatFinishProvider(ChatFinishMode::None))),
        );
        let resp = call_chat_handler(state_with(map), simple_chat("grok:grok-4.3", false))
            .await
            .expect("none is success");
        let bytes = axum::body::to_bytes(resp.into_body(), 1 << 20)
            .await
            .unwrap();
        let v: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["choices"][0]["finish_reason"], "stop");

        let mut map = HashMap::new();
        map.insert(
            "grok".into(),
            grok_arc_entry(Arc::new(ChatFinishProvider(ChatFinishMode::Unknown))),
        );
        let (state, _guard) = state_with_stats(map);
        let resp = call_chat_handler(state.clone(), simple_chat("grok:grok-4.3", false))
            .await
            .expect("unknown non-error finish is success");
        let bytes = axum::body::to_bytes(resp.into_body(), 1 << 20)
            .await
            .unwrap();
        let text = String::from_utf8(bytes.to_vec()).unwrap();
        assert!(text.contains("\"finish_reason\":\"stop\""), "{text}");
        assert!(!text.contains("model_context_window_exceeded"), "{text}");
        let snap = state.stats.as_ref().unwrap().snapshot();
        assert_eq!(snap.errors, 0);
        assert_eq!(snap.models["grok:grok-4.3"].output_tokens, 9);

        let mut map = HashMap::new();
        map.insert(
            "grok".into(),
            grok_arc_entry(Arc::new(ChatFinishProvider(ChatFinishMode::Tools))),
        );
        let resp = call_chat_handler(state_with(map), simple_chat("grok:grok-4.3", false))
            .await
            .expect("tool default is success");
        let bytes = axum::body::to_bytes(resp.into_body(), 1 << 20)
            .await
            .unwrap();
        let v: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["choices"][0]["finish_reason"], "tool_calls");
    }

    #[tokio::test]
    async fn test_chat_stream_unknown_finish_coerces_to_stop_and_counts_success() {
        let mut map = HashMap::new();
        map.insert(
            "grok".into(),
            grok_arc_entry(Arc::new(ChatFinishProvider(ChatFinishMode::Unknown))),
        );
        let (state, _guard) = state_with_stats(map);
        let resp = call_chat_handler(state.clone(), simple_chat("grok:grok-4.3", true))
            .await
            .expect("stream opens");
        let bytes = axum::body::to_bytes(resp.into_body(), 1 << 20)
            .await
            .unwrap();
        let text = String::from_utf8(bytes.to_vec()).unwrap();
        assert!(text.contains("\"finish_reason\":\"stop\""), "{text}");
        assert!(!text.contains("model_context_window_exceeded"), "{text}");
        assert!(!text.contains("event: error"), "{text}");
        let snap = state.stats.as_ref().unwrap().snapshot();
        assert_eq!(snap.errors, 0);
        assert_eq!(snap.models["grok:grok-4.3"].output_tokens, 4);
    }

    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn test_responses_codex_nonstream_preserves_native_response_id() {
        // WHY: Codex Responses continuations use previous_response_id. Omni must
        // return Codex's native response id, not a synthetic gateway id.
        let _guard = PROVIDER_ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let server = MockServer::start().await;
        let _codex_home = TempCodexHome::install_for_mock(&server.uri());
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "resp_backend",
                "model": "gpt-5.5",
                "status": "completed",
                "output": [
                    {"type":"message","content":[{"type":"output_text","text":"ok"}]}
                ],
                "usage": {"input_tokens": 1, "output_tokens": 1}
            })))
            .expect(1)
            .mount(&server)
            .await;

        let mut map = HashMap::new();
        map.insert("codex".into(), codex_entry());
        let req = responses_req(r#"{"model":"codex:gpt-5.5","input":"hi"}"#);
        let resp = call_responses_handler(state_with(map), req)
            .await
            .expect("Codex non-stream response should route");
        let body = axum::body::to_bytes(resp.into_body(), 1 << 20)
            .await
            .unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["id"], "resp_backend");
        assert_eq!(v["output"][0]["id"], "msg_resp_backend");
    }

    #[test]
    fn test_subprocess_omni_binary_responses_route_exists() {
        // WHY: the route must be registered in the PRODUCTION router (not just a
        // test router). A parseable-but-unsupported body is rejected at parse
        // level (400) before any upstream call, so this is hermetic; a 404 means
        // /v1/responses is not wired.
        let port = free_port();
        let homes = TempDetectedProviderHomes::install();
        let _child = spawn_omni_owned(
            &["--no-auth", "--port", &port.to_string()],
            hermetic_provider_env(&homes, "claude", &[]),
        );
        assert!(wait_for_200_health(port, subprocess_health_timeout()));
        let out = post_json(
            port,
            "/v1/responses",
            r#"{"model":"claude:sonnet","input":[{"type":"message","role":"user","content":[{"type":"input_audio","input_audio":{"data":"x"}}]}]}"#,
        );
        assert_eq!(
            out.status, 400,
            "POST /v1/responses must exist and reject unsupported input with 400 (404 = route not registered)"
        );
    }

    #[test]
    fn test_subprocess_omni_binary_responses_live_roundtrip() {
        // WHY: end-to-end proof over real HTTP: a Responses request returns the
        // Responses envelope (non-stream) and Responses SSE events (stream)
        // through the aggregator's prefix routing. Live-conditional on explicit
        // opt-in + grok creds so the suite stays green offline.
        if !has_grok_creds() {
            eprintln!("skipping responses live roundtrip: set OMNI_LIVE_TESTS=1 with Grok creds");
            return;
        }
        let port = free_port();
        let _child = spawn_omni(
            &["--no-auth", "--port", &port.to_string()],
            &[("OMNI_PROVIDERS", "grok")],
        );
        assert!(wait_for_200_health(port, subprocess_health_timeout()));

        // Non-stream: Responses envelope with assistant output_text.
        let out = post_json(
            port,
            "/v1/responses",
            r#"{"model":"grok:grok-4.7","input":"Reply with the single word PONG","max_output_tokens":16}"#,
        );
        assert_eq!(out.status, 200, "live body: {}", out.body);
        let v = omni_common::test_support::parse_json(&out.body);
        assert_eq!(v["object"], "response", "live body: {v}");
        assert_eq!(v["status"], "completed");
        assert_eq!(v["output"][0]["type"], "message");
        assert!(
            !v["output"][0]["content"][0]["text"]
                .as_str()
                .unwrap_or("")
                .is_empty(),
            "live response must carry assistant text: {v}"
        );
        assert!(v["usage"]["total_tokens"].as_u64().unwrap_or(0) > 0);

        // Stream: Responses SSE events, no [DONE].
        let out2 = post_json(
            port,
            "/v1/responses",
            r#"{"model":"grok:grok-4.7","input":"Reply with the single word PONG","max_output_tokens":16,"stream":true}"#,
        );
        assert_eq!(out2.status, 200, "live stream body: {}", out2.body);
        let body = out2.body;
        assert!(
            body.contains("event: response.created"),
            "live stream must open with response.created: {body}"
        );
        assert!(body.contains("event: response.output_text.delta"));
        assert!(body.contains("event: response.completed"));
        assert!(!body.contains("[DONE]"));
    }

    #[test]
    fn live_tool_call_loop_both_backends_conditional() {
        // WHY: closes per-backend chat tool coverage on the AGGREGATOR. When a
        // backend's creds are present, runs the full multi-turn tool loop through
        // prefix routing for that backend: hop 1 declares a tool and the model
        // emits a get_weather tool_call (finish_reason "tool_calls"); hop 2 feeds
        // the tool RESULT back and the model answers using it (finish_reason
        // "stop", content contains the fed-back "72"). The hop-2 "72" assertion
        // proves the tool result actually round-tripped through the aggregator.
        // Skips unless OMNI_LIVE_TESTS=1 and at least one backend's creds are
        // present. Starts both providers; each reads its key fresh per request.
        if !has_grok_creds() && !has_claude_creds() {
            eprintln!("skipping live tool-call loop: set OMNI_LIVE_TESTS=1 with provider creds");
            return;
        }
        let port = free_port();
        let _child = spawn_omni(
            &["--no-auth", "--port", &port.to_string()],
            &[("OMNI_PROVIDERS", "claude,grok")],
        );
        assert!(wait_for_200_health(port, subprocess_health_timeout()));

        // Per-backend prefix model; only exercised when that backend has creds.
        let mut backends: Vec<&str> = Vec::new();
        if has_grok_creds() {
            backends.push("grok:grok-4.7");
        }
        if has_claude_creds() {
            backends.push("claude:haiku");
        }
        for model in backends {
            // Hop 1: declare a tool; model must emit a get_weather tool_call.
            let body1 = format!(
                r#"{{"model":"{model}","messages":[{{"role":"user","content":"What is the weather in San Francisco? Use the get_weather tool."}}],"tools":[{{"type":"function","function":{{"name":"get_weather","description":"Get weather for a city","parameters":{{"type":"object","properties":{{"city":{{"type":"string"}}}},"required":["city"]}}}}}}],"tool_choice":"auto","max_tokens":256}}"#
            );
            let out = post_json(port, "/v1/chat/completions", &body1);
            assert_eq!(out.status, 200, "{model} hop-1 body: {}", out.body);
            let v = omni_common::test_support::parse_json(&out.body);
            assert_eq!(
                v["choices"][0]["finish_reason"], "tool_calls",
                "{model} hop-1 must stop for tool_calls, got: {v}"
            );
            let tool_calls = v["choices"][0]["message"]["tool_calls"]
                .as_array()
                .cloned()
                .unwrap_or_default();
            assert!(
                !tool_calls.is_empty(),
                "{model} hop-1 must carry a non-empty tool_calls array: {v}"
            );
            assert_eq!(
                tool_calls[0]["function"]["name"], "get_weather",
                "{model} hop-1 tool call must name get_weather: {v}"
            );
            assert!(
                !tool_calls[0]["function"]["arguments"]
                    .as_str()
                    .unwrap_or("")
                    .is_empty(),
                "{model} hop-1 tool call must carry arguments (city), got: {v}"
            );

            // Hop 2: feed the tool result back; model must answer using it.
            let body2 = format!(
                r#"{{"model":"{model}","messages":[{{"role":"user","content":"What is the weather in SF?"}},{{"role":"assistant","content":null,"tool_calls":[{{"id":"call_1","type":"function","function":{{"name":"get_weather","arguments":"{{\"city\":\"SF\"}}"}}}}]}},{{"role":"tool","tool_call_id":"call_1","content":"72F and sunny"}}],"tools":[{{"type":"function","function":{{"name":"get_weather","parameters":{{"type":"object","properties":{{"city":{{"type":"string"}}}}}}}}}}],"max_tokens":256}}"#
            );
            let out2 = post_json(port, "/v1/chat/completions", &body2);
            assert_eq!(out2.status, 200, "{model} hop-2 body: {}", out2.body);
            let v2 = omni_common::test_support::parse_json(&out2.body);
            assert_eq!(
                v2["choices"][0]["finish_reason"], "stop",
                "{model} hop-2 must finish with stop after consuming the tool result, got: {v2}"
            );
            let content = v2["choices"][0]["message"]["content"]
                .as_str()
                .unwrap_or("");
            assert!(
                !content.is_empty(),
                "{model} hop-2 content must be present: {v2}"
            );
            assert!(
                content.contains("72"),
                "{model} hop-2 content must mention the fed-back temperature (proves the tool result round-tripped): {content}"
            );
        }
    }

    #[test]
    fn test_subprocess_omni_binary_responses_live_roundtrip_claude() {
        // WHY: closes the CLAUDE gap in the live Responses coverage (the grok
        // roundtrip test only covers grok). End-to-end over real HTTP through the
        // aggregator's prefix routing: non-stream yields the Responses envelope
        // (object "response", status completed, output[0] message with non-empty
        // text); stream yields Responses SSE events (response.created /
        // output_text.delta / completed) with no [DONE]. Live-conditional on
        // explicit opt-in + claude creds so the suite stays green offline.
        if !has_claude_creds() {
            eprintln!(
                "skipping responses live roundtrip (claude): set OMNI_LIVE_TESTS=1 with Claude creds"
            );
            return;
        }
        let port = free_port();
        let _child = spawn_omni(
            &["--no-auth", "--port", &port.to_string()],
            &[("OMNI_PROVIDERS", "claude")],
        );
        assert!(wait_for_200_health(port, subprocess_health_timeout()));

        // Non-stream: Responses envelope with assistant output_text.
        let out = post_json(
            port,
            "/v1/responses",
            r#"{"model":"claude:haiku","input":"Reply with the single word PONG","max_output_tokens":16}"#,
        );
        assert_eq!(out.status, 200, "live body: {}", out.body);
        let v = omni_common::test_support::parse_json(&out.body);
        assert_eq!(v["object"], "response", "live body: {v}");
        assert_eq!(v["status"], "completed");
        assert_eq!(v["output"][0]["type"], "message");
        assert!(
            !v["output"][0]["content"][0]["text"]
                .as_str()
                .unwrap_or("")
                .is_empty(),
            "live response must carry assistant text: {v}"
        );

        // Stream: Responses SSE events, no [DONE].
        let out2 = post_json(
            port,
            "/v1/responses",
            r#"{"model":"claude:haiku","input":"Reply with the single word PONG","max_output_tokens":16,"stream":true}"#,
        );
        assert_eq!(out2.status, 200, "live stream body: {}", out2.body);
        let body = out2.body;
        assert!(
            body.contains("event: response.created"),
            "live stream must open with response.created: {body}"
        );
        assert!(body.contains("event: response.output_text.delta"));
        assert!(body.contains("event: response.completed"));
        assert!(!body.contains("[DONE]"));

        // Full tool loop (payload 3): feed function_call + output back; the model
        // must complete using the fed-back result. The "72" assertion proves the
        // tool result round-tripped through the Responses protocol on claude.
        let out3 = post_json(
            port,
            "/v1/responses",
            r#"{"model":"claude:haiku","input":[{"type":"message","role":"user","content":"Weather in SF?"},{"type":"function_call","call_id":"c1","name":"get_weather","arguments":"{\"city\":\"SF\"}"},{"type":"function_call_output","call_id":"c1","output":"72F and sunny"}],"tools":[{"type":"function","name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}],"max_output_tokens":256}"#,
        );
        assert_eq!(out3.status, 200, "responses tool body: {}", out3.body);
        let v3 = omni_common::test_support::parse_json(&out3.body);
        assert_eq!(
            v3["status"], "completed",
            "responses tool loop must complete, got: {v3}"
        );
        let text3 = v3["output"]
            .as_array()
            .and_then(|items| {
                items
                    .iter()
                    .find(|it| it["type"] == "message")
                    .and_then(|m| m["content"][0]["text"].as_str())
            })
            .unwrap_or("");
        assert!(
            text3.contains("72"),
            "responses tool loop output must mention the fed-back temperature (proves the tool result round-tripped): {v3}"
        );
    }

    #[test]
    fn test_subprocess_omni_binary_responses_tool_loop_live() {
        // WHY: proves the Responses full-tool-loop on GROK through the aggregator
        // (payload 3): feeding a function_call + function_call_output back makes
        // the model complete using the fed-back result. The "72" assertion proves
        // the tool result round-tripped through the Responses protocol.
        // Live-conditional on explicit opt-in + grok creds.
        if !has_grok_creds() {
            eprintln!(
                "skipping responses tool loop live (grok): set OMNI_LIVE_TESTS=1 with Grok creds"
            );
            return;
        }
        let port = free_port();
        let _child = spawn_omni(
            &["--no-auth", "--port", &port.to_string()],
            &[("OMNI_PROVIDERS", "grok")],
        );
        assert!(wait_for_200_health(port, subprocess_health_timeout()));

        let out = post_json(
            port,
            "/v1/responses",
            r#"{"model":"grok:grok-4.7","input":[{"type":"message","role":"user","content":"Weather in SF?"},{"type":"function_call","call_id":"c1","name":"get_weather","arguments":"{\"city\":\"SF\"}"},{"type":"function_call_output","call_id":"c1","output":"72F and sunny"}],"tools":[{"type":"function","name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}],"max_output_tokens":256}"#,
        );
        assert_eq!(out.status, 200, "responses tool body: {}", out.body);
        let v = omni_common::test_support::parse_json(&out.body);
        assert_eq!(
            v["status"], "completed",
            "responses tool loop must complete, got: {v}"
        );
        let text = v["output"]
            .as_array()
            .and_then(|items| {
                items
                    .iter()
                    .find(|it| it["type"] == "message")
                    .and_then(|m| m["content"][0]["text"].as_str())
            })
            .unwrap_or("");
        assert!(
            text.contains("72"),
            "responses tool loop output must mention the fed-back temperature (proves the tool result round-tripped): {v}"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_subprocess_parallel_control_routes_repeated_launches() {
        use serde_json::{Value, json};
        let homes = TempDetectedProviderHomes::install();
        let mut previous_port = None;
        for launch in 0..2 {
            let server = MockServer::start().await;
            let claude_json = json!({
                "id":"msg_parallel", "type":"message", "role":"assistant", "model":"claude-sonnet-5-5",
                "content":[{"type":"text","text":"parallel route ok"}], "stop_reason":"end_turn", "stop_sequence":null,
                "usage":{"input_tokens":1,"output_tokens":2}
            });
            let claude_sse = concat!(
                "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_parallel\",\"model\":\"claude-sonnet-5-5\",\"usage\":{\"input_tokens\":1,\"output_tokens\":0}}}\n\n",
                "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
                "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"parallel route ok\"}}\n\n",
                "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
                "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":2}}\n\n",
                "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"
            );
            let chat_json = json!({"model":"grok-4.7","choices":[{"message":{"content":"parallel route ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":2}});
            let chat_sse = concat!(
                "data: {\"choices\":[{\"delta\":{\"content\":\"parallel route ok\"},\"finish_reason\":null}]}\n\n",
                "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":2}}\n\n",
                "data: [DONE]\n\n"
            );
            let responses_json = json!({"id":"resp_parallel","model":"gpt-5.5","status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":"parallel route ok"}]}],"usage":{"input_tokens":1,"output_tokens":2}});
            let responses_sse = concat!(
                "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_parallel\"}}\n\n",
                "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"parallel route ok\"}\n\n",
                "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"usage\":{\"input_tokens\":1,\"output_tokens\":2}}}\n\n"
            );
            for (route, nonstream, stream) in [
                ("/v1/messages", claude_json, claude_sse),
                ("/chat/completions", chat_json, chat_sse),
                ("/v1/responses", responses_json, responses_sse),
            ] {
                Mock::given(method("POST"))
                    .and(path(route))
                    .respond_with(move |request: &wiremock::Request| {
                        let body: Value = serde_json::from_slice(&request.body).unwrap();
                        if body["stream"] == true {
                            ResponseTemplate::new(200).set_body_raw(stream, "text/event-stream")
                        } else {
                            ResponseTemplate::new(200).set_body_json(&nonstream)
                        }
                    })
                    .mount(&server)
                    .await;
            }
            let mut port = free_port();
            while previous_port == Some(port) {
                port = free_port();
            }
            previous_port = Some(port);
            let stats = homes.root.join(format!("parallel-{launch}.redb"));
            let log = homes.root.join(format!("parallel-{launch}.log"));
            let base = server.uri();
            let child = spawn_omni_owned(
                &[
                    "--no-auth",
                    "--bind",
                    "127.0.0.1",
                    "--port",
                    &port.to_string(),
                    "--no-oauth-refresh",
                    "--stats-db",
                    stats.to_str().unwrap(),
                    "--log-file",
                    log.to_str().unwrap(),
                ],
                hermetic_provider_env(
                    &homes,
                    "claude,grok,codex",
                    &[
                        ("OMNI_CLAUDE_BASE_URL", &base),
                        ("OMNI_CLAUDE_API_KEY", "fixture-claude"),
                        ("OMNI_GROK_BASE_URL", &base),
                        ("OMNI_GROK_API_KEY", "fixture-grok"),
                        ("OMNI_CODEX_BASE_URL", &format!("{base}/v1")),
                        ("OMNI_CODEX_API_KEY", "fixture-codex"),
                    ],
                ),
            );
            assert!(
                wait_for_200_health(port, subprocess_health_timeout()),
                "launch {launch}"
            );
            eprintln!("PARALLEL_LAUNCH launch={launch} port={port} upstream={base}");
            for (route, model, stream, parallel, native) in [
                ("/v1/chat/completions", "claude:sonnet", false, false, false),
                ("/v1/responses", "claude:sonnet", true, true, false),
                ("/v1/messages", "claude:sonnet", false, false, true),
                ("/v1/messages", "grok:grok-4.7", false, true, false),
                ("/v1/chat/completions", "grok:grok-4.7", true, false, false),
                ("/v1/responses", "codex:gpt-5.5", false, false, false),
                ("/v1/messages", "codex:gpt-5.5", true, false, false),
            ] {
                let mut body = json!({"model":model,"stream":stream});
                if route == "/v1/responses" {
                    body["input"] = json!("hi");
                    body["tools"] =
                        json!([{"type":"function","name":"lookup","parameters":{"type":"object"}}]);
                    body["tool_choice"] = json!({"type":"function","name":"lookup"});
                } else {
                    body["messages"] = json!([{"role":"user","content":"hi"}]);
                    if route == "/v1/messages" {
                        body["max_tokens"] = json!(100);
                        body["tools"] = json!([{"name":"lookup","input_schema":{"type":"object"}}]);
                        body["tool_choice"] = json!({"type":"tool","name":"lookup","disable_parallel_tool_use":!parallel});
                    } else {
                        body["tools"] = json!([{"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}}]);
                        body["tool_choice"] =
                            json!({"type":"function","function":{"name":"lookup"}});
                    }
                }
                if route != "/v1/messages" {
                    body["parallel_tool_calls"] = json!(parallel);
                }
                let response = post_json(port, route, &body.to_string());
                assert_eq!(response.status, 200, "{model} {route}: {}", response.body);
                if !stream {
                    let value: Value = serde_json::from_str(&response.body).unwrap();
                    let text = match route {
                        "/v1/chat/completions" => &value["choices"][0]["message"]["content"],
                        "/v1/responses" => &value["output"][0]["content"][0]["text"],
                        _ => &value["content"][0]["text"],
                    };
                    assert_eq!(text, "parallel route ok");
                } else {
                    assert!(
                        response.body.contains("parallel route ok"),
                        "{}",
                        response.body
                    );
                    assert!(!response.body.contains("event: error"), "{}", response.body);
                }
                let requests = server.received_requests().await.unwrap();
                let request = requests.last().unwrap();
                let captured: Value = serde_json::from_slice(&request.body).unwrap();
                if model.starts_with("claude:") {
                    // Issue #63: Claude sends the forced choice as auto and
                    // keeps the parallel flag.
                    assert_eq!(
                        captured["tool_choice"],
                        json!({"type":"auto","disable_parallel_tool_use":!parallel})
                    );
                    assert!(captured.get("parallel_tool_calls").is_none());
                    assert_eq!(request.headers["x-api-key"], "fixture-claude");
                } else {
                    assert_eq!(captured["parallel_tool_calls"], parallel);
                    if model.starts_with("grok:") {
                        assert_eq!(captured["tool_choice"]["function"]["name"], "lookup");
                    } else {
                        assert_eq!(captured["tool_choice"]["name"], "lookup");
                    }
                }
                eprintln!(
                    "PARALLEL_CAPTURE model={model} route={route} native={native} input={body} upstream={captured} status={} response={}",
                    response.status, response.body
                );
            }
            drop(child);
            eprintln!(
                "PARALLEL_TEARDOWN launch={launch} log={}",
                std::fs::read_to_string(log).unwrap_or_default()
            );
        }
    }

    #[tokio::test]
    async fn test_parallel_control_grok_cli_route_capture() {
        use serde_json::json;
        for stream in [false, true] {
            let server = MockServer::start().await;
            let response = if stream {
                ResponseTemplate::new(200).set_body_raw(concat!(
                    "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_cli\"}}\n\n",
                    "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"CLI parallel ok\"}\n\n",
                    "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}\n\n"
                ), "text/event-stream")
            } else {
                ResponseTemplate::new(200).set_body_json(json!({"id":"resp_cli","model":"grok-4.7","status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":"CLI parallel ok"}]}]}))
            };
            Mock::given(method("POST"))
                .and(path("/v1/responses"))
                .respond_with(response)
                .expect(3)
                .mount(&server)
                .await;
            let provider = provider_grok::GrokProvider::new_for_test("fixture-cli", server.uri());
            let mut map = HashMap::new();
            map.insert(
                "grok".into(),
                entry_from_bootstrap("grok", provider_grok::from_provider(provider).unwrap())
                    .unwrap(),
            );
            let state = state_with(map);
            for parallel in [None, Some(true), Some(false)] {
                let mut body = json!({"model":"grok:grok-4.7","input":"hi","stream":stream,
                    "tools":[{"type":"function","name":"lookup","parameters":{"type":"object"}}],
                    "tool_choice":{"type":"function","name":"lookup"}});
                if let Some(parallel) = parallel {
                    body["parallel_tool_calls"] = json!(parallel);
                }
                let request = serde_json::from_value(body).unwrap();
                let response = call_responses_handler(state.clone(), request)
                    .await
                    .unwrap();
                assert_eq!(response.status(), StatusCode::OK);
                let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
                    .await
                    .unwrap();
                let response = String::from_utf8(bytes.to_vec()).unwrap();
                assert!(response.contains("CLI parallel ok"), "{response}");
                assert!(!response.contains("response.failed"), "{response}");
                let requests = server.received_requests().await.unwrap();
                let captured: Value =
                    serde_json::from_slice(&requests.last().unwrap().body).unwrap();
                assert_eq!(
                    captured.get("parallel_tool_calls"),
                    parallel.map(Value::Bool).as_ref()
                );
                assert_eq!(
                    captured["tool_choice"],
                    json!({"type":"function","name":"lookup"})
                );
                assert_eq!(captured["stream"], stream);
                eprintln!(
                    "PARALLEL_CLI_CAPTURE stream={stream} control={parallel:?} upstream={captured} response={response}"
                );
            }
        }
    }

    /// Stub provider. Generation usage comes only from a `usage:in,out,read,create`
    /// marker in the canonical text. Missing marker fails the request.
    struct FixedUsageProvider;

    fn usage_from_text(text: &str) -> Result<omni_core::CanonicalUsage, ProviderError> {
        let Some(rest) = text.split("usage:").nth(1) else {
            return Err(ProviderError::BadRequest("missing usage marker".into()));
        };
        let spec: String = rest
            .chars()
            .take_while(|c| c.is_ascii_digit() || *c == ',')
            .collect();
        let parts: Vec<&str> = spec.split(',').collect();
        if parts.len() != 4 || parts.iter().any(|part| part.is_empty()) {
            return Err(ProviderError::BadRequest(format!(
                "bad usage marker: {spec}"
            )));
        }
        let mut nums = [0u64; 4];
        for (index, part) in parts.iter().enumerate() {
            nums[index] = part
                .parse()
                .map_err(|_| ProviderError::BadRequest(format!("bad usage number: {part}")))?;
        }
        Ok(omni_core::CanonicalUsage {
            input_tokens: nums[0],
            output_tokens: nums[1],
            cache_read: nums[2],
            cache_creation: nums[3],
            ..Default::default()
        })
    }

    #[async_trait::async_trait]
    impl LlmProvider for FixedUsageProvider {
        fn id(&self) -> &'static str {
            "fixed"
        }

        async fn send(
            &self,
            req: omni_core::CanonicalRequest,
        ) -> Result<CanonicalResponse, ProviderError> {
            let text = req
                .messages
                .iter()
                .map(|message| message.content.as_text())
                .collect::<Vec<_>>()
                .join("\n");
            let usage = usage_from_text(&text)?;
            Ok(CanonicalResponse {
                model: req.model,
                content: "ok".into(),
                finish_reason: Some("stop".into()),
                usage,
                ..Default::default()
            })
        }
    }

    /// Native Anthropic stub. Generation frames carry the same marker.
    /// count_tokens returns a fixed estimate and does not read it as generation usage.
    struct FixedNative;

    fn prepared_native(
        raw_body: serde_json::Value,
        require_usage: bool,
    ) -> Result<omni_core::PreparedAnthropicNative, ProviderError> {
        if require_usage {
            usage_from_text(&raw_body.to_string())?;
        }
        let model = raw_body
            .get("model")
            .and_then(|value| value.as_str())
            .unwrap_or("")
            .to_string();
        let stream = raw_body
            .get("stream")
            .and_then(|value| value.as_bool())
            .unwrap_or(false);
        Ok(omni_core::PreparedAnthropicNative::new(
            model.clone(),
            model.clone(),
            model,
            stream,
            Vec::new(),
            raw_body,
        ))
    }

    #[async_trait::async_trait]
    impl AnthropicNativeSurface for FixedNative {
        fn prepare_messages(
            &self,
            raw_body: serde_json::Value,
            _inject_identity: bool,
        ) -> Result<omni_core::PreparedAnthropicNative, ProviderError> {
            prepared_native(raw_body, true)
        }

        fn prepare_count_tokens(
            &self,
            raw_body: serde_json::Value,
        ) -> Result<omni_core::PreparedAnthropicNative, ProviderError> {
            prepared_native(raw_body, false)
        }

        async fn send_messages_json(
            &self,
            prepared: &omni_core::PreparedAnthropicNative,
            _session_key: &str,
        ) -> Result<serde_json::Value, ProviderError> {
            let usage = usage_from_text(&prepared.body().to_string())?;
            Ok(serde_json::json!({
                "id": "msg_fixed",
                "type": "message",
                "role": "assistant",
                "model": prepared.model_canonical,
                "stop_reason": "end_turn",
                "content": [{"type": "text", "text": "ok"}],
                "usage": {
                    "input_tokens": usage.input_tokens,
                    "output_tokens": usage.output_tokens,
                    "cache_read_input_tokens": usage.cache_read,
                    "cache_creation_input_tokens": usage.cache_creation
                }
            }))
        }

        async fn send_messages_stream(
            &self,
            prepared: &omni_core::PreparedAnthropicNative,
            _session_key: &str,
        ) -> Result<NativeAnthropicSseStream, ProviderError> {
            let usage = usage_from_text(&prepared.body().to_string())?;
            let frames = vec![
                Ok(omni_core::NativeAnthropicSseFrame {
                    event: "message_start".into(),
                    data: serde_json::json!({
                        "type": "message_start",
                        "message": {
                            "usage": {
                                "input_tokens": usage.input_tokens,
                                "cache_read_input_tokens": usage.cache_read,
                                "cache_creation_input_tokens": usage.cache_creation
                            }
                        }
                    }),
                }),
                Ok(omni_core::NativeAnthropicSseFrame {
                    event: "content_block_delta".into(),
                    data: serde_json::json!({
                        "type": "content_block_delta",
                        "delta": {"type": "text_delta", "text": "ok"}
                    }),
                }),
                Ok(omni_core::NativeAnthropicSseFrame {
                    event: "message_delta".into(),
                    data: serde_json::json!({
                        "type": "message_delta",
                        "delta": {"stop_reason": "end_turn"},
                        "usage": {"output_tokens": usage.output_tokens}
                    }),
                }),
                Ok(omni_core::NativeAnthropicSseFrame {
                    event: "message_stop".into(),
                    data: serde_json::json!({"type": "message_stop"}),
                }),
            ];
            Ok(Box::pin(futures_util::stream::iter(frames)))
        }

        async fn send_count_tokens(
            &self,
            _prepared: &omni_core::PreparedAnthropicNative,
            _session_key: &str,
        ) -> Result<serde_json::Value, ProviderError> {
            Ok(serde_json::json!({"input_tokens": 999}))
        }
    }

    fn usage_marker(usage: (u64, u64, u64, u64)) -> String {
        format!("usage:{},{},{},{}", usage.0, usage.1, usage.2, usage.3)
    }

    /// Domain-separated SHA-256 of a raw key. This is the unkeyed digest the
    /// reports must not contain. It is not the HMAC attribution id.
    fn unkeyed_domain_sha256(raw_key: &str) -> String {
        const DOMAIN: &[u8] = b"omni-gateway-key-v1\0";
        let mut input = Vec::with_capacity(DOMAIN.len() + raw_key.len());
        input.extend_from_slice(DOMAIN);
        input.extend_from_slice(raw_key.as_bytes());
        let digest = ring::digest::digest(&ring::digest::SHA256, &input);
        let bytes = digest.as_ref();
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut out = String::with_capacity(bytes.len() * 2);
        for byte in bytes {
            out.push(HEX[(byte >> 4) as usize] as char);
            out.push(HEX[(byte & 0x0f) as usize] as char);
        }
        out
    }

    fn id_for_tokens(view: &DurableView, usage: (u64, u64, u64, u64)) -> String {
        let mut matches = view
            .keys
            .iter()
            .filter(|row| (row.3, row.4, row.5, row.6) == usage)
            .map(|row| row.0.clone());
        let id = matches
            .next()
            .unwrap_or_else(|| panic!("no key with tokens {usage:?} in {view:?}"));
        assert!(
            matches.next().is_none(),
            "two keys share tokens {usage:?} in {view:?}"
        );
        id
    }

    fn sum_usage(rows: &[(u64, u64, u64, u64)]) -> (u64, u64, u64, u64) {
        rows.iter().fold((0, 0, 0, 0), |acc, row| {
            (acc.0 + row.0, acc.1 + row.1, acc.2 + row.2, acc.3 + row.3)
        })
    }

    fn usage_providers() -> HashMap<String, ProviderEntry> {
        let mut grok = grok_entry("http://127.0.0.1:9");
        grok.provider = Arc::new(FixedUsageProvider);
        grok.anthropic_native = None;
        let mut claude = claude_entry();
        claude.provider = Arc::new(FixedUsageProvider);
        claude.anthropic_native = Some(Arc::new(FixedNative));
        HashMap::from([("grok".into(), grok), ("claude".into(), claude)])
    }

    fn app_with_stats(stats: Arc<Stats>) -> Arc<AppState> {
        Arc::new(AppState {
            providers: usage_providers(),
            stats: Some(stats),
            conversation_log: None,
            strict_cloud_fidelity: false,
            anthropic_auth_scheme: AnthropicAuthScheme::ApiKey,
        })
    }

    fn json_request(
        method: &str,
        path: &str,
        bearer: Option<&str>,
        x_api_key: Option<&str>,
        body: Option<serde_json::Value>,
    ) -> Request<Body> {
        let mut builder = Request::builder().method(method).uri(path);
        if body.is_some() {
            builder = builder.header(header::CONTENT_TYPE, "application/json");
        }
        if let Some(token) = bearer {
            builder = builder.header(header::AUTHORIZATION, format!("Bearer {token}"));
        }
        if let Some(key) = x_api_key {
            builder = builder.header("x-api-key", key);
        }
        let payload = body
            .map(|value| Body::from(serde_json::to_vec(&value).expect("json body")))
            .unwrap_or_else(Body::empty);
        builder.body(payload).expect("request")
    }

    async fn execute(app: &axum::Router, request: Request<Body>) -> (StatusCode, String) {
        use tower::ServiceExt;
        let response = app.clone().oneshot(request).await.expect("router response");
        let status = response.status();
        let bytes = axum::body::to_bytes(response.into_body(), 8 << 20)
            .await
            .expect("response body");
        let text = String::from_utf8(bytes.to_vec()).expect("utf8 body");
        (status, text)
    }

    async fn expect_ok(app: &axum::Router, request: Request<Body>, what: &str) -> String {
        let (status, body) = execute(app, request).await;
        assert_eq!(status, StatusCode::OK, "{what}: {body}");
        body
    }

    #[derive(Debug, PartialEq, Eq)]
    struct DurableView {
        requests: u64,
        input: u64,
        output: u64,
        cache_read: u64,
        cache_create: u64,
        errors: u64,
        keys: Vec<(String, u64, String, u64, u64, u64, u64)>,
        models: Vec<(String, u64, u64, u64, u64, u64)>,
    }

    fn durable_view(stats: &Stats) -> DurableView {
        let snap = stats.snapshot();
        let mut ids: Vec<String> = snap.api_keys.keys().cloned().collect();
        for id in snap.api_key_usage.keys() {
            if !ids.iter().any(|existing| existing == id) {
                ids.push(id.clone());
            }
        }
        ids.sort();
        let keys = ids
            .into_iter()
            .map(|id| {
                let count = snap.api_keys.get(&id).copied().unwrap_or(0);
                let usage = snap.api_key_usage.get(&id);
                (
                    id,
                    count,
                    usage.map(|row| row.display.clone()).unwrap_or_default(),
                    usage.map(|row| row.input_tokens).unwrap_or(0),
                    usage.map(|row| row.output_tokens).unwrap_or(0),
                    usage.map(|row| row.cache_read_input_tokens).unwrap_or(0),
                    usage
                        .map(|row| row.cache_creation_input_tokens)
                        .unwrap_or(0),
                )
            })
            .collect();
        let mut models: Vec<_> = snap
            .models
            .iter()
            .map(|(name, model)| {
                (
                    name.clone(),
                    model.requests,
                    model.input_tokens,
                    model.output_tokens,
                    model.cache_read_input_tokens,
                    model.cache_creation_input_tokens,
                )
            })
            .collect();
        models.sort();
        DurableView {
            requests: snap.total_requests,
            input: snap.total_input_tokens,
            output: snap.total_output_tokens,
            cache_read: snap.total_cache_read_input_tokens,
            cache_create: snap.total_cache_creation_input_tokens,
            errors: snap.errors,
            keys,
            models,
        }
    }

    fn assert_key(
        view: &DurableView,
        id: &str,
        requests: u64,
        usage: (u64, u64, u64, u64),
        display: &str,
    ) {
        let row = view
            .keys
            .iter()
            .find(|row| row.0 == id)
            .unwrap_or_else(|| panic!("missing key {id} in {view:?}"));
        assert_eq!(row.1, requests, "requests for {id}");
        assert_eq!(row.2, display, "display for {id}");
        assert_eq!(
            (row.3, row.4, row.5, row.6),
            usage,
            "generation tokens for {id}"
        );
    }

    /// Request count and four token totals on the human `/stats` row for `id`.
    /// A search of the whole report would still pass if two key rows were swapped.
    fn assert_human_key_row(
        human: &str,
        display: &str,
        id: &str,
        requests: u64,
        usage: (u64, u64, u64, u64),
    ) {
        let lines: Vec<&str> = human.lines().collect();
        let at = lines
            .iter()
            .position(|line| line.split_whitespace().any(|word| word == id))
            .unwrap_or_else(|| panic!("human report has no row for {id}\n{human}"));
        let header = lines[at];
        assert!(
            header.split_whitespace().any(|word| word == display),
            "display {display} is not on the row for {id}: {header}\n{human}"
        );
        let count = header
            .split(" - ")
            .nth(1)
            .and_then(|rest| rest.split_whitespace().next())
            .unwrap_or("")
            .replace(',', "");
        assert_eq!(
            count,
            requests.to_string(),
            "request count for {id} is not on its row: {header}\n{human}"
        );
        let tokens = lines.get(at + 1).copied().unwrap_or("");
        let cache = lines.get(at + 2).copied().unwrap_or("");
        assert_eq!(
            human_report_number(tokens, "in="),
            usage.0.to_string(),
            "input tokens for {id} are not on its row: {tokens}\n{human}"
        );
        assert_eq!(
            human_report_number(tokens, "out="),
            usage.1.to_string(),
            "output tokens for {id} are not on its row: {tokens}\n{human}"
        );
        assert_eq!(
            human_report_number(cache, "read="),
            usage.2.to_string(),
            "cache read for {id} is not on its row: {cache}\n{human}"
        );
        assert_eq!(
            human_report_number(cache, "create="),
            usage.3.to_string(),
            "cache create for {id} is not on its row: {cache}\n{human}"
        );
    }

    fn human_report_number(line: &str, label: &str) -> String {
        line.split_whitespace()
            .find_map(|word| word.strip_prefix(label))
            .unwrap_or("")
            .replace(',', "")
    }

    fn assert_model(view: &DurableView, name: &str, requests: u64, usage: (u64, u64, u64, u64)) {
        let row = view
            .models
            .iter()
            .find(|row| row.0 == name)
            .unwrap_or_else(|| panic!("missing model {name} in {view:?}"));
        assert_eq!(row.1, requests, "requests for {name}");
        assert_eq!((row.2, row.3, row.4, row.5), usage, "tokens for {name}");
    }

    #[tokio::test]
    async fn test_gateway_key_usage_on_every_inference_route() {
        // Two configured keys share a display mask. The stored ids come from
        // the stats database. sha_a and sha_b are the unkeyed digests the
        // reports must not contain.
        const KEY_A: &str = "abcdAAAAzzzzwxyz";
        const KEY_B: &str = "abcdBBBBzzzzwxyz";
        const MASK: &str = "abcd...wxyz";
        const GROK: &str = "grok:grok-4.7";
        const CLAUDE: &str = "claude:claude-sonnet-5-5";
        const LEGACY: &str = "legacy:old-model";

        let sha_a = unkeyed_domain_sha256(KEY_A);
        let sha_b = unkeyed_domain_sha256(KEY_B);
        assert_eq!(
            sha_a,
            "76204ec0b8944cdfd0c9df5f5ef3fa483acf19a0dfc9d7d0ce93dd0c6438b27e"
        );
        assert_eq!(
            sha_b,
            "078c038371a286be11f0294e33871c3f61ba5dfb48100ba5edb7ccdff90e9881"
        );
        assert_eq!(auth_key_id(KEY_A), MASK);
        assert_eq!(auth_key_id(KEY_B), MASK);
        let session_req: ChatCompletionRequest =
            serde_json::from_str(r#"{"model":"grok:grok-4.7","messages":[]}"#).unwrap();
        let session = chat_session_id(&HeaderMap::new(), &session_req, Some(MASK));
        assert_eq!(session, format!("key:{MASK}"));
        assert_ne!(session, format!("key:{sha_a}"));

        let key_a_chat = [(10, 1, 2, 3), (20, 4, 5, 6)];
        let key_a_responses = [(30, 7, 8, 9), (40, 10, 11, 12)];
        let key_b_native = [(50, 13, 14, 15), (60, 16, 17, 18)];
        let key_b_translated = [(70, 19, 20, 21), (80, 22, 23, 24)];
        let unauth = (1000, 2000, 3000, 4000);
        let legacy = (7, 8, 9, 10);
        let extra = (1, 1, 1, 1);
        let key_a_usage = sum_usage(
            &key_a_chat
                .into_iter()
                .chain(key_a_responses)
                .collect::<Vec<_>>(),
        );
        let key_b_usage = sum_usage(
            &key_b_native
                .into_iter()
                .chain(key_b_translated)
                .collect::<Vec<_>>(),
        );

        let stats_file = TempStats(temp_stats_path());
        let path = stats_file.0.clone();
        let stats = Arc::new(Stats::open(&path).expect("open stats"));
        stats.record_request(LEGACY, None);
        stats.record_response(
            LEGACY,
            TokenUsage {
                input_tokens: legacy.0,
                output_tokens: legacy.1,
                cache_read_input_tokens: legacy.2,
                cache_creation_input_tokens: legacy.3,
            },
            None,
            1.0,
            None,
        );

        let state = app_with_stats(stats.clone());
        let auth_keys = Arc::new(HashSet::from([KEY_A.to_string(), KEY_B.to_string()]));
        let auth_app = build_router(state.clone(), auth_keys);
        let open_app = build_router(state.clone(), Arc::new(HashSet::new()));

        let chat_body = |usage: (u64, u64, u64, u64), stream: bool| {
            serde_json::json!({
                "model": GROK,
                "stream": stream,
                "messages": [{"role": "user", "content": usage_marker(usage)}]
            })
        };
        let responses_body = |usage: (u64, u64, u64, u64), stream: bool| {
            serde_json::json!({
                "model": GROK,
                "stream": stream,
                "input": usage_marker(usage)
            })
        };
        let messages_body = |model: &str, usage: (u64, u64, u64, u64), stream: bool| {
            serde_json::json!({
                "model": model,
                "max_tokens": 32,
                "stream": stream,
                "messages": [{"role": "user", "content": usage_marker(usage)}]
            })
        };

        let chat_ns = expect_ok(
            &auth_app,
            json_request(
                "POST",
                "/v1/chat/completions",
                Some(KEY_A),
                None,
                Some(chat_body(key_a_chat[0], false)),
            ),
            "chat non-stream",
        )
        .await;
        assert!(chat_ns.contains("ok"), "{chat_ns}");
        let chat_stream = expect_ok(
            &auth_app,
            json_request(
                "POST",
                "/v1/chat/completions",
                Some(KEY_A),
                None,
                Some(chat_body(key_a_chat[1], true)),
            ),
            "chat stream",
        )
        .await;
        assert!(chat_stream.contains("[DONE]"), "{chat_stream}");
        expect_ok(
            &auth_app,
            json_request(
                "POST",
                "/v1/responses",
                Some(KEY_A),
                None,
                Some(responses_body(key_a_responses[0], false)),
            ),
            "responses non-stream",
        )
        .await;
        expect_ok(
            &auth_app,
            json_request(
                "POST",
                "/v1/responses",
                Some(KEY_A),
                None,
                Some(responses_body(key_a_responses[1], true)),
            ),
            "responses stream",
        )
        .await;

        expect_ok(
            &auth_app,
            json_request(
                "POST",
                "/v1/messages",
                None,
                Some(KEY_B),
                Some(messages_body(CLAUDE, key_b_native[0], false)),
            ),
            "native messages",
        )
        .await;
        let native_stream = expect_ok(
            &auth_app,
            json_request(
                "POST",
                "/v1/messages",
                None,
                Some(KEY_B),
                Some(messages_body(CLAUDE, key_b_native[1], true)),
            ),
            "native messages stream",
        )
        .await;
        assert!(native_stream.contains("message_stop"), "{native_stream}");
        expect_ok(
            &auth_app,
            json_request(
                "POST",
                "/v1/messages",
                None,
                Some(KEY_B),
                Some(messages_body(GROK, key_b_translated[0], false)),
            ),
            "translated messages",
        )
        .await;
        expect_ok(
            &auth_app,
            json_request(
                "POST",
                "/v1/messages",
                None,
                Some(KEY_B),
                Some(messages_body(GROK, key_b_translated[1], true)),
            ),
            "translated messages stream",
        )
        .await;
        let counted = expect_ok(
            &auth_app,
            json_request(
                "POST",
                "/v1/messages/count_tokens",
                None,
                Some(KEY_B),
                Some(serde_json::json!({
                    "model": CLAUDE,
                    "messages": [{"role": "user", "content": "count only"}]
                })),
            ),
            "count_tokens",
        )
        .await;
        assert!(counted.contains("999"), "{counted}");

        let before_reads = durable_view(&stats);
        // Ids come from the raw keys, not from whichever row holds the totals.
        // A swapped attribution must fail these checks.
        let id_a = stats.gateway_key_id(KEY_A);
        let id_b = stats.gateway_key_id(KEY_B);
        assert_eq!(id_for_tokens(&before_reads, key_a_usage), id_a);
        assert_eq!(id_for_tokens(&before_reads, key_b_usage), id_b);
        assert_ne!(id_a, id_b, "shared mask must stay two keys");
        assert_ne!(id_a, sha_a, "attribution must not be the unkeyed digest");
        assert_ne!(id_b, sha_b, "attribution must not be the unkeyed digest");
        assert_ne!(session, format!("key:{id_a}"));
        assert_eq!(before_reads.errors, 0, "{before_reads:?}");
        assert_eq!(stats.snapshot().active_requests, 0);
        assert_key(&before_reads, &id_a, 4, key_a_usage, MASK);
        assert_key(&before_reads, &id_b, 5, key_b_usage, MASK);
        assert_eq!(before_reads.keys.len(), 2, "{before_reads:?}");
        let grok_usage = sum_usage(&[key_a_usage, sum_usage(&key_b_translated)]);
        let claude_usage = sum_usage(&key_b_native);
        assert_model(&before_reads, GROK, 6, grok_usage);
        assert_model(&before_reads, CLAUDE, 3, claude_usage);
        assert_model(&before_reads, LEGACY, 1, legacy);
        assert_eq!(
            before_reads.requests,
            1 + 4 + 5,
            "legacy plus authenticated requests"
        );
        assert!(!before_reads.keys.iter().any(|row| row.0 == LEGACY));
        assert!(
            !before_reads
                .keys
                .iter()
                .any(|row| row.0.contains(KEY_A) || row.0.contains(KEY_B))
        );

        // Request counts still differ here (4 and 5). The later report has 5 and 5.
        let early_human = expect_ok(
            &auth_app,
            json_request("GET", "/stats", Some(KEY_A), None, None),
            "human stats while request counts differ",
        )
        .await;
        assert_human_key_row(&early_human, MASK, &id_a, 4, key_a_usage);
        assert_human_key_row(&early_human, MASK, &id_b, 5, key_b_usage);
        assert!(
            !early_human.contains(KEY_A) && !early_human.contains(KEY_B),
            "{early_human}"
        );

        for path in [
            "/health",
            "/v1/models",
            "/models",
            "/stats",
            "/stats/json",
            "/stats?format=json",
        ] {
            expect_ok(
                &auth_app,
                json_request("GET", path, Some(KEY_A), None, None),
                path,
            )
            .await;
        }
        assert_eq!(durable_view(&stats), before_reads, "reads add no usage");

        expect_ok(
            &open_app,
            json_request(
                "POST",
                "/v1/chat/completions",
                None,
                None,
                Some(chat_body(unauth, false)),
            ),
            "unauthenticated chat",
        )
        .await;
        let after_unauth = durable_view(&stats);
        assert_eq!(
            after_unauth.keys, before_reads.keys,
            "unauth stays off keys"
        );
        assert_eq!(after_unauth.requests, before_reads.requests + 1);
        assert_eq!(after_unauth.input, before_reads.input + unauth.0);
        assert_eq!(after_unauth.output, before_reads.output + unauth.1);
        assert_eq!(after_unauth.cache_read, before_reads.cache_read + unauth.2);
        assert_eq!(
            after_unauth.cache_create,
            before_reads.cache_create + unauth.3
        );
        assert_model(&after_unauth, GROK, 7, sum_usage(&[grok_usage, unauth]));
        assert_model(&after_unauth, CLAUDE, 3, claude_usage);
        assert_model(&after_unauth, LEGACY, 1, legacy);

        let persisted = after_unauth;
        drop(auth_app);
        drop(open_app);
        drop(state);
        drop(stats);

        let stats = Arc::new(Stats::open(&path).expect("reopen stats"));
        assert_eq!(stats.gateway_key_id(KEY_A), id_a);
        assert_eq!(stats.gateway_key_id(KEY_B), id_b);
        let reopened = durable_view(&stats);
        assert_eq!(reopened, persisted, "per-key split survives reopen");
        assert_model(&reopened, LEGACY, 1, legacy);
        assert!(!reopened.keys.iter().any(|row| row.0 == LEGACY));
        assert_key(&reopened, &id_a, 4, key_a_usage, MASK);

        let state = app_with_stats(stats.clone());
        let auth_app = build_router(
            state.clone(),
            Arc::new(HashSet::from([KEY_A.to_string(), KEY_B.to_string()])),
        );
        expect_ok(
            &auth_app,
            json_request(
                "POST",
                "/v1/chat/completions",
                Some(KEY_A),
                None,
                Some(chat_body(extra, false)),
            ),
            "post-reopen chat",
        )
        .await;
        let final_view = durable_view(&stats);
        let key_a_final = sum_usage(&[key_a_usage, extra]);
        assert_key(&final_view, &id_a, 5, key_a_final, MASK);
        assert_key(&final_view, &id_b, 5, key_b_usage, MASK);
        assert_eq!(final_view.keys.len(), 2);
        assert_model(&final_view, LEGACY, 1, legacy);
        assert_eq!(final_view.requests, persisted.requests + 1);
        assert_eq!(final_view.input, persisted.input + extra.0);
        assert_eq!(stats.snapshot().active_requests, 0);
        let key_input: u64 = final_view.keys.iter().map(|row| row.3).sum();
        assert_eq!(final_view.input - key_input, legacy.0 + unauth.0);

        let human = expect_ok(
            &auth_app,
            json_request("GET", "/stats", Some(KEY_A), None, None),
            "final human stats",
        )
        .await;
        let json_body = expect_ok(
            &auth_app,
            json_request("GET", "/stats/json", Some(KEY_A), None, None),
            "final json stats",
        )
        .await;
        let json_query = expect_ok(
            &auth_app,
            json_request("GET", "/stats?format=json", Some(KEY_A), None, None),
            "final format=json stats",
        )
        .await;
        assert_eq!(durable_view(&stats), final_view, "stats reads add no usage");

        eprintln!("STATS_HUMAN_BEGIN\n{human}\nSTATS_HUMAN_END");
        eprintln!("STATS_JSON_BEGIN\n{json_body}\nSTATS_JSON_END");

        assert_human_key_row(&human, MASK, &id_a, 5, key_a_final);
        assert_human_key_row(&human, MASK, &id_b, 5, key_b_usage);
        assert!(!human.contains(KEY_A) && !human.contains(KEY_B), "{human}");
        assert!(
            !human.contains(&sha_a) && !human.contains(&sha_b),
            "{human}"
        );

        for body in [&json_body, &json_query] {
            let parsed: serde_json::Value = serde_json::from_str(body).expect("stats json");
            assert!(parsed["api_keys"][&id_a].is_number(), "{body}");
            assert!(parsed["api_keys"][&id_b].is_number(), "{body}");
            assert_eq!(parsed["api_keys"][&id_a], 5, "{body}");
            assert_eq!(parsed["api_keys"][&id_b], 5, "{body}");
            assert_eq!(parsed["api_key_usage"][&id_a]["display"], MASK, "{body}");
            assert_eq!(parsed["api_key_usage"][&id_b]["display"], MASK, "{body}");
            assert_eq!(
                parsed["api_key_usage"][&id_a]["input_tokens"],
                key_a_final.0
            );
            assert_eq!(
                parsed["api_key_usage"][&id_a]["output_tokens"],
                key_a_final.1
            );
            assert_eq!(
                parsed["api_key_usage"][&id_a]["cache_read_input_tokens"],
                key_a_final.2
            );
            assert_eq!(
                parsed["api_key_usage"][&id_a]["cache_creation_input_tokens"],
                key_a_final.3
            );
            assert_eq!(
                parsed["api_key_usage"][&id_b]["input_tokens"],
                key_b_usage.0
            );
            assert_eq!(
                parsed["api_key_usage"][&id_b]["output_tokens"],
                key_b_usage.1
            );
            assert_eq!(
                parsed["api_key_usage"][&id_b]["cache_read_input_tokens"],
                key_b_usage.2
            );
            assert_eq!(
                parsed["api_key_usage"][&id_b]["cache_creation_input_tokens"],
                key_b_usage.3
            );
            assert!(!body.contains(KEY_A) && !body.contains(KEY_B), "{body}");
            assert!(!body.contains(&sha_a) && !body.contains(&sha_b), "{body}");
            for field in [
                "total_input_tokens",
                "total_output_tokens",
                "total_cache_read_input_tokens",
                "total_cache_creation_input_tokens",
            ] {
                assert_ne!(
                    parsed[field], 999,
                    "{field} absorbed the count_tokens estimate"
                );
            }
        }

        drop(auth_app);
        drop(state);
        drop(stats);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&path)
                .expect("stat stats db")
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600, "stats database must stay owner-only");
        }
        let stored = std::fs::read(&path).expect("read stats db");
        assert!(
            !stored
                .windows(KEY_A.len())
                .any(|window| window == KEY_A.as_bytes()),
            "raw key A stored in stats db"
        );
        assert!(
            !stored
                .windows(KEY_B.len())
                .any(|window| window == KEY_B.as_bytes()),
            "raw key B stored in stats db"
        );
        let _keep_file = stats_file;
    }
}
