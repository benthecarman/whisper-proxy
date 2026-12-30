use std::collections::BTreeMap;
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::io::Read;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};

const MAX_BODY_BYTES: usize = 30 * 1024 * 1024;
const MAX_VOCABULARY_TERMS: usize = 100;
const SILENCE_PEAK_THRESHOLD: i32 = 128;

const DEFAULT_MISTRAL_URL: &str = "https://api.mistral.ai/v1/audio/transcriptions";
const DEFAULT_OPENAI_URL: &str = "https://api.openai.com/v1/audio/transcriptions";
const DEFAULT_GROQ_URL: &str = "https://api.groq.com/openai/v1/audio/transcriptions";
const DEFAULT_DEEPGRAM_URL: &str = "https://api.deepgram.com/v1/listen";
const DEFAULT_ELEVENLABS_URL: &str = "https://api.elevenlabs.io/v1/speech-to-text";
const DEFAULT_XAI_URL: &str = "https://api.x.ai/v1/stt";

const MISTRAL_MODELS: &[&str] = &[
    "voxtral-small-transcribe-3-1",
    "voxtral-mini-transcribe-3-1",
];
const OPENAI_MODELS: &[&str] = &[
    "gpt-transcribe",
    "gpt-4o-transcribe",
    "gpt-4o-mini-transcribe",
];
const GROQ_MODELS: &[&str] = &["whisper-large-v3-turbo", "whisper-large-v3"];
const DEEPGRAM_MODELS: &[&str] = &["nova-3", "nova-2"];
const ELEVENLABS_MODELS: &[&str] = &["scribe_v2", "scribe_v1"];
const XAI_MODELS: &[&str] = &["grok-voice-transcribe-2.0"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BuiltinProvider {
    Mistral,
    OpenAi,
    Groq,
    Deepgram,
    ElevenLabs,
    Xai,
}

impl BuiltinProvider {
    const ALL: &[BuiltinProvider] = &[
        BuiltinProvider::Mistral,
        BuiltinProvider::OpenAi,
        BuiltinProvider::Groq,
        BuiltinProvider::Deepgram,
        BuiltinProvider::ElevenLabs,
        BuiltinProvider::Xai,
    ];

    fn from_prefix(prefix: &str) -> Option<Self> {
        match prefix.to_ascii_lowercase().as_str() {
            "mistral" => Some(BuiltinProvider::Mistral),
            "openai" => Some(BuiltinProvider::OpenAi),
            "groq" => Some(BuiltinProvider::Groq),
            "deepgram" => Some(BuiltinProvider::Deepgram),
            "elevenlabs" => Some(BuiltinProvider::ElevenLabs),
            "xai" => Some(BuiltinProvider::Xai),
            _ => None,
        }
    }

    fn owned_by(self) -> &'static str {
        match self {
            BuiltinProvider::Mistral => "mistral",
            BuiltinProvider::OpenAi => "openai",
            BuiltinProvider::Groq => "groq",
            BuiltinProvider::Deepgram => "deepgram",
            BuiltinProvider::ElevenLabs => "elevenlabs",
            BuiltinProvider::Xai => "xai",
        }
    }

    fn label(self) -> &'static str {
        match self {
            BuiltinProvider::Mistral => "Mistral",
            BuiltinProvider::OpenAi => "OpenAI",
            BuiltinProvider::Groq => "Groq",
            BuiltinProvider::Deepgram => "Deepgram",
            BuiltinProvider::ElevenLabs => "ElevenLabs",
            BuiltinProvider::Xai => "xAI",
        }
    }

    fn static_models(self) -> &'static [&'static str] {
        match self {
            BuiltinProvider::Mistral => MISTRAL_MODELS,
            BuiltinProvider::OpenAi => OPENAI_MODELS,
            BuiltinProvider::Groq => GROQ_MODELS,
            BuiltinProvider::Deepgram => DEEPGRAM_MODELS,
            BuiltinProvider::ElevenLabs => ELEVENLABS_MODELS,
            BuiltinProvider::Xai => XAI_MODELS,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum RouteTarget {
    Builtin(BuiltinProvider),
    Custom(String),
}

impl RouteTarget {
    fn label(&self) -> String {
        match self {
            RouteTarget::Builtin(p) => p.label().to_string(),
            RouteTarget::Custom(name) => format!("endpoint '{name}'"),
        }
    }
}

struct ProviderConfig {
    api_key: Option<String>,
    url: String,
}

struct CustomEndpoint {
    name: String,
    endpoint: ProviderConfig,
    models_url: Option<String>,
    models: Vec<String>,
}

#[derive(Default)]
struct Providers {
    mistral: Option<ProviderConfig>,
    openai: Option<ProviderConfig>,
    groq: Option<ProviderConfig>,
    deepgram: Option<ProviderConfig>,
    elevenlabs: Option<ProviderConfig>,
    xai: Option<ProviderConfig>,
    /// Named OpenAI-compatible endpoints (including `"local"` from `LOCAL_STT_URL`
    /// and arbitrary `STT_ENDPOINT_<NAME>_URL` entries).
    custom: BTreeMap<String, CustomEndpoint>,
}

impl Providers {
    fn from_env() -> Self {
        let env_map: BTreeMap<String, String> = env::vars().collect();
        Self::from_map(&env_map)
    }

    fn from_map(vars: &BTreeMap<String, String>) -> Self {
        let get_var = |name: &str| {
            vars.get(name)
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty())
        };
        let load = |key_var: &str, url_var: &str, default_url: &str| {
            get_var(key_var).map(|api_key| ProviderConfig {
                api_key: Some(api_key),
                url: get_var(url_var).unwrap_or_else(|| default_url.to_string()),
            })
        };

        let mut custom = BTreeMap::new();
        if let Some(raw_url) = get_var("LOCAL_STT_URL") {
            let (transcription_url, models_url) = resolve_endpoint_urls(&raw_url);
            let models = parse_csv_list(get_var("LOCAL_STT_MODELS").as_deref());
            custom.insert(
                "local".to_string(),
                CustomEndpoint {
                    name: "local".to_string(),
                    endpoint: ProviderConfig {
                        api_key: get_var("LOCAL_STT_API_KEY"),
                        url: transcription_url,
                    },
                    models_url,
                    models,
                },
            );
        }

        for (key, value) in vars {
            let Some(rest) = key.strip_prefix("STT_ENDPOINT_") else {
                continue;
            };
            let Some(raw_name) = rest.strip_suffix("_URL") else {
                continue;
            };
            let trimmed_url = value.trim();
            if raw_name.is_empty() || trimmed_url.is_empty() {
                continue;
            }
            let name = normalize_endpoint_name(raw_name);
            if name.is_empty() || BuiltinProvider::from_prefix(&name).is_some() {
                continue;
            }
            let api_key = get_var(&format!("STT_ENDPOINT_{raw_name}_API_KEY"));
            let models =
                parse_csv_list(get_var(&format!("STT_ENDPOINT_{raw_name}_MODELS")).as_deref());
            let (transcription_url, models_url) = resolve_endpoint_urls(trimmed_url);
            custom.insert(
                name.clone(),
                CustomEndpoint {
                    name,
                    endpoint: ProviderConfig {
                        api_key,
                        url: transcription_url,
                    },
                    models_url,
                    models,
                },
            );
        }

        Self {
            mistral: load("MISTRAL_API_KEY", "MISTRAL_STT_URL", DEFAULT_MISTRAL_URL),
            openai: load("OPENAI_API_KEY", "OPENAI_STT_URL", DEFAULT_OPENAI_URL),
            groq: load("GROQ_API_KEY", "GROQ_STT_URL", DEFAULT_GROQ_URL),
            deepgram: load("DEEPGRAM_API_KEY", "DEEPGRAM_STT_URL", DEFAULT_DEEPGRAM_URL),
            elevenlabs: load(
                "ELEVENLABS_API_KEY",
                "ELEVENLABS_STT_URL",
                DEFAULT_ELEVENLABS_URL,
            ),
            xai: load("XAI_API_KEY", "XAI_STT_URL", DEFAULT_XAI_URL),
            custom,
        }
    }

    fn get_builtin(&self, provider: BuiltinProvider) -> Option<&ProviderConfig> {
        match provider {
            BuiltinProvider::Mistral => self.mistral.as_ref(),
            BuiltinProvider::OpenAi => self.openai.as_ref(),
            BuiltinProvider::Groq => self.groq.as_ref(),
            BuiltinProvider::Deepgram => self.deepgram.as_ref(),
            BuiltinProvider::ElevenLabs => self.elevenlabs.as_ref(),
            BuiltinProvider::Xai => self.xai.as_ref(),
        }
    }

    fn get(&self, target: &RouteTarget) -> Option<&ProviderConfig> {
        match target {
            RouteTarget::Builtin(p) => self.get_builtin(*p),
            RouteTarget::Custom(name) => self.custom.get(name).map(|e| &e.endpoint),
        }
    }

    fn configured_names(&self) -> Vec<String> {
        let mut names: Vec<String> = BuiltinProvider::ALL
            .iter()
            .copied()
            .filter(|&p| self.get_builtin(p).is_some())
            .map(|p| p.owned_by().to_string())
            .collect();
        names.extend(self.custom.keys().cloned());
        names
    }

    fn default_model(&self) -> Option<String> {
        for &p in BuiltinProvider::ALL {
            if self.get_builtin(p).is_some() {
                return Some(p.static_models()[0].to_string());
            }
        }
        if let Some(local) = self.custom.get("local") {
            return Some(
                local
                    .models
                    .first()
                    .cloned()
                    .unwrap_or_else(|| "local/whisper-1".to_string()),
            );
        }
        self.custom.values().next().map(|ep| {
            ep.models
                .first()
                .cloned()
                .unwrap_or_else(|| format!("{}/whisper-1", ep.name))
        })
    }

    fn find_explicit_custom_model(&self, model: &str) -> Option<&str> {
        for ep in self.custom.values() {
            if ep.models.iter().any(|m| m == model) {
                return Some(ep.name.as_str());
            }
        }
        None
    }
}

struct Config {
    listen: String,
    default_model: String,
    providers: Providers,
    vocabulary: Vec<String>,
    agent: ureq::Agent,
    discovery_agent: ureq::Agent,
}

#[derive(Deserialize)]
struct StandardUpstreamResponse {
    #[serde(default)]
    text: String,
    #[serde(default)]
    language: Option<String>,
}

#[derive(Deserialize)]
struct ElevenLabsUpstreamResponse {
    #[serde(default)]
    text: String,
    #[serde(default)]
    language_code: Option<String>,
}

#[derive(Deserialize)]
struct DeepgramUpstreamResponse {
    #[serde(default)]
    results: DeepgramResults,
}

#[derive(Default, Deserialize)]
struct DeepgramResults {
    #[serde(default)]
    channels: Vec<DeepgramChannel>,
}

#[derive(Default, Deserialize)]
struct DeepgramChannel {
    #[serde(default)]
    alternatives: Vec<DeepgramAlternative>,
    #[serde(default)]
    detected_language: Option<String>,
}

#[derive(Default, Deserialize)]
struct DeepgramAlternative {
    #[serde(default)]
    transcript: String,
}

#[derive(Deserialize)]
struct UpstreamModelsList {
    #[serde(default)]
    data: Vec<UpstreamModelItem>,
}

#[derive(Deserialize)]
struct UpstreamModelItem {
    #[serde(default)]
    id: String,
}

#[derive(Debug, PartialEq, Eq, Serialize)]
struct TranscriptionResponse {
    text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    language: Option<String>,
}

#[derive(Serialize)]
struct ModelsListResponse {
    object: &'static str,
    data: Vec<ModelEntry>,
}

#[derive(Serialize)]
struct ModelEntry {
    id: String,
    object: &'static str,
    owned_by: String,
}

#[derive(Serialize)]
struct ErrorBody<'a> {
    error: ErrorMessage<'a>,
}

#[derive(Serialize)]
struct ErrorMessage<'a> {
    message: &'a str,
}

struct UploadedFile {
    filename: String,
    content_type: String,
    data: Vec<u8>,
}

#[derive(Default)]
struct IncomingForm {
    file: Option<UploadedFile>,
    model: Option<String>,
    language: Option<String>,
    prompt: Option<String>,
    response_format: Option<String>,
}

fn read_non_empty_env(name: &str) -> Option<String> {
    env::var(name)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

fn normalize_endpoint_name(raw: &str) -> String {
    raw.trim().to_ascii_lowercase().replace('_', "-")
}

fn parse_csv_list(raw: Option<&str>) -> Vec<String> {
    let mut items = Vec::new();
    if let Some(csv) = raw {
        for part in csv.split(',') {
            let trimmed = part.trim();
            if !trimmed.is_empty() && !items.iter().any(|existing| existing == trimmed) {
                items.push(trimmed.to_string());
            }
        }
    }
    items
}

/// Normalizes an OpenAI-compatible or custom STT URL into
/// `(transcription_url, optional_models_url)`.
/// Accepts an OpenAI-style `/v1` base URL, a full `/audio/transcriptions` URL,
/// or a custom endpoint such as `whisper.cpp`'s `/inference`.
fn resolve_endpoint_urls(raw: &str) -> (String, Option<String>) {
    let trimmed = raw.trim().trim_end_matches('/');
    if let Some(prefix) = trimmed.strip_suffix("/audio/transcriptions") {
        (trimmed.to_string(), Some(format!("{prefix}/models")))
    } else if trimmed.ends_with("/v1") {
        (
            format!("{trimmed}/audio/transcriptions"),
            Some(format!("{trimmed}/models")),
        )
    } else {
        (trimmed.to_string(), None)
    }
}

fn parse_vocabulary(file_contents: Option<&str>, env_csv: Option<&str>) -> Vec<String> {
    let mut vocabulary: Vec<String> = Vec::new();
    let mut push_unique = |term: &str| {
        let trimmed = term.trim();
        if !trimmed.is_empty() && !vocabulary.iter().any(|existing| existing == trimmed) {
            vocabulary.push(trimmed.to_string());
        }
    };

    if let Some(contents) = file_contents {
        for line in contents.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            push_unique(trimmed);
        }
    }

    if let Some(csv) = env_csv {
        for term in csv.split(',') {
            push_unique(term);
        }
    }

    vocabulary.truncate(MAX_VOCABULARY_TERMS);
    vocabulary
}

fn main() {
    let providers = Providers::from_env();
    let configured = providers.configured_names();

    if configured.is_empty() {
        eprintln!(
            "No STT providers configured (set one or more of MISTRAL_API_KEY, OPENAI_API_KEY, GROQ_API_KEY, DEEPGRAM_API_KEY, ELEVENLABS_API_KEY, XAI_API_KEY, LOCAL_STT_URL, or STT_ENDPOINT_<NAME>_URL)"
        );
        std::process::exit(1);
    }

    let default_model = read_non_empty_env("DEFAULT_STT_MODEL")
        .or_else(|| providers.default_model())
        .expect("at least one provider is configured");

    if let Err(err) = resolve_route(Some(&default_model), &default_model, &providers) {
        eprintln!("Invalid DEFAULT_STT_MODEL ({default_model}): {err}");
        std::process::exit(1);
    }

    let host = read_non_empty_env("HOST").unwrap_or_else(|| "127.0.0.1".to_string());
    let port = read_non_empty_env("PORT").unwrap_or_else(|| "18002".to_string());

    let vocab_file_contents = read_non_empty_env("STT_VOCABULARY_FILE").map(|path| {
        fs::read_to_string(&path).unwrap_or_else(|err| {
            eprintln!("Failed reading STT_VOCABULARY_FILE ({path}): {err}");
            std::process::exit(1);
        })
    });
    let vocab_env = read_non_empty_env("STT_VOCABULARY");
    let vocabulary = parse_vocabulary(vocab_file_contents.as_deref(), vocab_env.as_deref());

    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(60)))
        .http_status_as_error(false)
        .build()
        .into();
    let discovery_agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(2)))
        .http_status_as_error(false)
        .build()
        .into();

    let listen = format!("{host}:{port}");
    let config = Config {
        listen: listen.clone(),
        default_model,
        providers,
        vocabulary,
        agent,
        discovery_agent,
    };

    let server = Server::http(&config.listen).unwrap_or_else(|err| {
        eprintln!("Failed to bind {}: {err}", config.listen);
        std::process::exit(1);
    });
    eprintln!(
        "whisper-proxy listening on http://{} (default: {}, providers: [{}], vocabulary: {} terms)",
        config.listen,
        config.default_model,
        configured.join(", "),
        config.vocabulary.len(),
    );

    for request in server.incoming_requests() {
        handle_request(request, &config);
    }
}

fn is_local_model_prefix(raw: &str) -> bool {
    let lower = raw.to_ascii_lowercase();
    lower.starts_with("parakeet-")
        || lower.starts_with("distil-whisper")
        || lower.starts_with("faster-whisper")
        || lower.starts_with("ggml-")
        || lower.starts_with("systran/")
        || lower.starts_with("mlx-community/")
}

/// Maps a model ID (or explicit `<provider>/<model>` pair) to its upstream target
/// and upstream model name. Explicit `<endpoint>_MODELS` entries take priority over
/// built-in heuristics. Generic placeholders such as `whisper-1` return `None` so
/// callers fall back to `DEFAULT_STT_MODEL`.
fn parse_route_target<'a>(raw: &'a str, providers: &Providers) -> Option<(RouteTarget, &'a str)> {
    if let Some((prefix, rest)) = raw.split_once('/') {
        let model = rest.trim();
        let norm_prefix = normalize_endpoint_name(prefix);
        if !model.is_empty() {
            if let Some(provider) = BuiltinProvider::from_prefix(&norm_prefix) {
                return Some((RouteTarget::Builtin(provider), model));
            }
            if providers.custom.contains_key(&norm_prefix) {
                return Some((RouteTarget::Custom(norm_prefix), model));
            }
            if norm_prefix == "local" {
                return Some((RouteTarget::Custom("local".to_string()), model));
            }
        }
    }

    if let Some(endpoint_name) = providers.find_explicit_custom_model(raw) {
        return Some((RouteTarget::Custom(endpoint_name.to_string()), raw));
    }

    if raw.starts_with("voxtral-") {
        Some((RouteTarget::Builtin(BuiltinProvider::Mistral), raw))
    } else if raw == "gpt-transcribe"
        || raw.starts_with("gpt-transcribe-")
        || raw == "gpt-4o-transcribe"
        || raw.starts_with("gpt-4o-transcribe-")
        || raw == "gpt-4o-mini-transcribe"
        || raw.starts_with("gpt-4o-mini-transcribe-")
    {
        Some((RouteTarget::Builtin(BuiltinProvider::OpenAi), raw))
    } else if raw.starts_with("whisper-large-") {
        Some((RouteTarget::Builtin(BuiltinProvider::Groq), raw))
    } else if raw.starts_with("nova-") {
        Some((RouteTarget::Builtin(BuiltinProvider::Deepgram), raw))
    } else if raw.starts_with("scribe_") || raw.starts_with("scribe-") {
        Some((RouteTarget::Builtin(BuiltinProvider::ElevenLabs), raw))
    } else if raw.starts_with("grok-") {
        Some((RouteTarget::Builtin(BuiltinProvider::Xai), raw))
    } else if is_local_model_prefix(raw) {
        Some((RouteTarget::Custom("local".to_string()), raw))
    } else {
        None
    }
}

fn resolve_route<'a>(
    requested: Option<&'a str>,
    default_model: &'a str,
    providers: &Providers,
) -> Result<(RouteTarget, &'a str), String> {
    let trimmed = requested.map(str::trim).filter(|s| !s.is_empty());
    let (target, model) = match trimmed.and_then(|m| parse_route_target(m, providers)) {
        Some(pair) => pair,
        None => parse_route_target(default_model, providers)
            .ok_or_else(|| format!("Unsupported default model: {default_model}"))?,
    };

    if providers.get(&target).is_none() {
        return Err(format!(
            "{} is not configured for model '{model}'",
            target.label()
        ));
    }
    Ok((target, model))
}

fn handle_request(req: Request, cfg: &Config) {
    let path = req.url().split('?').next().unwrap_or("/");
    match (req.method(), path) {
        (Method::Get, "/v1/health") => {
            respond_json(req, 200, r#"{"status":"ok"}"#);
        }
        (Method::Get, "/v1/models") => {
            let discovered = discover_custom_models(&cfg.discovery_agent, &cfg.providers);
            let body = models_list_json(&cfg.default_model, &cfg.providers, &discovered);
            respond_json(req, 200, &body);
        }
        (Method::Post, "/v1/audio/transcriptions") => handle_transcription(req, cfg),
        _ => respond_error(req, 404, "Not found"),
    }
}

fn discover_endpoint_models(agent: &ureq::Agent, endpoint: &CustomEndpoint) -> Vec<String> {
    let Some(models_url) = endpoint.models_url.as_deref() else {
        return Vec::new();
    };

    let req = agent.get(models_url).header("Accept", "application/json");
    let req = match endpoint.endpoint.api_key.as_deref() {
        Some(key) => req.header("Authorization", &format!("Bearer {key}")),
        None => req,
    };

    let mut res = match req.call() {
        Ok(res) if (200..300).contains(&res.status().as_u16()) => res,
        _ => return Vec::new(),
    };
    let Ok(text) = res.body_mut().read_to_string() else {
        return Vec::new();
    };
    let Ok(parsed) = serde_json::from_str::<UpstreamModelsList>(&text) else {
        return Vec::new();
    };

    let mut ids = Vec::new();
    for item in parsed.data {
        let id = item.id.trim();
        if !id.is_empty() && !ids.iter().any(|existing| existing == id) {
            ids.push(id.to_string());
        }
    }
    ids
}

fn discover_custom_models(
    agent: &ureq::Agent,
    providers: &Providers,
) -> BTreeMap<String, Vec<String>> {
    let mut out = BTreeMap::new();
    for (name, ep) in &providers.custom {
        let ids = discover_endpoint_models(agent, ep);
        if !ids.is_empty() {
            out.insert(name.clone(), ids);
        }
    }
    out
}

fn advertise_custom_model_id(endpoint_name: &str, raw: &str, providers: &Providers) -> String {
    match parse_route_target(raw, providers) {
        Some((RouteTarget::Custom(ref target_name), _)) if target_name == endpoint_name => {
            raw.to_string()
        }
        _ => format!("{endpoint_name}/{raw}"),
    }
}

fn models_list_json(
    default_model: &str,
    providers: &Providers,
    discovered_custom: &BTreeMap<String, Vec<String>>,
) -> String {
    let mut entries: Vec<ModelEntry> = Vec::new();
    let mut push_unique = |id: &str, owned_by: &str| {
        if !entries.iter().any(|e| e.id == id) {
            entries.push(ModelEntry {
                id: id.to_string(),
                object: "model",
                owned_by: owned_by.to_string(),
            });
        }
    };

    if let Some((target, _)) = parse_route_target(default_model, providers)
        && providers.get(&target).is_some()
    {
        let owner = match &target {
            RouteTarget::Builtin(p) => p.owned_by(),
            RouteTarget::Custom(name) => name.as_str(),
        };
        push_unique(default_model, owner);
    }
    for &provider in BuiltinProvider::ALL {
        if providers.get_builtin(provider).is_some() {
            for &model in provider.static_models() {
                push_unique(model, provider.owned_by());
            }
        }
    }
    for (name, ep) in &providers.custom {
        for model in &ep.models {
            push_unique(model, name);
        }
        if let Some(ids) = discovered_custom.get(name) {
            for model in ids {
                let advertised = advertise_custom_model_id(name, model, providers);
                push_unique(&advertised, name);
            }
        }
    }

    let payload = ModelsListResponse {
        object: "list",
        data: entries,
    };
    serde_json::to_string(&payload).unwrap_or_else(|_| r#"{"object":"list","data":[]}"#.to_string())
}

fn handle_transcription(mut req: Request, cfg: &Config) {
    let content_type = req
        .headers()
        .iter()
        .find(|h| h.field.equiv("content-type"))
        .map(|h| h.value.as_str().to_string())
        .unwrap_or_default();

    let Some(boundary) = extract_boundary(&content_type) else {
        respond_error(req, 400, "Expected multipart/form-data request");
        return;
    };

    let mut body = Vec::new();
    let mut limited = req.as_reader().take((MAX_BODY_BYTES + 1) as u64);
    if let Err(err) = limited.read_to_end(&mut body) {
        eprintln!("Failed reading request body: {err}");
        respond_error(req, 400, "Failed to read request body");
        return;
    }
    if body.len() > MAX_BODY_BYTES {
        respond_error(req, 413, "Request body too large");
        return;
    }

    let form = match parse_multipart(&body, &boundary) {
        Ok(form) => form,
        Err(msg) => {
            respond_error(req, 400, msg);
            return;
        }
    };

    let Some(file) = form.file else {
        respond_error(req, 400, "Missing audio file");
        return;
    };

    let response_format = form
        .response_format
        .as_deref()
        .unwrap_or("json")
        .trim()
        .to_ascii_lowercase();

    // Short-circuit pure silence before calling upstream so vocabulary biasing
    // terms cannot be hallucinated on silent clips.
    if is_silent_pcm16_wav(&file.data) {
        if response_format == "text" {
            respond_text(req, "");
        } else {
            respond_json(req, 200, r#"{"text":""}"#);
        }
        return;
    }

    let (target, model) =
        match resolve_route(form.model.as_deref(), &cfg.default_model, &cfg.providers) {
            Ok(route) => route,
            Err(msg) => {
                respond_error(req, 400, &msg);
                return;
            }
        };
    let provider_cfg = cfg
        .providers
        .get(&target)
        .expect("checked by resolve_route");
    let language = normalize_language(form.language.as_deref());
    let prompt = form
        .prompt
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let upstream_res = send_upstream_request(
        &cfg.agent,
        &target,
        provider_cfg,
        model,
        language.as_deref(),
        prompt,
        &cfg.vocabulary,
        &file,
    );

    let mut upstream_res = match upstream_res {
        Ok(res) => res,
        Err(err) => {
            eprintln!("{} STT request failed: {err}", target.label());
            respond_error(req, 502, "Upstream STT request failed");
            return;
        }
    };

    let status = upstream_res.status().as_u16();
    let upstream_text = match upstream_res.body_mut().read_to_string() {
        Ok(text) => text,
        Err(err) => {
            eprintln!("Failed reading {} STT response: {err}", target.label());
            respond_error(req, 502, "Failed reading upstream STT response");
            return;
        }
    };

    if !(200..300).contains(&status) {
        let preview: String = upstream_text.chars().take(200).collect();
        eprintln!("{} STT failed: HTTP {status} {preview}", target.label());
        let msg = format!("Upstream STT error (HTTP {status})");
        respond_error(req, status, &msg);
        return;
    }

    let out = match parse_upstream_response(&target, &upstream_text) {
        Ok(out) => out,
        Err(err) => {
            eprintln!("Failed parsing {} STT JSON: {err}", target.label());
            respond_error(req, 502, "Invalid JSON from upstream STT");
            return;
        }
    };

    if response_format == "text" {
        respond_text(req, &out.text);
        return;
    }

    let json = serde_json::to_string(&out).unwrap_or_else(|_| r#"{"text":""}"#.to_string());
    respond_json(req, 200, &json);
}

#[allow(clippy::too_many_arguments)]
fn send_upstream_request(
    agent: &ureq::Agent,
    target: &RouteTarget,
    provider_cfg: &ProviderConfig,
    model: &str,
    language: Option<&str>,
    prompt: Option<&str>,
    vocabulary: &[String],
    file: &UploadedFile,
) -> Result<ureq::http::Response<ureq::Body>, ureq::Error> {
    if matches!(target, RouteTarget::Builtin(BuiltinProvider::Deepgram)) {
        let url = build_deepgram_url(&provider_cfg.url, model, language, vocabulary);
        let req = agent
            .post(&url)
            .header("Content-Type", &sanitize_header_value(&file.content_type));
        let req = match provider_cfg.api_key.as_deref() {
            Some(key) => req.header("Authorization", &format!("Token {key}")),
            None => req,
        };
        return req.send(&file.data[..]);
    }

    let out_boundary = make_boundary();
    let out_body = build_upstream_multipart(
        target,
        &out_boundary,
        model,
        language,
        prompt,
        vocabulary,
        file,
    );

    let req = agent.post(&provider_cfg.url).header(
        "Content-Type",
        &format!("multipart/form-data; boundary={out_boundary}"),
    );
    let req = match (target, provider_cfg.api_key.as_deref()) {
        (RouteTarget::Builtin(BuiltinProvider::ElevenLabs), Some(key)) => {
            req.header("xi-api-key", key)
        }
        (_, Some(key)) => req.header("Authorization", &format!("Bearer {key}")),
        (_, None) => req,
    };
    req.send(&out_body[..])
}

fn parse_upstream_response(
    target: &RouteTarget,
    body: &str,
) -> Result<TranscriptionResponse, serde_json::Error> {
    match target {
        RouteTarget::Builtin(BuiltinProvider::Deepgram) => {
            let parsed: DeepgramUpstreamResponse = serde_json::from_str(body)?;
            let channel = parsed.results.channels.into_iter().next();
            let (text, language) = match channel {
                Some(ch) => {
                    let transcript = ch
                        .alternatives
                        .into_iter()
                        .next()
                        .map(|a| a.transcript)
                        .unwrap_or_default();
                    (transcript, ch.detected_language.filter(|s| !s.is_empty()))
                }
                None => (String::new(), None),
            };
            Ok(TranscriptionResponse { text, language })
        }
        RouteTarget::Builtin(BuiltinProvider::ElevenLabs) => {
            let parsed: ElevenLabsUpstreamResponse = serde_json::from_str(body)?;
            Ok(TranscriptionResponse {
                text: parsed.text,
                language: parsed.language_code.filter(|s| !s.is_empty()),
            })
        }
        _ => {
            let parsed: StandardUpstreamResponse = serde_json::from_str(body)?;
            Ok(TranscriptionResponse {
                text: parsed.text,
                language: parsed.language.filter(|s| !s.is_empty()),
            })
        }
    }
}

fn percent_encode(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for byte in input.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            out.push(byte as char);
        } else {
            let _ = write!(&mut out, "%{byte:02X}");
        }
    }
    out
}

fn build_deepgram_url(
    base_url: &str,
    model: &str,
    language: Option<&str>,
    vocabulary: &[String],
) -> String {
    let mut url = base_url.to_string();
    let mut sep = if url.contains('?') { '&' } else { '?' };
    let mut push_param = |key: &str, value: &str| {
        url.push(sep);
        sep = '&';
        url.push_str(key);
        url.push('=');
        url.push_str(&percent_encode(value));
    };

    push_param("model", model);
    push_param("smart_format", "true");
    if let Some(lang) = language {
        push_param("language", lang);
    }
    if model.starts_with("nova-3") {
        for term in vocabulary {
            push_param("keyterm", term);
        }
    }
    url
}

fn combine_prompt(client_prompt: Option<&str>, vocabulary: &[String]) -> Option<String> {
    let vocab_joined = (!vocabulary.is_empty()).then(|| vocabulary.join(", "));
    match (client_prompt, vocab_joined) {
        (Some(p), Some(v)) => Some(format!("{p}, {v}")),
        (Some(p), None) => Some(p.to_string()),
        (None, Some(v)) => Some(v),
        (None, None) => None,
    }
}

fn respond_text(req: Request, body: &str) {
    let header = Header::from_bytes("Content-Type", "text/plain; charset=utf-8").unwrap();
    let response = Response::from_string(body)
        .with_status_code(StatusCode(200))
        .with_header(header);
    let _ = req.respond(response);
}

fn respond_json(req: Request, status: u16, body: &str) {
    let header = Header::from_bytes("Content-Type", "application/json").unwrap();
    let response = Response::from_string(body)
        .with_status_code(StatusCode(status))
        .with_header(header);
    let _ = req.respond(response);
}

fn respond_error(req: Request, status: u16, message: &str) {
    let json = serde_json::to_string(&ErrorBody {
        error: ErrorMessage { message },
    })
    .unwrap_or_else(|_| r#"{"error":{"message":"Internal error"}}"#.to_string());
    respond_json(req, status, &json);
}

fn normalize_language(raw: Option<&str>) -> Option<String> {
    match raw.map(str::trim) {
        Some(s) if !s.is_empty() && !s.eq_ignore_ascii_case("auto") => Some(s.to_string()),
        _ => None,
    }
}

/// Returns true when `wav` is a PCM16 RIFF/WAVE payload whose samples stay
/// strictly below `SILENCE_PEAK_THRESHOLD`. Non-WAV or non-PCM16 inputs return
/// false so they are forwarded untouched.
fn is_silent_pcm16_wav(wav: &[u8]) -> bool {
    if wav.len() < 44 || &wav[0..4] != b"RIFF" || &wav[8..12] != b"WAVE" {
        return false;
    }

    let mut pos = 12;
    let mut is_pcm16 = false;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= wav.len() {
        let id = &wav[pos..pos + 4];
        let size = u32::from_le_bytes(wav[pos + 4..pos + 8].try_into().unwrap()) as usize;
        pos += 8;
        let end = pos.saturating_add(size).min(wav.len());
        let chunk = &wav[pos..end];

        if id == b"fmt " && chunk.len() >= 16 {
            let audio_format = u16::from_le_bytes([chunk[0], chunk[1]]);
            let bits_per_sample = u16::from_le_bytes([chunk[14], chunk[15]]);
            is_pcm16 = audio_format == 1 && bits_per_sample == 16;
        } else if id == b"data" {
            data_slice = Some(chunk);
            break;
        }

        // RIFF chunks are word-aligned (padded to even byte count).
        pos = end.saturating_add(size & 1);
    }

    if !is_pcm16 {
        return false;
    }
    let Some(pcm) = data_slice else {
        return false;
    };

    for pair in pcm.as_chunks::<2>().0 {
        let sample = i16::from_le_bytes(*pair) as i32;
        if sample.abs() >= SILENCE_PEAK_THRESHOLD {
            return false;
        }
    }
    true
}

fn extract_boundary(content_type: &str) -> Option<String> {
    let mut parts = content_type.split(';');
    let mime = parts.next()?.trim();
    if !mime.eq_ignore_ascii_case("multipart/form-data") {
        return None;
    }
    for param in parts {
        let (k, v) = param.split_once('=')?;
        if k.trim().eq_ignore_ascii_case("boundary") {
            let trimmed = v.trim().trim_matches('"');
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn parse_disposition_param(header: &str, key: &str) -> Option<String> {
    for segment in header.split(';').skip(1) {
        if let Some((k, v)) = segment.split_once('=')
            && k.trim().eq_ignore_ascii_case(key)
        {
            return Some(v.trim().trim_matches('"').to_string());
        }
    }
    None
}

fn parse_multipart(body: &[u8], boundary: &str) -> Result<IncomingForm, &'static str> {
    let delimiter = format!("--{boundary}");
    let delimiter_bytes = delimiter.as_bytes();
    let mut form = IncomingForm::default();

    let mut pos = find_bytes(body, delimiter_bytes).ok_or("Missing multipart boundary")?;
    pos += delimiter_bytes.len();

    loop {
        if body[pos..].starts_with(b"--") {
            break;
        }
        if body[pos..].starts_with(b"\r\n") {
            pos += 2;
        } else if body[pos..].starts_with(b"\n") {
            pos += 1;
        } else {
            return Err("Malformed multipart boundary");
        }

        let header_end_rel =
            find_bytes(&body[pos..], b"\r\n\r\n").ok_or("Malformed multipart headers")?;
        let headers_raw = std::str::from_utf8(&body[pos..pos + header_end_rel])
            .map_err(|_| "Non-UTF8 multipart headers")?;
        pos += header_end_rel + 4;

        let next_delim_rel =
            find_bytes(&body[pos..], delimiter_bytes).ok_or("Unterminated multipart part")?;
        let mut part_end = pos + next_delim_rel;
        if part_end >= pos + 2 && &body[part_end - 2..part_end] == b"\r\n" {
            part_end -= 2;
        } else if part_end > pos && body[part_end - 1] == b'\n' {
            part_end -= 1;
        }
        let content = &body[pos..part_end];
        pos = pos + next_delim_rel + delimiter_bytes.len();

        let mut field_name = None;
        let mut filename = None;
        let mut content_type = None;
        for line in headers_raw.split("\r\n") {
            if let Some((k, v)) = line.split_once(':') {
                if k.trim().eq_ignore_ascii_case("content-disposition") {
                    field_name = parse_disposition_param(v, "name");
                    filename = parse_disposition_param(v, "filename");
                } else if k.trim().eq_ignore_ascii_case("content-type") {
                    content_type = Some(v.trim().to_string());
                }
            }
        }

        match field_name.as_deref() {
            Some("file") => {
                form.file = Some(UploadedFile {
                    filename: filename
                        .filter(|s| !s.is_empty())
                        .unwrap_or_else(|| "audio.wav".to_string()),
                    content_type: content_type
                        .filter(|s| !s.is_empty())
                        .unwrap_or_else(|| "audio/wav".to_string()),
                    data: content.to_vec(),
                });
            }
            Some("model") => {
                form.model = Some(String::from_utf8_lossy(content).into_owned());
            }
            Some("language") => {
                form.language = Some(String::from_utf8_lossy(content).into_owned());
            }
            Some("prompt") => {
                form.prompt = Some(String::from_utf8_lossy(content).into_owned());
            }
            Some("response_format") => {
                form.response_format = Some(String::from_utf8_lossy(content).into_owned());
            }
            _ => {}
        }
    }

    Ok(form)
}

fn make_boundary() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("----whisperproxy{nanos:x}")
}

fn append_text_field(buf: &mut Vec<u8>, boundary: &str, name: &str, value: &str) {
    buf.extend_from_slice(b"--");
    buf.extend_from_slice(boundary.as_bytes());
    buf.extend_from_slice(b"\r\nContent-Disposition: form-data; name=\"");
    buf.extend_from_slice(name.as_bytes());
    buf.extend_from_slice(b"\"\r\n\r\n");
    buf.extend_from_slice(value.as_bytes());
    buf.extend_from_slice(b"\r\n");
}

fn sanitize_header_value(raw: &str) -> String {
    raw.chars()
        .filter(|c| !matches!(c, '\r' | '\n' | '"'))
        .collect()
}

fn build_upstream_multipart(
    target: &RouteTarget,
    boundary: &str,
    model: &str,
    language: Option<&str>,
    prompt: Option<&str>,
    vocabulary: &[String],
    file: &UploadedFile,
) -> Vec<u8> {
    let mut buf = Vec::with_capacity(file.data.len() + 4096);

    match target {
        RouteTarget::Builtin(BuiltinProvider::Mistral) => {
            append_text_field(&mut buf, boundary, "model", model);
            if let Some(lang) = language {
                append_text_field(&mut buf, boundary, "language", lang);
            }
            for term in vocabulary {
                append_text_field(&mut buf, boundary, "context_bias", term);
            }
        }
        RouteTarget::Builtin(BuiltinProvider::OpenAi | BuiltinProvider::Groq)
        | RouteTarget::Custom(_) => {
            append_text_field(&mut buf, boundary, "model", model);
            if let Some(lang) = language {
                append_text_field(&mut buf, boundary, "language", lang);
            }
            if let Some(combined) = combine_prompt(prompt, vocabulary) {
                append_text_field(&mut buf, boundary, "prompt", &combined);
            }
        }
        RouteTarget::Builtin(BuiltinProvider::ElevenLabs) => {
            append_text_field(&mut buf, boundary, "model_id", model);
            if let Some(lang) = language {
                append_text_field(&mut buf, boundary, "language_code", lang);
            }
            if model != "scribe_v1" {
                for term in vocabulary {
                    append_text_field(&mut buf, boundary, "keyterms", term);
                }
            }
        }
        RouteTarget::Builtin(BuiltinProvider::Xai) => {
            append_text_field(&mut buf, boundary, "model", model);
            // xAI requires language when format=true.
            append_text_field(&mut buf, boundary, "format", "true");
            append_text_field(&mut buf, boundary, "language", language.unwrap_or("en"));
            for term in vocabulary {
                append_text_field(&mut buf, boundary, "keyterm", term);
            }
        }
        RouteTarget::Builtin(BuiltinProvider::Deepgram) => {
            unreachable!("Deepgram sends raw audio body")
        }
    }

    let safe_name = sanitize_header_value(&file.filename);
    let safe_ct = sanitize_header_value(&file.content_type);
    buf.extend_from_slice(b"--");
    buf.extend_from_slice(boundary.as_bytes());
    buf.extend_from_slice(b"\r\nContent-Disposition: form-data; name=\"file\"; filename=\"");
    buf.extend_from_slice(safe_name.as_bytes());
    buf.extend_from_slice(b"\"\r\nContent-Type: ");
    buf.extend_from_slice(safe_ct.as_bytes());
    buf.extend_from_slice(b"\r\n\r\n");
    buf.extend_from_slice(&file.data);
    buf.extend_from_slice(b"\r\n--");
    buf.extend_from_slice(boundary.as_bytes());
    buf.extend_from_slice(b"--\r\n");
    buf
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env_map(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
        pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect()
    }

    fn all_providers() -> Providers {
        Providers::from_map(&env_map(&[
            ("MISTRAL_API_KEY", "test-key"),
            ("OPENAI_API_KEY", "test-key"),
            ("GROQ_API_KEY", "test-key"),
            ("DEEPGRAM_API_KEY", "test-key"),
            ("ELEVENLABS_API_KEY", "test-key"),
            ("XAI_API_KEY", "test-key"),
            ("LOCAL_STT_URL", "http://127.0.0.1:8000/v1"),
            ("LOCAL_STT_MODELS", "parakeet-tdt-0.6b-v2"),
            (
                "STT_ENDPOINT_FIREWORKS_URL",
                "https://audio-turbo.us-virginia-1.direct.fireworks.ai/v1",
            ),
            ("STT_ENDPOINT_FIREWORKS_API_KEY", "fw-key"),
            ("STT_ENDPOINT_FIREWORKS_MODELS", "whisper-v3-turbo"),
            ("STT_ENDPOINT_DGX_SPARK_URL", "http://spark:8000/v1"),
        ]))
    }

    fn make_pcm16_wav(samples: &[i16]) -> Vec<u8> {
        let data_len = (samples.len() * 2) as u32;
        let mut wav = Vec::with_capacity(44 + data_len as usize);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_len).to_le_bytes());
        wav.extend_from_slice(b"WAVE");
        wav.extend_from_slice(b"fmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
        wav.extend_from_slice(&1u16.to_le_bytes()); // mono
        wav.extend_from_slice(&16000u32.to_le_bytes());
        wav.extend_from_slice(&32000u32.to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_len.to_le_bytes());
        for &s in samples {
            wav.extend_from_slice(&s.to_le_bytes());
        }
        wav
    }

    #[test]
    fn normalizes_endpoint_urls() {
        assert_eq!(
            resolve_endpoint_urls("http://127.0.0.1:8000/v1"),
            (
                "http://127.0.0.1:8000/v1/audio/transcriptions".into(),
                Some("http://127.0.0.1:8000/v1/models".into())
            )
        );
        assert_eq!(
            resolve_endpoint_urls("http://127.0.0.1:8000/v1/"),
            (
                "http://127.0.0.1:8000/v1/audio/transcriptions".into(),
                Some("http://127.0.0.1:8000/v1/models".into())
            )
        );
        assert_eq!(
            resolve_endpoint_urls("http://127.0.0.1:8000/v1/audio/transcriptions"),
            (
                "http://127.0.0.1:8000/v1/audio/transcriptions".into(),
                Some("http://127.0.0.1:8000/v1/models".into())
            )
        );
        // whisper.cpp whisper-server uses /inference directly without /v1/models.
        assert_eq!(
            resolve_endpoint_urls("http://127.0.0.1:8080/inference"),
            ("http://127.0.0.1:8080/inference".into(), None)
        );
    }

    #[test]
    fn routes_builtin_local_and_arbitrary_endpoints() {
        let p = all_providers();
        let def = MISTRAL_MODELS[0];

        assert_eq!(
            resolve_route(Some("voxtral-mini-transcribe-3-1"), def, &p).unwrap(),
            (
                RouteTarget::Builtin(BuiltinProvider::Mistral),
                "voxtral-mini-transcribe-3-1"
            )
        );
        assert_eq!(
            resolve_route(Some("gpt-transcribe"), def, &p).unwrap(),
            (
                RouteTarget::Builtin(BuiltinProvider::OpenAi),
                "gpt-transcribe"
            )
        );
        assert_eq!(
            resolve_route(Some("whisper-large-v3-turbo"), def, &p).unwrap(),
            (
                RouteTarget::Builtin(BuiltinProvider::Groq),
                "whisper-large-v3-turbo"
            )
        );
        assert_eq!(
            resolve_route(Some("nova-3"), def, &p).unwrap(),
            (RouteTarget::Builtin(BuiltinProvider::Deepgram), "nova-3")
        );
        assert_eq!(
            resolve_route(Some("scribe_v2"), def, &p).unwrap(),
            (
                RouteTarget::Builtin(BuiltinProvider::ElevenLabs),
                "scribe_v2"
            )
        );
        assert_eq!(
            resolve_route(Some("grok-voice-transcribe-2.0"), def, &p).unwrap(),
            (
                RouteTarget::Builtin(BuiltinProvider::Xai),
                "grok-voice-transcribe-2.0"
            )
        );
        // Local endpoint via explicit LOCAL_STT_MODELS, local-only prefixes, and prefix override.
        assert_eq!(
            resolve_route(Some("parakeet-tdt-0.6b-v2"), def, &p).unwrap(),
            (RouteTarget::Custom("local".into()), "parakeet-tdt-0.6b-v2")
        );
        assert_eq!(
            resolve_route(Some("Systran/faster-whisper-large-v3"), def, &p).unwrap(),
            (
                RouteTarget::Custom("local".into()),
                "Systran/faster-whisper-large-v3"
            )
        );
        assert_eq!(
            resolve_route(Some("local/whisper-large-v3-turbo"), def, &p).unwrap(),
            (
                RouteTarget::Custom("local".into()),
                "whisper-large-v3-turbo"
            )
        );
        // Arbitrary named endpoints via explicit models list or <name>/<model> prefix.
        assert_eq!(
            resolve_route(Some("whisper-v3-turbo"), def, &p).unwrap(),
            (RouteTarget::Custom("fireworks".into()), "whisper-v3-turbo")
        );
        assert_eq!(
            resolve_route(Some("fireworks/whisper-v3"), def, &p).unwrap(),
            (RouteTarget::Custom("fireworks".into()), "whisper-v3")
        );
        assert_eq!(
            resolve_route(Some("dgx-spark/voxtral-mini-3b"), def, &p).unwrap(),
            (RouteTarget::Custom("dgx-spark".into()), "voxtral-mini-3b")
        );
        // Explicit built-in prefix overrides generic placeholders like whisper-1.
        assert_eq!(
            resolve_route(Some("openai/whisper-1"), def, &p).unwrap(),
            (RouteTarget::Builtin(BuiltinProvider::OpenAi), "whisper-1")
        );
        // Unprefixed whisper-1 and omitted model fall back to DEFAULT_STT_MODEL.
        assert_eq!(
            resolve_route(Some("whisper-1"), def, &p).unwrap(),
            (RouteTarget::Builtin(BuiltinProvider::Mistral), def)
        );
        assert_eq!(
            resolve_route(None, def, &p).unwrap(),
            (RouteTarget::Builtin(BuiltinProvider::Mistral), def)
        );

        let mistral_only = Providers::from_map(&env_map(&[("MISTRAL_API_KEY", "k")]));
        assert!(resolve_route(Some("gpt-transcribe"), def, &mistral_only).is_err());
        assert!(resolve_route(Some("parakeet-tdt-0.6b-v2"), def, &mistral_only).is_err());
    }

    #[test]
    fn builds_deepgram_url_and_parses_response() {
        let vocab = vec!["Hugging Face".to_string(), "vLLM".to_string()];
        assert_eq!(
            build_deepgram_url(DEFAULT_DEEPGRAM_URL, "nova-3", Some("en"), &vocab),
            "https://api.deepgram.com/v1/listen?model=nova-3&smart_format=true&language=en&keyterm=Hugging%20Face&keyterm=vLLM"
        );
        // nova-2 does not support keyterm.
        assert_eq!(
            build_deepgram_url(DEFAULT_DEEPGRAM_URL, "nova-2", None, &vocab),
            "https://api.deepgram.com/v1/listen?model=nova-2&smart_format=true"
        );

        let body = r#"{"results":{"channels":[{"detected_language":"en","alternatives":[{"transcript":"hello world"}]}]}}"#;
        assert_eq!(
            parse_upstream_response(&RouteTarget::Builtin(BuiltinProvider::Deepgram), body)
                .unwrap(),
            TranscriptionResponse {
                text: "hello world".into(),
                language: Some("en".into()),
            }
        );
    }

    #[test]
    fn builds_elevenlabs_and_openai_multipart_and_parses_response() {
        let file = UploadedFile {
            filename: "clip.wav".into(),
            content_type: "audio/wav".into(),
            data: b"WAVDATA".to_vec(),
        };
        let vocab = vec!["NixOS".to_string(), "Hugging Face".to_string()];

        let el_body = String::from_utf8(build_upstream_multipart(
            &RouteTarget::Builtin(BuiltinProvider::ElevenLabs),
            "b1",
            "scribe_v2",
            Some("en"),
            None,
            &vocab,
            &file,
        ))
        .unwrap();
        assert!(el_body.contains("name=\"model_id\"\r\n\r\nscribe_v2"));
        assert!(el_body.contains("name=\"language_code\"\r\n\r\nen"));
        assert!(el_body.contains("name=\"keyterms\"\r\n\r\nNixOS"));
        assert!(el_body.contains("name=\"keyterms\"\r\n\r\nHugging Face"));

        let el_v1_body = String::from_utf8(build_upstream_multipart(
            &RouteTarget::Builtin(BuiltinProvider::ElevenLabs),
            "b1",
            "scribe_v1",
            None,
            None,
            &vocab,
            &file,
        ))
        .unwrap();
        assert!(!el_v1_body.contains("name=\"keyterms\""));

        assert_eq!(
            parse_upstream_response(
                &RouteTarget::Builtin(BuiltinProvider::ElevenLabs),
                r#"{"text":"hi there","language_code":"en"}"#
            )
            .unwrap(),
            TranscriptionResponse {
                text: "hi there".into(),
                language: Some("en".into()),
            }
        );

        let openai_body = String::from_utf8(build_upstream_multipart(
            &RouteTarget::Builtin(BuiltinProvider::OpenAi),
            "b1",
            "gpt-transcribe",
            Some("en"),
            Some("Technical context"),
            &vocab,
            &file,
        ))
        .unwrap();
        assert!(openai_body.contains("name=\"model\"\r\n\r\ngpt-transcribe"));
        assert!(
            openai_body.contains("name=\"prompt\"\r\n\r\nTechnical context, NixOS, Hugging Face")
        );
    }

    #[test]
    fn parses_vocabulary_from_file_and_env() {
        let file = "# comment\n\nNixOS\nHugging Face\nRust\n";
        let env = "Rust, Tailscale, , vLLM";
        assert_eq!(
            parse_vocabulary(Some(file), Some(env)),
            vec!["NixOS", "Hugging Face", "Rust", "Tailscale", "vLLM"]
        );

        let many: String = (0..150)
            .map(|i| format!("term{i}"))
            .collect::<Vec<_>>()
            .join(",");
        assert_eq!(
            parse_vocabulary(None, Some(&many)).len(),
            MAX_VOCABULARY_TERMS
        );
    }

    #[test]
    fn extracts_quoted_and_unquoted_boundary() {
        assert_eq!(
            extract_boundary("multipart/form-data; boundary=abc123").as_deref(),
            Some("abc123")
        );
        assert_eq!(
            extract_boundary("multipart/form-data; charset=utf-8; boundary=\"xyz-9\"").as_deref(),
            Some("xyz-9")
        );
        assert_eq!(extract_boundary("application/json"), None);
    }

    #[test]
    fn parses_multipart_fields_and_binary_audio() {
        let body = concat!(
            "--b123\r\n",
            "Content-Disposition: form-data; name=\"model\"\r\n\r\n",
            "voxtral-small-transcribe-3-1\r\n",
            "--b123\r\n",
            "Content-Disposition: form-data; name=\"language\"\r\n\r\n",
            "en\r\n",
            "--b123\r\n",
            "Content-Disposition: form-data; name=\"prompt\"\r\n\r\n",
            "custom prompt\r\n",
            "--b123\r\n",
            "Content-Disposition: form-data; name=\"file\"; filename=\"clip.wav\"\r\n",
            "Content-Type: audio/wav\r\n\r\n",
            "RIFF\x00\x01\x02WAVE\r\n",
            "--b123--\r\n"
        )
        .as_bytes();

        let form = parse_multipart(body, "b123").expect("valid multipart");
        assert_eq!(form.model.as_deref(), Some("voxtral-small-transcribe-3-1"));
        assert_eq!(form.language.as_deref(), Some("en"));
        assert_eq!(form.prompt.as_deref(), Some("custom prompt"));
        let file = form.file.expect("file present");
        assert_eq!(file.filename, "clip.wav");
        assert_eq!(file.content_type, "audio/wav");
        assert_eq!(file.data, b"RIFF\x00\x01\x02WAVE");
    }

    #[test]
    fn normalizes_language() {
        assert_eq!(normalize_language(None), None);
        assert_eq!(normalize_language(Some("")), None);
        assert_eq!(normalize_language(Some("auto")), None);
        assert_eq!(normalize_language(Some("en")).as_deref(), Some("en"));
    }

    #[test]
    fn detects_silent_pcm16_wav() {
        assert!(is_silent_pcm16_wav(&make_pcm16_wav(&[0, 5, -10, 127])));
        assert!(!is_silent_pcm16_wav(&make_pcm16_wav(&[0, 128, 0])));
        assert!(!is_silent_pcm16_wav(&make_pcm16_wav(&[0, -1000, 0])));
        assert!(!is_silent_pcm16_wav(b"not a wav"));
    }

    #[test]
    fn lists_only_configured_providers_and_prefixes_colliding_custom_models() {
        let subset = Providers::from_map(&env_map(&[
            ("MISTRAL_API_KEY", "k"),
            ("GROQ_API_KEY", "k"),
            ("LOCAL_STT_URL", "http://127.0.0.1:8000/v1"),
            ("LOCAL_STT_MODELS", "parakeet-tdt-0.6b-v2"),
            ("STT_ENDPOINT_SPARK_URL", "http://spark:8000/v1"),
        ]));
        let mut discovered = BTreeMap::new();
        discovered.insert(
            "local".to_string(),
            vec![
                "Systran/faster-whisper-large-v3".to_string(),
                "whisper-large-v3-turbo".to_string(),
                "custom-local-stt".to_string(),
            ],
        );
        discovered.insert(
            "spark".to_string(),
            vec!["voxtral-mini-3b".to_string(), "my-whisper".to_string()],
        );

        let parsed: serde_json::Value =
            serde_json::from_str(&models_list_json(MISTRAL_MODELS[0], &subset, &discovered))
                .expect("valid json");
        assert_eq!(parsed["object"], "list");
        let ids: Vec<&str> = parsed["data"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m["id"].as_str().unwrap())
            .collect();
        assert_eq!(
            ids,
            vec![
                "voxtral-small-transcribe-3-1",
                "voxtral-mini-transcribe-3-1",
                "whisper-large-v3-turbo",
                "whisper-large-v3",
                "parakeet-tdt-0.6b-v2",
                "Systran/faster-whisper-large-v3",
                "local/whisper-large-v3-turbo",
                "local/custom-local-stt",
                "spark/voxtral-mini-3b",
                "spark/my-whisper",
            ]
        );
        // Every advertised model ID resolves cleanly to its owning endpoint.
        for id in ids {
            assert!(resolve_route(Some(id), MISTRAL_MODELS[0], &subset).is_ok());
        }
    }

    #[test]
    fn discovers_models_from_custom_http_endpoint() {
        let server = Server::http("127.0.0.1:0").expect("bind ephemeral port");
        let addr = server.server_addr().to_ip().expect("tcp addr");
        let handle = std::thread::spawn(move || {
            if let Ok(req) = server.recv() {
                let header = Header::from_bytes("Content-Type", "application/json").unwrap();
                let body = r#"{"object":"list","data":[{"id":"Systran/faster-whisper-large-v3"},{"id":"my-stt"}]}"#;
                let _ = req.respond(Response::from_string(body).with_header(header));
            }
        });

        let providers = Providers::from_map(&env_map(&[(
            "STT_ENDPOINT_SPARK_URL",
            &format!("http://{addr}/v1"),
        )]));
        let agent = ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(2)))
            .build()
            .into();

        let discovered = discover_custom_models(&agent, &providers);
        assert_eq!(
            discovered.get("spark").map(Vec::as_slice),
            Some(
                &[
                    "Systran/faster-whisper-large-v3".to_string(),
                    "my-stt".to_string()
                ][..]
            )
        );
        handle.join().unwrap();
    }
}
