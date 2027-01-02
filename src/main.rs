use std::collections::BTreeMap;
use std::env;
use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::io::{self, Read, Write as _};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};

const MAX_BODY_BYTES: usize = 30 * 1024 * 1024;
const MAX_VOCABULARY_TERMS: usize = 100;
const SILENCE_PEAK_THRESHOLD: i32 = 128;
const UPSTREAM_TIMEOUT: Duration = Duration::from_secs(60);
const DISCOVERY_TIMEOUT: Duration = Duration::from_secs(2);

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
const TINYASR_MODELS: &[&str] = &["tinyasr"];
const DEFAULT_TINYASR_THREADS: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BuiltinProvider {
    Mistral,
    OpenAi,
    Groq,
    Deepgram,
    ElevenLabs,
    Xai,
    TinyAsr,
}

impl BuiltinProvider {
    const ALL: &[BuiltinProvider] = &[
        BuiltinProvider::Mistral,
        BuiltinProvider::OpenAi,
        BuiltinProvider::Groq,
        BuiltinProvider::Deepgram,
        BuiltinProvider::ElevenLabs,
        BuiltinProvider::Xai,
        BuiltinProvider::TinyAsr,
    ];

    fn from_prefix(prefix: &str) -> Option<Self> {
        match prefix.to_ascii_lowercase().as_str() {
            "mistral" => Some(BuiltinProvider::Mistral),
            "openai" => Some(BuiltinProvider::OpenAi),
            "groq" => Some(BuiltinProvider::Groq),
            "deepgram" => Some(BuiltinProvider::Deepgram),
            "elevenlabs" => Some(BuiltinProvider::ElevenLabs),
            "xai" => Some(BuiltinProvider::Xai),
            "tinyasr" => Some(BuiltinProvider::TinyAsr),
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
            BuiltinProvider::TinyAsr => "tinyasr",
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
            BuiltinProvider::TinyAsr => "TinyASR",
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
            BuiltinProvider::TinyAsr => TINYASR_MODELS,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum RouteTarget {
    Builtin(BuiltinProvider),
    Custom(String),
}

impl RouteTarget {
    fn owned_by(&self) -> &str {
        match self {
            RouteTarget::Builtin(p) => p.owned_by(),
            RouteTarget::Custom(name) => name.as_str(),
        }
    }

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

struct TinyAsrEngine {
    models: tinyasr::Models,
    default_lang: String,
    beam: usize,
}

#[derive(Default)]
struct Providers {
    mistral: Option<ProviderConfig>,
    openai: Option<ProviderConfig>,
    groq: Option<ProviderConfig>,
    deepgram: Option<ProviderConfig>,
    elevenlabs: Option<ProviderConfig>,
    xai: Option<ProviderConfig>,
    tinyasr_enabled: bool,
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

        let tinyasr_enabled =
            get_var("TINYASR_MODEL_PATH").is_some() && get_var("TINYASR_VAD_PATH").is_some();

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
            tinyasr_enabled,
            custom,
        }
    }

    fn has_builtin(&self, provider: BuiltinProvider) -> bool {
        match provider {
            BuiltinProvider::TinyAsr => self.tinyasr_enabled,
            other => self.get_builtin(other).is_some(),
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
            BuiltinProvider::TinyAsr => None,
        }
    }

    fn has_target(&self, target: &RouteTarget) -> bool {
        match target {
            RouteTarget::Builtin(p) => self.has_builtin(*p),
            RouteTarget::Custom(name) => self.custom.contains_key(name),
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
            .filter(|&p| self.has_builtin(p))
            .map(|p| p.owned_by().to_string())
            .collect();
        names.extend(self.custom.keys().cloned());
        names
    }

    fn default_model(&self) -> Option<String> {
        for &p in BuiltinProvider::ALL {
            if self.has_builtin(p) {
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

const ARCHIVE_SCHEMA_SQL: &str = "
CREATE TABLE IF NOT EXISTS transcriptions (
    id TEXT PRIMARY KEY,
    timestamp TEXT NOT NULL,
    timestamp_ms INTEGER NOT NULL,
    date TEXT NOT NULL,
    status TEXT NOT NULL,
    audio_file TEXT NOT NULL,
    metadata_file TEXT NOT NULL,
    audio_bytes INTEGER NOT NULL,
    audio_duration_ms INTEGER,
    content_type TEXT NOT NULL,
    original_filename TEXT NOT NULL,
    provider TEXT,
    requested_model TEXT,
    resolved_model TEXT,
    requested_language TEXT,
    detected_language TEXT,
    prompt TEXT,
    response_format TEXT NOT NULL,
    latency_ms INTEGER NOT NULL,
    text TEXT,
    word_count INTEGER,
    error TEXT
);

CREATE INDEX IF NOT EXISTS idx_transcriptions_timestamp_ms
    ON transcriptions (timestamp_ms);
CREATE INDEX IF NOT EXISTS idx_transcriptions_date
    ON transcriptions (date);
CREATE INDEX IF NOT EXISTS idx_transcriptions_status
    ON transcriptions (status);
CREATE INDEX IF NOT EXISTS idx_transcriptions_provider_model
    ON transcriptions (provider, resolved_model);

CREATE VIRTUAL TABLE IF NOT EXISTS transcriptions_fts USING fts5(
    id UNINDEXED,
    text,
    prompt,
    error,
    content='transcriptions',
    content_rowid='rowid'
);

CREATE TRIGGER IF NOT EXISTS transcriptions_ai AFTER INSERT ON transcriptions BEGIN
    INSERT INTO transcriptions_fts(rowid, id, text, prompt, error)
    VALUES (new.rowid, new.id, new.text, new.prompt, new.error);
END;

CREATE TRIGGER IF NOT EXISTS transcriptions_ad AFTER DELETE ON transcriptions BEGIN
    INSERT INTO transcriptions_fts(transcriptions_fts, rowid, id, text, prompt, error)
    VALUES ('delete', old.rowid, old.id, old.text, old.prompt, old.error);
END;

CREATE TRIGGER IF NOT EXISTS transcriptions_au AFTER UPDATE ON transcriptions BEGIN
    INSERT INTO transcriptions_fts(transcriptions_fts, rowid, id, text, prompt, error)
    VALUES ('delete', old.rowid, old.id, old.text, old.prompt, old.error);
    INSERT INTO transcriptions_fts(rowid, id, text, prompt, error)
    VALUES (new.rowid, new.id, new.text, new.prompt, new.error);
END;
";

struct ArchiveConfig {
    dir: PathBuf,
    include_silence: bool,
    db: Mutex<Connection>,
    seq: AtomicU64,
}

impl ArchiveConfig {
    fn open(dir: PathBuf, include_silence: bool) -> io::Result<Self> {
        fs::create_dir_all(&dir)?;
        let db_path = dir.join("transcriptions.db");
        let conn = Connection::open(&db_path).map_err(io::Error::other)?;
        // Rollback journal (DELETE) lets read-only users query the DB directly
        // without needing write permission to create WAL -shm files.
        conn.pragma_update(None, "journal_mode", "DELETE")
            .map_err(io::Error::other)?;
        conn.pragma_update(None, "synchronous", "NORMAL")
            .map_err(io::Error::other)?;
        conn.busy_timeout(Duration::from_secs(5))
            .map_err(io::Error::other)?;
        conn.execute_batch(ARCHIVE_SCHEMA_SQL)
            .map_err(io::Error::other)?;
        Ok(Self {
            dir,
            include_silence,
            db: Mutex::new(conn),
            seq: AtomicU64::new(0),
        })
    }

    fn insert_record(&self, date: &str, record: &ArchiveRecord) -> io::Result<()> {
        let conn = self
            .db
            .lock()
            .map_err(|_| io::Error::other("Archive SQLite mutex poisoned"))?;
        let word_count = record
            .text
            .as_deref()
            .map(|t| t.split_whitespace().count() as i64);
        conn.execute(
            "INSERT INTO transcriptions (
                id, timestamp, timestamp_ms, date, status, audio_file, metadata_file,
                audio_bytes, audio_duration_ms, content_type, original_filename,
                provider, requested_model, resolved_model, requested_language,
                detected_language, prompt, response_format, latency_ms, text,
                word_count, error
            ) VALUES (
                ?1, ?2, ?3, ?4, ?5, ?6, ?7,
                ?8, ?9, ?10, ?11,
                ?12, ?13, ?14, ?15,
                ?16, ?17, ?18, ?19, ?20,
                ?21, ?22
            )",
            params![
                &record.id,
                &record.timestamp,
                record.timestamp_ms as i64,
                date,
                &record.status,
                &record.audio_file,
                &record.metadata_file,
                record.audio_bytes as i64,
                record.audio_duration_ms.map(|d| d as i64),
                &record.content_type,
                &record.original_filename,
                &record.provider,
                &record.requested_model,
                &record.resolved_model,
                &record.requested_language,
                &record.detected_language,
                &record.prompt,
                &record.response_format,
                record.latency_ms as i64,
                &record.text,
                word_count,
                &record.error,
            ],
        )
        .map_err(io::Error::other)?;
        Ok(())
    }
}

struct Config {
    listen: String,
    default_model: String,
    providers: Providers,
    tinyasr: Option<TinyAsrEngine>,
    vocabulary: Vec<String>,
    archive: Option<ArchiveConfig>,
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

#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
struct ArchiveRecord {
    id: String,
    timestamp: String,
    timestamp_ms: u64,
    status: String,
    audio_file: String,
    metadata_file: String,
    audio_bytes: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    audio_duration_ms: Option<u64>,
    content_type: String,
    original_filename: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    provider: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    requested_model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    resolved_model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    requested_language: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    detected_language: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    prompt: Option<String>,
    response_format: String,
    latency_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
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

fn read_bool_env(name: &str) -> bool {
    read_non_empty_env(name)
        .is_some_and(|v| matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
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

fn load_tinyasr_from_env() -> Option<TinyAsrEngine> {
    let model_path = read_non_empty_env("TINYASR_MODEL_PATH")?;
    let vad_path = read_non_empty_env("TINYASR_VAD_PATH").unwrap_or_else(|| {
        eprintln!("TINYASR_MODEL_PATH is set but TINYASR_VAD_PATH is missing");
        std::process::exit(1);
    });

    let mut models = tinyasr::Models::load_file(&model_path, &vad_path).unwrap_or_else(|err| {
        eprintln!("Failed loading TinyASR model ({model_path}, {vad_path}): {err}");
        std::process::exit(1);
    });

    if let Some(par_path) = read_non_empty_env("TINYASR_PAR_PATH") {
        models
            .set_para_file(Some(Path::new(&par_path)))
            .unwrap_or_else(|err| {
                eprintln!("Failed loading TinyASR paragraph model ({par_path}): {err}");
                std::process::exit(1);
            });
    }

    let threads = read_non_empty_env("TINYASR_THREADS")
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n >= 1)
        .unwrap_or(DEFAULT_TINYASR_THREADS);
    models.set_threads(threads);

    let beam = read_non_empty_env("TINYASR_BEAM")
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n >= 1)
        .unwrap_or(tinyasr::DEFAULT_BEAM);

    let langs = models.langs();
    let default_lang = read_non_empty_env("TINYASR_DEFAULT_LANG")
        .filter(|requested| langs.iter().any(|l| l.eq_ignore_ascii_case(requested)))
        .or_else(|| {
            langs
                .iter()
                .find(|l| l.eq_ignore_ascii_case("en"))
                .map(|l| (*l).to_string())
        })
        .or_else(|| langs.first().map(|l| (*l).to_string()))
        .unwrap_or_else(|| "en".to_string());

    eprintln!(
        "Loaded TinyASR ({model_path}, langs: [{}], default_lang: {default_lang}, threads: {threads}, beam: {beam})",
        langs.join(", "),
    );

    Some(TinyAsrEngine {
        models,
        default_lang,
        beam,
    })
}

fn main() {
    let tinyasr = load_tinyasr_from_env();
    let providers = Providers::from_env();
    let configured = providers.configured_names();

    if configured.is_empty() {
        eprintln!(
            "No STT providers configured (set one or more of MISTRAL_API_KEY, OPENAI_API_KEY, GROQ_API_KEY, DEEPGRAM_API_KEY, ELEVENLABS_API_KEY, XAI_API_KEY, TINYASR_MODEL_PATH+TINYASR_VAD_PATH, LOCAL_STT_URL, or STT_ENDPOINT_<NAME>_URL)"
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

    let archive = read_non_empty_env("STT_ARCHIVE_DIR").map(|raw_dir| {
        let dir = PathBuf::from(raw_dir);
        ArchiveConfig::open(dir.clone(), read_bool_env("STT_ARCHIVE_INCLUDE_SILENCE"))
            .unwrap_or_else(|err| {
                eprintln!(
                    "Failed initializing STT_ARCHIVE_DIR ({}): {err}",
                    dir.display()
                );
                std::process::exit(1);
            })
    });

    let listen = format!("{host}:{port}");
    let config = Config {
        listen: listen.clone(),
        default_model,
        providers,
        tinyasr,
        vocabulary,
        archive,
    };

    let server = Server::http(&config.listen).unwrap_or_else(|err| {
        eprintln!("Failed to bind {}: {err}", config.listen);
        std::process::exit(1);
    });
    let archive_desc = config
        .archive
        .as_ref()
        .map(|a| format!(", archive: {}", a.dir.display()))
        .unwrap_or_default();
    eprintln!(
        "whisper-proxy listening on http://{} (default: {}, providers: [{}], vocabulary: {} terms{})",
        config.listen,
        config.default_model,
        configured.join(", "),
        config.vocabulary.len(),
        archive_desc,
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
    } else if raw == "tinyasr" || raw.starts_with("tinyasr-") {
        Some((RouteTarget::Builtin(BuiltinProvider::TinyAsr), raw))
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

    if !providers.has_target(&target) {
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
            let discovered = discover_custom_models(&cfg.providers);
            let body = models_list_json(&cfg.default_model, &cfg.providers, &discovered);
            respond_json(req, 200, &body);
        }
        (Method::Post, "/v1/audio/transcriptions") => handle_transcription(req, cfg),
        _ => respond_error(req, 404, "Not found"),
    }
}

fn discover_endpoint_models(endpoint: &CustomEndpoint) -> Vec<String> {
    let Some(models_url) = endpoint.models_url.as_deref() else {
        return Vec::new();
    };

    let req = bitreq::get(models_url)
        .with_header("Accept", "application/json")
        .with_timeout(DISCOVERY_TIMEOUT);
    let req = match endpoint.endpoint.api_key.as_deref() {
        Some(key) => req.with_header("Authorization", format!("Bearer {key}")),
        None => req,
    };

    let res = match req.send() {
        Ok(res) if (200..300).contains(&res.status_code) => res,
        _ => return Vec::new(),
    };
    let Ok(text) = res.as_str() else {
        return Vec::new();
    };
    let Ok(parsed) = serde_json::from_str::<UpstreamModelsList>(text) else {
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

fn discover_custom_models(providers: &Providers) -> BTreeMap<String, Vec<String>> {
    let mut out = BTreeMap::new();
    for (name, ep) in &providers.custom {
        let ids = discover_endpoint_models(ep);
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
        && providers.has_target(&target)
    {
        let owner = match &target {
            RouteTarget::Builtin(p) => p.owned_by(),
            RouteTarget::Custom(name) => name.as_str(),
        };
        push_unique(default_model, owner);
    }
    for &provider in BuiltinProvider::ALL {
        if providers.has_builtin(provider) {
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

    let started_at = Instant::now();
    let response_format = form
        .response_format
        .as_deref()
        .unwrap_or("json")
        .trim()
        .to_ascii_lowercase();
    let requested_model = form
        .model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let language = normalize_language(form.language.as_deref());
    let prompt = form
        .prompt
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());

    // Short-circuit pure silence before calling upstream so vocabulary biasing
    // terms cannot be hallucinated on silent clips.
    if is_silent_pcm16_wav(&file.data) {
        let archive_id = cfg
            .archive
            .as_ref()
            .filter(|a| a.include_silence)
            .and_then(|archive| {
                archive_transcription(
                    archive,
                    ArchiveInput {
                        file: &file,
                        status: "silent",
                        provider: None,
                        requested_model,
                        resolved_model: None,
                        requested_language: language.as_deref(),
                        detected_language: None,
                        prompt,
                        response_format: &response_format,
                        latency_ms: started_at.elapsed().as_millis() as u64,
                        text: Some(""),
                        error: None,
                    },
                )
                .map_err(|err| eprintln!("Failed archiving silent clip: {err}"))
                .ok()
            });
        if response_format == "text" {
            respond_text_with_id(req, "", archive_id.as_deref());
        } else {
            respond_json_with_id(req, 200, r#"{"text":""}"#, archive_id.as_deref());
        }
        return;
    }

    let (target, model) = match resolve_route(requested_model, &cfg.default_model, &cfg.providers) {
        Ok(route) => route,
        Err(msg) => {
            let archive_id = maybe_archive(
                cfg.archive.as_ref(),
                ArchiveInput {
                    file: &file,
                    status: "error",
                    provider: None,
                    requested_model,
                    resolved_model: None,
                    requested_language: language.as_deref(),
                    detected_language: None,
                    prompt,
                    response_format: &response_format,
                    latency_ms: started_at.elapsed().as_millis() as u64,
                    text: None,
                    error: Some(&msg),
                },
            );
            respond_error_with_id(req, 400, &msg, archive_id.as_deref());
            return;
        }
    };

    let result = execute_transcription(cfg, &target, model, language.as_deref(), prompt, &file);
    let latency_ms = started_at.elapsed().as_millis() as u64;

    match result {
        Ok(out) => {
            let archive_id = maybe_archive(
                cfg.archive.as_ref(),
                ArchiveInput {
                    file: &file,
                    status: "ok",
                    provider: Some(target.owned_by()),
                    requested_model,
                    resolved_model: Some(model),
                    requested_language: language.as_deref(),
                    detected_language: out.language.as_deref(),
                    prompt,
                    response_format: &response_format,
                    latency_ms,
                    text: Some(&out.text),
                    error: None,
                },
            );
            if response_format == "text" {
                respond_text_with_id(req, &out.text, archive_id.as_deref());
            } else {
                let json =
                    serde_json::to_string(&out).unwrap_or_else(|_| r#"{"text":""}"#.to_string());
                respond_json_with_id(req, 200, &json, archive_id.as_deref());
            }
        }
        Err((status, msg)) => {
            let archive_id = maybe_archive(
                cfg.archive.as_ref(),
                ArchiveInput {
                    file: &file,
                    status: "error",
                    provider: Some(target.owned_by()),
                    requested_model,
                    resolved_model: Some(model),
                    requested_language: language.as_deref(),
                    detected_language: None,
                    prompt,
                    response_format: &response_format,
                    latency_ms,
                    text: None,
                    error: Some(&msg),
                },
            );
            respond_error_with_id(req, status, &msg, archive_id.as_deref());
        }
    }
}

fn execute_transcription(
    cfg: &Config,
    target: &RouteTarget,
    model: &str,
    language: Option<&str>,
    prompt: Option<&str>,
    file: &UploadedFile,
) -> Result<TranscriptionResponse, (u16, String)> {
    if matches!(target, RouteTarget::Builtin(BuiltinProvider::TinyAsr)) {
        let Some(engine) = cfg.tinyasr.as_ref() else {
            return Err((500, "TinyASR engine is not loaded".to_string()));
        };
        return transcribe_tinyasr(engine, &file.data, language, prompt, &cfg.vocabulary);
    }

    let provider_cfg = cfg.providers.get(target).expect("checked by resolve_route");

    let upstream_res = send_upstream_request(
        target,
        provider_cfg,
        model,
        language,
        prompt,
        &cfg.vocabulary,
        file,
    )
    .map_err(|err| {
        eprintln!("{} STT request failed: {err}", target.label());
        (502, "Upstream STT request failed".to_string())
    })?;

    let status = u16::try_from(upstream_res.status_code).unwrap_or(502);
    let upstream_text = upstream_res.as_str().map_err(|err| {
        eprintln!("Failed reading {} STT response: {err}", target.label());
        (502, "Failed reading upstream STT response".to_string())
    })?;

    if !(200..300).contains(&status) {
        let preview: String = upstream_text.chars().take(200).collect();
        eprintln!("{} STT failed: HTTP {status} {preview}", target.label());
        return Err((status, format!("Upstream STT error (HTTP {status})")));
    }

    parse_upstream_response(target, upstream_text).map_err(|err| {
        eprintln!("Failed parsing {} STT JSON: {err}", target.label());
        (502, "Invalid JSON from upstream STT".to_string())
    })
}

#[allow(clippy::too_many_arguments)]
fn send_upstream_request(
    target: &RouteTarget,
    provider_cfg: &ProviderConfig,
    model: &str,
    language: Option<&str>,
    prompt: Option<&str>,
    vocabulary: &[String],
    file: &UploadedFile,
) -> Result<bitreq::Response, bitreq::Error> {
    if matches!(target, RouteTarget::Builtin(BuiltinProvider::Deepgram)) {
        let url = build_deepgram_url(&provider_cfg.url, model, language, vocabulary);
        let req = bitreq::post(&url)
            .with_timeout(UPSTREAM_TIMEOUT)
            .with_header("Content-Type", sanitize_header_value(&file.content_type))
            .with_body(file.data.as_slice());
        let req = match provider_cfg.api_key.as_deref() {
            Some(key) => req.with_header("Authorization", format!("Token {key}")),
            None => req,
        };
        return req.send();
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

    let req = bitreq::post(&provider_cfg.url)
        .with_timeout(UPSTREAM_TIMEOUT)
        .with_header(
            "Content-Type",
            format!("multipart/form-data; boundary={out_boundary}"),
        )
        .with_body(out_body);
    let req = match (target, provider_cfg.api_key.as_deref()) {
        (RouteTarget::Builtin(BuiltinProvider::ElevenLabs), Some(key)) => {
            req.with_header("xi-api-key", key)
        }
        (_, Some(key)) => req.with_header("Authorization", format!("Bearer {key}")),
        (_, None) => req,
    };
    req.send()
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

struct ArchiveInput<'a> {
    file: &'a UploadedFile,
    status: &'a str,
    provider: Option<&'a str>,
    requested_model: Option<&'a str>,
    resolved_model: Option<&'a str>,
    requested_language: Option<&'a str>,
    detected_language: Option<&'a str>,
    prompt: Option<&'a str>,
    response_format: &'a str,
    latency_ms: u64,
    text: Option<&'a str>,
    error: Option<&'a str>,
}

fn maybe_archive(archive: Option<&ArchiveConfig>, input: ArchiveInput<'_>) -> Option<String> {
    let archive = archive?;
    match archive_transcription(archive, input) {
        Ok(id) => Some(id),
        Err(err) => {
            eprintln!(
                "Failed archiving transcription to {}: {err}",
                archive.dir.display()
            );
            None
        }
    }
}

/// Converts Unix epoch milliseconds into `(year, month, day, hour, min, sec, millis)` in UTC.
fn utc_datetime_parts(timestamp_ms: u64) -> (i64, u32, u32, u32, u32, u32, u32) {
    let total_secs = timestamp_ms / 1000;
    let millis = (timestamp_ms % 1000) as u32;
    let days = (total_secs / 86_400) as i64;
    let secs_of_day = (total_secs % 86_400) as u32;
    let hour = secs_of_day / 3600;
    let min = (secs_of_day % 3600) / 60;
    let sec = secs_of_day % 60;

    // Howard Hinnant's civil_from_days (days since 1970-01-01).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);

    (year, m as u32, d as u32, hour, min, sec, millis)
}

fn infer_audio_extension(filename: &str, content_type: &str, data: &[u8]) -> String {
    let base = filename.rsplit(['/', '\\']).next().unwrap_or(filename);
    if let Some((_, ext)) = base.rsplit_once('.') {
        let lower = ext.trim().to_ascii_lowercase();
        if (1..=8).contains(&lower.len()) && lower.bytes().all(|b| b.is_ascii_alphanumeric()) {
            return lower;
        }
    }

    let mime = content_type
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    let from_mime = match mime.as_str() {
        "audio/wav" | "audio/x-wav" | "audio/wave" | "audio/vnd.wave" => Some("wav"),
        "audio/mpeg" | "audio/mp3" => Some("mp3"),
        "audio/mp4" | "audio/m4a" | "audio/x-m4a" => Some("m4a"),
        "audio/ogg" | "application/ogg" => Some("ogg"),
        "audio/opus" => Some("opus"),
        "audio/webm" | "video/webm" => Some("webm"),
        "audio/flac" | "audio/x-flac" => Some("flac"),
        "audio/aac" => Some("aac"),
        "video/mp4" => Some("mp4"),
        _ => None,
    };
    if let Some(ext) = from_mime {
        return ext.to_string();
    }

    if data.len() >= 12 && &data[0..4] == b"RIFF" && &data[8..12] == b"WAVE" {
        return "wav".to_string();
    }
    if data.starts_with(b"fLaC") {
        return "flac".to_string();
    }
    if data.starts_with(b"OggS") {
        return "ogg".to_string();
    }
    if data.starts_with(b"\x1a\x45\xdf\xa3") {
        return "webm".to_string();
    }
    if data.starts_with(b"ID3") || (data.len() >= 2 && data[0] == 0xFF && (data[1] & 0xE0) == 0xE0)
    {
        return "mp3".to_string();
    }
    if data.len() >= 8 && &data[4..8] == b"ftyp" {
        return "m4a".to_string();
    }

    "bin".to_string()
}

fn wav_duration_ms(wav: &[u8]) -> Option<u64> {
    if wav.len() < 44 || &wav[0..4] != b"RIFF" || &wav[8..12] != b"WAVE" {
        return None;
    }

    let mut pos = 12;
    let mut byte_rate: Option<u32> = None;
    let mut data_len: Option<usize> = None;

    while pos + 8 <= wav.len() {
        let id = &wav[pos..pos + 4];
        let size = u32::from_le_bytes(wav[pos + 4..pos + 8].try_into().unwrap()) as usize;
        pos += 8;
        let end = pos.saturating_add(size).min(wav.len());
        let chunk = &wav[pos..end];

        if id == b"fmt " && chunk.len() >= 16 {
            let channels = u16::from_le_bytes([chunk[2], chunk[3]]) as u32;
            let sample_rate = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            let raw_byte_rate = u32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]);
            let bits_per_sample = u16::from_le_bytes([chunk[14], chunk[15]]) as u32;
            let computed = sample_rate
                .saturating_mul(channels)
                .saturating_mul(bits_per_sample / 8);
            byte_rate = (raw_byte_rate > 0)
                .then_some(raw_byte_rate)
                .or((computed > 0).then_some(computed));
        } else if id == b"data" {
            data_len = Some(chunk.len());
            break;
        }

        pos = end.saturating_add(size & 1);
    }

    let rate = byte_rate? as u128;
    let bytes = data_len? as u128;
    Some(((bytes * 1000) / rate) as u64)
}

fn archive_transcription_at(
    archive: &ArchiveConfig,
    timestamp_ms: u64,
    input: ArchiveInput<'_>,
) -> io::Result<String> {
    let (year, month, day, hour, min, sec, millis) = utc_datetime_parts(timestamp_ms);
    let date_dir = format!("{year:04}-{month:02}-{day:02}");
    let timestamp =
        format!("{year:04}-{month:02}-{day:02}T{hour:02}:{min:02}:{sec:02}.{millis:03}Z");
    let id_prefix = format!("{year:04}{month:02}{day:02}T{hour:02}{min:02}{sec:02}.{millis:03}Z");

    let day_path = archive.dir.join(&date_dir);
    fs::create_dir_all(&day_path)?;

    let ext = infer_audio_extension(
        &input.file.filename,
        &input.file.content_type,
        &input.file.data,
    );

    let mut chosen: Option<(String, String)> = None;
    for _ in 0..1000 {
        let seq = archive.seq.fetch_add(1, Ordering::Relaxed) + 1;
        let id = format!("{id_prefix}-{seq:04}");
        let audio_rel = format!("{date_dir}/{id}.{ext}");
        let audio_abs = archive.dir.join(&audio_rel);
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&audio_abs)
        {
            Ok(mut f) => {
                f.write_all(&input.file.data)?;
                chosen = Some((id, audio_rel));
                break;
            }
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(err),
        }
    }

    let (id, audio_file) = chosen.ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::AlreadyExists,
            "Exhausted archive ID attempts for timestamp",
        )
    })?;

    let metadata_file = format!("{date_dir}/{id}.json");
    let record = ArchiveRecord {
        id: id.clone(),
        timestamp,
        timestamp_ms,
        status: input.status.to_string(),
        audio_file,
        metadata_file: metadata_file.clone(),
        audio_bytes: input.file.data.len(),
        audio_duration_ms: wav_duration_ms(&input.file.data),
        content_type: input.file.content_type.clone(),
        original_filename: input.file.filename.clone(),
        provider: input.provider.map(str::to_string),
        requested_model: input.requested_model.map(str::to_string),
        resolved_model: input.resolved_model.map(str::to_string),
        requested_language: input.requested_language.map(str::to_string),
        detected_language: input.detected_language.map(str::to_string),
        prompt: input.prompt.map(str::to_string),
        response_format: input.response_format.to_string(),
        latency_ms: input.latency_ms,
        text: input.text.map(str::to_string),
        error: input.error.map(str::to_string),
    };

    let mut pretty = serde_json::to_string_pretty(&record).map_err(io::Error::other)?;
    pretty.push('\n');
    fs::write(archive.dir.join(&metadata_file), pretty.as_bytes())?;

    let mut jsonl_line = serde_json::to_string(&record).map_err(io::Error::other)?;
    jsonl_line.push('\n');
    let mut log_file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(archive.dir.join("transcriptions.jsonl"))?;
    log_file.write_all(jsonl_line.as_bytes())?;

    archive.insert_record(&date_dir, &record)?;

    Ok(id)
}

fn archive_transcription(archive: &ArchiveConfig, input: ArchiveInput<'_>) -> io::Result<String> {
    let timestamp_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    archive_transcription_at(archive, timestamp_ms, input)
}

fn respond_text_with_id(req: Request, body: &str, archive_id: Option<&str>) {
    let header = Header::from_bytes("Content-Type", "text/plain; charset=utf-8").unwrap();
    let mut response = Response::from_string(body)
        .with_status_code(StatusCode(200))
        .with_header(header);
    if let Some(id) = archive_id
        && let Ok(id_header) = Header::from_bytes("X-Transcription-Id", id)
    {
        response.add_header(id_header);
    }
    let _ = req.respond(response);
}

fn respond_json(req: Request, status: u16, body: &str) {
    respond_json_with_id(req, status, body, None);
}

fn respond_json_with_id(req: Request, status: u16, body: &str, archive_id: Option<&str>) {
    let header = Header::from_bytes("Content-Type", "application/json").unwrap();
    let mut response = Response::from_string(body)
        .with_status_code(StatusCode(status))
        .with_header(header);
    if let Some(id) = archive_id
        && let Ok(id_header) = Header::from_bytes("X-Transcription-Id", id)
    {
        response.add_header(id_header);
    }
    let _ = req.respond(response);
}

fn respond_error(req: Request, status: u16, message: &str) {
    respond_error_with_id(req, status, message, None);
}

fn respond_error_with_id(req: Request, status: u16, message: &str, archive_id: Option<&str>) {
    let json = serde_json::to_string(&ErrorBody {
        error: ErrorMessage { message },
    })
    .unwrap_or_else(|_| r#"{"error":{"message":"Internal error"}}"#.to_string());
    respond_json_with_id(req, status, &json, archive_id);
}

fn format_tinyasr_words(words: &[tinyasr::Word]) -> String {
    let mut out = String::new();
    for word in words {
        if !out.is_empty() && !word.join && !out.ends_with('\n') && !word.text.starts_with('\n') {
            out.push(' ');
        }
        out.push_str(&word.text);
    }
    out.trim().to_string()
}

/// Decodes a RIFF/WAVE file (PCM16 or IEEE float32, mono or multi-channel, any sample rate)
/// into 16 kHz mono f32 samples in `[-1.0, 1.0]` for TinyASR.
fn decode_wav_to_16k_mono_f32(wav: &[u8]) -> Result<Vec<f32>, &'static str> {
    if wav.len() < 44 || &wav[0..4] != b"RIFF" || &wav[8..12] != b"WAVE" {
        return Err("TinyASR requires WAV audio (RIFF/WAVE)");
    }

    let mut pos = 12;
    let mut fmt_info: Option<(u16, u16, u32, u16)> = None;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= wav.len() {
        let id = &wav[pos..pos + 4];
        let size = u32::from_le_bytes(wav[pos + 4..pos + 8].try_into().unwrap()) as usize;
        pos += 8;
        let end = pos.saturating_add(size).min(wav.len());
        let chunk = &wav[pos..end];

        if id == b"fmt " && chunk.len() >= 16 {
            let audio_format = u16::from_le_bytes([chunk[0], chunk[1]]);
            let channels = u16::from_le_bytes([chunk[2], chunk[3]]);
            let sample_rate = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            let bits_per_sample = u16::from_le_bytes([chunk[14], chunk[15]]);
            fmt_info = Some((audio_format, channels, sample_rate, bits_per_sample));
        } else if id == b"data" {
            data_slice = Some(chunk);
            break;
        }

        pos = end.saturating_add(size & 1);
    }

    let (audio_format, channels, sample_rate, bits_per_sample) =
        fmt_info.ok_or("WAV missing fmt chunk")?;
    let data = data_slice.ok_or("WAV missing data chunk")?;
    if channels == 0 || sample_rate == 0 {
        return Err("WAV has invalid channels or sample rate");
    }

    let ch = channels as usize;
    let mono: Vec<f32> = match (audio_format, bits_per_sample) {
        (1, 16) => {
            let frame_bytes = ch * 2;
            let mut out = Vec::with_capacity(data.len() / frame_bytes);
            for frame in data.chunks_exact(frame_bytes) {
                let mut sum = 0.0f32;
                for sample in frame.as_chunks::<2>().0 {
                    sum += i16::from_le_bytes(*sample) as f32 / 32768.0;
                }
                out.push(sum / ch as f32);
            }
            out
        }
        (3, 32) => {
            let frame_bytes = ch * 4;
            let mut out = Vec::with_capacity(data.len() / frame_bytes);
            for frame in data.chunks_exact(frame_bytes) {
                let mut sum = 0.0f32;
                for sample in frame.as_chunks::<4>().0 {
                    sum += f32::from_le_bytes(*sample).clamp(-1.0, 1.0);
                }
                out.push(sum / ch as f32);
            }
            out
        }
        _ => return Err("TinyASR supports only PCM16 or 32-bit float WAV audio"),
    };

    if sample_rate == tinyasr::SAMPLE_RATE || mono.is_empty() {
        return Ok(mono);
    }

    let ratio = sample_rate as f64 / tinyasr::SAMPLE_RATE as f64;
    let out_len = ((mono.len() as f64) / ratio).round().max(1.0) as usize;
    let mut resampled = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let src = i as f64 * ratio;
        let idx = src.floor() as usize;
        let frac = (src - idx as f64) as f32;
        let s0 = mono[idx.min(mono.len() - 1)];
        let s1 = mono[(idx + 1).min(mono.len() - 1)];
        resampled.push(s0 + (s1 - s0) * frac);
    }
    Ok(resampled)
}

fn transcribe_tinyasr(
    engine: &TinyAsrEngine,
    audio: &[u8],
    language: Option<&str>,
    prompt: Option<&str>,
    vocabulary: &[String],
) -> Result<TranscriptionResponse, (u16, String)> {
    let samples = decode_wav_to_16k_mono_f32(audio).map_err(|msg| (400, msg.to_string()))?;
    if samples.is_empty() {
        return Ok(TranscriptionResponse {
            text: String::new(),
            language: None,
        });
    }

    let langs = engine.models.langs();
    let selected_lang = language
        .and_then(|req_lang| {
            langs
                .iter()
                .find(|l| {
                    l.eq_ignore_ascii_case(req_lang)
                        || l.split(['-', '_'])
                            .next()
                            .is_some_and(|base| base.eq_ignore_ascii_case(req_lang))
                })
                .copied()
        })
        .unwrap_or(engine.default_lang.as_str());

    let mut tr = tinyasr::Transcription::new(&engine.models, selected_lang, engine.beam)
        .map_err(|err| (500, format!("TinyASR init failed: {err}")))?;

    let mut phrases: Vec<&str> = vocabulary.iter().map(String::as_str).collect();
    if let Some(extra) = prompt {
        for term in extra.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            if !phrases.contains(&term) {
                phrases.push(term);
            }
        }
    }
    if !phrases.is_empty() {
        tr.set_context_phrases(&phrases, tinyasr::DEFAULT_CONTEXT_SCORE);
    }

    tr.push(&samples);
    tr.finish();
    let mut words: Vec<tinyasr::Word> = Vec::new();
    for piece in tr {
        words.extend(piece);
    }

    Ok(TranscriptionResponse {
        text: format_tinyasr_words(&words),
        language: Some(selected_lang.to_string()),
    })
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
        RouteTarget::Builtin(BuiltinProvider::Deepgram | BuiltinProvider::TinyAsr) => {
            unreachable!("Deepgram and TinyASR do not use multipart HTTP")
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
            ("TINYASR_MODEL_PATH", "/models/en-ru-uk.tzf"),
            ("TINYASR_VAD_PATH", "/models/silero_vad.onnx"),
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
        assert_eq!(
            resolve_route(Some("tinyasr"), def, &p).unwrap(),
            (RouteTarget::Builtin(BuiltinProvider::TinyAsr), "tinyasr")
        );
        assert_eq!(
            resolve_route(Some("tinyasr/en"), def, &p).unwrap(),
            (RouteTarget::Builtin(BuiltinProvider::TinyAsr), "en")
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
        assert!(resolve_route(Some("tinyasr"), def, &mistral_only).is_err());
    }

    #[test]
    fn decodes_wav_and_formats_tinyasr_words() {
        let wav = make_pcm16_wav(&[0, 16384, -16384, 32767]);
        let decoded = decode_wav_to_16k_mono_f32(&wav).expect("valid pcm16 wav");
        assert_eq!(decoded.len(), 4);
        assert!((decoded[0] - 0.0).abs() < 1e-6);
        assert!((decoded[1] - 0.5).abs() < 1e-4);
        assert!((decoded[2] + 0.5).abs() < 1e-4);
        assert!(decode_wav_to_16k_mono_f32(b"not a wav").is_err());

        let words = vec![
            tinyasr::Word {
                text: "Hello".into(),
                start: 0.0,
                end: 0.2,
                join: false,
            },
            tinyasr::Word {
                text: "world.".into(),
                start: 0.2,
                end: 0.5,
                join: false,
            },
            tinyasr::Word {
                text: "\n\nNext".into(),
                start: 0.6,
                end: 0.8,
                join: false,
            },
            tinyasr::Word {
                text: "!".into(),
                start: 0.8,
                end: 0.9,
                join: true,
            },
        ];
        assert_eq!(format_tinyasr_words(&words), "Hello world.\n\nNext!");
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

        let discovered = discover_custom_models(&providers);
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

    fn temp_test_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = env::temp_dir().join(format!(
            "whisper-proxy-{label}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create temp test dir");
        dir
    }

    #[test]
    fn formats_utc_datetime_parts() {
        assert_eq!(utc_datetime_parts(0), (1970, 1, 1, 0, 0, 0, 0));
        // 2024-02-29T23:59:59.999Z (leap day)
        assert_eq!(
            utc_datetime_parts(1_709_251_199_999),
            (2024, 2, 29, 23, 59, 59, 999)
        );
        // 2000-02-29T12:34:56.789Z (century leap day)
        assert_eq!(
            utc_datetime_parts(951_827_696_789),
            (2000, 2, 29, 12, 34, 56, 789)
        );
        // 2027-01-02T11:35:12.042Z
        assert_eq!(
            utc_datetime_parts(1_798_889_712_042),
            (2027, 1, 2, 11, 35, 12, 42)
        );
    }

    #[test]
    fn infers_audio_extension_safely() {
        assert_eq!(infer_audio_extension("clip.WAV", "audio/mpeg", b""), "wav");
        assert_eq!(
            infer_audio_extension("../../etc/passwd", "audio/webm; codecs=opus", b""),
            "webm"
        );
        assert_eq!(
            infer_audio_extension(
                "blob",
                "application/octet-stream",
                b"RIFF\x00\x00\x00\x00WAVE"
            ),
            "wav"
        );
        assert_eq!(
            infer_audio_extension("bad.ext/../../x", "audio/ogg", b""),
            "ogg"
        );
        assert_eq!(
            infer_audio_extension("unknown", "application/octet-stream", b"????"),
            "bin"
        );
    }

    #[test]
    fn computes_wav_duration_ms() {
        // 16000 samples at 16 kHz mono PCM16 = 1000 ms.
        let wav = make_pcm16_wav(&vec![1000i16; 16_000]);
        assert_eq!(wav_duration_ms(&wav), Some(1000));
        assert_eq!(wav_duration_ms(b"not a wav"), None);
    }

    #[test]
    fn archives_paired_audio_sidecar_and_jsonl() {
        let dir = temp_test_dir("archive-unit");
        let archive = ArchiveConfig::open(dir.clone(), false).expect("open archive");
        let wav = make_pcm16_wav(&[0, 2000, -2000, 1500]);
        let file = UploadedFile {
            filename: "speech.wav".into(),
            content_type: "audio/wav".into(),
            data: wav.clone(),
        };

        let ts = 1_798_889_712_042u64; // 2027-01-02T11:35:12.042Z
        let id1 = archive_transcription_at(
            &archive,
            ts,
            ArchiveInput {
                file: &file,
                status: "ok",
                provider: Some("mistral"),
                requested_model: Some("whisper-1"),
                resolved_model: Some("voxtral-small-transcribe-3-1"),
                requested_language: Some("en"),
                detected_language: Some("en"),
                prompt: None,
                response_format: "json",
                latency_ms: 123,
                text: Some("hello speech therapy"),
                error: None,
            },
        )
        .expect("archive first clip");
        assert_eq!(id1, "20270102T113512.042Z-0001");

        // Second archive at the exact same millisecond gets a distinct ID even if sequence resets.
        let restarted = ArchiveConfig::open(dir.clone(), false).expect("reopen archive");
        let id2 = archive_transcription_at(
            &restarted,
            ts,
            ArchiveInput {
                file: &file,
                status: "error",
                provider: Some("mistral"),
                requested_model: Some("voxtral-small-transcribe-3-1"),
                resolved_model: Some("voxtral-small-transcribe-3-1"),
                requested_language: None,
                detected_language: None,
                prompt: None,
                response_format: "json",
                latency_ms: 45,
                text: None,
                error: Some("Upstream STT error (HTTP 503)"),
            },
        )
        .expect("archive second clip without collision");
        assert_eq!(id2, "20270102T113512.042Z-0002");

        // Verify paired audio + JSON sidecar files.
        assert_eq!(
            fs::read(dir.join("2027-01-02/20270102T113512.042Z-0001.wav")).unwrap(),
            wav
        );
        let sidecar1: ArchiveRecord = serde_json::from_str(
            &fs::read_to_string(dir.join("2027-01-02/20270102T113512.042Z-0001.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(sidecar1.id, id1);
        assert_eq!(sidecar1.timestamp, "2027-01-02T11:35:12.042Z");
        assert_eq!(sidecar1.status, "ok");
        assert_eq!(
            sidecar1.audio_file,
            "2027-01-02/20270102T113512.042Z-0001.wav"
        );
        assert_eq!(
            sidecar1.metadata_file,
            "2027-01-02/20270102T113512.042Z-0001.json"
        );
        assert_eq!(sidecar1.text.as_deref(), Some("hello speech therapy"));
        assert_eq!(sidecar1.error, None);

        // Verify append-only JSONL manifest matches both records.
        let jsonl = fs::read_to_string(dir.join("transcriptions.jsonl")).unwrap();
        let lines: Vec<ArchiveRecord> = jsonl
            .lines()
            .map(|l| serde_json::from_str(l).expect("valid jsonl line"))
            .collect();
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0], sidecar1);
        assert_eq!(lines[1].id, id2);
        assert_eq!(lines[1].status, "error");
        assert_eq!(
            lines[1].error.as_deref(),
            Some("Upstream STT error (HTTP 503)")
        );

        // Verify SQLite table + FTS5 full-text search index.
        let conn = Connection::open(dir.join("transcriptions.db")).expect("open sqlite db");
        let (db_date, db_audio, db_words): (String, String, i64) = conn
            .query_row(
                "SELECT date, audio_file, word_count FROM transcriptions WHERE id = ?1",
                params![&id1],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .expect("query archived row");
        assert_eq!(db_date, "2027-01-02");
        assert_eq!(db_audio, "2027-01-02/20270102T113512.042Z-0001.wav");
        assert_eq!(db_words, 3);

        let fts_match: String = conn
            .query_row(
                "SELECT t.id FROM transcriptions_fts f JOIN transcriptions t ON t.rowid = f.rowid WHERE transcriptions_fts MATCH 'therapy'",
                [],
                |row| row.get(0),
            )
            .expect("fts5 search match");
        assert_eq!(fts_match, id1);

        let error_match: String = conn
            .query_row(
                "SELECT t.id FROM transcriptions_fts f JOIN transcriptions t ON t.rowid = f.rowid WHERE transcriptions_fts MATCH '503'",
                [],
                |row| row.get(0),
            )
            .expect("fts5 error search match");
        assert_eq!(error_match, id2);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn end_to_end_transcription_archives_audio_and_transcript() {
        let dir = temp_test_dir("archive-e2e");

        // Mock upstream OpenAI-compatible STT server (handles 2 calls: ok, then 503).
        let upstream = Server::http("127.0.0.1:0").expect("bind mock upstream");
        let upstream_addr = upstream.server_addr().to_ip().expect("upstream tcp addr");
        let upstream_handle = std::thread::spawn(move || {
            for (status, body) in [
                (
                    200u16,
                    r#"{"text":"practice reading aloud","language":"en"}"#,
                ),
                (503u16, r#"{"error":"overloaded"}"#),
            ] {
                if let Ok(req) = upstream.recv() {
                    let header = Header::from_bytes("Content-Type", "application/json").unwrap();
                    let _ = req.respond(
                        Response::from_string(body)
                            .with_status_code(StatusCode(status))
                            .with_header(header),
                    );
                }
            }
        });

        let providers = Providers::from_map(&env_map(&[(
            "LOCAL_STT_URL",
            &format!("http://{upstream_addr}/v1"),
        )]));
        let proxy = Server::http("127.0.0.1:0").expect("bind proxy");
        let proxy_addr = proxy.server_addr().to_ip().expect("proxy tcp addr");
        let cfg = Config {
            listen: proxy_addr.to_string(),
            default_model: "local/whisper-1".to_string(),
            providers,
            tinyasr: None,
            vocabulary: Vec::new(),
            archive: Some(ArchiveConfig::open(dir.clone(), false).expect("open e2e archive")),
        };

        let proxy_handle = std::thread::spawn(move || {
            for _ in 0..3 {
                if let Ok(req) = proxy.recv() {
                    handle_request(req, &cfg);
                }
            }
        });

        let build_req_body = |wav: &[u8]| {
            let mut body = Vec::new();
            body.extend_from_slice(
                b"--testb\r\nContent-Disposition: form-data; name=\"file\"; filename=\"take1.wav\"\r\nContent-Type: audio/wav\r\n\r\n",
            );
            body.extend_from_slice(wav);
            body.extend_from_slice(
                b"\r\n--testb\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\nen\r\n--testb--\r\n",
            );
            body
        };

        let url = format!("http://{proxy_addr}/v1/audio/transcriptions");

        // 1. Non-silent WAV -> archived as ok with X-Transcription-Id header.
        let speech_wav = make_pcm16_wav(&[0, 4000, -4000, 3000]);
        let res1 = bitreq::post(&url)
            .with_header("Content-Type", "multipart/form-data; boundary=testb")
            .with_body(build_req_body(&speech_wav))
            .send()
            .expect("send speech clip");
        assert_eq!(res1.status_code, 200);
        let id1 = res1
            .headers
            .get("x-transcription-id")
            .expect("X-Transcription-Id header")
            .clone();

        // 2. Silent WAV -> short-circuited and skipped from archive by default.
        let silent_wav = make_pcm16_wav(&[0, 0, 10, -10]);
        let res2 = bitreq::post(&url)
            .with_header("Content-Type", "multipart/form-data; boundary=testb")
            .with_body(build_req_body(&silent_wav))
            .send()
            .expect("send silent clip");
        assert_eq!(res2.status_code, 200);
        assert_eq!(res2.headers.get("x-transcription-id"), None);

        // 3. Upstream 503 -> still archived with status="error" so audio is not lost.
        let res3 = bitreq::post(&url)
            .with_header("Content-Type", "multipart/form-data; boundary=testb")
            .with_body(build_req_body(&speech_wav))
            .send()
            .expect("send failing clip");
        assert_eq!(res3.status_code, 503);
        let id3 = res3
            .headers
            .get("x-transcription-id")
            .expect("X-Transcription-Id header on error")
            .clone();
        assert_ne!(id1, id3);

        proxy_handle.join().unwrap();
        upstream_handle.join().unwrap();

        let jsonl = fs::read_to_string(dir.join("transcriptions.jsonl")).unwrap();
        let records: Vec<ArchiveRecord> = jsonl
            .lines()
            .map(|l| serde_json::from_str(l).expect("valid jsonl"))
            .collect();
        assert_eq!(records.len(), 2);
        assert_eq!(records[0].id, id1);
        assert_eq!(records[0].status, "ok");
        assert_eq!(records[0].text.as_deref(), Some("practice reading aloud"));
        assert_eq!(
            fs::read(dir.join(&records[0].audio_file)).unwrap(),
            speech_wav
        );
        assert_eq!(records[1].id, id3);
        assert_eq!(records[1].status, "error");
        assert_eq!(
            fs::read(dir.join(&records[1].audio_file)).unwrap(),
            speech_wav
        );

        // Verify SQLite DB has both records and FTS5 finds the speech transcript.
        let conn = Connection::open(dir.join("transcriptions.db")).expect("open e2e db");
        let count: i64 = conn
            .query_row("SELECT COUNT(*) FROM transcriptions", [], |row| row.get(0))
            .expect("count rows");
        assert_eq!(count, 2);
        let found: String = conn
            .query_row(
                "SELECT t.audio_file FROM transcriptions_fts f JOIN transcriptions t ON t.rowid = f.rowid WHERE transcriptions_fts MATCH 'reading aloud'",
                [],
                |row| row.get(0),
            )
            .expect("fts5 e2e search");
        assert_eq!(found, records[0].audio_file);

        let _ = fs::remove_dir_all(&dir);
    }
}
