use std::env;
use std::fs;
use std::io::Read;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};

const MAX_BODY_BYTES: usize = 30 * 1024 * 1024;
const MAX_VOCABULARY_TERMS: usize = 100;
const SILENCE_PEAK_THRESHOLD: i32 = 128;

const DEFAULT_MISTRAL_URL: &str = "https://api.mistral.ai/v1/audio/transcriptions";
const DEFAULT_XAI_URL: &str = "https://api.x.ai/v1/stt";

const MISTRAL_MODELS: &[&str] = &[
    "voxtral-small-transcribe-3-1",
    "voxtral-mini-transcribe-3-1",
];
const XAI_MODELS: &[&str] = &["grok-voice-transcribe-2.0"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Provider {
    Mistral,
    Xai,
}

impl Provider {
    fn owned_by(self) -> &'static str {
        match self {
            Provider::Mistral => "mistral",
            Provider::Xai => "xai",
        }
    }

    fn label(self) -> &'static str {
        match self {
            Provider::Mistral => "Mistral",
            Provider::Xai => "xAI",
        }
    }
}

struct ProviderConfig {
    api_key: String,
    url: String,
}

struct Providers {
    mistral: Option<ProviderConfig>,
    xai: Option<ProviderConfig>,
}

impl Providers {
    fn get(&self, provider: Provider) -> Option<&ProviderConfig> {
        match provider {
            Provider::Mistral => self.mistral.as_ref(),
            Provider::Xai => self.xai.as_ref(),
        }
    }
}

struct Config {
    listen: String,
    default_model: String,
    providers: Providers,
    vocabulary: Vec<String>,
    agent: ureq::Agent,
}

#[derive(Deserialize)]
struct UpstreamResponse {
    #[serde(default)]
    text: String,
    #[serde(default)]
    language: Option<String>,
}

#[derive(Serialize)]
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
    owned_by: &'static str,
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
    response_format: Option<String>,
}

fn read_non_empty_env(name: &str) -> Option<String> {
    env::var(name)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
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
    let providers = Providers {
        mistral: read_non_empty_env("MISTRAL_API_KEY").map(|api_key| ProviderConfig {
            api_key,
            url: read_non_empty_env("MISTRAL_STT_URL")
                .unwrap_or_else(|| DEFAULT_MISTRAL_URL.to_string()),
        }),
        xai: read_non_empty_env("XAI_API_KEY").map(|api_key| ProviderConfig {
            api_key,
            url: read_non_empty_env("XAI_STT_URL").unwrap_or_else(|| DEFAULT_XAI_URL.to_string()),
        }),
    };

    if providers.mistral.is_none() && providers.xai.is_none() {
        eprintln!("No STT provider keys configured (set MISTRAL_API_KEY and/or XAI_API_KEY)");
        std::process::exit(1);
    }

    let default_model = read_non_empty_env("DEFAULT_STT_MODEL").unwrap_or_else(|| {
        if providers.mistral.is_some() {
            MISTRAL_MODELS[0].to_string()
        } else {
            XAI_MODELS[0].to_string()
        }
    });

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

    let listen = format!("{host}:{port}");
    let config = Config {
        listen: listen.clone(),
        default_model,
        providers,
        vocabulary,
        agent,
    };

    let server = Server::http(&config.listen).unwrap_or_else(|err| {
        eprintln!("Failed to bind {}: {err}", config.listen);
        std::process::exit(1);
    });
    eprintln!(
        "whisper-proxy listening on http://{} (default: {}, mistral: {}, xai: {}, vocabulary: {} terms)",
        config.listen,
        config.default_model,
        config.providers.mistral.is_some(),
        config.providers.xai.is_some(),
        config.vocabulary.len(),
    );

    for request in server.incoming_requests() {
        handle_request(request, &config);
    }
}

fn provider_for_model(model: &str) -> Option<Provider> {
    if model.starts_with("voxtral-") {
        Some(Provider::Mistral)
    } else if model.starts_with("grok-") {
        Some(Provider::Xai)
    } else {
        None
    }
}

fn resolve_route<'a>(
    requested: Option<&'a str>,
    default_model: &'a str,
    providers: &Providers,
) -> Result<(Provider, &'a str), String> {
    let trimmed = requested.map(str::trim).filter(|s| !s.is_empty());
    let (provider, model) = match trimmed.and_then(|m| provider_for_model(m).map(|p| (p, m))) {
        Some(pair) => pair,
        None => {
            let p = provider_for_model(default_model)
                .ok_or_else(|| format!("Unsupported default model: {default_model}"))?;
            (p, default_model)
        }
    };

    if providers.get(provider).is_none() {
        return Err(format!(
            "{} provider is not configured for model '{model}'",
            provider.label()
        ));
    }
    Ok((provider, model))
}

fn handle_request(req: Request, cfg: &Config) {
    let path = req.url().split('?').next().unwrap_or("/");
    match (req.method(), path) {
        (Method::Get, "/v1/health") => {
            respond_json(req, 200, r#"{"status":"ok"}"#);
        }
        (Method::Get, "/v1/models") => {
            let body = models_list_json(&cfg.default_model, &cfg.providers);
            respond_json(req, 200, &body);
        }
        (Method::Post, "/v1/audio/transcriptions") => handle_transcription(req, cfg),
        _ => respond_error(req, 404, "Not found"),
    }
}

fn models_list_json(default_model: &str, providers: &Providers) -> String {
    let mut entries: Vec<ModelEntry> = Vec::new();
    let mut push_unique = |id: &str, provider: Provider| {
        if !entries.iter().any(|e| e.id == id) {
            entries.push(ModelEntry {
                id: id.to_string(),
                object: "model",
                owned_by: provider.owned_by(),
            });
        }
    };

    if let Some(p) = provider_for_model(default_model)
        && providers.get(p).is_some()
    {
        push_unique(default_model, p);
    }
    if providers.mistral.is_some() {
        for &m in MISTRAL_MODELS {
            push_unique(m, Provider::Mistral);
        }
    }
    if providers.xai.is_some() {
        for &m in XAI_MODELS {
            push_unique(m, Provider::Xai);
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

    let (provider, model) =
        match resolve_route(form.model.as_deref(), &cfg.default_model, &cfg.providers) {
            Ok(route) => route,
            Err(msg) => {
                respond_error(req, 400, &msg);
                return;
            }
        };
    let provider_cfg = cfg
        .providers
        .get(provider)
        .expect("checked by resolve_route");
    let language = normalize_language(form.language.as_deref());

    let out_boundary = make_boundary();
    let out_body = build_upstream_multipart(
        provider,
        &out_boundary,
        model,
        language.as_deref(),
        &cfg.vocabulary,
        &file,
    );

    let upstream_res = cfg
        .agent
        .post(&provider_cfg.url)
        .header("Authorization", &format!("Bearer {}", provider_cfg.api_key))
        .header(
            "Content-Type",
            &format!("multipart/form-data; boundary={out_boundary}"),
        )
        .send(&out_body[..]);

    let mut upstream_res = match upstream_res {
        Ok(res) => res,
        Err(err) => {
            eprintln!("{} STT request failed: {err}", provider.label());
            respond_error(req, 502, "Upstream STT request failed");
            return;
        }
    };

    let status = upstream_res.status().as_u16();
    let upstream_text = match upstream_res.body_mut().read_to_string() {
        Ok(text) => text,
        Err(err) => {
            eprintln!("Failed reading {} STT response: {err}", provider.label());
            respond_error(req, 502, "Failed reading upstream STT response");
            return;
        }
    };

    if !(200..300).contains(&status) {
        let preview: String = upstream_text.chars().take(200).collect();
        eprintln!("{} STT failed: HTTP {status} {preview}", provider.label());
        let msg = format!("Upstream STT error (HTTP {status})");
        respond_error(req, status, &msg);
        return;
    }

    let parsed: UpstreamResponse = match serde_json::from_str(&upstream_text) {
        Ok(parsed) => parsed,
        Err(err) => {
            eprintln!("Failed parsing {} STT JSON: {err}", provider.label());
            respond_error(req, 502, "Invalid JSON from upstream STT");
            return;
        }
    };

    if response_format == "text" {
        respond_text(req, &parsed.text);
        return;
    }

    let out = TranscriptionResponse {
        text: parsed.text,
        language: parsed.language.filter(|s| !s.is_empty()),
    };
    let json = serde_json::to_string(&out).unwrap_or_else(|_| r#"{"text":""}"#.to_string());
    respond_json(req, 200, &json);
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
    provider: Provider,
    boundary: &str,
    model: &str,
    language: Option<&str>,
    vocabulary: &[String],
    file: &UploadedFile,
) -> Vec<u8> {
    let mut buf = Vec::with_capacity(file.data.len() + 4096);
    append_text_field(&mut buf, boundary, "model", model);

    match provider {
        Provider::Mistral => {
            if let Some(lang) = language {
                append_text_field(&mut buf, boundary, "language", lang);
            }
            for term in vocabulary {
                append_text_field(&mut buf, boundary, "context_bias", term);
            }
        }
        Provider::Xai => {
            // xAI requires language when format=true.
            append_text_field(&mut buf, boundary, "format", "true");
            append_text_field(&mut buf, boundary, "language", language.unwrap_or("en"));
            for term in vocabulary {
                append_text_field(&mut buf, boundary, "keyterm", term);
            }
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

    fn both_providers() -> Providers {
        Providers {
            mistral: Some(ProviderConfig {
                api_key: "m".into(),
                url: DEFAULT_MISTRAL_URL.into(),
            }),
            xai: Some(ProviderConfig {
                api_key: "x".into(),
                url: DEFAULT_XAI_URL.into(),
            }),
        }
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
    fn routes_models_across_providers() {
        let p = both_providers();
        let def = MISTRAL_MODELS[0];
        assert_eq!(
            resolve_route(Some("voxtral-mini-transcribe-3-1"), def, &p).unwrap(),
            (Provider::Mistral, "voxtral-mini-transcribe-3-1")
        );
        assert_eq!(
            resolve_route(Some("grok-voice-transcribe-2.0"), def, &p).unwrap(),
            (Provider::Xai, "grok-voice-transcribe-2.0")
        );
        assert_eq!(
            resolve_route(Some("whisper-1"), def, &p).unwrap(),
            (Provider::Mistral, def)
        );
        assert_eq!(
            resolve_route(None, def, &p).unwrap(),
            (Provider::Mistral, def)
        );

        let mistral_only = Providers {
            mistral: p.mistral,
            xai: None,
        };
        assert!(resolve_route(Some("grok-voice-transcribe-2.0"), def, &mistral_only).is_err());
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
            "Content-Disposition: form-data; name=\"file\"; filename=\"clip.wav\"\r\n",
            "Content-Type: audio/wav\r\n\r\n",
            "RIFF\x00\x01\x02WAVE\r\n",
            "--b123--\r\n"
        )
        .as_bytes();

        let form = parse_multipart(body, "b123").expect("valid multipart");
        assert_eq!(form.model.as_deref(), Some("voxtral-small-transcribe-3-1"));
        assert_eq!(form.language.as_deref(), Some("en"));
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
    fn lists_only_configured_provider_models() {
        let parsed: serde_json::Value =
            serde_json::from_str(&models_list_json(MISTRAL_MODELS[0], &both_providers()))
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
                "grok-voice-transcribe-2.0",
            ]
        );
    }
}
