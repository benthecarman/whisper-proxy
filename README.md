# whisper-proxy

A lightweight, single-binary Rust HTTP router that exposes a unified OpenAI-compatible speech-to-text API in front of **Mistral**, **OpenAI**, **Groq**, **Deepgram**, **ElevenLabs**, **xAI**, **local STT servers**, and **arbitrary OpenAI-compatible endpoints**.

Built to plug hosted, local, and self-hosted speech-to-text backends — including ones that do not speak OpenAI's multipart `/v1/audio/transcriptions` wire format — into any OpenAI STT client (such as [Paseo](https://github.com/getpaseo/paseo)) with minimal memory overhead (~2 MB RSS), `/v1/models` discovery, custom vocabulary biasing, and local silence short-circuiting.

## Features

- **Unified OpenAI-compatible API**: Implements `POST /v1/audio/transcriptions`, `GET /v1/models`, and `GET /v1/health`.
- **Six built-in providers plus local and arbitrary endpoints**:
  - **Mistral**: `voxtral-*` → `POST /v1/audio/transcriptions` with `context_bias`
  - **OpenAI**: `gpt-transcribe*`, `gpt-4o-transcribe*`, `gpt-4o-mini-transcribe*` → `POST /v1/audio/transcriptions` with `prompt`
  - **Groq**: `whisper-large-*` → `POST /openai/v1/audio/transcriptions` with `prompt`
  - **Deepgram**: `nova-*` → `POST /v1/listen` (raw audio body, `Token` auth, `smart_format=true`, `keyterm` on `nova-3`)
  - **ElevenLabs**: `scribe_*` → `POST /v1/speech-to-text` (`xi-api-key` auth, `model_id`, `keyterms` on `scribe_v2`)
  - **xAI**: `grok-*` → `POST /v1/stt` with `keyterm`
  - **TinyASR (built-in, on-device CPU)**: `tinyasr` → runs Telegram's Apache 2.0 INT4 Zipformer (`dkaraush/tinyasr`) in-process on CPU with zero GPU usage and native hotword biasing (`set_context_phrases`)
  - **Local (`LOCAL_STT_URL`)**: forwards to any local STT server (`speaches`, `faster-whisper-server`, `whisper.cpp` `whisper-server`, `mlx-audio`, `vLLM`) with automatic `/v1/models` discovery
  - **Arbitrary named endpoints (`STT_ENDPOINT_<NAME>_URL`)**: add as many custom OpenAI-compatible upstreams as you want (Fireworks, Together, DeepInfra, a LAN/tailnet GPU box, LiteLLM, etc.) with optional auth, explicit model lists, and live `/v1/models` discovery
- **Explicit provider prefixes**: Use `<provider>/<model>` (for example `openai/whisper-1`, `local/whisper-large-v3-turbo`, or `fireworks/whisper-v3-turbo`) to route any model ID directly.
- **Fallback default**: Omitted model names or generic placeholders like `whisper-1` route to `DEFAULT_STT_MODEL`.
- **Model discovery (`/v1/models`)**: Advertises only configured providers' models, plus explicit and live-discovered models from `LOCAL_STT_URL` and every `STT_ENDPOINT_<NAME>_URL`.
- **Custom vocabulary biasing**: Loads up to 100 domain terms from `STT_VOCABULARY_FILE` and/or `STT_VOCABULARY` and translates them into each provider's native biasing parameter (`context_bias`, `prompt`, `keyterm`, `keyterms`).
- **Silence short-circuit**: Detects silent PCM16 WAV clips locally before calling upstream so vocabulary biasing terms cannot be hallucinated on silent recordings.
- **Paired audio & transcript archive**: Optionally records every audio clip alongside a paired sidecar `.json`, an append-only `transcriptions.jsonl` log, and an indexed SQLite database (`transcriptions.db` with FTS5 full-text search) via `STT_ARCHIVE_DIR`, returning the paired ID in `X-Transcription-Id`.
- **Tiny footprint**: Pure Rust (`tiny_http` + `bitreq` with `rustls`), no async runtime, ~1–2 MB RSS.

## Supported providers and models

| Provider | Advertised model IDs | Routing match | Required env var | Vocabulary biasing |
| --- | --- | --- | --- | --- |
| Mistral | `voxtral-small-transcribe-3-1`, `voxtral-mini-transcribe-3-1` | `voxtral-*`, `mistral/*` | `MISTRAL_API_KEY` | `context_bias` |
| OpenAI | `gpt-transcribe`, `gpt-4o-transcribe`, `gpt-4o-mini-transcribe` | `gpt-transcribe*`, `gpt-4o-*transcribe*`, `openai/*` | `OPENAI_API_KEY` | `prompt` |
| Groq | `whisper-large-v3-turbo`, `whisper-large-v3` | `whisper-large-*`, `groq/*` | `GROQ_API_KEY` | `prompt` |
| Deepgram | `nova-3`, `nova-2` | `nova-*`, `deepgram/*` | `DEEPGRAM_API_KEY` | `keyterm` (`nova-3`) |
| ElevenLabs | `scribe_v2`, `scribe_v1` | `scribe_*`, `scribe-*`, `elevenlabs/*` | `ELEVENLABS_API_KEY` | `keyterms` (`scribe_v2`+) |
| xAI | `grok-voice-transcribe-2.0` | `grok-*`, `xai/*` | `XAI_API_KEY` | `keyterm` |
| TinyASR (in-process CPU) | `tinyasr` | `tinyasr`, `tinyasr-*`, `tinyasr/*` | `TINYASR_MODEL_PATH` + `TINYASR_VAD_PATH` | `set_context_phrases` |
| Local | `LOCAL_STT_MODELS` + discovered `/v1/models` | `LOCAL_STT_MODELS`, `local/*`, `parakeet-*`, `ggml-*`, `faster-whisper*`, `distil-whisper*`, `Systran/*`, `mlx-community/*` | `LOCAL_STT_URL` | `prompt` |
| Arbitrary (`<name>`) | `STT_ENDPOINT_<NAME>_MODELS` + discovered `/v1/models` | `STT_ENDPOINT_<NAME>_MODELS`, `<name>/*` | `STT_ENDPOINT_<NAME>_URL` | `prompt` |

Configure any subset of providers; only configured providers are advertised by `GET /v1/models`.

## Configuration

| Variable | Default | Description |
| --- | --- | --- |
| `MISTRAL_API_KEY` | — | Enables Mistral Voxtral models |
| `OPENAI_API_KEY` | — | Enables OpenAI transcription models |
| `GROQ_API_KEY` | — | Enables Groq Whisper models |
| `DEEPGRAM_API_KEY` | — | Enables Deepgram Nova models |
| `ELEVENLABS_API_KEY` | — | Enables ElevenLabs Scribe models |
| `XAI_API_KEY` | — | Enables xAI Grok STT models |
| `TINYASR_MODEL_PATH` | — | Path to uncompressed TinyASR `.tzf` model file from `TelegramMessenger/TinyASR` (enables in-process `tinyasr` on CPU) |
| `TINYASR_VAD_PATH` | — | Path to uncompressed `silero_vad.onnx` (required with `TINYASR_MODEL_PATH`) |
| `TINYASR_PAR_PATH` | — | Optional path to uncompressed `tinypar.tpar` paragraphing model |
| `TINYASR_THREADS` | `4` | CPU threads for TinyASR inference |
| `TINYASR_BEAM` | `4` | Beam width for TinyASR decoding (`1` for greedy) |
| `TINYASR_DEFAULT_LANG` | `en` (or first model language) | Default language code when the request omits `language` |
| `LOCAL_STT_URL` | — | Local STT server URL: `/v1` base URL (auto-discovers `/v1/models`), full `/audio/transcriptions` URL, or custom path like `whisper.cpp`'s `http://127.0.0.1:8080/inference` |
| `LOCAL_STT_API_KEY` | — | Optional Bearer token for `LOCAL_STT_URL` |
| `LOCAL_STT_MODELS` | — | Optional comma-separated list of model IDs to advertise and route directly to `LOCAL_STT_URL` |
| `STT_ENDPOINT_<NAME>_URL` | — | Registers an arbitrary OpenAI-compatible STT endpoint named `<name>` (lowercased with `_` → `-`, e.g. `STT_ENDPOINT_DGX_SPARK_URL` → `dgx-spark/*`) |
| `STT_ENDPOINT_<NAME>_API_KEY` | — | Optional Bearer token for `STT_ENDPOINT_<NAME>_URL` |
| `STT_ENDPOINT_<NAME>_MODELS` | — | Optional comma-separated list of model IDs to advertise and route directly to `STT_ENDPOINT_<NAME>_URL` |
| `DEFAULT_STT_MODEL` | First configured provider's default | Model used when the client omits `model` or sends an unknown name like `whisper-1` |
| `HOST` | `127.0.0.1` | Bind address |
| `PORT` | `18002` | Bind port |
| `STT_VOCABULARY` | — | Comma-separated vocabulary terms for biasing (max 100 total) |
| `STT_VOCABULARY_FILE` | — | Path to a newline-separated vocabulary file (`#` lines and blank lines ignored; combined with `STT_VOCABULARY`) |
| `STT_ARCHIVE_DIR` | — | Optional directory to archive each audio clip (`YYYY-MM-DD/<id>.<ext>`) paired with its metadata/transcript (`YYYY-MM-DD/<id>.json`), an append-only `transcriptions.jsonl`, and a SQLite + FTS5 database (`transcriptions.db`) |
| `STT_ARCHIVE_INCLUDE_SILENCE` | `false` | Set to `true`/`1` to also archive silent PCM16 WAV clips that short-circuit locally |
| `MISTRAL_STT_URL` | `https://api.mistral.ai/v1/audio/transcriptions` | Override Mistral upstream URL |
| `OPENAI_STT_URL` | `https://api.openai.com/v1/audio/transcriptions` | Override OpenAI upstream URL |
| `GROQ_STT_URL` | `https://api.groq.com/openai/v1/audio/transcriptions` | Override Groq upstream URL |
| `DEEPGRAM_STT_URL` | `https://api.deepgram.com/v1/listen` | Override Deepgram upstream URL |
| `ELEVENLABS_STT_URL` | `https://api.elevenlabs.io/v1/speech-to-text` | Override ElevenLabs upstream URL |
| `XAI_STT_URL` | `https://api.x.ai/v1/stt` | Override xAI upstream URL |

## Quick start

### Mixed hosted + local + custom endpoints

```bash
MISTRAL_API_KEY=your-mistral-key \
OPENAI_API_KEY=your-openai-key \
LOCAL_STT_URL=http://127.0.0.1:8000/v1 \
STT_ENDPOINT_FIREWORKS_URL=https://audio-turbo.us-virginia-1.direct.fireworks.ai/v1 \
STT_ENDPOINT_FIREWORKS_API_KEY=your-fireworks-key \
STT_ENDPOINT_FIREWORKS_MODELS=whisper-v3-turbo \
STT_VOCABULARY="NixOS,Tailscale,Hugging Face,vLLM" \
cargo run --release
```

### Local-only (`speaches`, `mlx-audio`, `vLLM`, or `whisper.cpp`)

```bash
# OpenAI-compatible local server (auto-discovers models from /v1/models):
LOCAL_STT_URL=http://127.0.0.1:8000/v1 cargo run --release

# whisper.cpp whisper-server (/inference endpoint):
LOCAL_STT_URL=http://127.0.0.1:8080/inference \
LOCAL_STT_MODELS=ggml-large-v3-turbo \
cargo run --release
```

### Nix

```bash
nix run github:benthecarman/whisper-proxy
```

## Usage

### List available models

```bash
curl http://127.0.0.1:18002/v1/models
```

```json
{
  "object": "list",
  "data": [
    { "id": "voxtral-small-transcribe-3-1", "object": "model", "owned_by": "mistral" },
    { "id": "voxtral-mini-transcribe-3-1", "object": "model", "owned_by": "mistral" },
    { "id": "gpt-transcribe", "object": "model", "owned_by": "openai" },
    { "id": "Systran/faster-whisper-large-v3", "object": "model", "owned_by": "local" },
    { "id": "whisper-v3-turbo", "object": "model", "owned_by": "fireworks" }
  ]
}
```

### Transcribe audio

```bash
curl -X POST http://127.0.0.1:18002/v1/audio/transcriptions \
  -F file=@clip.wav \
  -F model=fireworks/whisper-v3-turbo \
  -F language=en
```

Supports `response_format=json` (default) and `response_format=text`.

### Health check

```bash
curl http://127.0.0.1:18002/v1/health
# {"status":"ok"}
```

### Archive layout

When `STT_ARCHIVE_DIR` is set, every transcribed request gets a unique UTC timestamp ID (returned in the `X-Transcription-Id` response header) and writes:

```text
<STT_ARCHIVE_DIR>/
├── transcriptions.db      # SQLite database (transcriptions + transcriptions_fts FTS5 index)
├── transcriptions.jsonl   # append-only JSON Lines log
└── YYYY-MM-DD/
    ├── <id>.wav
    └── <id>.json
```

Each audio file and its `.json` sidecar share the exact same `<id>` basename, and every record is inserted into `transcriptions.db` (and `transcriptions.jsonl`) with relative `audio_file` and `metadata_file` paths, timestamps, date, audio duration (for WAV), word count, provider/model, latency, transcript `text`, and any `error`. Pure-silence clips that short-circuit locally are skipped unless `STT_ARCHIVE_INCLUDE_SILENCE=true` is set.

Example SQL queries:

```bash
# Full-text search across transcripts and pair back to audio files:
sqlite3 /path/to/archive/transcriptions.db \
  "SELECT t.timestamp, t.audio_file, t.text
   FROM transcriptions_fts f
   JOIN transcriptions t ON t.rowid = f.rowid
   WHERE transcriptions_fts MATCH 'speech therapy'
   ORDER BY t.timestamp_ms DESC;"

# Daily summary with word count and approximate speaking rate (WPM):
sqlite3 -header -column /path/to/archive/transcriptions.db \
  "SELECT date, COUNT(*) AS clips, SUM(word_count) AS words,
          ROUND(SUM(word_count) * 60000.0 / NULLIF(SUM(audio_duration_ms), 0), 1) AS wpm
   FROM transcriptions
   WHERE status = 'ok'
   GROUP BY date
   ORDER BY date DESC;"
```

### Paseo

In **Settings → Host → Voice → Speech-to-text**:

- **Provider**: `OpenAI`
- **API key**: leave blank (the proxy injects upstream keys)
- **Base URL**: `http://127.0.0.1:18002/v1` (or your Tailscale service URL)
- **Model**: any model advertised by `GET /v1/models` (or `<provider>/<model>`)

## License

MIT
