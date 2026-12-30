# whisper-proxy

A lightweight, single-binary Rust HTTP router that exposes a unified OpenAI-compatible speech-to-text API in front of **Mistral**, **OpenAI**, **Groq**, **Deepgram**, **ElevenLabs**, and **xAI**.

Built to plug hosted speech-to-text providers — including ones that do not speak OpenAI's multipart `/v1/audio/transcriptions` wire format — into any OpenAI STT client (such as [Paseo](https://github.com/getpaseo/paseo)) with minimal memory overhead (~2 MB RSS), `/v1/models` discovery, custom vocabulary biasing, and local silence short-circuiting.

## Features

- **Unified OpenAI-compatible API**: Implements `POST /v1/audio/transcriptions`, `GET /v1/models`, and `GET /v1/health`.
- **Six hosted STT providers behind one endpoint**:
  - **Mistral**: `voxtral-*` → `POST /v1/audio/transcriptions` with `context_bias`
  - **OpenAI**: `gpt-transcribe*`, `gpt-4o-transcribe*`, `gpt-4o-mini-transcribe*` → `POST /v1/audio/transcriptions` with `prompt`
  - **Groq**: `whisper-large-*` → `POST /openai/v1/audio/transcriptions` with `prompt`
  - **Deepgram**: `nova-*` → `POST /v1/listen` (raw audio body, `Token` auth, `smart_format=true`, `keyterm` on `nova-3`)
  - **ElevenLabs**: `scribe_*` → `POST /v1/speech-to-text` (`xi-api-key` auth, `model_id`, `keyterms` on `scribe_v2`)
  - **xAI**: `grok-*` → `POST /v1/stt` with `keyterm`
- **Explicit provider prefixes**: Use `<provider>/<model>` (for example `openai/whisper-1` or `deepgram/nova-3-medical`) to route any custom or new model ID directly.
- **Fallback default**: Omitted model names or generic placeholders like `whisper-1` route to `DEFAULT_STT_MODEL`.
- **Model discovery (`/v1/models`)**: Advertises only the models whose upstream API key is configured.
- **Custom vocabulary biasing**: Loads up to 100 domain terms from `STT_VOCABULARY_FILE` and/or `STT_VOCABULARY` and translates them into each provider's native biasing parameter (`context_bias`, `prompt`, `keyterm`, `keyterms`).
- **Silence short-circuit**: Detects silent PCM16 WAV clips locally before calling upstream so vocabulary biasing terms cannot be hallucinated on silent recordings.
- **Tiny footprint**: Pure Rust (`tiny_http` + `ureq` with `rustls`), no async runtime, ~2 MB RSS.

## Supported providers and models

| Provider | Advertised model IDs | Routing match | Required env var | Vocabulary biasing |
| --- | --- | --- | --- | --- |
| Mistral | `voxtral-small-transcribe-3-1`, `voxtral-mini-transcribe-3-1` | `voxtral-*`, `mistral/*` | `MISTRAL_API_KEY` | `context_bias` |
| OpenAI | `gpt-transcribe`, `gpt-4o-transcribe`, `gpt-4o-mini-transcribe` | `gpt-transcribe*`, `gpt-4o-*transcribe*`, `openai/*` | `OPENAI_API_KEY` | `prompt` |
| Groq | `whisper-large-v3-turbo`, `whisper-large-v3` | `whisper-large-*`, `groq/*` | `GROQ_API_KEY` | `prompt` |
| Deepgram | `nova-3`, `nova-2` | `nova-*`, `deepgram/*` | `DEEPGRAM_API_KEY` | `keyterm` (`nova-3`) |
| ElevenLabs | `scribe_v2`, `scribe_v1` | `scribe_*`, `scribe-*`, `elevenlabs/*` | `ELEVENLABS_API_KEY` | `keyterms` (`scribe_v2`+) |
| xAI | `grok-voice-transcribe-2.0` | `grok-*`, `xai/*` | `XAI_API_KEY` | `keyterm` |

Configure any subset of provider keys; only configured providers are advertised by `GET /v1/models`.

## Configuration

| Variable | Default | Description |
| --- | --- | --- |
| `MISTRAL_API_KEY` | — | Enables Mistral Voxtral models |
| `OPENAI_API_KEY` | — | Enables OpenAI transcription models |
| `GROQ_API_KEY` | — | Enables Groq Whisper models |
| `DEEPGRAM_API_KEY` | — | Enables Deepgram Nova models |
| `ELEVENLABS_API_KEY` | — | Enables ElevenLabs Scribe models |
| `XAI_API_KEY` | — | Enables xAI Grok STT models |
| `DEFAULT_STT_MODEL` | First configured provider's default | Model used when the client omits `model` or sends an unknown name like `whisper-1` |
| `HOST` | `127.0.0.1` | Bind address |
| `PORT` | `18002` | Bind port |
| `STT_VOCABULARY` | — | Comma-separated vocabulary terms for biasing (max 100 total) |
| `STT_VOCABULARY_FILE` | — | Path to a newline-separated vocabulary file (`#` lines and blank lines ignored; combined with `STT_VOCABULARY`) |
| `MISTRAL_STT_URL` | `https://api.mistral.ai/v1/audio/transcriptions` | Override Mistral upstream URL |
| `OPENAI_STT_URL` | `https://api.openai.com/v1/audio/transcriptions` | Override OpenAI upstream URL |
| `GROQ_STT_URL` | `https://api.groq.com/openai/v1/audio/transcriptions` | Override Groq upstream URL |
| `DEEPGRAM_STT_URL` | `https://api.deepgram.com/v1/listen` | Override Deepgram upstream URL |
| `ELEVENLABS_STT_URL` | `https://api.elevenlabs.io/v1/speech-to-text` | Override ElevenLabs upstream URL |
| `XAI_STT_URL` | `https://api.x.ai/v1/stt` | Override xAI upstream URL |

## Quick start

### Cargo

```bash
MISTRAL_API_KEY=your-mistral-key \
OPENAI_API_KEY=your-openai-key \
DEEPGRAM_API_KEY=your-deepgram-key \
STT_VOCABULARY="NixOS,Tailscale,Hugging Face,vLLM" \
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
    { "id": "gpt-4o-transcribe", "object": "model", "owned_by": "openai" },
    { "id": "gpt-4o-mini-transcribe", "object": "model", "owned_by": "openai" },
    { "id": "nova-3", "object": "model", "owned_by": "deepgram" },
    { "id": "nova-2", "object": "model", "owned_by": "deepgram" }
  ]
}
```

### Transcribe audio

```bash
curl -X POST http://127.0.0.1:18002/v1/audio/transcriptions \
  -F file=@clip.wav \
  -F model=nova-3 \
  -F language=en
```

Supports `response_format=json` (default) and `response_format=text`.

### Health check

```bash
curl http://127.0.0.1:18002/v1/health
# {"status":"ok"}
```

### Paseo

In **Settings → Host → Voice → Speech-to-text**:

- **Provider**: `OpenAI`
- **API key**: leave blank (the proxy injects upstream keys)
- **Base URL**: `http://127.0.0.1:18002/v1` (or your Tailscale service URL)
- **Model**: any model advertised by `GET /v1/models` (or `<provider>/<model>`)

## License

MIT
