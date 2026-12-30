# whisper-proxy

A lightweight, single-binary Rust HTTP router that exposes an OpenAI-compatible speech-to-text API in front of **Mistral Voxtral** and **xAI Grok STT**.

Built to plug hosted speech-to-text models into clients that speak OpenAI's `/v1/audio/transcriptions` protocol (such as [Paseo](https://github.com/getpaseo/paseo)) with minimal memory overhead (~2 MB RSS), model discovery via `/v1/models`, custom vocabulary biasing, and local silence short-circuiting.

## Features

- **OpenAI-compatible API**: Implements `POST /v1/audio/transcriptions`, `GET /v1/models`, and `GET /v1/health`.
- **Multi-provider model routing**:
  - `voxtral-*` → Mistral (`https://api.mistral.ai/v1/audio/transcriptions`)
  - `grok-*` → xAI (`https://api.x.ai/v1/stt`)
  - Unknown or omitted model names (e.g. `whisper-1`) fall back to `DEFAULT_STT_MODEL`.
- **Model discovery (`/v1/models`)**: Advertises only the models whose upstream provider key is configured.
- **Custom vocabulary biasing**: Loads up to 100 domain terms from `STT_VOCABULARY_FILE` and/or `STT_VOCABULARY`, forwarding them as `context_bias` (Mistral) or `keyterm` (xAI).
- **Silence short-circuit**: Detects silent PCM16 WAV clips locally before calling upstream so vocabulary biasing terms cannot be hallucinated on silent recordings.
- **Tiny footprint**: Pure Rust (`tiny_http` + `ureq` with `rustls`), no async runtime, ~2 MB RSS.

## Supported models

| Model ID | Provider | Required env var |
| --- | --- | --- |
| `voxtral-small-transcribe-3-1` | Mistral | `MISTRAL_API_KEY` |
| `voxtral-mini-transcribe-3-1` | Mistral | `MISTRAL_API_KEY` |
| `grok-voice-transcribe-2.0` | xAI | `XAI_API_KEY` |

Configure one or both keys; only configured providers are advertised by `GET /v1/models`.

## Configuration

| Variable | Default | Description |
| --- | --- | --- |
| `MISTRAL_API_KEY` | — | Enables `voxtral-*` models via Mistral |
| `XAI_API_KEY` | — | Enables `grok-*` models via xAI |
| `DEFAULT_STT_MODEL` | First configured provider's default | Model used when the client omits `model` or sends an unknown name like `whisper-1` |
| `HOST` | `127.0.0.1` | Bind address |
| `PORT` | `18002` | Bind port |
| `STT_VOCABULARY` | — | Comma-separated vocabulary terms for biasing (max 100 total) |
| `STT_VOCABULARY_FILE` | — | Path to a newline-separated vocabulary file (`#` lines and blank lines ignored; combined with `STT_VOCABULARY`) |
| `MISTRAL_STT_URL` | `https://api.mistral.ai/v1/audio/transcriptions` | Override Mistral upstream URL |
| `XAI_STT_URL` | `https://api.x.ai/v1/stt` | Override xAI upstream URL |

## Quick start

### Cargo

```bash
MISTRAL_API_KEY=your-mistral-key \
XAI_API_KEY=your-xai-key \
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
    { "id": "grok-voice-transcribe-2.0", "object": "model", "owned_by": "xai" }
  ]
}
```

### Transcribe audio

```bash
curl -X POST http://127.0.0.1:18002/v1/audio/transcriptions \
  -F file=@clip.wav \
  -F model=voxtral-small-transcribe-3-1 \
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
- **Model**: `voxtral-small-transcribe-3-1`, `voxtral-mini-transcribe-3-1`, or `grok-voice-transcribe-2.0`

## License

MIT
