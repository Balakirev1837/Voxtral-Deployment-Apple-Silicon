# Voxtral Realtime — Local Deployment on Apple Silicon

Self-contained deployment of [Voxtral-Mini-4B-Realtime-2602](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602) via [vLLM](https://github.com/vllm-project/vllm) on macOS Apple Silicon, with API key authentication for enterprise use.

Voxtral Mini 4B Realtime is Mistral's multilingual streaming speech-transcription model. It supports 13 languages, achieves accuracy comparable to offline systems with sub-500ms latency, and is optimized for on-device deployment at just 4B parameters. Use cases include voice assistants, live subtitling, and meeting transcription.

---

## Requirements

- **macOS 14+** on **Apple Silicon** (M1/M2/M3/M4)
- **16 GB RAM** minimum (the model is ~8.9 GB in BF16)
- **~15 GB free disk space** (model weights + Python environment)
- **Xcode Command Line Tools** (the setup script will prompt you to install them if missing)
- **HuggingFace token** (only if the model is gated) — get one at https://huggingface.co/settings/tokens

## Quick Start

```bash
mkdir voxtral && cd voxtral

# If the model requires authentication:
export HF_TOKEN=hf_your_token_here

chmod +x setup-voxtral.sh
./setup-voxtral.sh
```

The setup script handles everything: installing `uv`, creating a Python 3.11 virtual environment, building vLLM from source, downloading the model, generating an API key, and creating the helper scripts. First run takes 15–30 minutes depending on your network speed (the model download is ~8.9 GB).

Once complete, start the server:

```bash
./serve-voxtral.sh
```

## What the Setup Creates

```
voxtral/
├── .venv/                    # Python 3.11 virtual environment
├── .api_key                  # Auto-generated API key (chmod 600)
├── models/                   # Local HuggingFace model cache (~8.9 GB)
├── setup-voxtral.sh          # One-time setup (this script)
├── serve-voxtral.sh          # Start the vLLM server
├── test-voxtral.sh           # Verify endpoints and authentication
└── manage-voxtral-key.sh     # View or rotate the API key
```

Everything is self-contained in this directory. No files are written to `$HOME` or system directories (aside from `uv` itself if it wasn't already installed).

## Serving the Model

```bash
# Start with defaults (port 8000, 16K context)
./serve-voxtral.sh

# Custom port
PORT=9000 ./serve-voxtral.sh

# Shorter context window (saves memory)
MAX_MODEL_LEN=4096 ./serve-voxtral.sh

# Larger KV cache allocation
VLLM_CPU_KVCACHE_SPACE=6 ./serve-voxtral.sh
```

The server binds to `0.0.0.0` so it is accessible from other machines on the network. On startup it prints the API key and all available endpoints.

### Server Defaults

| Parameter | Default | Notes |
|---|---|---|
| `PORT` | `8000` | HTTP/WebSocket listen port |
| `MAX_MODEL_LEN` | `16384` | Max context tokens (~22 min of audio at 80ms/token) |
| `VLLM_CPU_KVCACHE_SPACE` | `4` | GB reserved for KV cache |
| `--dtype` | `float16` | Data type (float16 supported on macOS CPU) |

### Memory Budget (16 GB Mac Mini)

| Component | ~RAM |
|---|---|
| macOS + system | ~4 GB |
| Model (float16) | ~8 GB |
| KV cache + vLLM overhead | ~3 GB |
| **Headroom** | ~1 GB |

If you run into out-of-memory issues, lower `MAX_MODEL_LEN` to `4096` or `8192`, or reduce `VLLM_CPU_KVCACHE_SPACE`.

## API Endpoints

All `/v1/*` endpoints require a Bearer token. The API is OpenAI-compatible.

| Endpoint | Method | Auth | Description |
|---|---|---|---|
| `/health` | GET | No | Health check |
| `/v1/models` | GET | Yes | List loaded models |
| `/v1/chat/completions` | POST | Yes | Chat completions |
| `/v1/completions` | POST | Yes | Text completions |
| `/v1/realtime` | WebSocket | Yes | Streaming audio transcription |

### Calling from Another Machine

Replace `192.168.x.x` with your Mac Mini's IP address.

**curl:**

```bash
curl -H "Authorization: Bearer YOUR_API_KEY" \
     -H "Content-Type: application/json" \
     http://192.168.x.x:8000/v1/chat/completions \
     -d '{
       "model": "mistralai/Voxtral-Mini-4B-Realtime-2602",
       "messages": [{"role": "user", "content": "Hello!"}],
       "max_tokens": 64
     }'
```

**Python (OpenAI SDK):**

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://192.168.x.x:8000/v1",
    api_key="YOUR_API_KEY",
)

response = client.chat.completions.create(
    model="mistralai/Voxtral-Mini-4B-Realtime-2602",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(response.choices[0].message.content)
```

### Realtime Audio Streaming

Voxtral's primary use case is the `/v1/realtime` WebSocket endpoint for streaming audio transcription. Connect from a client, stream audio chunks in, and receive partial transcripts back in real time.

```
ws://192.168.x.x:8000/v1/realtime
```

The WebSocket session flow is: open connection → create session → stream audio chunks → receive partial transcripts → close. See the [vLLM Realtime API docs](https://docs.vllm.ai/) and the example clients referenced in the [Voxtral model card](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602) for implementation details.

## Authentication

Setup generates a cryptographically secure API key stored at `.api_key` with `600` permissions (owner-read only). All `/v1/*` endpoints require it via the `Authorization: Bearer <key>` header.

**View the current key:**

```bash
./manage-voxtral-key.sh show
```

**Rotate the key:**

```bash
./manage-voxtral-key.sh rotate
```

After rotating, restart the server and update all clients with the new key.

**Verify auth is working:**

```bash
./test-voxtral.sh
```

The test script makes both authenticated and unauthenticated requests, confirming that unauthenticated calls receive HTTP 401.

## Firewall

Make sure your Mac Mini's firewall allows incoming connections on the serving port. Go to System Settings → Network → Firewall and either disable it for your local network or add an exception for port 8000 (or whichever port you configured).

## Known Limitations

### CPU-Only Execution

As of February 2026, Voxtral runs on **CPU only** on macOS. Here's why:

- Voxtral has a novel architecture that only exists in vLLM's bleeding-edge main branch.
- The [vllm-metal](https://github.com/vllm-project/vllm-metal) plugin (the only path to Metal GPU acceleration on Apple Silicon) is pinned to vLLM 0.13.0 and does not yet include Voxtral's model architecture.
- vLLM's built-in macOS support is CPU-only; it does not use Metal directly.

The M2's CPU is capable and the model is only 4B parameters, so it will work for real-time transcription — but expect higher latency than on a CUDA GPU. When `vllm-metal` adds support for Voxtral's architecture, switching over will give a significant speedup via Metal GPU acceleration.

### Context Length vs. Memory

Each token represents ~80ms of audio. The default `MAX_MODEL_LEN=16384` supports roughly 22 minutes of continuous recording. For longer sessions (e.g., a 1-hour meeting), you'd need `MAX_MODEL_LEN=45000`, which requires more memory than a 16 GB machine can provide. For long recordings, consider chunking the audio into segments.

## Troubleshooting

**Setup fails at Xcode Command Line Tools:**
The script triggers the macOS install dialog. Complete it, then re-run `./setup-voxtral.sh`.

**Model download fails:**
If the model is gated, make sure you've accepted the license on HuggingFace and set `export HF_TOKEN=hf_...` before running setup.

**Out of memory / process killed:**
Lower the context window: `MAX_MODEL_LEN=4096 ./serve-voxtral.sh`. Close other memory-heavy applications.

**Slow inference:**
Expected on CPU. For faster results, keep `MAX_MODEL_LEN` as low as your use case allows, and ensure nothing else is consuming significant CPU or memory.

**Port already in use:**
Change the port: `PORT=9000 ./serve-voxtral.sh`.

**Re-running setup:**
The script is safe to re-run. It will recreate the venv and scripts but will keep your existing `.api_key` and skip re-downloading the model if it's already cached in `models/`.

## References

- [Voxtral-Mini-4B-Realtime-2602 Model Card](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602)
- [vLLM Documentation](https://docs.vllm.ai/)
- [vLLM Metal Plugin](https://github.com/vllm-project/vllm-metal) (Apple Silicon GPU — does not yet support Voxtral)
- [vLLM Security Guide](https://docs.vllm.ai/en/stable/usage/security/)
