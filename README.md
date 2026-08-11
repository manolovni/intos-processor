# INTOS Processor

**Lossless structured-context compression for LLM requests.**

INTOS Processor is a lightweight, self-hosted gateway that sits between an application or agent and an LLM endpoint. It detects structured informational context, compiles eligible JSON into a smaller representation, and forwards the request to the model.

The goal is simple:

> **Run one container. Change one base URL. Send fewer tokens. Keep the same information.**

```text
Application / Agent
        |
        v
  INTOS Processor
  compress what is safe
        |
        v
OpenAI / Anthropic / vLLM / Hermes / other LiteLLM-supported upstream
```

INTOS is designed as a **general-purpose compressor first**. OpenClaw, Hermes, vLLM, and individual model providers are integrations, not separate modes.

## Quick start — Docker

The recommended way to run INTOS Processor is as a single container.

Build it:

```bash
docker build -t intos-processor .
```

Create `.env` from the example:

```bash
cp .env.example .env
```

For OpenAI, a minimal configuration is:

```env
PROVIDER=openai

MODEL=
REASONING=
BASE_URL=
API_KEY=

OPENAI_API_KEY=your-key-here
```

Run Processor:

```bash
docker run --rm \
  --name intos-processor \
  --env-file .env \
  -p 4000:4000 \
  intos-processor
```

Check that it is healthy:

```bash
curl http://localhost:4000/health
```

Expected response:

```json
{"status":"ok","service":"intos-processor","version":"0.8.2"}
```

The image runs as a non-root user and includes a container health check. No database, Redis, or additional service is required.

## What it does

INTOS separates an LLM request into two conceptual planes.

**Control plane stays intact:** provider envelopes, tool definitions, function schemas, tool calls, arguments, response schemas, and other structures where representation itself may be semantically important.

**Information plane can be compressed:** API results, tool-result JSON, structured RAG context, database rows, tables, and other structured data supplied for the model to reason over.

Eligible JSON is recursively compiled into **typed TSV**:

```json
{
  "customers": [
    {"id": "C1", "name": "John", "address": {"city": "Dubai"}, "revenue": 1250},
    {"id": "C2", "name": "Mary", "address": {"city": "Miami"}, "revenue": 2300}
  ]
}
```

becomes approximately:

```text
customers:
id:str	name:str	address.city:str	revenue:int
C1	John	Dubai	1250
C2	Mary	Miami	2300
```

INTOS handles:

- homogeneous arrays of objects
- nested scalar objects through dotted columns
- multiple arrays as named sections
- JSON fenced inside prose
- multiple JSON blocks in one message
- JSON across multiple messages
- structured tool results
- irregular structures through compact-JSON fallback

Ordinary prose is left alone.

## Safety model

INTOS may change representation, but it must not intentionally change or remove information.

Every typed-TSV candidate is decoded back locally and accepted only when:

1. the reconstructed value is exactly equal to the original JSON, and
2. the transformed representation is estimated to use fewer tokens than minified JSON.

If validation fails, INTOS falls back to compact JSON. If compression itself fails, the gateway forwards the original request.

This is **lossless at the data-representation layer**. It does not imply that every model will produce byte-for-byte identical inference from two equivalent representations, so quality should still be measured on the target workload.

## Run from source

Docker is the recommended deployment path. For local development, you can run Processor directly with Python:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Copy the environment template:

```bash
cp .env.example .env
```

Start Processor:

```bash
uvicorn main:app --port 4000
```

Health check:

```bash
curl http://localhost:4000/health
```

## Use it from an application

INTOS exposes an OpenAI-compatible Chat Completions endpoint.

With the OpenAI Python SDK, change only the base URL:

```python
from openai import OpenAI

client = OpenAI(
    api_key="your-provider-key",
    base_url="http://localhost:4000/v1",
)

response = client.chat.completions.create(
    model="gpt-5.6-sol",
    messages=[
        {"role": "user", "content": "Analyze this data ..."}
    ],
)
```

The request goes:

```text
your application
    -> http://localhost:4000/v1/chat/completions
    -> INTOS compression
    -> upstream model
```

`MODEL` and `REASONING` in `.env` are optional defaults. Values supplied by the request take precedence.

## Routing and credentials

The gateway settings are intentionally small:

```env
MODEL=
REASONING=
PROVIDER=openai
BASE_URL=
API_KEY=
```

`MODEL` — optional default model if the request does not specify one.

`REASONING` — optional default reasoning effort if the request does not specify it.

`PROVIDER` — optional LiteLLM provider routing prefix.

`BASE_URL` — optional custom OpenAI-compatible upstream.

`API_KEY` — optional gateway-owned upstream credential.

Credential precedence is:

```text
API_KEY in Processor .env
    -> incoming Bearer token
    -> provider-specific environment variables resolved by LiteLLM
```

If you want INTOS to behave as a transparent proxy, leave `API_KEY` blank and send the real provider key from the client.

If you want the gateway to own the upstream credential, set `API_KEY` and clients can use a local placeholder token.

**INTOS does not currently implement inbound client authentication. Do not expose it directly to the public internet without a trusted network boundary or reverse proxy.**

## Custom and self-hosted models

Any OpenAI-compatible Chat Completions server can sit behind INTOS.

For a Hermes model served through vLLM:

```env
MODEL=<your-Hermes-model-id>
REASONING=
PROVIDER=openai
BASE_URL=http://127.0.0.1:8000/v1
API_KEY=
```

Then applications still call:

```text
http://localhost:4000/v1/chat/completions
```

while INTOS forwards the compressed request to vLLM.

No Hermes-specific compressor code is required.

## OpenClaw

OpenClaw can treat INTOS as a custom OpenAI-compatible provider.

Example:

```json5
{
  agents: {
    defaults: {
      model: {
        primary: "intos/gpt-5.6-sol"
      }
    }
  },

  models: {
    mode: "merge",
    providers: {
      intos: {
        baseUrl: "http://127.0.0.1:4000/v1",
        api: "openai-completions",
        apiKey: "local",
        models: [
          {
            id: "gpt-5.6-sol",
            name: "GPT-5.6 Sol via INTOS",
            reasoning: true
          }
        ]
      }
    }
  }
}
```

If OpenClaw uses a local placeholder key, configure the real upstream credential as `API_KEY` in the INTOS environment.

INTOS itself has no OpenClaw-specific execution path. OpenClaw is simply another client talking to the same `/v1/chat/completions` endpoint.

## Benchmark

The repository intentionally contains **one benchmark: `benchmark.py`**.

It makes real API calls and compares the same workloads in two arms:

```text
raw request -> upstream directly

raw request -> INTOS Processor -> same upstream
```

The benchmark contains ten mixed structured-context tasks covering nested JSON, prose plus JSON, multiple JSON segments, multiple messages, multiple arrays, irregular metadata, code plus JSON, and structured tool results.

If Processor is running in Docker on port `4000`, run the benchmark from the host:

```bash
python benchmark.py
```

That compares:

```text
Direct arm:
benchmark.py -> upstream provider

INTOS arm:
benchmark.py -> localhost:4000 -> Docker INTOS Processor -> same upstream provider
```

You can also benchmark a Processor instance started directly with Uvicorn; the benchmark uses the same `http://localhost:4000/v1/chat/completions` endpoint.

The benchmark prints:

- answer accuracy
- provider-reported prompt tokens
- reasoning tokens
- completion tokens
- full-cycle cost when LiteLLM knows the model pricing
- latency
- cached tokens

It writes **no CSV or other result files**.

Cost is not hardcoded in INTOS. Most model responses report token usage, not the USD price of that individual request. `benchmark.py` therefore asks LiteLLM's maintained model-cost map to estimate cost. If pricing is unknown — common for local/self-hosted models — the benchmark reports cost as `n/a` and continues with token and quality metrics.

### Reference result

One reference run on **GPT-5.6 Sol with `xhigh` reasoning**, using all 10 benchmark cases and zero cached tokens:

| Metric | Direct | INTOS | Change |
|---|---:|---:|---:|
| Accuracy | 10/10 | 10/10 | parity |
| Prompt tokens | 68,099 | 33,808 | **-50.35%** |
| Reasoning tokens | 2,527 | 2,971 | +17.57% |
| Completion tokens | 2,718 | 3,168 | +16.56% |
| Full-cycle cost | $0.422035 | $0.264080 | **-37.43%** |
| Median latency | 3421.2 ms | 3213.6 ms | -6.07% |
| Cached tokens | 0 | 0 | — |

This is a small benchmark, not a universal performance claim. Results vary by model, workload, provider pricing, caching, and the model's response to the compact representation. Individual requests can occasionally use more reasoning even when input is substantially smaller.

The primary invariant INTOS controls is **representation size**. Provider-reported usage is the ground truth for actual token consumption.

## Local inspection

`POST /process` runs compression without calling an upstream model.

This is useful for inspecting what INTOS would transform:

```bash
curl -X POST http://localhost:4000/process \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gpt-5.6-sol",
    "messages": [
      {
        "role": "user",
        "content": "{\"customers\":[{\"id\":\"C1\",\"revenue\":1250},{\"id\":\"C2\",\"revenue\":2300}]}"
      }
    ]
  }'
```

## Endpoints

```text
GET  /health
POST /process
POST /v1/chat/completions
```

Streaming Chat Completions are supported.

## Compression headers

Responses include local Processor estimates:

```text
X-Intos-Tokens-Before
X-Intos-Tokens-After
X-Intos-Tokens-Saved
X-Intos-Compression-Ratio
```

These headers measure the local transformation. Provider-reported usage remains the authoritative measure of tokens actually billed or consumed upstream.

## Current scope

The initial release deliberately stays small.

Currently supported:

- OpenAI-compatible `/v1/chat/completions`
- streaming
- tool-call conversations
- structured tool results
- general LiteLLM routing
- custom OpenAI-compatible upstreams
- lossless structured-context compilation

Not yet implemented:

- `/v1/responses`
- embeddings
- image/audio compression
- inbound authentication
- persistent observability/storage
- aggressive parsing of bare JSON embedded inside arbitrary prose

Bare JSON that occupies an entire message can be compressed. JSON inside a fenced `json` block can be compressed. Ambiguous brace parsing inside ordinary prose is intentionally left untouched for safety.

## Design principle

> **Compress what is structured. Preserve what controls behavior. Fall back when uncertain.**

## License

MIT. See [`LICENSE`](LICENSE).
