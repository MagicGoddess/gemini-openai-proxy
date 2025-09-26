# Gemini Search‑Grounded OpenAI Proxy

OpenAI-compatible FastAPI proxy that exposes /v1/chat/completions and forwards requests to Gemini's native generateContent API with Google Search Grounding enabled. This lets clients that only speak the OpenAI Chat Completions spec use Gemini's search grounding without code changes on the client side.

## Features

- OpenAI-style /v1/chat/completions endpoint with request/response shape parity.
- OpenAI-style /v1/models endpoint that lists available Gemini models.
- Automatic Google Search Grounding via Gemini's google_search tool on each request.
- Per-request authentication using the incoming Authorization: Bearer <Gemini_API_Key> header, mapped to the Gemini SDK client.

## How it works

- The proxy accepts an OpenAI-spec payload (model, messages, temperature, etc.) and translates it to Gemini generateContent with a Tool(google_search=...) so the model can search and ground its answer.
- The response is normalized back to OpenAI-style choices.message.content. Optional inline citations can be inserted from grounding metadata if enabled in the request body.

## Requirements

- Python 3.10+ recommended.
- Packages pinned via requirements.txt:
  - fastapi
  - uvicorn[standard]
  - google-genai
  - pydantic
  - httpx
  
These are standard for a minimal FastAPI + Gemini client app and align with common FastAPI usage patterns.

## Installation

### Option 1: Local Python Installation

This project should be installed into a virtual environment to avoid the "externally-managed-environment" error introduced by PEP 668 on many Linux distros. Installing globally with pip can conflict with the OS package manager and is discouraged; use a venv instead.

#### Create and activate venv (bash/zsh)

- Create venv, activate, and install:
  - python3 -m venv .venv && source .venv/bin/activate && pip install -U pip && pip install -r requirements.txt
- Subsequent sessions:
  - source .venv/bin/activate

#### Create and activate venv (fish)

- Create:
  - python3 -m venv .venv
- Activate for fish:
  - source .venv/bin/activate.fish
- Install:
  - pip install -U pip && pip install -r requirements.txt

Tip: Avoid using pip with --break-system-packages. A venv keeps dependencies isolated and prevents conflicts with system Python packages post‑PEP 668.

### Option 2: Docker Compose

The simplest way to run the application without dealing with Python environments or dependencies.

#### Prerequisites

- Docker and Docker Compose installed on your system

#### Quick Start

```bash
# Clone/download the project files
# Navigate to the project directory
# Build and run with Docker Compose
docker compose up -d --build
```

The service will be available at `http://localhost:8000`. No Python installation or virtual environment setup required.

## Configuration

- Authentication: pass the Gemini API key via the standard OpenAI-style header:
  - Authorization: Bearer YOUR_GEMINI_API_KEY
- Model: any current Gemini model string supported by generateContent (e.g., gemini-2.5-flash). The proxy forwards this string directly to Gemini.
- Grounding: enabled by default using Gemini's google_search tool per request, per official docs.

## Run the server

### Using Python directly

- Development:
  - uvicorn app:app --reload  
  This assumes the entry file is app.py and the FastAPI instance is named app.
- Production example:
  - uvicorn app:app --host 0.0.0.0 --port 8000

### Using Docker Compose

The easiest way to run the proxy is using Docker Compose, which handles containerization and dependencies automatically.

- Build and start the service:
  - docker compose up --build
- Run in background (detached mode):
  - docker compose up -d --build
- Stop the service:
  - docker compose down
- View logs:
  - docker compose logs -f

The service will be available at `http://localhost:8000` once started.

## API usage

### Chat Completions Endpoint

- Endpoint:
  - POST /v1/chat/completions (OpenAI-compatible)
- Headers:
  - Content-Type: application/json
  - Authorization: Bearer YOUR_GEMINI_API_KEY
- Example request body:
  {
    "model": "gemini-2.5-flash",
    "messages": [
      {"role": "user", "content": "Who won Euro 2024?"}
    ],
    "temperature": 0.7,
    "inline_citations": true
  }

The proxy enables Search Grounding automatically and returns an OpenAI-shaped response, optionally inserting inline citations derived from Gemini's grounding metadata when inline_citations is true.

### Models Endpoint

- Endpoint:
  - GET /v1/models (OpenAI-compatible)
- Headers:
  - Authorization: Bearer YOUR_GEMINI_API_KEY
- Behavior:
  - Returns a list of available Gemini models in OpenAI format, proxied directly from Gemini's OpenAI-compatible models endpoint.

## Example: Test with curl

Replace `YOUR_GEMINI_API_KEY` with your actual Gemini API key.

> **Note**: If using Docker Compose, make sure the service is running with `docker compose up -d` before testing the endpoints.

- List available models:
```sh
curl -X GET http://localhost:8000/v1/models \
  -H "Authorization: Bearer YOUR_GEMINI_API_KEY"
```

- Basic chat completion:
```sh
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer YOUR_GEMINI_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gemini-2.5-flash",
    "messages": [
      {"role": "user", "content": "Who won Euro 2024?"}
    ]
  }'
```

- With inline citations:
```sh
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer YOUR_GEMINI_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gemini-2.5-flash",
    "messages": [
      {"role": "user", "content": "Summarize the latest news about AI."}
    ],
    "inline_citations": true
  }'
```

- With temperature and max_tokens:
```sh
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer YOUR_GEMINI_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gemini-2.5-flash",
    "messages": [
      {"role": "user", "content": "Explain quantum computing simply."}
    ],
    "temperature": 0.5,
    "max_tokens": 256
  }'
```

## Notes

- System messages are mapped to Gemini system_instruction and user/assistant turns are converted to Gemini contents before calling generateContent.
- Grounding metadata can be surfaced or used to inject inline references; see Gemini docs for grounding_chunks and grounding_supports.
- The proxy does not store API keys; it uses the bearer key per request to initialize the Gemini client so quotas and permissions follow the caller’s key.

## Troubleshooting

- error: externally-managed-environment during pip install:
  - Create and activate a venv, then install inside it (expected on Debian/Ubuntu due to PEP 668).
- 401 Missing or invalid Authorization header:
  - Ensure Authorization: Bearer <Gemini_API_Key> is set on the request.
- Model not found:
  - Use a current Gemini model name supported by generateContent; see Gemini API docs for available models and versions.