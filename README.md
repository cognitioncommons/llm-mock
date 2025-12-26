# llm-mock

Mock LLM API server for testing and development.

A lightweight server that simulates OpenAI and Anthropic APIs with deterministic responses, perfect for testing LLM applications without making real API calls.

## Installation

```bash
pip install llm-mock
```

Or install from source:

```bash
git clone https://github.com/cognitioncommons/llm-mock.git
cd llm-mock
pip install -e .
```

## Quick Start

```bash
# Start the mock server
llm-mock serve --port 8080

# In another terminal, use with any OpenAI client:
export OPENAI_BASE_URL=http://localhost:8080/v1
python your_app.py
```

## Usage

### Start Server

```bash
# Basic server
llm-mock serve

# With custom fixtures
llm-mock serve --fixtures ./my-fixtures/

# With simulated latency
llm-mock serve --delay 500  # 500ms delay

# Development mode with auto-reload
llm-mock serve --reload
```

### Initialize Fixtures

```bash
# Create a fixtures directory with examples
llm-mock init ./fixtures

# List loaded fixtures
llm-mock list --fixtures ./fixtures

# Test which fixture matches a prompt
llm-mock test "Hello world" --fixtures ./fixtures
```

## Fixture Format

Fixtures are YAML or JSON files that define mock responses:

```yaml
fixtures:
  - id: greeting
    match:
      content_contains: "hello"
    response:
      content: "Hello! How can I help you today?"

  - id: coding
    match:
      content_contains: "code"
      model: "gpt-4o"
    response:
      content: |
        Here's some example code:
        ```python
        print("Hello!")
        ```
    delay_ms: 100

  - id: rate_limit
    match:
      content_contains: "trigger_rate_limit"
    error:
      type: rate_limit_error
      message: Rate limit exceeded
      status_code: 429
```

### Match Criteria

| Criterion | Description |
|-----------|-------------|
| `content_contains` | Match if user message contains string |
| `content_matches` | Match if user message matches regex |
| `model` | Match specific model name (or regex) |
| `has_role` | Match if messages include specific role |
| `has_tools` | Match if request includes tools |
| `max_tokens` | Match specific max_tokens value |

### Response Options

| Option | Description |
|--------|-------------|
| `content` | Response text content |
| `delay_ms` | Simulated response delay in milliseconds |
| `stream` | Enable streaming response (default: false) |
| `error` | Inject an error response |

### Variable Substitution

Use `{{user_message}}` and `{{model}}` in responses:

```yaml
- id: echo
  match:
    content_contains: "echo"
  response:
    content: "You said: {{user_message}}"
```

## API Endpoints

### OpenAI Compatible

- `POST /v1/chat/completions` - Chat completions
- `GET /v1/models` - List models

### Anthropic Compatible

- `POST /v1/messages` - Messages API

### Other

- `GET /health` - Health check

## Using with OpenAI SDK

```python
from openai import OpenAI

# Point to mock server
client = OpenAI(
    base_url="http://localhost:8080/v1",
    api_key="mock-key",  # Any string works
)

response = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "Hello!"}],
)

print(response.choices[0].message.content)
```

## Using with Anthropic SDK

```python
from anthropic import Anthropic

# Point to mock server
client = Anthropic(
    base_url="http://localhost:8080",
    api_key="mock-key",
)

response = client.messages.create(
    model="claude-3-sonnet",
    max_tokens=1024,
    messages=[{"role": "user", "content": "Hello!"}],
)

print(response.content[0].text)
```

## Testing Streaming

```python
# OpenAI streaming
for chunk in client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "Tell me a story"}],
    stream=True,
):
    print(chunk.choices[0].delta.content or "", end="")
```

## Error Injection

Test error handling by creating fixtures that return errors:

```yaml
- id: auth_error
  match:
    content_contains: "trigger_auth_error"
  error:
    type: authentication_error
    message: Invalid API key
    status_code: 401

- id: server_error
  match:
    content_contains: "trigger_server_error"
  error:
    type: server_error
    message: Internal server error
    status_code: 500
```

## Python API

```python
from llm_mock import create_app

# Create app with fixtures
app = create_app(fixtures_dir="./fixtures")

# Use with any ASGI server
# uvicorn.run(app, port=8080)
```

## License

MIT License - see [LICENSE](LICENSE) for details.

## Contributing

Contributions welcome! Please open an issue or submit a PR.

---

A [Cognition Commons](https://cognitioncommons.org) project.
