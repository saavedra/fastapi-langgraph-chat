# FastAPI LangGraph Chat

A minimal Python boilerplate for building streaming AI chat applications with
FastAPI, LangGraph, LangChain, and OpenAI-compatible models. It includes a static
Markdown chat interface, SQLite checkpoint persistence, conversation threads,
branching, message editing, and token streaming.

## Run the application

Install the project with uv:

```bash
uv sync --group dev
```

Create the local configuration file:

```bash
cp .env.example .env
```

Set the connection details for your model server:

```dotenv
OPENAI_API_KEY=your-api-key
OPENAI_BASE_URL=https://your-server.example/v1
OPENAI_MODEL=your-model-name
```

Start the server:

```bash
uv run uvicorn main:app --reload
```

The chat interface is available at <http://127.0.0.1:8000> and the generated API
documentation at <http://127.0.0.1:8000/docs>.

## Change the agent

The graph is defined in `src/langgraph_chat/agent.py`. Its default implementation
contains a single `generate_completion` node. Extend `build_graph()` to add
nodes, tools, routing, or application state.

The system prompt is stored in:

```text
src/langgraph_chat/prompts/system.txt
```

`create_app()` accepts an alternative `model_factory`, so the graph and tests do
not depend directly on `ChatOpenAI`. Model messages can be adjusted through the
preparation function passed to `build_graph()`.

## Conversations

LangGraph checkpoints are stored in `data/checkpoints.sqlite`. A thread ID
identifies a conversation and a checkpoint ID identifies a particular branch.

The interface supports:

- streamed responses and cancellation
- resuming a conversation by thread ID
- editing user and assistant messages
- regenerating assistant messages
- navigating between branches
- Markdown and math in user and assistant messages

Saving an edit creates a branch containing only the edited message; it never
generates a response. Regeneration remains a separate Retry action. The History
dialog obtains its thread IDs directly from the checkpointer, so there is no
separate conversation table.

## API

All application endpoints are under `/api/v1`.

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/health` | Check application availability |
| `GET` | `/threads` | List resumable thread IDs |
| `POST` | `/chat` | Add a message and stream a response |
| `GET` | `/history/{thread_id}` | Read a conversation branch |
| `POST` | `/messages/edit` | Branch from an edited message |
| `POST` | `/messages/regenerate` | Generate another assistant branch |
| `DELETE` | `/threads/{thread_id}` | Delete a thread |

For example:

```bash
curl -N http://127.0.0.1:8000/api/v1/chat \
  -H 'Content-Type: application/json' \
  -d '{
    "message": "Hello",
    "thread_id": "example-thread",
    "parent_checkpoint_id": null
  }'
```

Streaming responses use newline-delimited JSON:

```json
{"version":1,"type":"token","content":"Hello"}
{"version":1,"type":"done","checkpoint_id":"..."}
```

## Configuration

The optional runtime settings are:

| Variable | Default |
| --- | --- |
| `CHECKPOINT_DATABASE` | `data/checkpoints.sqlite` |
| `SYSTEM_PROMPT_FILE` | `src/langgraph_chat/prompts/system.txt` |
| `REQUEST_TIMEOUT_SECONDS` | `120` |

Configuration is loaded when the application starts. Tests inject `Settings`
directly.

## Project structure

```text
main.py
src/langgraph_chat/
├── agent.py            # graph and model construction
├── api.py              # HTTP endpoints
├── app.py              # application factory and lifecycle
├── config.py           # runtime configuration
├── conversations.py    # checkpoint and branch operations
├── runtime.py          # live services and thread locks
├── schemas.py          # API and stream models
├── streaming.py        # graph-to-NDJSON streaming
├── prompts/
└── static/
tests/
```

The included lock serializes writes only within one application process. Use one
worker with the SQLite setup. A multi-process deployment needs shared concurrency
control and an appropriate production checkpointer.

## Development

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

## License

[MIT](LICENSE)
