"""
FastAPI server implementing OpenAI and Anthropic API endpoints.
"""

import asyncio
import json
import time
import uuid
from typing import Optional, AsyncGenerator

from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse

from .fixtures import FixtureManager, create_default_fixtures


def create_app(
    fixtures_dir: Optional[str] = None,
    default_delay_ms: int = 0,
) -> FastAPI:
    """Create a FastAPI app with mock LLM endpoints."""

    app = FastAPI(
        title="llm-mock",
        description="Mock LLM API server for testing",
        version="0.1.0",
    )

    # Initialize fixture manager
    manager = FixtureManager()
    manager.default_delay_ms = default_delay_ms

    if fixtures_dir:
        from pathlib import Path
        count = manager.load_directory(Path(fixtures_dir))
        print(f"Loaded {count} fixtures from {fixtures_dir}")
    else:
        # Load default fixtures
        for fixture in create_default_fixtures():
            manager.add_fixture(fixture)
        print("Loaded default fixtures")

    # Store manager in app state
    app.state.manager = manager

    # Health check
    @app.get("/health")
    async def health():
        return {"status": "ok", "version": "0.1.0"}

    # OpenAI Chat Completions
    @app.post("/v1/chat/completions")
    @app.post("/chat/completions")
    async def openai_chat_completions(request: Request):
        body = await request.json()
        return await handle_chat_completion(body, manager, "openai")

    # Anthropic Messages
    @app.post("/v1/messages")
    @app.post("/messages")
    async def anthropic_messages(request: Request):
        body = await request.json()
        return await handle_chat_completion(body, manager, "anthropic")

    # OpenAI Models list
    @app.get("/v1/models")
    @app.get("/models")
    async def list_models():
        return {
            "object": "list",
            "data": [
                {"id": "gpt-4o", "object": "model", "owned_by": "mock"},
                {"id": "gpt-4o-mini", "object": "model", "owned_by": "mock"},
                {"id": "gpt-4-turbo", "object": "model", "owned_by": "mock"},
                {"id": "gpt-3.5-turbo", "object": "model", "owned_by": "mock"},
            ]
        }

    return app


async def handle_chat_completion(
    body: dict,
    manager: FixtureManager,
    api_type: str,
) -> JSONResponse | StreamingResponse:
    """Handle a chat completion request for either API type."""

    # Find matching fixture
    result = manager.match(body, api_type)

    if not result.matched:
        # Use default response
        content = "This is a mock response. Configure fixtures for specific responses."
        fixture = None
    else:
        fixture = result.fixture

        # Check for error injection
        if fixture.error:
            raise HTTPException(
                status_code=fixture.error.get('status_code', 500),
                detail={
                    "error": {
                        "type": fixture.error.get('type', 'error'),
                        "message": fixture.error.get('message', 'Mock error'),
                    }
                }
            )

        # Apply delay
        if fixture.delay_ms > 0:
            await asyncio.sleep(fixture.delay_ms / 1000)

        content = manager.get_response(fixture, body, api_type).get('content', '')

    # Check if streaming is requested
    stream = body.get('stream', False)

    if stream:
        return StreamingResponse(
            stream_response(content, body, api_type),
            media_type="text/event-stream",
        )

    # Build response based on API type
    if api_type == "anthropic":
        response = build_anthropic_response(content, body)
    else:
        response = build_openai_response(content, body)

    return JSONResponse(content=response)


def build_openai_response(content: str, request: dict) -> dict:
    """Build an OpenAI-format response."""
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": request.get("model", "gpt-4o-mock"),
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": content,
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": estimate_tokens(request),
            "completion_tokens": len(content) // 4,
            "total_tokens": estimate_tokens(request) + len(content) // 4,
        }
    }


def build_anthropic_response(content: str, request: dict) -> dict:
    """Build an Anthropic-format response."""
    return {
        "id": f"msg_{uuid.uuid4().hex[:24]}",
        "type": "message",
        "role": "assistant",
        "content": [
            {
                "type": "text",
                "text": content,
            }
        ],
        "model": request.get("model", "claude-3-sonnet-mock"),
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {
            "input_tokens": estimate_tokens(request),
            "output_tokens": len(content) // 4,
        }
    }


async def stream_response(
    content: str,
    request: dict,
    api_type: str,
) -> AsyncGenerator[str, None]:
    """Stream response chunks."""
    chunk_size = 10  # Characters per chunk
    chunks = [content[i:i+chunk_size] for i in range(0, len(content), chunk_size)]

    request_id = uuid.uuid4().hex[:24]

    for i, chunk in enumerate(chunks):
        await asyncio.sleep(0.05)  # Simulate streaming delay

        if api_type == "anthropic":
            if i == 0:
                # Send message start
                yield f"event: message_start\ndata: {json.dumps({'type': 'message_start', 'message': {'id': f'msg_{request_id}', 'type': 'message', 'role': 'assistant', 'content': [], 'model': request.get('model', 'mock')}})}\n\n"
                yield f"event: content_block_start\ndata: {json.dumps({'type': 'content_block_start', 'index': 0, 'content_block': {'type': 'text', 'text': ''}})}\n\n"

            yield f"event: content_block_delta\ndata: {json.dumps({'type': 'content_block_delta', 'index': 0, 'delta': {'type': 'text_delta', 'text': chunk}})}\n\n"

            if i == len(chunks) - 1:
                yield f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': 0})}\n\n"
                yield f"event: message_delta\ndata: {json.dumps({'type': 'message_delta', 'delta': {'stop_reason': 'end_turn'}})}\n\n"
                yield f"event: message_stop\ndata: {json.dumps({'type': 'message_stop'})}\n\n"
        else:
            # OpenAI format
            chunk_data = {
                "id": f"chatcmpl-{request_id}",
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": request.get("model", "gpt-4o-mock"),
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": chunk} if i > 0 else {"role": "assistant", "content": chunk},
                        "finish_reason": None if i < len(chunks) - 1 else "stop",
                    }
                ]
            }
            yield f"data: {json.dumps(chunk_data)}\n\n"

        if i == len(chunks) - 1 and api_type == "openai":
            yield "data: [DONE]\n\n"


def estimate_tokens(request: dict) -> int:
    """Estimate token count for a request."""
    messages = request.get("messages", [])
    total_chars = sum(
        len(m.get("content", "")) for m in messages
        if isinstance(m.get("content"), str)
    )
    return total_chars // 4  # Rough approximation
