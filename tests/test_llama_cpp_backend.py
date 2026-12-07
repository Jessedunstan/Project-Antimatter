"""Tests for llama.cpp (llama-server) backend configuration, health checks, and SSE streaming."""

import json
import httpx
import pytest

from antimatter.brain.client import LocalLLMClient
from antimatter.brain.types import ChatMessage, ChatRole, ToolDefinition, ToolFunctionSchema
from antimatter.core.config import AntimatterSettings, LLMBackendType


def test_llama_cpp_settings_defaults():
    settings = AntimatterSettings(llm_backend=LLMBackendType.LLAMA_CPP)
    assert settings.llm_backend == LLMBackendType.LLAMA_CPP
    assert settings.llama_cpp_base_url == "http://127.0.0.1:8080/v1"
    assert settings.architect_model is None


@pytest.mark.asyncio
async def test_llama_cpp_health_check_models_and_fallback():
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={"data": [{"id": "qwen3-coder-30b-a3b-q4_k_m.gguf"}]},
            )
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        return httpx.Response(404)

    settings = AntimatterSettings(llm_backend=LLMBackendType.LLAMA_CPP)
    client = LocalLLMClient(settings=settings, transport=httpx.MockTransport(handler))
    health = await client.check_health()
    assert health["status"] == "ok"
    assert health["backend"] == "llama_cpp"
    assert health["models"] == ["qwen3-coder-30b-a3b-q4_k_m.gguf"]

    async def health_only_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(404)
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        return httpx.Response(404)

    client_fallback = LocalLLMClient(settings=settings, transport=httpx.MockTransport(health_only_handler))
    health2 = await client_fallback.check_health()
    assert health2["status"] == "ok"
    assert health2["backend"] == "llama_cpp"


@pytest.mark.asyncio
async def test_llama_cpp_stream_chat_text_and_chunked_tool_calls():
    sse_lines = [
        'data: ' + json.dumps({"choices": [{"delta": {"content": "Checking file... "}, "finish_reason": None}]}),
        'data: ' + json.dumps({
            "choices": [{
                "delta": {
                    "tool_calls": [{
                        "index": 0,
                        "id": "call_llama_1",
                        "function": {"name": "read_file", "arguments": '{"path": '},
                    }]
                },
                "finish_reason": None,
            }]
        }),
        'data: ' + json.dumps({
            "choices": [{
                "delta": {
                    "tool_calls": [{
                        "index": 0,
                        "function": {"arguments": '"main.py"}'},
                    }]
                },
                "finish_reason": "tool_calls",
            }]
        }),
        "data: [DONE]",
    ]
    sse_body = ("\n".join(sse_lines) + "\n").encode("utf-8")

    captured_payload = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            captured_payload.update(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, content=sse_body, headers={"content-type": "text/event-stream"})
        return httpx.Response(404)

    settings = AntimatterSettings(
        llm_backend=LLMBackendType.LLAMA_CPP,
        llama_cpp_base_url="http://127.0.0.1:8080/v1",
        planner_model="qwen3-coder-30b-a3b",
    )
    client = LocalLLMClient(settings=settings, transport=httpx.MockTransport(handler))
    tools = [
        ToolDefinition(
            function=ToolFunctionSchema(
                name="read_file",
                description="Read a file",
                parameters={"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
            )
        )
    ]

    reply = await client.chat(
        messages=[ChatMessage(role=ChatRole.USER, content="Inspect main.py")],
        tools=tools,
    )
    assert captured_payload["model"] == "qwen3-coder-30b-a3b"
    assert len(captured_payload["tools"]) == 1
    assert reply.content == "Checking file... "
    assert reply.tool_calls is not None
    assert len(reply.tool_calls) == 1
    assert reply.tool_calls[0].id == "call_llama_1"
    assert reply.tool_calls[0].name == "read_file"
    assert reply.tool_calls[0].arguments == {"path": "main.py"}
