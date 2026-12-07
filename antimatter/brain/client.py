"""Universal Local LLM Client supporting Ollama, llama-cpp-python, vLLM, and Mock.

All operations execute strictly on localhost with zero external cloud dependencies.
"""

import json
import logging
import time
import uuid
from typing import AsyncGenerator, List, Optional, Dict, Any
import httpx

from antimatter.core.config import AntimatterSettings, LLMBackendType, get_settings
from antimatter.brain.types import (
    ChatMessage,
    ChatRole,
    CompletionChunk,
    ToolCall,
    ToolDefinition,
)
from antimatter.brain.tool_extractor import ToolCallExtractor
from antimatter.core.telemetry import TurnUsage, append_jsonl

logger = logging.getLogger(__name__)


RESPOND_TOOL = "respond"


def build_tool_call_schema(tools: List[ToolDefinition]) -> Dict[str, Any]:
    """JSON Schema (Ollama `format`) admitting exactly one registered tool call or a final text reply."""
    variants: List[Dict[str, Any]] = [
        {
            "type": "object",
            "properties": {
                "tool": {"const": t.function.name},
                "arguments": t.function.parameters,
            },
            "required": ["tool", "arguments"],
        }
        for t in tools
    ]
    variants.append(
        {
            "type": "object",
            "properties": {"tool": {"const": RESPOND_TOOL}, "text": {"type": "string"}},
            "required": ["tool", "text"],
        }
    )
    return {"anyOf": variants}


def decode_structured_turn(raw: str) -> tuple[str, Optional[ToolCall]]:
    """Decode a schema-constrained turn into (text, tool_call). Unparseable JSON is returned as text."""
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        return raw, None
    if not isinstance(obj, dict):
        return raw, None
    if obj.get("tool") == RESPOND_TOOL:
        return str(obj.get("text", "")), None
    name = obj.get("tool")
    if not name:
        return raw, None
    args = LocalLLMClient._normalize_tool_arguments(obj.get("arguments", {}))
    return "", ToolCall(id=str(uuid.uuid4())[:8], name=name, arguments=args)


class LocalLLMClient:
    """Universal client interface for sovereign local language models."""

    def __init__(
        self,
        settings: Optional[AntimatterSettings] = None,
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ):
        self.settings = settings or get_settings()
        self.backend = self.settings.llm_backend
        self.usage_log: List[TurnUsage] = []
        self._transport = transport

    def _make_async_client(self, timeout: float) -> httpx.AsyncClient:
        if self._transport is not None:
            return httpx.AsyncClient(timeout=timeout, transport=self._transport)
        return httpx.AsyncClient(timeout=timeout)

    async def check_health(self) -> Dict[str, Any]:
        """Verify local model server connectivity and report available models."""
        if self.backend == LLMBackendType.MOCK:
            return {"status": "ok", "backend": "mock", "models": ["mock-model"]}

        if self.backend == LLMBackendType.OLLAMA:
            try:
                async with self._make_async_client(timeout=5.0) as client:
                    resp = await client.get(f"{self.settings.ollama_base_url}/api/tags")
                    if resp.status_code == 200:
                        data = resp.json()
                        models = [m.get("name") for m in data.get("models", [])]
                        return {"status": "ok", "backend": "ollama", "models": models}
                    return {"status": "error", "message": f"Ollama HTTP {resp.status_code}"}
            except Exception as e:
                return {"status": "unreachable", "error": str(e), "target": self.settings.ollama_base_url}

        if self.backend == LLMBackendType.VLLM:
            try:
                async with self._make_async_client(timeout=5.0) as client:
                    resp = await client.get(f"{self.settings.vllm_base_url}/models")
                    if resp.status_code == 200:
                        data = resp.json()
                        models = [m.get("id") for m in data.get("data", [])]
                        return {"status": "ok", "backend": "vllm", "models": models}
                    return {"status": "error", "message": f"vLLM HTTP {resp.status_code}"}
            except Exception as e:
                return {"status": "unreachable", "error": str(e), "target": self.settings.vllm_base_url}

        if self.backend == LLMBackendType.LLAMA_CPP:
            base = self.settings.llama_cpp_base_url.rstrip("/")
            try:
                async with self._make_async_client(timeout=5.0) as client:
                    resp = await client.get(f"{base}/models")
                    if resp.status_code == 200:
                        data = resp.json()
                        models = [
                            m.get("id") or m.get("name")
                            for m in data.get("data", data.get("models", []))
                            if isinstance(m, dict)
                        ]
                        return {"status": "ok", "backend": "llama_cpp", "models": models}
                    root_url = base[:-3] if base.endswith("/v1") else base
                    health_resp = await client.get(f"{root_url}/health")
                    if health_resp.status_code == 200:
                        return {"status": "ok", "backend": "llama_cpp", "models": []}
                    return {"status": "error", "message": f"llama.cpp HTTP {resp.status_code}"}
            except Exception as e:
                return {"status": "unreachable", "error": str(e), "target": self.settings.llama_cpp_base_url}

        return {"status": "ready", "backend": str(self.backend)}

    async def stream_chat(
        self,
        messages: List[ChatMessage],
        tools: Optional[List[ToolDefinition]] = None,
        model: Optional[str] = None,
        temperature: float = 0.2,
    ) -> AsyncGenerator[CompletionChunk, None]:
        """Stream model responses token-by-token with tool call detection."""
        target_model = model or self.settings.planner_model

        if self.backend == LLMBackendType.MOCK:
            yield CompletionChunk(delta_text="Antimatter Mock Engine: Operational and offline.")
            yield CompletionChunk(finish_reason="stop")
            return

        if self.backend == LLMBackendType.OLLAMA:
            async for chunk in self._stream_ollama(messages, tools, target_model, temperature):
                yield chunk
            return

        if self.backend == LLMBackendType.VLLM:
            async for chunk in self._stream_openai_compatible(
                self.settings.vllm_base_url, "vLLM", messages, tools, target_model, temperature
            ):
                yield chunk
            return

        if self.backend == LLMBackendType.LLAMA_CPP:
            async for chunk in self._stream_openai_compatible(
                self.settings.llama_cpp_base_url, "llama.cpp", messages, tools, target_model, temperature
            ):
                yield chunk
            return

        raise NotImplementedError(f"Backend '{self.backend}' streaming is not yet initialized.")

    async def chat(
        self,
        messages: List[ChatMessage],
        tools: Optional[List[ToolDefinition]] = None,
        model: Optional[str] = None,
        temperature: float = 0.2,
    ) -> ChatMessage:
        """Accumulate streaming chat response into a single ChatMessage."""
        text_parts: List[str] = []
        tool_calls: List[ToolCall] = []

        async for chunk in self.stream_chat(
            messages=messages,
            tools=tools,
            model=model,
            temperature=temperature,
        ):
            if chunk.delta_text:
                text_parts.append(chunk.delta_text)
            if chunk.tool_call_delta:
                tool_calls.append(chunk.tool_call_delta)

        return ChatMessage(
            role=ChatRole.ASSISTANT,
            content="".join(text_parts),
            tool_calls=tool_calls if tool_calls else None,
        )

    @staticmethod
    def _normalize_tool_arguments(raw_args: Any) -> Dict[str, Any]:
        """Normalize tool call arguments across local models and serving backends.

        Handles JSON string parsing and extracts actual parameter values when small
        local models inadvertently mirror schema artifacts (e.g. nested 'properties').
        """
        if isinstance(raw_args, str):
            try:
                raw_args = json.loads(raw_args)
            except json.JSONDecodeError:
                return {"raw": raw_args}

        if not isinstance(raw_args, dict):
            return {}

        args = dict(raw_args)
        schema_keys = {"type", "properties", "required", "$schema", "description"}
        real_top_level_keys = {k for k in args.keys() if k not in schema_keys}

        if real_top_level_keys:
            if "properties" in args and isinstance(args["properties"], dict):
                del args["properties"]
            if "type" in args and args["type"] == "object":
                del args["type"]
            if "required" in args and isinstance(args["required"], list):
                del args["required"]
            return args

        if "properties" in args and isinstance(args["properties"], dict):
            extracted = {}
            for k, v in args["properties"].items():
                if not isinstance(v, dict):
                    if v is not None:
                        extracted[k] = v
                elif "value" in v:
                    extracted[k] = v["value"]
            if extracted:
                return extracted

        return args

    def _ollama_options(self, temperature: float) -> Dict[str, Any]:
        """Ollama runtime options. num_ctx is constant per session so the model is not reloaded."""
        return {
            "temperature": temperature,
            "num_ctx": self.settings.num_ctx,
            "num_predict": self.settings.max_new_tokens,
        }

    def _record_usage(self, final: Dict[str, Any], model: str, wall_sec: float, options: Dict[str, Any]) -> None:
        usage = TurnUsage.from_ollama_final(
            final, model, wall_sec, options.get("num_ctx"), options.get("num_predict")
        )
        self.usage_log.append(usage)
        append_jsonl(self.settings.telemetry_path, usage)

    async def _stream_ollama(
        self,
        messages: List[ChatMessage],
        tools: Optional[List[ToolDefinition]],
        model: str,
        temperature: float,
    ) -> AsyncGenerator[CompletionChunk, None]:
        """Stream from Ollama /api/chat endpoint with hybrid tool-call extraction."""
        url = f"{self.settings.ollama_base_url}/api/chat"

        required_by_tool = {
            t.function.name: bool(t.function.parameters.get("required"))
            for t in (tools or [])
        }

        payload: Dict[str, Any] = {
            "model": model,
            "messages": [
                {
                    "role": m.role.value,
                    "content": m.content,
                    **(
                        {
                            "tool_calls": [
                                {"function": {"name": tc.name, "arguments": tc.arguments}}
                                for tc in m.tool_calls
                            ]
                        }
                        if m.tool_calls
                        else {}
                    ),
                }
                for m in messages
            ],
            "options": self._ollama_options(temperature),
            "keep_alive": self.settings.keep_alive,
            "stream": True,
        }

        structured = bool(tools) and self.settings.structured_tool_calls
        if tools:
            payload["tools"] = [t.model_dump() for t in tools]
        if structured:
            payload["format"] = build_tool_call_schema(tools)

        accumulated_text = ""
        yielded_native_tool_call = False
        t_start = time.perf_counter()

        async with self._make_async_client(timeout=self.settings.max_exec_timeout_sec) as client:
            async with client.stream("POST", url, json=payload) as response:
                if response.status_code != 200:
                    err_msg = await response.aread()
                    raise RuntimeError(f"Ollama error ({response.status_code}): {err_msg.decode()}")

                async for line in response.aiter_lines():
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    message_dict = data.get("message", {})
                    content_delta = message_dict.get("content", "")
                    raw_tool_calls = message_dict.get("tool_calls")
                    done = data.get("done", False)

                    if structured:
                        # Output is schema-constrained JSON; buffer it and decode on completion.
                        accumulated_text += content_delta
                        if done:
                            self._record_usage(data, model, time.perf_counter() - t_start, payload["options"])
                            text, call = decode_structured_turn(accumulated_text)
                            if call is not None:
                                yield CompletionChunk(tool_call_delta=call)
                            elif text:
                                yield CompletionChunk(delta_text=text)
                            yield CompletionChunk(finish_reason="stop")
                        continue

                    if raw_tool_calls:
                        for tc in raw_tool_calls:
                            func = tc.get("function", {})
                            name = func.get("name", "unknown_tool")
                            call_id = str(uuid.uuid4())[:8]
                            normalized_args = self._normalize_tool_arguments(func.get("arguments", {}))
                            
                            # Filter out hallucinated empty calls from tiny models when tool requires args
                            if not normalized_args and required_by_tool.get(name, True):
                                continue

                            yielded_native_tool_call = True
                            yield CompletionChunk(
                                tool_call_delta=ToolCall(
                                    id=call_id,
                                    name=name,
                                    arguments=normalized_args,
                                )
                            )

                    if content_delta:
                        accumulated_text += content_delta
                        yield CompletionChunk(delta_text=content_delta)

                    if done:
                        self._record_usage(data, model, time.perf_counter() - t_start, payload["options"])
                        # Fallback extraction if model output tool calls in freeform text
                        if not yielded_native_tool_call and tools and accumulated_text:
                            _, fallback_tcs = ToolCallExtractor.extract_from_text(accumulated_text, tools)
                            for tc in fallback_tcs:
                                if tc.arguments:
                                    yield CompletionChunk(tool_call_delta=tc)

                        yield CompletionChunk(finish_reason="stop")

    async def _stream_openai_compatible(
        self,
        base_url: str,
        provider_label: str,
        messages: List[ChatMessage],
        tools: Optional[List[ToolDefinition]],
        model: str,
        temperature: float,
    ) -> AsyncGenerator[CompletionChunk, None]:
        """Stream from an OpenAI-compatible /chat/completions SSE endpoint (vLLM or llama-server)."""
        url = f"{base_url.rstrip('/')}/chat/completions"
        formatted_messages: List[Dict[str, Any]] = []
        for m in messages:
            msg_obj: Dict[str, Any] = {"role": m.role.value, "content": m.content}
            if m.tool_calls:
                msg_obj["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments),
                        },
                    }
                    for tc in m.tool_calls
                ]
            if m.tool_call_id:
                msg_obj["tool_call_id"] = m.tool_call_id
            if m.name:
                msg_obj["name"] = m.name
            formatted_messages.append(msg_obj)

        payload: Dict[str, Any] = {
            "model": model,
            "messages": formatted_messages,
            "temperature": temperature,
            "max_tokens": self.settings.max_new_tokens,
            "stream": True,
        }
        if tools:
            payload["tools"] = [t.model_dump() for t in tools]

        accumulated_text = ""
        pending_calls: Dict[int, Dict[str, Any]] = {}
        yielded_tool_calls = False

        async with self._make_async_client(timeout=self.settings.max_exec_timeout_sec) as client:
            async with client.stream("POST", url, json=payload) as response:
                if response.status_code != 200:
                    err_text = await response.aread()
                    raise RuntimeError(f"{provider_label} error ({response.status_code}): {err_text.decode()}")

                async for raw_line in response.aiter_lines():
                    line = raw_line.strip()
                    if not line or not line.startswith("data: "):
                        continue
                    data_str = line[6:]
                    if data_str == "[DONE]":
                        break

                    try:
                        chunk_json = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    choices = chunk_json.get("choices", [])
                    if not choices:
                        continue
                    choice = choices[0]
                    delta = choice.get("delta", {})
                    text = delta.get("content") or ""
                    finish = choice.get("finish_reason")
                    tool_calls = delta.get("tool_calls")

                    if tool_calls:
                        for pos, tc in enumerate(tool_calls):
                            idx = tc.get("index", pos)
                            entry = pending_calls.setdefault(
                                idx,
                                {
                                    "id": tc.get("id") or str(uuid.uuid4())[:8],
                                    "name": "",
                                    "args_parts": [],
                                    "args_dict": None,
                                },
                            )
                            if tc.get("id"):
                                entry["id"] = tc["id"]
                            func = tc.get("function", {})
                            if func.get("name"):
                                entry["name"] = func["name"]
                            raw_arg = func.get("arguments")
                            if isinstance(raw_arg, dict):
                                entry["args_dict"] = raw_arg
                            elif isinstance(raw_arg, str) and raw_arg:
                                entry["args_parts"].append(raw_arg)

                    if text:
                        accumulated_text += text
                        yield CompletionChunk(delta_text=text)

                    if finish:
                        for idx in sorted(pending_calls.keys()):
                            entry = pending_calls[idx]
                            raw_args = (
                                entry["args_dict"]
                                if entry["args_dict"] is not None
                                else "".join(entry["args_parts"])
                            )
                            normalized_args = self._normalize_tool_arguments(raw_args)
                            yielded_tool_calls = True
                            yield CompletionChunk(
                                tool_call_delta=ToolCall(
                                    id=entry["id"],
                                    name=entry["name"] or "unknown_tool",
                                    arguments=normalized_args,
                                )
                            )
                        pending_calls.clear()
                        if not yielded_tool_calls and tools and accumulated_text:
                            _, fallback_tcs = ToolCallExtractor.extract_from_text(accumulated_text, tools)
                            for tc in fallback_tcs:
                                if tc.arguments:
                                    yielded_tool_calls = True
                                    yield CompletionChunk(tool_call_delta=tc)
                        yield CompletionChunk(finish_reason=finish)

                for idx in sorted(pending_calls.keys()):
                    entry = pending_calls[idx]
                    raw_args = (
                        entry["args_dict"]
                        if entry["args_dict"] is not None
                        else "".join(entry["args_parts"])
                    )
                    normalized_args = self._normalize_tool_arguments(raw_args)
                    yielded_tool_calls = True
                    yield CompletionChunk(
                        tool_call_delta=ToolCall(
                            id=entry["id"],
                            name=entry["name"] or "unknown_tool",
                            arguments=normalized_args,
                        )
                    )
                if not yielded_tool_calls and tools and accumulated_text:
                    _, fallback_tcs = ToolCallExtractor.extract_from_text(accumulated_text, tools)
                    for tc in fallback_tcs:
                        if tc.arguments:
                            yielded_tool_calls = True
                            yield CompletionChunk(tool_call_delta=tc)

    async def _stream_vllm(
        self,
        messages: List[ChatMessage],
        tools: Optional[List[ToolDefinition]],
        model: str,
        temperature: float,
    ) -> AsyncGenerator[CompletionChunk, None]:
        """Stream from OpenAI-compatible vLLM /v1/chat/completions endpoint."""
        async for chunk in self._stream_openai_compatible(
            self.settings.vllm_base_url, "vLLM", messages, tools, model, temperature
        ):
            yield chunk
