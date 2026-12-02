"""Protocol adapters: ``Request`` -> HTTP payload and HTTP body -> ``Response``.

One pair of functions per protocol (``openai`` / ``anthropic`` / ``google`` /
``ollama``). They are pure: no I/O, so they are unit-tested without a network.
"""

import hashlib
import json
import re
from typing import Any, Dict, List, Optional, Tuple

from disesfgewuAgent.model import (
    STOP_END,
    STOP_FILTERED,
    STOP_MAX_TOKENS,
    STOP_OTHER,
    STOP_SEQUENCE,
    STOP_TOOL_CALLS,
    BadToolCallError,
    InvalidRequestError,
    Message,
    Request,
    Response,
    ToolCall,
    Usage,
)

EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")
_ANTHROPIC_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _system_text(request: Request) -> str:
    """All system text: the request's own plus any system-role messages.

    Merged into one block because several providers reject more than one.
    """
    parts = [request.system] if request.system else []
    parts += [m.content for m in request.messages if m.role == "system" and m.content]
    return "\n\n".join(parts)


def _reasoning(api: dict, request: Request):
    value = request.reasoning if request.reasoning is not None else api.get("reasoning")
    if isinstance(value, str):
        value = value.strip().lower() or None
    return value


def _max_tokens(api: dict, request: Request) -> int:
    return int(request.max_output_tokens or api["maxOutputToken"])


def _int(value) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


# --------------------------------------------------------------------------- #
# Anthropic
# --------------------------------------------------------------------------- #
def _anthropic_id(call_id: str) -> str:
    # The Messages API only accepts [A-Za-z0-9_-] ids. An id minted by another
    # provider (after a failover) is rewritten deterministically, so the
    # tool_use and its tool_result still match. Ids already in the rewritten
    # namespace are rewritten too, so two different ids can never collide.
    if _ANTHROPIC_ID.match(call_id) and not call_id.startswith("idx_"):
        return call_id
    return "idx_" + hashlib.sha256(call_id.encode("utf-8")).hexdigest()[:24]


def _anthropic_media(att) -> dict:
    kind = att.kind
    if kind not in ("image", "pdf"):
        raise InvalidRequestError(f"anthropic: {kind or att.media_type} input is not supported")
    if att.data:
        source = {"type": "base64", "media_type": att.media_type, "data": att.data}
    else:
        source = {"type": "url", "url": att.url}
    return {"type": "image" if kind == "image" else "document", "source": source}


def _anthropic_messages(request: Request) -> List[dict]:
    out: List[dict] = []

    def push(role: str, blocks: List[dict]) -> None:
        if not blocks:
            return
        # Consecutive turns of one role are merged: all results of a parallel
        # tool call must arrive in a single user message.
        if out and out[-1]["role"] == role:
            out[-1]["content"].extend(blocks)
        else:
            out.append({"role": role, "content": list(blocks)})

    for msg in request.messages:
        if msg.role == "system":
            continue
        if msg.role == "user":
            blocks = [_anthropic_media(att) for att in msg.attachments]
            if msg.content.strip():
                # Media first: models read a document before the question.
                blocks.append({"type": "text", "text": msg.content})
            push("user", blocks)
        elif msg.role == "tool":
            block = {
                "type": "tool_result",
                "tool_use_id": _anthropic_id(msg.tool_call_id),
                "content": msg.content if msg.content else "(empty)",
            }
            if msg.is_error:
                block["is_error"] = True
            push("user", [block])
        else:  # assistant
            replay = msg.replay or {}
            if replay.get("protocol") == "anthropic" and replay.get("content"):
                # Sent back unchanged: thinking blocks carry signatures that
                # are only valid byte-for-byte, in their original position.
                push("assistant", list(replay["content"]))
                continue
            blocks = []
            if msg.content.strip():
                blocks.append({"type": "text", "text": msg.content})
            for call in msg.tool_calls:
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": _anthropic_id(call.id),
                        "name": call.name,
                        "input": call.input or {},
                    }
                )
            push("assistant", blocks)
    if not out or out[0]["role"] != "user":
        raise InvalidRequestError("anthropic: the first message must be a user message")
    return out


def build_anthropic(api: dict, request: Request) -> Tuple[str, dict, dict]:
    headers = {
        "x-api-key": api.get("apiKey", ""),
        "anthropic-version": api.get("apiVersion", "2023-06-01"),
        "Content-Type": "application/json",
    }
    payload: Dict[str, Any] = {
        "model": api["modelName"],
        "max_tokens": _max_tokens(api, request),
        "messages": _anthropic_messages(request),
    }
    system = _system_text(request)
    if system:
        payload["system"] = system
    cache = api.get("promptCache", True)
    if cache == "always" or (cache and (request.tools or len(payload["messages"]) > 1)):
        # Automatic caching: the API caches the longest stable prefix, so the
        # system prompt, tools and earlier turns of a tool loop are re-read at
        # a fraction of the price instead of being billed in full every turn.
        # A one-shot request is left alone: writing a cache entry costs extra
        # and nothing would ever read it. Set "promptCache": "always" on the
        # model entry to cache those too (e.g. a large shared system prompt).
        payload["cache_control"] = {"type": "ephemeral"}
    if request.stop:
        payload["stop_sequences"] = list(request.stop)
    if request.tools:
        payload["tools"] = [
            {
                "name": t.name,
                "description": t.description,
                "input_schema": t.input_schema or {"type": "object"},
            }
            for t in request.tools
        ]
        if request.tool_choice == "none":
            payload["tool_choice"] = {"type": "none"}
        elif request.tool_choice == "required":
            payload["tool_choice"] = {"type": "any"}
        elif request.tool_choice != "auto":
            payload["tool_choice"] = {"type": "tool", "name": request.tool_choice}

    output_config: Dict[str, Any] = {}
    reasoning = _reasoning(api, request)
    if reasoning in (None, "default"):
        pass  # the model's own default (current models think adaptively)
    elif reasoning == "off":
        payload["thinking"] = {"type": "disabled"}
    elif reasoning == "adaptive":
        payload["thinking"] = {"type": "adaptive"}
    elif reasoning in EFFORT_LEVELS:
        payload["thinking"] = {"type": "adaptive"}
        output_config["effort"] = reasoning
    elif isinstance(reasoning, int) and not isinstance(reasoning, bool):
        # Fixed thinking budget: only for older models that still take one.
        if reasoning < 1024:
            raise InvalidRequestError("anthropic: a thinking budget must be >= 1024")
        if payload["max_tokens"] <= reasoning:
            raise InvalidRequestError(
                "anthropic: maxOutputToken must be larger than the thinking budget"
            )
        payload["thinking"] = {"type": "enabled", "budget_tokens": reasoning}
    else:
        raise InvalidRequestError(f"anthropic: unsupported reasoning setting {reasoning!r}")
    if request.json_schema:
        output_config["format"] = {"type": "json_schema", "schema": request.json_schema}
    if output_config:
        payload["output_config"] = output_config
    return api["endpointUrl"].rstrip("/"), headers, payload


_ANTHROPIC_STOP = {
    "end_turn": STOP_END,
    "tool_use": STOP_TOOL_CALLS,
    "max_tokens": STOP_MAX_TOKENS,
    "model_context_window_exceeded": STOP_MAX_TOKENS,
    "stop_sequence": STOP_SEQUENCE,
    "refusal": STOP_FILTERED,
}


def parse_anthropic(api: dict, data: dict) -> Response:
    blocks = data.get("content") or []
    text, reasoning, calls = [], [], []
    for block in blocks:
        kind = block.get("type")
        if kind == "text":
            text.append(block.get("text", ""))
        elif kind == "thinking":
            reasoning.append(block.get("thinking", ""))
        elif kind == "tool_use":
            tool_input = block.get("input")
            if not block.get("name") or not isinstance(tool_input, dict):
                raise BadToolCallError("anthropic: malformed tool_use block", api["modelName"])
            calls.append(ToolCall(block.get("id", ""), block["name"], tool_input))
    raw = data.get("usage") or {}
    cache_read = _int(raw.get("cache_read_input_tokens"))
    cache_write = _int(raw.get("cache_creation_input_tokens"))
    details = raw.get("output_tokens_details") or {}
    usage = Usage(
        input_tokens=_int(raw.get("input_tokens")) + cache_read + cache_write,
        output_tokens=_int(raw.get("output_tokens")),
        cache_read_tokens=cache_read,
        cache_write_tokens=cache_write,
        reasoning_tokens=_int(details.get("thinking_tokens")),
        known=bool(raw),
        requests=1,
    )
    details = data.get("stop_details") or {}
    return Response(
        text="".join(text),
        reasoning="\n".join(r for r in reasoning if r),
        tool_calls=calls,
        stop_reason=_ANTHROPIC_STOP.get(data.get("stop_reason"), STOP_OTHER),
        stop_detail=" - ".join(
            str(v) for v in (details.get("category"), details.get("explanation")) if v
        ),
        usage=usage,
        served_model=data.get("model", ""),
        replay={"protocol": "anthropic", "content": blocks},
    )


# --------------------------------------------------------------------------- #
# OpenAI-compatible chat completions (OpenAI, DeepSeek, NIM, vLLM, ...)
# --------------------------------------------------------------------------- #
def _openai_user(msg: Message, openai_style: bool) -> dict:
    if not msg.attachments:
        return {"role": "user", "content": msg.content}
    if not openai_style:  # Ollama: images only, as bare base64 strings
        for att in msg.attachments:
            if att.kind != "image" or not att.data:
                raise InvalidRequestError(
                    "ollama: only inline images are supported as attachments"
                )
        return {
            "role": "user",
            "content": msg.content,
            "images": [att.data for att in msg.attachments],
        }
    parts: List[dict] = []
    for att in msg.attachments:
        uri = att.url or f"data:{att.media_type};base64,{att.data}"
        if att.kind == "image":
            parts.append({"type": "image_url", "image_url": {"url": uri}})
        elif att.kind == "pdf" and att.data:
            parts.append(
                {"type": "file", "file": {"filename": att.name or "file.pdf", "file_data": uri}}
            )
        elif att.kind == "audio" and att.data:
            fmt = "mp3" if "mpeg" in att.media_type else "wav"
            parts.append({"type": "input_audio", "input_audio": {"data": att.data, "format": fmt}})
        else:
            raise InvalidRequestError(f"openai: cannot send {att.kind or att.media_type} input")
    if msg.content:
        parts.append({"type": "text", "text": msg.content})
    return {"role": "user", "content": parts}


def _openai_messages(request: Request, arguments_as_json: bool) -> List[dict]:
    out: List[dict] = []
    system = _system_text(request)
    if system:
        out.append({"role": "system", "content": system})
    for msg in request.messages:
        if msg.role == "system":
            continue
        if msg.role == "user":
            out.append(_openai_user(msg, arguments_as_json))
        elif msg.role == "tool":
            entry = {"role": "tool", "content": msg.content}
            if arguments_as_json:
                entry["tool_call_id"] = msg.tool_call_id
            else:
                entry["tool_name"] = msg.name
            out.append(entry)
        else:
            entry: Dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
            if msg.tool_calls:
                entry["tool_calls"] = [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "name": call.name,
                            "arguments": (
                                json.dumps(call.input or {}, ensure_ascii=False)
                                if arguments_as_json
                                else (call.input or {})
                            ),
                        },
                    }
                    for call in msg.tool_calls
                ]
            out.append(entry)
    return out


def _openai_tools(request: Request) -> List[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.input_schema or {"type": "object", "properties": {}},
            },
        }
        for t in request.tools
    ]


def build_openai(api: dict, request: Request) -> Tuple[str, dict, dict]:
    headers = {
        "Authorization": f"Bearer {api.get('apiKey', '')}",
        "Content-Type": "application/json",
    }
    payload: Dict[str, Any] = {
        "model": api["modelName"],
        "messages": _openai_messages(request, arguments_as_json=True),
        # Newer OpenAI models want "max_completion_tokens"; set
        # "maxTokensField" on the model entry to switch.
        api.get("maxTokensField", "max_tokens"): _max_tokens(api, request),
    }
    if request.stop:
        payload["stop"] = list(request.stop)
    if request.json_schema:
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "response", "schema": request.json_schema},
        }
    elif request.json_mode:
        payload["response_format"] = {"type": "json_object"}
    if request.tools:
        payload["tools"] = _openai_tools(request)
        if request.tool_choice in ("auto", "none", "required"):
            payload["tool_choice"] = request.tool_choice
        else:
            payload["tool_choice"] = {
                "type": "function",
                "function": {"name": request.tool_choice},
            }
    reasoning = _reasoning(api, request)
    if reasoning in (None, "default"):
        pass
    elif isinstance(reasoning, str) and reasoning not in ("off", "adaptive"):
        payload["reasoning_effort"] = reasoning
    elif reasoning == "off":
        payload["reasoning_effort"] = "none"
    else:
        raise InvalidRequestError(f"openai: unsupported reasoning setting {reasoning!r}")
    return api["endpointUrl"].rstrip("/"), headers, payload


_OPENAI_STOP = {
    "stop": STOP_END,
    "tool_calls": STOP_TOOL_CALLS,
    "function_call": STOP_TOOL_CALLS,
    "length": STOP_MAX_TOKENS,
    "content_filter": STOP_FILTERED,
}


def _text_of(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # content parts
        return "".join(
            p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"
        )
    return ""


def parse_openai(api: dict, data: dict) -> Response:
    choice = (data.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    calls = []
    for i, raw_call in enumerate(message.get("tool_calls") or []):
        fn = raw_call.get("function") or {}
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except json.JSONDecodeError:
                raise BadToolCallError(
                    f"openai: tool call '{fn.get('name')}' arguments are not valid JSON",
                    api["modelName"],
                )
        if not fn.get("name") or not isinstance(args, dict):
            raise BadToolCallError("openai: malformed tool call", api["modelName"])
        calls.append(ToolCall(raw_call.get("id") or f"call_{i}", fn["name"], args))
    raw = data.get("usage") or {}
    usage = Usage(
        input_tokens=_int(raw.get("prompt_tokens")),
        output_tokens=_int(raw.get("completion_tokens")),
        cache_read_tokens=_int((raw.get("prompt_tokens_details") or {}).get("cached_tokens")),
        reasoning_tokens=_int(
            (raw.get("completion_tokens_details") or {}).get("reasoning_tokens")
        ),
        known=bool(raw),
        requests=1,
    )
    stop = _OPENAI_STOP.get(choice.get("finish_reason"), STOP_OTHER)
    if calls:
        stop = STOP_TOOL_CALLS
    return Response(
        text=_text_of(message.get("content")),
        reasoning=message.get("reasoning_content") or message.get("reasoning") or "",
        tool_calls=calls,
        stop_reason=stop,
        usage=usage,
        served_model=data.get("model", ""),
    )


# --------------------------------------------------------------------------- #
# Google Gemini (generateContent)
# --------------------------------------------------------------------------- #
def _google_contents(request: Request) -> List[dict]:
    out: List[dict] = []

    def push(role: str, parts: List[dict]) -> None:
        if not parts:
            return
        if out and out[-1]["role"] == role:
            out[-1]["parts"].extend(parts)
        else:
            out.append({"role": role, "parts": list(parts)})

    for msg in request.messages:
        if msg.role == "system":
            continue
        if msg.role == "user":
            parts = []
            for att in msg.attachments:
                if att.data:
                    parts.append({"inlineData": {"mimeType": att.media_type, "data": att.data}})
                else:
                    parts.append({"fileData": {"mimeType": att.media_type, "fileUri": att.url}})
            if msg.content or not parts:
                parts.append({"text": msg.content})
            push("user", parts)
        elif msg.role == "tool":
            try:
                value = json.loads(msg.content)
            except (TypeError, ValueError):
                value = msg.content
            key = "error" if msg.is_error else "result"
            push(
                "user",
                [{"functionResponse": {"name": msg.name, "response": {key: value}}}],
            )
        else:
            replay = msg.replay or {}
            if replay.get("protocol") == "google" and replay.get("content"):
                # Keeps thought signatures, which Gemini requires back as-is.
                push("model", list(replay["content"]))
                continue
            parts = []
            if msg.content:
                parts.append({"text": msg.content})
            for call in msg.tool_calls:
                parts.append({"functionCall": {"name": call.name, "args": call.input or {}}})
            push("model", parts)
    return out


def build_google(api: dict, request: Request) -> Tuple[str, dict, dict]:
    base = api["endpointUrl"].rstrip("/")
    url = f"{base}/v1beta/models/{api['modelName']}:generateContent"
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api.get("apiKey", ""),
    }
    config: Dict[str, Any] = {"maxOutputTokens": _max_tokens(api, request)}
    if request.json_schema:
        config["responseMimeType"] = "application/json"
        config["responseJsonSchema"] = request.json_schema
    elif request.json_mode:
        config["responseMimeType"] = "application/json"
    if request.stop:
        config["stopSequences"] = list(request.stop)
    reasoning = _reasoning(api, request)
    if reasoning in (None, "default", "adaptive"):
        pass
    elif reasoning == "off":
        config["thinkingConfig"] = {"thinkingBudget": 0}
    elif isinstance(reasoning, int) and not isinstance(reasoning, bool):
        config["thinkingConfig"] = {"thinkingBudget": reasoning}
    elif isinstance(reasoning, str):
        config["thinkingConfig"] = {"thinkingLevel": reasoning}
    else:
        raise InvalidRequestError(f"google: unsupported reasoning setting {reasoning!r}")
    payload: Dict[str, Any] = {
        "contents": _google_contents(request),
        "generationConfig": config,
    }
    system = _system_text(request)
    if system:
        payload["systemInstruction"] = {"parts": [{"text": system}]}
    if request.tools:
        payload["tools"] = [
            {
                "functionDeclarations": [
                    {
                        "name": t.name,
                        "description": t.description,
                        "parametersJsonSchema": t.input_schema
                        or {"type": "object", "properties": {}},
                    }
                    for t in request.tools
                ]
            }
        ]
        calling: Dict[str, Any] = {"mode": "AUTO"}
        if request.tool_choice == "none":
            calling = {"mode": "NONE"}
        elif request.tool_choice == "required":
            calling = {"mode": "ANY"}
        elif request.tool_choice != "auto":
            calling = {"mode": "ANY", "allowedFunctionNames": [request.tool_choice]}
        payload["toolConfig"] = {"functionCallingConfig": calling}
    return url, headers, payload


_GOOGLE_STOP = {
    "STOP": STOP_END,
    "MAX_TOKENS": STOP_MAX_TOKENS,
    "SAFETY": STOP_FILTERED,
    "RECITATION": STOP_FILTERED,
    "BLOCKLIST": STOP_FILTERED,
    "PROHIBITED_CONTENT": STOP_FILTERED,
    "SPII": STOP_FILTERED,
}


def parse_google(api: dict, data: dict) -> Response:
    candidate = (data.get("candidates") or [{}])[0]
    parts = (candidate.get("content") or {}).get("parts") or []
    text, reasoning, calls = [], [], []
    for i, part in enumerate(parts):
        if "functionCall" in part:
            fc = part["functionCall"] or {}
            args = fc.get("args") or {}
            if not fc.get("name") or not isinstance(args, dict):
                raise BadToolCallError("google: malformed functionCall", api["modelName"])
            calls.append(ToolCall(fc.get("id") or f"call_{i}", fc["name"], args))
        elif "text" in part:
            (reasoning if part.get("thought") else text).append(part["text"])
    raw = data.get("usageMetadata") or {}
    usage = Usage(
        input_tokens=_int(raw.get("promptTokenCount")),
        output_tokens=_int(raw.get("candidatesTokenCount")) + _int(raw.get("thoughtsTokenCount")),
        cache_read_tokens=_int(raw.get("cachedContentTokenCount")),
        reasoning_tokens=_int(raw.get("thoughtsTokenCount")),
        known=bool(raw),
        requests=1,
    )
    if not data.get("candidates") and (data.get("promptFeedback") or {}).get("blockReason"):
        stop = STOP_FILTERED
    else:
        stop = _GOOGLE_STOP.get(candidate.get("finishReason"), STOP_OTHER)
    if calls:
        stop = STOP_TOOL_CALLS
    return Response(
        text="".join(text),
        reasoning="\n".join(reasoning),
        tool_calls=calls,
        stop_reason=stop,
        usage=usage,
        served_model=data.get("modelVersion", ""),
        replay={"protocol": "google", "content": parts} if parts else None,
    )


# --------------------------------------------------------------------------- #
# Ollama (/api/chat)
# --------------------------------------------------------------------------- #
def build_ollama(api: dict, request: Request) -> Tuple[str, dict, dict]:
    payload: Dict[str, Any] = {
        "model": api["modelName"],
        "messages": _openai_messages(request, arguments_as_json=False),
        "stream": False,
        "options": {"num_predict": _max_tokens(api, request)},
    }
    if request.stop:
        payload["options"]["stop"] = list(request.stop)
    if request.json_schema:
        payload["format"] = request.json_schema
    elif request.json_mode:
        payload["format"] = "json"
    if request.tools and request.tool_choice != "none":
        payload["tools"] = _openai_tools(request)
    reasoning = _reasoning(api, request)
    if reasoning in (None, "default"):
        pass
    elif reasoning == "off":
        payload["think"] = False
    elif reasoning == "adaptive":
        payload["think"] = True
    elif isinstance(reasoning, str):
        payload["think"] = reasoning
    else:
        raise InvalidRequestError(f"ollama: unsupported reasoning setting {reasoning!r}")
    return api["endpointUrl"].rstrip("/"), {"Content-Type": "application/json"}, payload


def parse_ollama(api: dict, data: dict) -> Response:
    message = data.get("message") or {}
    calls = []
    for i, raw_call in enumerate(message.get("tool_calls") or []):
        fn = raw_call.get("function") or {}
        args = fn.get("arguments") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                raise BadToolCallError("ollama: tool arguments are not JSON", api["modelName"])
        if not fn.get("name") or not isinstance(args, dict):
            raise BadToolCallError("ollama: malformed tool call", api["modelName"])
        calls.append(ToolCall(raw_call.get("id") or f"call_{i}", fn["name"], args))
    known = "prompt_eval_count" in data or "eval_count" in data
    usage = Usage(
        input_tokens=_int(data.get("prompt_eval_count")),
        output_tokens=_int(data.get("eval_count")),
        known=known,
        requests=1,
    )
    done = data.get("done_reason")
    stop = {"stop": STOP_END, "length": STOP_MAX_TOKENS}.get(done, STOP_OTHER if done else STOP_END)
    if calls:
        stop = STOP_TOOL_CALLS
    return Response(
        text=message.get("content") or "",
        reasoning=message.get("thinking") or "",
        tool_calls=calls,
        stop_reason=stop,
        usage=usage,
        served_model=data.get("model", ""),
    )


# Attachment kinds each protocol accepts when the model entry does not declare
# its own "modalities". Ollama defaults to text only: vision depends on the
# local model, so it has to be declared.
DEFAULT_MODALITIES = {
    "anthropic": ("image", "pdf"),
    "google": ("image", "pdf", "audio", "video"),
    "openai": ("image",),
    "ollama": (),
}

ADAPTERS = {
    "openai": (build_openai, parse_openai),
    "anthropic": (build_anthropic, parse_anthropic),
    "google": (build_google, parse_google),
    "ollama": (build_ollama, parse_ollama),
}


def get_adapter(protocol: Optional[str]):
    return ADAPTERS.get(protocol or "openai", ADAPTERS["openai"])
