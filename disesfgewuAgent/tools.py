"""Tools the model can call: definition, strict input checking, safe execution.

A tool declares its *effect*:

* ``reversible`` - reading, searching, computing. Safe to run again, so a
  transient failure may be retried and no approval is needed.
* ``irreversible`` - anything that changes the world (writes a file, sends a
  message, runs arbitrary code). Never retried automatically, and gated by the
  approval hook before every call.
"""

import asyncio
import inspect
import json
import time
import typing
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from disesfgewuAgent.model import ToolSpec

REVERSIBLE = "reversible"
IRREVERSIBLE = "irreversible"

MAX_RESULT_CHARS = 20000


class ToolError(Exception):
    """Raise from a tool to report a failure whose text the model should see."""


class RetryableToolError(ToolError):
    """A transient failure. Reversible tools are run again; others are not."""


@dataclass
class ToolResult:
    name: str
    ok: bool
    content: str  # what the model sees (JSON or text)
    error: str = ""
    duration_ms: int = 0
    attempts: int = 1
    effect: str = REVERSIBLE
    value: Any = None  # the tool's raw return value (not sent to the model)


@dataclass
class Tool:
    name: str
    func: Callable[..., Any]
    description: str = ""
    input_schema: Dict[str, Any] = field(
        default_factory=lambda: {"type": "object", "properties": {}}
    )
    effect: str = IRREVERSIBLE
    timeout: Optional[float] = None

    def __post_init__(self):
        if not self.name or not all(c.isalnum() or c in "_-" for c in self.name):
            raise ValueError(
                f"tool name {self.name!r} must be letters, digits, '_' or '-'"
            )
        if self.effect not in (REVERSIBLE, IRREVERSIBLE):
            raise ValueError("effect must be 'reversible' or 'irreversible'")

    def spec(self) -> ToolSpec:
        return ToolSpec(self.name, self.description, self.input_schema)


# --------------------------------------------------------------------------- #
# Schema from a function signature
# --------------------------------------------------------------------------- #
_JSON_TYPES = {str: "string", int: "integer", float: "number", bool: "boolean"}


def _schema_for(annotation) -> dict:
    if annotation in _JSON_TYPES:
        return {"type": _JSON_TYPES[annotation]}
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)
    if origin is typing.Union:
        inner = [a for a in args if a is not type(None)]
        if len(inner) == 1:
            return _schema_for(inner[0])
        return {}
    if origin in (list, tuple, set) or annotation in (list, tuple, set):
        schema = {"type": "array"}
        if args and args[0] is not Ellipsis:
            schema["items"] = _schema_for(args[0])
        return schema
    if origin is dict or annotation is dict:
        return {"type": "object"}
    if origin is typing.Literal:
        return {"enum": list(args)}
    return {}


def schema_from_function(func: Callable) -> dict:
    """JSON Schema for a function's keyword arguments, from its type hints."""
    try:
        hints = typing.get_type_hints(func)
    except Exception:
        hints = {}
    properties, required = {}, []
    for name, param in inspect.signature(func).parameters.items():
        if name in ("self", "cls") or param.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue
        properties[name] = _schema_for(hints.get(name, param.annotation))
        if param.default is inspect.Parameter.empty:
            required.append(name)
    schema = {"type": "object", "properties": properties, "additionalProperties": False}
    if required:
        schema["required"] = required
    return schema


def tool(
    func: Optional[Callable] = None,
    *,
    name: Optional[str] = None,
    description: Optional[str] = None,
    input_schema: Optional[dict] = None,
    effect: str = IRREVERSIBLE,
    timeout: Optional[float] = None,
):
    """Turn a function into a :class:`Tool`.

    The schema comes from the type hints and the description from the
    docstring unless given. ``effect`` defaults to ``irreversible`` - the safe
    assumption - so mark read-only tools ``effect="reversible"``::

        @tool(effect="reversible")
        def get_weather(city: str) -> dict:
            "Current weather for a city."
            ...
    """

    def wrap(f: Callable) -> Tool:
        return Tool(
            name=name or f.__name__,
            func=f,
            description=(description or inspect.getdoc(f) or "").strip(),
            input_schema=input_schema or schema_from_function(f),
            effect=effect,
            timeout=timeout,
        )

    return wrap(func) if func is not None else wrap


# --------------------------------------------------------------------------- #
# Input validation (the subset of JSON Schema tools actually use)
# --------------------------------------------------------------------------- #
_TYPE_CHECKS = {
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "array": lambda v: isinstance(v, list),
    "object": lambda v: isinstance(v, dict),
    "null": lambda v: v is None,
}


def validate_input(value, schema: dict, path: str = "input") -> List[str]:
    """Check ``value`` against ``schema``. Returns every problem found."""
    problems: List[str] = []
    if not isinstance(schema, dict):
        return problems
    expected = schema.get("type")
    if expected:
        kinds = expected if isinstance(expected, list) else [expected]
        if not any(_TYPE_CHECKS.get(k, lambda v: True)(value) for k in kinds):
            problems.append(f"{path} must be {' or '.join(kinds)}, got {type(value).__name__}")
            return problems
    if "enum" in schema and value not in schema["enum"]:
        problems.append(f"{path} must be one of {schema['enum']}")
    if isinstance(value, dict):
        properties = schema.get("properties") or {}
        for key in schema.get("required") or []:
            if key not in value:
                problems.append(f"{path}.{key} is required")
        for key, item in value.items():
            if key in properties:
                problems.extend(validate_input(item, properties[key], f"{path}.{key}"))
            elif schema.get("additionalProperties") is False:
                problems.append(f"{path}.{key} is not a known field")
    elif isinstance(value, list) and isinstance(schema.get("items"), dict):
        for i, item in enumerate(value):
            problems.extend(validate_input(item, schema["items"], f"{path}[{i}]"))
    return problems


def _render(value) -> str:
    if value is None:
        return "null"
    if isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(value, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            text = str(value)
    if len(text) > MAX_RESULT_CHARS:
        dropped = len(text) - MAX_RESULT_CHARS
        text = text[:MAX_RESULT_CHARS] + f"\n... [truncated {dropped} characters]"
    return text


class ToolBox:
    """A named set of tools with uniform, contained execution.

    ``call`` never raises: a bad name, invalid input, timeout or exception all
    come back as a failed :class:`ToolResult`, because the model must receive
    an answer for every call it makes.
    """

    def __init__(
        self,
        tools: Optional[List[Any]] = None,
        defaultTimeout: float = 60.0,
        maxRetries: int = 2,
        auditLog=None,
    ):
        self._tools: Dict[str, Tool] = {}
        self._defaultTimeout = defaultTimeout
        self._maxRetries = maxRetries
        self._audit = auditLog
        for item in tools or []:
            self.register(item)

    def register(self, item) -> Tool:
        entry = item if isinstance(item, Tool) else tool(item)
        if entry.name in self._tools:
            raise ValueError(f"duplicate tool name '{entry.name}'")
        self._tools[entry.name] = entry
        return entry

    def get(self, name: str) -> Optional[Tool]:
        return self._tools.get(name)

    def names(self) -> List[str]:
        return list(self._tools)

    def specs(self) -> List[ToolSpec]:
        return [t.spec() for t in self._tools.values()]

    def __len__(self) -> int:
        return len(self._tools)

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    async def _run(self, entry: Tool, tool_input: dict):
        if inspect.iscoroutinefunction(entry.func):
            return await entry.func(**tool_input)
        value = await asyncio.to_thread(entry.func, **tool_input)
        if inspect.isawaitable(value):
            value = await value
        return value

    async def call(self, name: str, tool_input: Optional[dict] = None) -> ToolResult:
        started = time.monotonic()
        entry = self._tools.get(name)
        if entry is None:
            known = ", ".join(self._tools) or "(none)"
            return self._finish(
                ToolResult(name, False, "", f"unknown tool '{name}'. Available: {known}"),
                started,
                tool_input,
            )
        result = ToolResult(name, False, "", effect=entry.effect)
        if not isinstance(tool_input, dict):
            result.error = "tool input must be a JSON object"
            return self._finish(result, started, tool_input)
        problems = validate_input(tool_input, entry.input_schema)
        if problems:
            result.error = "invalid input: " + "; ".join(problems)
            return self._finish(result, started, tool_input)

        timeout = entry.timeout or self._defaultTimeout
        # Only a reversible tool is ever run twice. An irreversible one may
        # already have acted when it failed, so it gets exactly one attempt.
        attempts = 1 + (self._maxRetries if entry.effect == REVERSIBLE else 0)
        for attempt in range(1, attempts + 1):
            result.attempts = attempt
            try:
                value = await asyncio.wait_for(self._run(entry, tool_input), timeout)
                result.ok, result.value, result.error = True, value, ""
                result.content = _render(value)
                break
            except asyncio.TimeoutError:
                # A timed-out function running in a thread cannot be killed
                # and may still finish its work; never retry it.
                result.error = f"timed out after {timeout:g}s"
                break
            except RetryableToolError as e:
                result.error = str(e) or "transient failure"
                if attempt < attempts:
                    await asyncio.sleep(min(2.0, 0.25 * 2 ** attempt))
            except ToolError as e:
                result.error = str(e) or "tool failed"
                break
            except Exception as e:  # contained: a tool bug must not kill the loop
                result.error = f"{type(e).__name__}: {e}"
                break
        return self._finish(result, started, tool_input)

    def _finish(self, result: ToolResult, started: float, tool_input) -> ToolResult:
        result.duration_ms = int((time.monotonic() - started) * 1000)
        if not result.ok:
            result.content = json.dumps({"error": result.error}, ensure_ascii=False)
        if self._audit is not None:
            self._audit.record(
                {
                    "kind": "tool",
                    "tool": result.name,
                    "effect": result.effect,
                    "input": tool_input,
                    "ok": result.ok,
                    "output": result.content if result.ok else None,
                    "error": result.error or None,
                    "attempts": result.attempts,
                    "duration_ms": result.duration_ms,
                }
            )
        return result
