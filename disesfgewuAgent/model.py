"""Provider-neutral request / response types and the error taxonomy.

Every protocol adapter (see ``providers.py``) maps these to and from its own
wire format, so the router, the tool loop and callers never touch a provider's
JSON directly.
"""

import base64
import mimetypes
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

# Why a model stopped. Adapters map every provider value onto one of these.
STOP_END = "end"
STOP_TOOL_CALLS = "tool_calls"
STOP_MAX_TOKENS = "max_tokens"
STOP_SEQUENCE = "stop_sequence"
STOP_FILTERED = "filtered"  # safety refusal / content filter
STOP_OTHER = "other"

ROLES = ("system", "user", "assistant", "tool")

# HTTP statuses worth sending the same request again for.
RETRYABLE_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504, 529})


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #
class LLMError(Exception):
    """Base class for everything the model layer raises."""


class InvalidRequestError(LLMError, ValueError):
    """The request is malformed. It is never sent, retried or failed over."""


class ProviderError(LLMError):
    """One model endpoint failed.

    ``retryable`` says whether sending the same request again can help
    (rate limit, overload, timeout). ``retry_after`` is the server's hint in
    seconds, when it gave one. ``body`` is a short, key-scrubbed excerpt.
    """

    def __init__(
        self,
        message: str,
        status: Optional[int] = None,
        retryable: bool = False,
        retry_after: Optional[float] = None,
        body: str = "",
        model: str = "",
    ):
        super().__init__(message)
        self.status = status
        self.retryable = retryable
        self.retry_after = retry_after
        self.body = body
        self.model = model


class BadToolCallError(ProviderError):
    """The model produced a tool call that cannot be used (bad JSON, no name).

    Retryable: a second sample usually comes back well-formed.
    """

    def __init__(self, message: str, model: str = ""):
        super().__init__(message, retryable=True, model=model)


class AllModelsFailedError(LLMError):
    """Every candidate model failed or was skipped. ``errors`` lists why."""

    def __init__(self, errors: List[str], causes: Optional[List[Exception]] = None):
        super().__init__("All LLM endpoints failed:\n" + "\n".join(errors))
        self.errors = list(errors)
        self.causes = list(causes or [])


# --------------------------------------------------------------------------- #
# Messages
# --------------------------------------------------------------------------- #
@dataclass
class ToolCall:
    id: str
    name: str
    input: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolSpec:
    """What the model is told about one tool."""

    name: str
    description: str = ""
    input_schema: Dict[str, Any] = field(
        default_factory=lambda: {"type": "object", "properties": {}}
    )


# Largest single attachment sent inline (bytes, before base64). Providers cap
# inline media at a few MB; bigger files should be extracted to text instead.
MAX_ATTACHMENT_BYTES = 20 * 1024 * 1024

_EXTRA_MEDIA_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".pdf": "application/pdf",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".m4a": "audio/mp4",
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
}


def media_kind(media_type: str) -> str:
    """"image" | "pdf" | "audio" | "video" | "" for a MIME type."""
    media_type = (media_type or "").lower()
    if media_type.startswith("image/"):
        return "image"
    if media_type == "application/pdf":
        return "pdf"
    if media_type.startswith("audio/"):
        return "audio"
    if media_type.startswith("video/"):
        return "video"
    return ""


def guess_media_type(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    return _EXTRA_MEDIA_TYPES.get(ext) or mimetypes.guess_type(path)[0] or ""


@dataclass
class Attachment:
    """Non-text input for a user message: an image, PDF, audio or video.

    Carries either inline ``data`` (base64) or a ``url``. Which kinds a model
    accepts is declared per model entry (``modalities``); the router skips
    models that cannot take a request's attachments.
    """

    media_type: str
    data: str = ""  # base64, no newlines
    url: str = ""
    name: str = ""

    @property
    def kind(self) -> str:
        return media_kind(self.media_type)

    @staticmethod
    def from_bytes(data: bytes, media_type: str, name: str = "") -> "Attachment":
        if len(data) > MAX_ATTACHMENT_BYTES:
            raise InvalidRequestError(
                f"attachment '{name or media_type}' is {len(data)} bytes; "
                f"the inline limit is {MAX_ATTACHMENT_BYTES}"
            )
        return Attachment(
            media_type=media_type,
            data=base64.standard_b64encode(data).decode("ascii"),
            name=name,
        )

    @staticmethod
    def from_path(path: str, media_type: str = "") -> "Attachment":
        media_type = media_type or guess_media_type(path)
        if not media_kind(media_type):
            raise InvalidRequestError(
                f"'{path}' is not an image, PDF, audio or video file "
                f"(media type {media_type or 'unknown'})"
            )
        with open(path, "rb") as f:
            return Attachment.from_bytes(f.read(), media_type, os.path.basename(path))

    @staticmethod
    def from_url(url: str, media_type: str = "", name: str = "") -> "Attachment":
        media_type = media_type or guess_media_type(url.split("?", 1)[0])
        return Attachment(media_type=media_type, url=url, name=name)


@dataclass
class Message:
    """One turn.

    * ``user`` / ``system``: ``content`` is the text. A user message may also
      carry ``attachments`` (images, PDFs, audio, video).
    * ``assistant``: ``content`` plus any ``tool_calls`` the model made.
      ``replay`` is the provider's own representation of the turn (thinking
      blocks, signatures). It is sent back verbatim to the *same* protocol and
      ignored by every other one, which is what keeps a conversation valid
      after failing over to a different provider.
    * ``tool``: the result of the call ``tool_call_id`` (``name`` is the tool's
      name, ``is_error`` marks a failed call).
    """

    role: str
    content: str = ""
    tool_calls: List[ToolCall] = field(default_factory=list)
    tool_call_id: str = ""
    name: str = ""
    is_error: bool = False
    replay: Optional[Dict[str, Any]] = None
    attachments: List[Attachment] = field(default_factory=list)

    @staticmethod
    def user(content: str, attachments: Optional[List[Attachment]] = None) -> "Message":
        return Message("user", content, attachments=list(attachments or []))

    @staticmethod
    def system(content: str) -> "Message":
        return Message("system", content)

    @staticmethod
    def assistant(content: str = "", tool_calls: Optional[List[ToolCall]] = None) -> "Message":
        return Message("assistant", content, tool_calls=list(tool_calls or []))

    @staticmethod
    def tool(tool_call_id: str, content: str, name: str = "", is_error: bool = False) -> "Message":
        return Message(
            "tool", content, tool_call_id=tool_call_id, name=name, is_error=is_error
        )


@dataclass
class Usage:
    """Token accounting. ``known`` separates "the provider did not say" from 0.

    ``input_tokens`` is the whole prompt, including the cached part;
    ``cache_read_tokens`` / ``cache_write_tokens`` break the cached part out.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    reasoning_tokens: int = 0
    known: bool = False
    requests: int = 0

    def add(self, other: "Usage") -> "Usage":
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cache_read_tokens += other.cache_read_tokens
        self.cache_write_tokens += other.cache_write_tokens
        self.reasoning_tokens += other.reasoning_tokens
        self.requests += other.requests
        self.known = self.known or other.known
        return self

    def to_dict(self) -> Dict[str, Any]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "requests": self.requests,
            "known": self.known,
        }


@dataclass
class Request:
    messages: List[Message]
    system: str = ""
    tools: List[ToolSpec] = field(default_factory=list)
    # "auto" | "none" | "required" | a tool name. Several current models reject
    # "required" and named choices; "auto" and "none" work everywhere.
    tool_choice: str = "auto"
    max_output_tokens: Optional[int] = None
    json_mode: bool = False
    json_schema: Optional[Dict[str, Any]] = None
    stop: List[str] = field(default_factory=list)
    # Reasoning depth for this request; overrides the model entry's
    # "reasoning" setting. See README "Reasoning".
    reasoning: Any = None
    # Pin one configured model. Disables failover.
    model: Optional[str] = None

    def validate(self) -> List[str]:
        """Return every problem at once (empty list = valid)."""
        problems = []
        if not self.messages:
            problems.append("messages must not be empty")
        tool_names = set()
        for spec in self.tools:
            if not spec.name:
                problems.append("a tool has no name")
            elif spec.name in tool_names:
                problems.append(f"duplicate tool name '{spec.name}'")
            tool_names.add(spec.name)
        if self.tool_choice not in ("auto", "none", "required"):
            if self.tool_choice not in tool_names:
                problems.append(
                    f"tool_choice '{self.tool_choice}' is not auto/none/required "
                    "or a declared tool"
                )
        elif self.tool_choice == "required" and not self.tools:
            problems.append("tool_choice 'required' needs at least one tool")
        if self.max_output_tokens is not None and self.max_output_tokens < 1:
            problems.append("max_output_tokens must be >= 1")

        pending = {}  # tool_call_id -> answered?
        for i, msg in enumerate(self.messages):
            if msg.role not in ROLES:
                problems.append(f"messages[{i}]: unknown role '{msg.role}'")
                continue
            if msg.attachments and msg.role != "user":
                problems.append(f"messages[{i}]: only user messages carry attachments")
            for att in msg.attachments:
                if not att.kind:
                    problems.append(
                        f"messages[{i}]: attachment '{att.name}' has unsupported "
                        f"media type '{att.media_type}'"
                    )
                elif not att.data and not att.url:
                    problems.append(f"messages[{i}]: attachment '{att.name}' is empty")
            if msg.role == "assistant":
                for call in msg.tool_calls:
                    if not call.id or not call.name:
                        problems.append(f"messages[{i}]: tool call needs id and name")
                    elif call.id in pending:
                        problems.append(f"messages[{i}]: duplicate tool call id '{call.id}'")
                    else:
                        pending[call.id] = False
            elif msg.role == "tool":
                if msg.tool_call_id not in pending:
                    problems.append(
                        f"messages[{i}]: tool result for unknown call '{msg.tool_call_id}'"
                    )
                else:
                    pending[msg.tool_call_id] = True
            elif msg.tool_calls:
                problems.append(f"messages[{i}]: only assistant messages carry tool_calls")
        unanswered = [cid for cid, done in pending.items() if not done]
        if unanswered:
            # Every provider rejects a call left without a result.
            problems.append(f"tool calls without a result: {', '.join(unanswered)}")
        return problems

    def modalities(self) -> List[str]:
        """The attachment kinds this request needs a model to accept."""
        kinds = []
        for msg in self.messages:
            for att in msg.attachments:
                if att.kind and att.kind not in kinds:
                    kinds.append(att.kind)
        return kinds


@dataclass
class Response:
    text: str = ""
    reasoning: str = ""
    tool_calls: List[ToolCall] = field(default_factory=list)
    stop_reason: str = STOP_END
    # Provider detail for a "filtered" stop, e.g. the refusal category.
    stop_detail: str = ""
    usage: Usage = field(default_factory=Usage)
    model: str = ""  # the configured model entry that answered
    served_model: str = ""  # the model id the provider reports
    protocol: str = ""
    replay: Optional[Dict[str, Any]] = None
    request_id: str = ""
    attempts: int = 1

    def to_message(self) -> Message:
        """The assistant turn to append to the conversation."""
        return Message(
            "assistant",
            self.text,
            tool_calls=list(self.tool_calls),
            replay=self.replay,
        )
