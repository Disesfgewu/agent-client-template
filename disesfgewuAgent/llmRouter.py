import asyncio
import email.utils
import json
import logging
import os
import random
import re
import time
from typing import Dict, List, Optional

import httpx
from dotenv import load_dotenv

from disesfgewuAgent.model import (
    RETRYABLE_STATUS,
    STOP_FILTERED,
    AllModelsFailedError,
    InvalidRequestError,
    LLMError,
    Message,
    ProviderError,
    Request,
    Response,
    Usage,
)
from disesfgewuAgent.providers import DEFAULT_MODALITIES, get_adapter

logger = logging.getLogger(__name__)

_ENV_REF = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
# Template values people forget to replace ("sk-your-openai-key").
_PLACEHOLDER_KEY = re.compile(r"^(sk-(ant-)?)?your[-_]", re.IGNORECASE)

DEFAULT_TIMEOUT = 180.0  # seconds per HTTP attempt
DEFAULT_MAX_RETRIES = 2  # extra attempts on the same model
BACKOFF_BASE = 1.0
BACKOFF_CAP = 30.0
MAX_RETRY_AFTER = 60.0  # a longer server hint means "use another model"
DEFAULT_COOLDOWN = 60.0  # how long a dead endpoint is tried last
MAX_BODY_BYTES = 8 * 1024 * 1024


def _expandEnv(value):
    if not isinstance(value, str):
        return value
    return _ENV_REF.sub(lambda m: os.getenv(m.group(1), ""), value)


def _parseRetryAfter(value: Optional[str]) -> Optional[float]:
    """Seconds from a Retry-After header (delta-seconds or an HTTP date)."""
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = email.utils.parsedate_to_datetime(value)
        return max(0.0, when.timestamp() - time.time())
    except (TypeError, ValueError):
        return None


class llmRouter:
    """Routes a request across the configured models.

    Per model: a rate limit, then retries with backoff on transient errors.
    Across models: difficulty-tiered ordering, a fit guard for the context
    window and input modalities, and failover to the next candidate.
    """

    def __init__(
        self,
        config,
        priority: str = "",
        complexityThreshold: int = 4000,
        maxRetries: int = DEFAULT_MAX_RETRIES,
        timeout: float = DEFAULT_TIMEOUT,
        cooldown: float = DEFAULT_COOLDOWN,
        auditLog=None,
    ) -> None:
        # Explicit config injection (no package-relative file lookups), so the
        # router works the same whether run from a checkout or pip-installed.
        # `config` is either a list of model dicts or a path to a JSON file.
        # complexityThreshold: prompt length (chars) above which the
        # "taskComplex" strategy treats a task as hard (see
        # priorityAlgorithmByTaskComplex).
        if config is None:
            raise ValueError(
                "llmRouter requires a model config: pass a list of model dicts "
                "or a path to a JSON file describing them."
            )
        if isinstance(config, (str, os.PathLike)):
            with open(config, "r", encoding="utf-8") as f:
                config = json.load(f)
        # Keys referenced by "apiKeyEnv" / "${VAR}" may live in a local .env.
        load_dotenv()
        self._complexity_threshold = complexityThreshold
        self._maxRetries = maxRetries
        self._timeout = timeout
        self._cooldown = cooldown
        self._audit = auditLog
        self._api = self.decompose(config, priority)
        self._asyncClient: Optional[httpx.AsyncClient] = None

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #
    async def _getClient(self) -> httpx.AsyncClient:
        # An httpx client's connections belong to the event loop that opened
        # them. Callers that run several asyncio.run() calls on one router
        # would otherwise get "Event loop is closed" from a pooled connection.
        loop = asyncio.get_running_loop()
        owner = getattr(self, "_clientLoop", None)
        if owner is not loop:
            # A client that was handed in (owner unknown) is kept as it is.
            if owner is not None:
                self._asyncClient = None
            self._clientLoop = loop
        if self._asyncClient is None or self._asyncClient.is_closed:
            # Redirects are never followed: a redirect would forward the API
            # key to whatever host the response names.
            self._asyncClient = httpx.AsyncClient(
                timeout=httpx.Timeout(getattr(self, "_timeout", DEFAULT_TIMEOUT), connect=15.0),
                follow_redirects=False,
            )
        return self._asyncClient

    async def close(self) -> None:
        if self._asyncClient and not self._asyncClient.is_closed:
            owner = getattr(self, "_clientLoop", None)
            if owner is None or owner is asyncio.get_running_loop():
                await self._asyncClient.aclose()
            else:
                # Its loop is gone; the connections cannot be closed from here.
                self._asyncClient = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        await self.close()

    # ------------------------------------------------------------------ #
    # Config
    # ------------------------------------------------------------------ #
    def decompose(self, api: list, priority: str = "") -> dict:
        models = {}
        for item in api:
            model_name = item["modelName"]
            protocol = item.get("protocol", "openai")
            # The key comes from "apiKeyEnv" (name of an environment variable)
            # or from "apiKey", where "${VAR}" is expanded. Keeping the secret
            # in the environment means the config file can be committed.
            key = ""
            if item.get("apiKeyEnv"):
                key = os.getenv(item["apiKeyEnv"], "")
            if not key:
                key = _expandEnv(item.get("apiKey", "")) or ""
            entry = {
                "provider": item["provider"],
                "protocol": protocol,
                "endpointUrl": _expandEnv(item["endpointUrl"]),
                "modelName": item["modelName"],
                "maxInputToken": item["maxInputToken"],
                "maxOutputToken": item["maxOutputToken"],
                "apiKey": key,
                # Capability tier (higher = more capable). Drives difficulty
                # tiering in priorityAlgorithmByTaskComplex. Defaults to 2.
                "tier": item.get("tier", 2),
                # Attachment kinds the model accepts (image / pdf / audio /
                # video). Defaults by protocol; declare it to override.
                "modalities": list(
                    item["modalities"]
                    if "modalities" in item
                    else DEFAULT_MODALITIES.get(protocol, ())
                ),
            }
            # Optional per-model settings, passed through when present.
            for optional in (
                "reasoning",
                "rpm",
                "timeout",
                "maxRetries",
                "promptCache",
                "apiVersion",
                "maxTokensField",
                "tools",
            ):
                if optional in item:
                    entry[optional] = item[optional]
            # A model with no usable key is kept (so getApi still finds it)
            # but routed around, instead of failing a request on every call.
            # An empty key is allowed (local OpenAI-compatible servers need none),
            # but a key that was clearly never filled in is not worth a request.
            if item.get("apiKeyEnv") and not key:
                entry["disabled"] = f"no API key (environment variable {item['apiKeyEnv']} is not set)"
            elif key and _PLACEHOLDER_KEY.match(key):
                entry["disabled"] = "apiKey is still the template placeholder"
            models[model_name] = entry

        self._priority_strategy = priority

        return {"models": models}

    def getApi(self, modelName: str) -> Optional[dict]:
        if modelName in self._api["models"]:
            return self._api["models"][modelName]
        return None

    def _usableModels(self) -> dict:
        models = self._api["models"]
        usable = {n: a for n, a in models.items() if not a.get("disabled")}
        return usable or models

    def getMinInputToken(self) -> int:
        return min(api["maxInputToken"] for api in self._usableModels().values())

    def getMaxInputToken(self) -> int:
        return max(api["maxInputToken"] for api in self._usableModels().values())

    def supports(self, modality: str) -> bool:
        """True when at least one usable model accepts this attachment kind."""
        return any(modality in api.get("modalities", ()) for api in self._usableModels().values())

    # ------------------------------------------------------------------ #
    # Usage accounting
    # ------------------------------------------------------------------ #
    @property
    def usage(self) -> Usage:
        """Tokens spent by this router since creation (or resetUsage())."""
        total = Usage()
        for item in getattr(self, "_usageByModel", {}).values():
            total.add(item)
        return total

    def usageByModel(self) -> Dict[str, dict]:
        return {name: u.to_dict() for name, u in getattr(self, "_usageByModel", {}).items()}

    def resetUsage(self) -> None:
        self._usageByModel = {}

    def _recordUsage(self, model: str, usage: Usage) -> None:
        if not hasattr(self, "_usageByModel"):
            self._usageByModel = {}
        self._usageByModel.setdefault(model, Usage()).add(usage)

    # ------------------------------------------------------------------ #
    # Routing
    # ------------------------------------------------------------------ #
    def _getPriorityList(
        self, inputStr: str, priority: str = "", isComplex=None
    ) -> list:
        strategy = priority or self._priority_strategy
        models = self._api["models"]
        if strategy == "maxTokens":
            ordered = self.priorityAlgorithmByMaxTokens(models)
        elif strategy == "taskComplex":
            ordered = self.priorityAlgorithmByTaskComplex(models, inputStr, isComplex)
        else:
            ordered = self.priorityAlgorithm(models)
        # Endpoints that just failed for a non-transient reason (bad key,
        # connection refused) go last until their cooldown ends, so a dead
        # local model does not cost a round trip on every step of a loop.
        down = getattr(self, "_down", {})
        now = time.monotonic()
        healthy = [m for m in ordered if down.get(m, 0) <= now]
        cooling = [m for m in ordered if down.get(m, 0) > now]
        return healthy + cooling

    def _candidates(self, inputStr, modelName, priority, isComplex) -> list:
        if modelName:
            if not self.getApi(modelName):
                raise ValueError(f"Model '{modelName}' not found in config")
            return [modelName]
        return self._getPriorityList(inputStr, priority, isComplex)

    def _skipReason(self, api: dict, inputToken: int, modalities, needsTools: bool, pinned: bool):
        if api.get("disabled") and not pinned:
            return f"skipped, {api['disabled']}"
        if inputToken > int(api["maxInputToken"]):
            return (
                f"skipped, input {inputToken} tokens "
                f"exceeds maxInputToken {api['maxInputToken']}"
            )
        missing = [m for m in modalities if m not in api.get("modalities", ())]
        if missing:
            return f"skipped, does not accept {'/'.join(missing)} input"
        if needsTools and api.get("tools") is False:
            return "skipped, model entry declares tools: false"
        return None

    def _markDown(self, model: str, error: Exception) -> None:
        status = getattr(error, "status", None)
        if status in (401, 403, 404) or isinstance(
            getattr(error, "__cause__", None), httpx.ConnectError
        ):
            if not hasattr(self, "_down"):
                self._down = {}
            self._down[model] = time.monotonic() + getattr(self, "_cooldown", DEFAULT_COOLDOWN)

    async def connect(
        self,
        inputStr: str,
        modelName: str = None,
        priority: str = "",
        inputToken=0,
        isComplex=None,
        jsonMode=False,
        attachments=None,
    ):
        """Send one prompt, get the answer text. See chat() for the full API."""
        priority_list = self._candidates(inputStr, modelName, priority, isComplex)
        modalities = Request([Message.user(inputStr, attachments)]).modalities()

        errors = []
        causes = []
        for model_name in priority_list:
            api = self.getApi(model_name)
            if not api:
                continue
            reason = self._skipReason(api, inputToken, modalities, False, bool(modelName))
            if reason:
                errors.append(f"{model_name}: {reason}")
                continue
            try:
                if attachments:
                    answer = await self._callLLM(api, inputStr, jsonMode, attachments=attachments)
                else:
                    answer = await self._callLLM(api, inputStr, jsonMode)
                logger.info(
                    "Routed to '%s' (tier %s, %s, %s tokens in)",
                    model_name,
                    api.get("tier", 2),
                    api.get("protocol", "openai"),
                    inputToken,
                )
                return answer
            except InvalidRequestError:
                raise
            except Exception as e:
                errors.append(f"{model_name}: {str(e)}")
                causes.append(e)
                self._markDown(model_name, e)
                continue

        raise AllModelsFailedError(errors, causes)

    async def chat(
        self,
        request: Request,
        priority: str = "",
        inputToken: int = 0,
        isComplex=None,
    ) -> Response:
        """Send a structured request (messages, tools, attachments).

        Tries the candidate models in priority order. A model is skipped when
        the input does not fit its window, when it cannot take the request's
        attachments, or when it has no key. Each model retries transient
        errors itself before the next candidate is tried.
        """
        problems = request.validate()
        if problems:
            raise InvalidRequestError("; ".join(problems))
        hint = next((m.content for m in reversed(request.messages) if m.role == "user"), "")
        priority_list = self._candidates(hint, request.model, priority, isComplex)
        modalities = request.modalities()

        errors = []
        causes = []
        refused: Optional[Response] = None
        for model_name in priority_list:
            api = self.getApi(model_name)
            if not api:
                continue
            reason = self._skipReason(
                api, inputToken, modalities, bool(request.tools), bool(request.model)
            )
            if reason:
                errors.append(f"{model_name}: {reason}")
                continue
            try:
                response = await self._send(api, request)
                if (
                    response.stop_reason == STOP_FILTERED
                    and not response.tool_calls
                    and not request.model
                ):
                    # A refusal is one model's decision: give the next
                    # candidate a chance, and hand the refusal back only if
                    # nobody answers.
                    refused = refused or response
                    errors.append(f"{model_name}: declined ({response.stop_detail or 'filtered'})")
                    continue
                logger.info(
                    "Routed to '%s' (tier %s, %s, %s in / %s out tokens)",
                    model_name,
                    api.get("tier", 2),
                    api.get("protocol", "openai"),
                    response.usage.input_tokens,
                    response.usage.output_tokens,
                )
                return response
            except InvalidRequestError:
                raise
            except Exception as e:
                errors.append(f"{model_name}: {str(e)}")
                causes.append(e)
                self._markDown(model_name, e)
                continue

        if refused is not None:
            return refused
        raise AllModelsFailedError(errors, causes)

    # ------------------------------------------------------------------ #
    # One model: rate limit + retry
    # ------------------------------------------------------------------ #
    async def _awaitRate(self, api: dict) -> None:
        rpm = api.get("rpm")
        if not rpm:
            return
        if not hasattr(self, "_nextSlot"):
            self._nextSlot = {}
            self._rateLock = asyncio.Lock()
        interval = 60.0 / float(rpm)
        async with self._rateLock:
            now = time.monotonic()
            slot = max(now, self._nextSlot.get(api["modelName"], 0.0))
            self._nextSlot[api["modelName"]] = slot + interval
        if slot > now:
            await asyncio.sleep(slot - now)

    @staticmethod
    def _backoff(attempt: int, retry_after: Optional[float]) -> float:
        # Equal jitter: wait between half and all of the exponential ceiling,
        # so parallel callers do not retry in lockstep.
        ceiling = min(BACKOFF_CAP, BACKOFF_BASE * (2 ** attempt))
        delay = ceiling / 2 + random.uniform(0, ceiling / 2)
        return max(delay, retry_after or 0.0)

    async def _send(self, api: dict, request: Request) -> Response:
        """Call one model, retrying transient failures. Returns a Response."""
        retries = int(api.get("maxRetries", getattr(self, "_maxRetries", DEFAULT_MAX_RETRIES)))
        attempt = 0
        while True:
            await self._awaitRate(api)
            try:
                response = await self._attempt(api, request, attempt)
                response.attempts = attempt + 1
                return response
            except ProviderError as e:
                if not e.retryable or attempt >= retries:
                    raise
                if e.retry_after is not None and e.retry_after > MAX_RETRY_AFTER:
                    # Asked to wait longer than we are willing to: give the
                    # time to another model instead.
                    raise
                delay = self._backoff(attempt, e.retry_after)
                logger.warning(
                    "'%s' attempt %d failed (%s); retrying in %.1fs",
                    api["modelName"],
                    attempt + 1,
                    e,
                    delay,
                )
                await asyncio.sleep(delay)
                attempt += 1

    def _scrub(self, text: str, api: dict) -> str:
        key = api.get("apiKey") or ""
        if key and len(key) >= 6:
            text = text.replace(key, "[REDACTED]")
        return text

    async def _attempt(self, api: dict, request: Request, attempt: int) -> Response:
        build, parse = get_adapter(api.get("protocol"))
        url, headers, payload = build(api, request)
        client = await self._getClient()
        model = api["modelName"]
        started = time.monotonic()
        audit = getattr(self, "_audit", None)
        span = {
            "kind": "model",
            "model": model,
            "protocol": api.get("protocol", "openai"),
            "attempt": attempt + 1,
            "request": payload,
        }
        kwargs = {}
        if api.get("timeout"):
            kwargs["timeout"] = float(api["timeout"])
        try:
            try:
                http = await client.post(url, json=payload, headers=headers, **kwargs)
            except httpx.TimeoutException as e:
                raise ProviderError(
                    f"timed out after {time.monotonic() - started:.0f}s",
                    retryable=True,
                    model=model,
                ) from e
            except httpx.ConnectError as e:
                # Refused / unresolvable: the endpoint is not there. Retrying
                # in a second will not bring it up, so fail over at once.
                raise ProviderError(
                    self._scrub(f"cannot connect: {e}", api), retryable=False, model=model
                ) from e
            except httpx.TransportError as e:
                raise ProviderError(
                    self._scrub(f"transport error: {type(e).__name__}: {e}", api),
                    retryable=True,
                    model=model,
                ) from e

            if http.status_code != 200:
                excerpt = self._scrub(http.text[:500], api)
                raise ProviderError(
                    f"HTTP {http.status_code}: {excerpt}",
                    status=http.status_code,
                    retryable=http.status_code in RETRYABLE_STATUS,
                    retry_after=_parseRetryAfter(http.headers.get("retry-after")),
                    body=excerpt,
                    model=model,
                )
            if len(http.content) > MAX_BODY_BYTES:
                raise ProviderError("response body too large", model=model)
            try:
                data = http.json()
            except ValueError as e:
                raise ProviderError(
                    "response is not JSON", status=200, retryable=True, model=model
                ) from e
            try:
                response = parse(api, data)
            except ProviderError:
                raise
            except (KeyError, IndexError, TypeError, AttributeError) as e:
                raise ProviderError(
                    f"unexpected response shape: {type(e).__name__}: {e}",
                    status=200,
                    retryable=True,
                    model=model,
                ) from e
        except Exception as e:
            if audit is not None:
                span["error"] = str(e)
                span["duration_ms"] = int((time.monotonic() - started) * 1000)
                audit.record(span)
            raise

        response.model = model
        response.protocol = api.get("protocol", "openai")
        response.request_id = (
            http.headers.get("request-id") or http.headers.get("x-request-id") or ""
        )
        self._recordUsage(model, response.usage)
        self._lastResponse = response
        if audit is not None:
            span["duration_ms"] = int((time.monotonic() - started) * 1000)
            span["response"] = {
                "text": response.text,
                "tool_calls": [
                    {"id": c.id, "name": c.name, "input": c.input} for c in response.tool_calls
                ],
                "stop_reason": response.stop_reason,
                "served_model": response.served_model,
                "request_id": response.request_id,
                "usage": response.usage.to_dict(),
            }
            audit.record(span)
        return response

    @property
    def lastResponse(self) -> Optional[Response]:
        return getattr(self, "_lastResponse", None)

    # ------------------------------------------------------------------ #
    # Text-in / text-out helpers (the original API)
    # ------------------------------------------------------------------ #
    async def _callLLM(
        self, api: dict, inputStr: str, jsonMode: bool = False, attachments=None
    ) -> str:
        request = Request([Message.user(inputStr, attachments)], json_mode=jsonMode)
        response = await self._send(api, request)
        if not response.text:
            detail = f": {response.stop_detail}" if response.stop_detail else ""
            raise ProviderError(
                f"No text content in response (stop reason: {response.stop_reason}{detail})",
                model=api["modelName"],
            )
        return response.text

    async def _callOpenAI(self, api: dict, inputStr: str, jsonMode: bool = False) -> str:
        return await self._callLLM(dict(api, protocol="openai"), inputStr, jsonMode)

    async def _callAnthropic(self, api: dict, inputStr: str, jsonMode: bool = False) -> str:
        return await self._callLLM(dict(api, protocol="anthropic"), inputStr, jsonMode)

    async def _callGoogle(self, api: dict, inputStr: str, jsonMode: bool = False) -> str:
        return await self._callLLM(dict(api, protocol="google"), inputStr, jsonMode)

    async def _callOllama(self, api: dict, inputStr: str, jsonMode: bool = False) -> str:
        return await self._callLLM(dict(api, protocol="ollama"), inputStr, jsonMode)

    # ------------------------------------------------------------------ #
    # Priority strategies
    # ------------------------------------------------------------------ #
    def priorityAlgorithm(self, models: dict) -> list:
        return list(models.keys())

    def priorityAlgorithmByMaxTokens(self, models: dict) -> list:
        sorted_models = sorted(
            models.items(),
            key=lambda x: x[1]["maxInputToken"] + x[1]["maxOutputToken"],
            reverse=True,
        )
        return [name for name, _ in sorted_models]

    def priorityAlgorithmByTaskComplex(
        self, models: dict, inputStr: str, isComplex=None
    ) -> list:
        # Hard tasks prefer higher-tier (more capable) models; easy tasks prefer
        # the lowest-tier model first to save cost. Within a tier, ties break by
        # window size (bigger first for hard tasks). The token-fit guard in
        # connect() still drops any model whose window cannot hold the input.
        #
        # isComplex is decided by the caller from richer signals (see
        # AgentClient._assessComplexity). When not provided we fall back to a
        # crude prompt-length check so the router still works standalone.
        if isComplex is None:
            isComplex = len(inputStr) > getattr(self, "_complexity_threshold", 4000)
        sorted_models = sorted(
            models.items(),
            key=lambda x: (x[1].get("tier", 2), x[1]["maxInputToken"]),
            reverse=isComplex,
        )
        return [name for name, _ in sorted_models]


__all__ = ["llmRouter", "LLMError", "ProviderError", "AllModelsFailedError"]
