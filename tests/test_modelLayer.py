"""Offline tests for the model layer: adapters, retry, rate limit, failover."""

import asyncio
import json
import os
import sys
import unittest
from unittest.mock import patch

import httpx

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from disesfgewuAgent.llmRouter import llmRouter, _parseRetryAfter
from disesfgewuAgent.model import (
    STOP_FILTERED,
    STOP_MAX_TOKENS,
    STOP_TOOL_CALLS,
    AllModelsFailedError,
    Attachment,
    BadToolCallError,
    InvalidRequestError,
    Message,
    ProviderError,
    Request,
    ToolCall,
    ToolSpec,
)
from disesfgewuAgent.providers import (
    build_anthropic,
    build_google,
    build_ollama,
    build_openai,
    parse_anthropic,
    parse_google,
    parse_ollama,
    parse_openai,
)

routerModule = sys.modules["disesfgewuAgent.llmRouter"]

PNG = Attachment(media_type="image/png", data="aGVsbG8=", name="a.png")
WEATHER = ToolSpec(
    "get_weather",
    "Weather for a city.",
    {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
)


def entry(name="m", protocol="anthropic", **extra):
    base = {
        "provider": "x",
        "protocol": protocol,
        "endpointUrl": f"https://{name}.test/v1/messages",
        "modelName": name,
        "maxInputToken": 1000,
        "maxOutputToken": 256,
        "apiKey": "secret-key-123456",
    }
    base.update(extra)
    return base


def tool_conversation():
    return [
        Message.user("weather?"),
        Message.assistant("checking", [ToolCall("call_1", "get_weather", {"city": "Taipei"})]),
        Message.tool("call_1", '{"temp": 23}', "get_weather"),
    ]


class TestRequestValidation(unittest.TestCase):
    def test_reports_every_problem(self):
        req = Request(
            [Message("robot", "x")],
            tools=[ToolSpec("a"), ToolSpec("a")],
            tool_choice="missing",
            max_output_tokens=0,
        )
        problems = req.validate()
        self.assertEqual(len(problems), 4)

    def test_unanswered_tool_call_is_invalid(self):
        req = Request([Message.user("hi"), Message.assistant("", [ToolCall("c1", "t", {})])])
        self.assertTrue(any("without a result" in p for p in req.validate()))

    def test_result_for_unknown_call_is_invalid(self):
        req = Request([Message.user("hi"), Message.tool("nope", "{}", "t")])
        self.assertTrue(any("unknown call" in p for p in req.validate()))

    def test_valid_tool_round_trip(self):
        self.assertEqual(Request(tool_conversation(), tools=[WEATHER]).validate(), [])

    def test_modalities(self):
        req = Request([Message.user("look", [PNG, Attachment("application/pdf", data="eA==")])])
        self.assertEqual(req.modalities(), ["image", "pdf"])

    def test_attachment_size_limit(self):
        with patch("disesfgewuAgent.model.MAX_ATTACHMENT_BYTES", 4):
            with self.assertRaises(InvalidRequestError):
                Attachment.from_bytes(b"12345", "image/png")


class TestAnthropicAdapter(unittest.TestCase):
    def test_system_tools_and_cache(self):
        req = Request(
            [Message.system("be brief"), Message.user("hi")], system="base", tools=[WEATHER]
        )
        url, headers, payload = build_anthropic(entry(), req)
        self.assertEqual(headers["x-api-key"], "secret-key-123456")
        self.assertEqual(payload["system"], "base\n\nbe brief")
        self.assertEqual(payload["tools"][0]["input_schema"], WEATHER.input_schema)
        self.assertNotIn("tool_choice", payload)
        self.assertEqual(payload["cache_control"], {"type": "ephemeral"})
        self.assertEqual(payload["messages"], [{"role": "user", "content": [{"type": "text", "text": "hi"}]}])

    def test_one_shot_is_not_cached_unless_forced(self):
        req = Request([Message.user("hi")])
        self.assertNotIn("cache_control", build_anthropic(entry(), req)[2])
        self.assertIn("cache_control", build_anthropic(entry(promptCache="always"), req)[2])
        multi = Request([Message.user("a"), Message.assistant("b"), Message.user("c")])
        self.assertNotIn("cache_control", build_anthropic(entry(promptCache=False), multi)[2])

    def test_tool_results_merge_into_one_user_message(self):
        msgs = [
            Message.user("go"),
            Message.assistant(
                "", [ToolCall("a1", "get_weather", {"city": "A"}), ToolCall("a2", "get_weather", {"city": "B"})]
            ),
            Message.tool("a1", "1", "get_weather"),
            Message.tool("a2", "boom", "get_weather", is_error=True),
        ]
        payload = build_anthropic(entry(), Request(msgs, tools=[WEATHER]))[2]
        self.assertEqual([m["role"] for m in payload["messages"]], ["user", "assistant", "user"])
        results = payload["messages"][2]["content"]
        self.assertEqual([b["tool_use_id"] for b in results], ["a1", "a2"])
        self.assertTrue(results[1]["is_error"])
        self.assertNotIn("is_error", results[0])

    def test_replay_is_sent_back_verbatim(self):
        raw = [
            {"type": "thinking", "thinking": "", "signature": "sig"},
            {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "X"}},
        ]
        assistant = Message.assistant("", [ToolCall("toolu_1", "get_weather", {"city": "X"})])
        assistant.replay = {"protocol": "anthropic", "content": raw}
        msgs = [Message.user("go"), assistant, Message.tool("toolu_1", "ok", "get_weather")]
        payload = build_anthropic(entry(), Request(msgs, tools=[WEATHER]))[2]
        self.assertEqual(payload["messages"][1]["content"], raw)

    def test_foreign_replay_is_ignored_and_ids_rewritten(self):
        assistant = Message.assistant("", [ToolCall("call:1/x", "get_weather", {"city": "X"})])
        assistant.replay = {"protocol": "google", "content": [{"functionCall": {}}]}
        msgs = [Message.user("go"), assistant, Message.tool("call:1/x", "ok", "get_weather")]
        payload = build_anthropic(entry(), Request(msgs, tools=[WEATHER]))[2]
        use = payload["messages"][1]["content"][0]
        result = payload["messages"][2]["content"][0]
        self.assertEqual(use["type"], "tool_use")
        self.assertTrue(use["id"].startswith("idx_"))
        self.assertEqual(use["id"], result["tool_use_id"])

    def test_image_and_pdf_blocks_come_before_text(self):
        pdf = Attachment("application/pdf", data="eA==", name="d.pdf")
        payload = build_anthropic(entry(), Request([Message.user("what?", [PNG, pdf])]))[2]
        content = payload["messages"][0]["content"]
        self.assertEqual([b["type"] for b in content], ["image", "document", "text"])
        self.assertEqual(content[0]["source"], {"type": "base64", "media_type": "image/png", "data": "aGVsbG8="})

    def test_video_is_rejected(self):
        video = Attachment("video/mp4", data="eA==")
        with self.assertRaises(InvalidRequestError):
            build_anthropic(entry(), Request([Message.user("x", [video])]))

    def test_reasoning_settings(self):
        req = Request([Message.user("hi")])
        self.assertNotIn("thinking", build_anthropic(entry(), req)[2])
        low = build_anthropic(entry(reasoning="low"), req)[2]
        self.assertEqual(low["thinking"], {"type": "adaptive"})
        self.assertEqual(low["output_config"], {"effort": "low"})
        self.assertEqual(build_anthropic(entry(reasoning="off"), req)[2]["thinking"], {"type": "disabled"})
        budget = build_anthropic(entry(reasoning=2048, maxOutputToken=4096), req)[2]
        self.assertEqual(budget["thinking"], {"type": "enabled", "budget_tokens": 2048})
        with self.assertRaises(InvalidRequestError):
            build_anthropic(entry(reasoning=2048, maxOutputToken=1024), req)
        # the request overrides the model entry
        override = build_anthropic(entry(reasoning="low"), Request([Message.user("hi")], reasoning="max"))[2]
        self.assertEqual(override["output_config"]["effort"], "max")

    def test_json_schema_and_tool_choice(self):
        schema = {"type": "object", "properties": {}}
        req = Request([Message.user("hi")], tools=[WEATHER], tool_choice="none", json_schema=schema)
        payload = build_anthropic(entry(), req)[2]
        self.assertEqual(payload["tool_choice"], {"type": "none"})
        self.assertEqual(payload["output_config"]["format"], {"type": "json_schema", "schema": schema})

    def test_parse_tool_use_usage_and_replay(self):
        data = {
            "model": "claude-x",
            "stop_reason": "tool_use",
            "content": [
                {"type": "thinking", "thinking": "hmm", "signature": "s"},
                {"type": "text", "text": "Let me check."},
                {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "X"}},
            ],
            "usage": {
                "input_tokens": 10,
                "cache_read_input_tokens": 100,
                "cache_creation_input_tokens": 5,
                "output_tokens": 7,
            },
        }
        r = parse_anthropic(entry(), data)
        self.assertEqual(r.stop_reason, STOP_TOOL_CALLS)
        self.assertEqual(r.text, "Let me check.")
        self.assertEqual(r.reasoning, "hmm")
        self.assertEqual(r.tool_calls[0].input, {"city": "X"})
        self.assertEqual(r.usage.input_tokens, 115)
        self.assertEqual(r.usage.cache_read_tokens, 100)
        self.assertEqual(r.replay["content"], data["content"])
        self.assertEqual(r.to_message().replay, r.replay)

    def test_parse_refusal(self):
        data = {
            "stop_reason": "refusal",
            "stop_details": {"category": "cyber", "explanation": "no"},
            "content": [],
        }
        r = parse_anthropic(entry(), data)
        self.assertEqual(r.stop_reason, STOP_FILTERED)
        self.assertEqual(r.stop_detail, "cyber - no")
        self.assertFalse(r.usage.known)


class TestOpenAIAdapter(unittest.TestCase):
    def test_messages_tools_and_images(self):
        msgs = [Message.user("look", [PNG])] + tool_conversation()[1:]
        req = Request(msgs, system="sys", tools=[WEATHER], json_mode=True)
        _, headers, payload = build_openai(entry(protocol="openai"), req)
        self.assertEqual(headers["Authorization"], "Bearer secret-key-123456")
        self.assertEqual(payload["messages"][0], {"role": "system", "content": "sys"})
        parts = payload["messages"][1]["content"]
        self.assertEqual(parts[0]["image_url"]["url"], "data:image/png;base64,aGVsbG8=")
        call = payload["messages"][2]["tool_calls"][0]
        self.assertEqual(json.loads(call["function"]["arguments"]), {"city": "Taipei"})
        self.assertEqual(payload["messages"][3]["tool_call_id"], "call_1")
        self.assertEqual(payload["tools"][0]["function"]["name"], "get_weather")
        self.assertEqual(payload["response_format"], {"type": "json_object"})
        self.assertEqual(payload["max_tokens"], 256)

    def test_max_tokens_field_is_configurable(self):
        api = entry(protocol="openai", maxTokensField="max_completion_tokens")
        payload = build_openai(api, Request([Message.user("hi")]))[2]
        self.assertEqual(payload["max_completion_tokens"], 256)
        self.assertNotIn("max_tokens", payload)

    def test_parse_tool_calls(self):
        data = {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "content": None,
                        "tool_calls": [
                            {"id": "c1", "function": {"name": "get_weather", "arguments": '{"city": "X"}'}}
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 9, "completion_tokens": 3},
        }
        r = parse_openai(entry(protocol="openai"), data)
        self.assertEqual(r.stop_reason, STOP_TOOL_CALLS)
        self.assertEqual(r.tool_calls[0].input, {"city": "X"})
        self.assertEqual(r.text, "")
        self.assertEqual((r.usage.input_tokens, r.usage.output_tokens), (9, 3))

    def test_parse_bad_arguments_is_retryable(self):
        data = {
            "choices": [
                {"message": {"tool_calls": [{"id": "c", "function": {"name": "t", "arguments": "{oops"}}]}}
            ]
        }
        with self.assertRaises(BadToolCallError) as ctx:
            parse_openai(entry(protocol="openai"), data)
        self.assertTrue(ctx.exception.retryable)

    def test_parse_length(self):
        data = {"choices": [{"finish_reason": "length", "message": {"content": "cut"}}]}
        self.assertEqual(parse_openai(entry(protocol="openai"), data).stop_reason, STOP_MAX_TOKENS)


class TestGoogleAndOllamaAdapters(unittest.TestCase):
    def test_google_payload(self):
        api = entry("gemini", protocol="google", endpointUrl="https://g.test")
        msgs = [Message.user("look", [PNG])] + tool_conversation()[1:]
        url, headers, payload = build_google(api, Request(msgs, system="sys", tools=[WEATHER]))
        self.assertEqual(url, "https://g.test/v1beta/models/gemini:generateContent")
        self.assertEqual(headers["x-goog-api-key"], "secret-key-123456")
        self.assertEqual(payload["systemInstruction"], {"parts": [{"text": "sys"}]})
        self.assertEqual([c["role"] for c in payload["contents"]], ["user", "model", "user"])
        self.assertEqual(payload["contents"][0]["parts"][0]["inlineData"]["mimeType"], "image/png")
        self.assertEqual(payload["contents"][1]["parts"][1]["functionCall"]["name"], "get_weather")
        response = payload["contents"][2]["parts"][0]["functionResponse"]
        self.assertEqual(response, {"name": "get_weather", "response": {"result": {"temp": 23}}})
        self.assertEqual(payload["toolConfig"]["functionCallingConfig"], {"mode": "AUTO"})

    def test_google_parse(self):
        data = {
            "candidates": [
                {
                    "finishReason": "STOP",
                    "content": {
                        "parts": [
                            {"text": "thinking...", "thought": True},
                            {"functionCall": {"name": "get_weather", "args": {"city": "X"}}},
                        ]
                    },
                }
            ],
            "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 2, "thoughtsTokenCount": 4},
        }
        r = parse_google(entry(protocol="google"), data)
        self.assertEqual(r.stop_reason, STOP_TOOL_CALLS)
        self.assertEqual(r.reasoning, "thinking...")
        self.assertEqual(r.usage.output_tokens, 6)
        self.assertEqual(r.replay["protocol"], "google")

    def test_google_blocked_prompt(self):
        r = parse_google(entry(protocol="google"), {"promptFeedback": {"blockReason": "SAFETY"}})
        self.assertEqual(r.stop_reason, STOP_FILTERED)

    def test_ollama_payload_and_parse(self):
        api = entry(protocol="ollama")
        msgs = [Message.user("look", [PNG])] + tool_conversation()[1:]
        payload = build_ollama(api, Request(msgs, tools=[WEATHER], json_mode=True))[2]
        self.assertEqual(payload["messages"][0]["images"], ["aGVsbG8="])
        self.assertEqual(payload["messages"][1]["tool_calls"][0]["function"]["arguments"], {"city": "Taipei"})
        self.assertEqual(payload["messages"][2]["tool_name"], "get_weather")
        self.assertEqual(payload["format"], "json")
        self.assertEqual(payload["options"]["num_predict"], 256)
        r = parse_ollama(
            api,
            {
                "message": {"content": "", "tool_calls": [{"function": {"name": "t", "arguments": {"a": 1}}}]},
                "prompt_eval_count": 3,
                "eval_count": 1,
            },
        )
        self.assertEqual(r.tool_calls[0].id, "call_0")
        self.assertTrue(r.usage.known)

    def test_ollama_rejects_pdf(self):
        pdf = Attachment("application/pdf", data="eA==")
        with self.assertRaises(InvalidRequestError):
            build_ollama(entry(protocol="ollama"), Request([Message.user("x", [pdf])]))


def anthropic_ok(text="ok"):
    return httpx.Response(
        200,
        json={
            "model": "served",
            "stop_reason": "end_turn",
            "content": [{"type": "text", "text": text}],
            "usage": {"input_tokens": 3, "output_tokens": 1},
        },
        headers={"request-id": "req_1"},
    )


class RouterCase(unittest.IsolatedAsyncioTestCase):
    def make(self, config, handler, **kwargs):
        router = llmRouter(config, **kwargs)
        router._asyncClient = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        self.addAsyncCleanup(router.close)
        return router

    def setUp(self):
        self.sleeps = []

        async def fake_sleep(seconds):
            self.sleeps.append(seconds)

        patcher = patch.object(routerModule.asyncio, "sleep", fake_sleep)
        patcher.start()
        self.addCleanup(patcher.stop)


class TestRouterRetry(RouterCase):
    async def test_retries_transient_status_then_succeeds(self):
        calls = []

        def handler(request):
            calls.append(request)
            if len(calls) < 3:
                return httpx.Response(529, text="overloaded")
            return anthropic_ok("fine")

        router = self.make([entry()], handler)
        response = await router.chat(Request([Message.user("hi")]))
        self.assertEqual(response.text, "fine")
        self.assertEqual(response.attempts, 3)
        self.assertEqual(response.request_id, "req_1")
        self.assertEqual(len(self.sleeps), 2)
        self.assertTrue(0.5 <= self.sleeps[0] <= 1.0)
        self.assertTrue(1.0 <= self.sleeps[1] <= 2.0)
        self.assertEqual(router.usage.requests, 1)

    async def test_honours_retry_after(self):
        calls = []

        def handler(request):
            calls.append(1)
            if len(calls) == 1:
                return httpx.Response(429, text="slow down", headers={"retry-after": "7"})
            return anthropic_ok()

        router = self.make([entry()], handler)
        await router.chat(Request([Message.user("hi")]))
        self.assertEqual(self.sleeps, [7.0])

    async def test_long_retry_after_gives_up_on_that_model(self):
        calls = []

        def handler(request):
            calls.append(request.url.host)
            if request.url.host == "a.test":
                return httpx.Response(429, text="later", headers={"retry-after": "600"})
            return anthropic_ok("from b")

        router = self.make([entry("a"), entry("b")], handler)
        response = await router.chat(Request([Message.user("hi")]))
        self.assertEqual(response.text, "from b")
        self.assertEqual(calls, ["a.test", "b.test"])
        self.assertEqual(self.sleeps, [])

    async def test_client_error_is_not_retried_but_fails_over(self):
        calls = []

        def handler(request):
            calls.append(request.url.host)
            if request.url.host == "a.test":
                return httpx.Response(401, text="bad key secret-key-123456")
            return anthropic_ok("from b")

        router = self.make([entry("a"), entry("b")], handler)
        response = await router.chat(Request([Message.user("hi")]))
        self.assertEqual(response.model, "b")
        self.assertEqual(calls, ["a.test", "b.test"])
        # the dead model is now tried last
        self.assertEqual(router._getPriorityList("hi"), ["b", "a"])

    async def test_all_fail_error_lists_reasons_and_hides_the_key(self):
        router = self.make([entry("a")], lambda request: httpx.Response(400, text="bad secret-key-123456"))
        with self.assertRaises(AllModelsFailedError) as ctx:
            await router.chat(Request([Message.user("hi")]))
        message = str(ctx.exception)
        self.assertIn("All LLM endpoints failed", message)
        self.assertIn("a: HTTP 400", message)
        self.assertNotIn("secret-key-123456", message)
        self.assertIsInstance(ctx.exception.causes[0], ProviderError)
        self.assertEqual(ctx.exception.causes[0].status, 400)

    async def test_retries_are_bounded(self):
        calls = []

        def handler(request):
            calls.append(1)
            return httpx.Response(503, text="down")

        router = self.make([entry()], handler, maxRetries=1)
        with self.assertRaises(AllModelsFailedError):
            await router.chat(Request([Message.user("hi")]))
        self.assertEqual(len(calls), 2)

    async def test_connection_refused_fails_over_without_retry(self):
        calls = []

        def handler(request):
            calls.append(request.url.host)
            if request.url.host == "a.test":
                raise httpx.ConnectError("refused")
            return anthropic_ok()

        router = self.make([entry("a"), entry("b")], handler)
        await router.chat(Request([Message.user("hi")]))
        self.assertEqual(calls, ["a.test", "b.test"])
        self.assertEqual(self.sleeps, [])

    async def test_timeout_is_retried(self):
        calls = []

        def handler(request):
            calls.append(1)
            if len(calls) == 1:
                raise httpx.ReadTimeout("slow")
            return anthropic_ok()

        router = self.make([entry()], handler)
        response = await router.chat(Request([Message.user("hi")]))
        self.assertEqual(response.attempts, 2)

    async def test_invalid_request_is_never_sent(self):
        calls = []
        router = self.make([entry()], lambda request: calls.append(1) or anthropic_ok())
        with self.assertRaises(InvalidRequestError):
            await router.chat(Request([]))
        self.assertEqual(calls, [])

    async def test_redirects_are_not_followed(self):
        router = llmRouter([entry()])
        client = await router._getClient()
        self.assertFalse(client.follow_redirects)
        await router.close()


class TestRouterSelection(RouterCase):
    async def test_skips_models_without_the_modality(self):
        calls = []

        def handler(request):
            calls.append(request.url.host)
            return anthropic_ok()

        config = [entry("text", modalities=[]), entry("vision")]
        router = self.make(config, handler)
        await router.chat(Request([Message.user("look", [PNG])]))
        self.assertEqual(calls, ["vision.test"])
        self.assertTrue(router.supports("image"))
        self.assertFalse(router.supports("video"))

    async def test_no_model_accepts_the_attachment(self):
        router = self.make([entry("text", modalities=[])], lambda request: anthropic_ok())
        with self.assertRaises(AllModelsFailedError) as ctx:
            await router.chat(Request([Message.user("look", [PNG])]))
        self.assertIn("does not accept image input", str(ctx.exception))

    async def test_placeholder_and_missing_env_keys_are_skipped(self):
        calls = []

        def handler(request):
            calls.append(request.url.host)
            return anthropic_ok()

        config = [
            entry("template", apiKey="sk-ant-your-key"),
            entry("noenv", apiKey="", apiKeyEnv="TEST_KEY_THAT_IS_NOT_SET"),
            entry("real"),
        ]
        router = self.make(config, handler)
        await router.chat(Request([Message.user("hi")]))
        self.assertEqual(calls, ["real.test"])
        self.assertEqual(router.getMaxInputToken(), 1000)

    async def test_key_from_environment(self):
        seen = {}

        def handler(request):
            seen["key"] = request.headers["x-api-key"]
            return anthropic_ok()

        with patch.dict(os.environ, {"TEST_ROUTER_KEY": "from-env-123"}):
            router = self.make(
                [entry("a", apiKey="", apiKeyEnv="TEST_ROUTER_KEY"), entry("b", apiKey="${TEST_ROUTER_KEY}")],
                handler,
            )
        await router.chat(Request([Message.user("hi")], model="a"))
        self.assertEqual(seen["key"], "from-env-123")
        await router.chat(Request([Message.user("hi")], model="b"))
        self.assertEqual(seen["key"], "from-env-123")

    async def test_refusal_fails_over_and_is_returned_if_nobody_answers(self):
        def refusing(request):
            if request.url.host == "a.test":
                return httpx.Response(
                    200, json={"stop_reason": "refusal", "stop_details": {"category": "cyber"}, "content": []}
                )
            return anthropic_ok("from b")

        router = self.make([entry("a"), entry("b")], refusing)
        self.assertEqual((await router.chat(Request([Message.user("hi")]))).text, "from b")

        only = self.make(
            [entry("a")],
            lambda request: httpx.Response(200, json={"stop_reason": "refusal", "content": []}),
        )
        response = await only.chat(Request([Message.user("hi")]))
        self.assertEqual(response.stop_reason, STOP_FILTERED)

    async def test_pinned_model_disables_failover(self):
        calls = []

        def handler(request):
            calls.append(request.url.host)
            return httpx.Response(500, text="x")

        router = self.make([entry("a"), entry("b")], handler, maxRetries=0)
        with self.assertRaises(AllModelsFailedError):
            await router.chat(Request([Message.user("hi")], model="a"))
        self.assertEqual(calls, ["a.test"])

    async def test_rate_limit_spaces_requests(self):
        router = self.make([entry(rpm=60)], lambda request: anthropic_ok())
        await asyncio.gather(*[router.chat(Request([Message.user("hi")])) for _ in range(3)])
        self.assertEqual(len(self.sleeps), 2)
        self.assertAlmostEqual(self.sleeps[0], 1.0, delta=0.2)
        self.assertAlmostEqual(self.sleeps[1], 2.0, delta=0.2)

    async def test_usage_is_tracked_per_model(self):
        router = self.make([entry("a"), entry("b")], lambda request: anthropic_ok())
        await router.chat(Request([Message.user("hi")], model="a"))
        await router.chat(Request([Message.user("hi")], model="a"))
        await router.chat(Request([Message.user("hi")], model="b"))
        self.assertEqual(router.usageByModel()["a"]["input_tokens"], 6)
        self.assertEqual(router.usage.requests, 3)
        router.resetUsage()
        self.assertEqual(router.usage.requests, 0)

    async def test_legacy_connect_sends_attachments(self):
        seen = {}

        def handler(request):
            seen["body"] = json.loads(request.content)
            return anthropic_ok("three")

        router = self.make([entry()], handler)
        answer = await router.connect("count", attachments=[PNG])
        self.assertEqual(answer, "three")
        self.assertEqual(seen["body"]["messages"][0]["content"][0]["type"], "image")


class TestRetryAfter(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(_parseRetryAfter("12"), 12.0)
        self.assertIsNone(_parseRetryAfter(None))
        self.assertIsNone(_parseRetryAfter("soon"))
        self.assertEqual(_parseRetryAfter("Wed, 21 Oct 2015 07:28:00 GMT"), 0.0)


if __name__ == "__main__":
    unittest.main()
