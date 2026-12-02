"""Offline tests for tools, the audit log, image input and the native tool loop."""

import asyncio
import json
import os
import sys
import tempfile
import time
import unittest
from typing import List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from disesfgewuAgent.agent import AgentClient
from disesfgewuAgent.audit import REDACTED, AuditLog, read, redact, verify
from disesfgewuAgent.inputFileManager import inputFileManager
from disesfgewuAgent.model import (
    STOP_FILTERED,
    STOP_MAX_TOKENS,
    STOP_TOOL_CALLS,
    AllModelsFailedError,
    Response,
    ToolCall,
    Usage,
)
from disesfgewuAgent.tools import (
    IRREVERSIBLE,
    REVERSIBLE,
    RetryableToolError,
    Tool,
    ToolBox,
    ToolError,
    schema_from_function,
    tool,
    validate_input,
)

MODEL = [
    {
        "provider": "x",
        "protocol": "anthropic",
        "endpointUrl": "https://m.test/v1/messages",
        "modelName": "m",
        "maxInputToken": 100000,
        "maxOutputToken": 1024,
        "apiKey": "secret-key-123456",
    }
]


class TestToolDefinition(unittest.TestCase):
    def test_schema_from_type_hints(self):
        def f(city: str, days: int = 1, tags: Optional[List[str]] = None, exact: bool = False):
            "Forecast."

        schema = schema_from_function(f)
        self.assertEqual(schema["required"], ["city"])
        self.assertEqual(schema["properties"]["days"], {"type": "integer"})
        self.assertEqual(schema["properties"]["tags"], {"type": "array", "items": {"type": "string"}})
        self.assertFalse(schema["additionalProperties"])

    def test_decorator_defaults_to_irreversible(self):
        @tool
        def send(to: str) -> str:
            "Send a message."
            return to

        @tool(effect="reversible", name="lookup")
        def find(q: str) -> str:
            return q

        self.assertEqual((send.name, send.effect, send.description), ("send", IRREVERSIBLE, "Send a message."))
        self.assertEqual((find.name, find.effect), ("lookup", REVERSIBLE))

    def test_bad_name_and_effect(self):
        with self.assertRaises(ValueError):
            Tool("has space", lambda: 1)
        with self.assertRaises(ValueError):
            Tool("ok", lambda: 1, effect="maybe")

    def test_validate_input(self):
        schema = {
            "type": "object",
            "properties": {"n": {"type": "integer"}, "mode": {"enum": ["a", "b"]}, "xs": {"type": "array", "items": {"type": "string"}}},
            "required": ["n"],
            "additionalProperties": False,
        }
        self.assertEqual(validate_input({"n": 1, "mode": "a", "xs": ["q"]}, schema), [])
        problems = validate_input({"n": True, "mode": "z", "xs": [1], "extra": 1}, schema)
        self.assertEqual(len(problems), 4)
        self.assertEqual(validate_input({}, schema), ["input.n is required"])


class TestToolBox(unittest.IsolatedAsyncioTestCase):
    async def test_runs_sync_and_async_tools(self):
        @tool(effect="reversible")
        def add(a: int, b: int) -> dict:
            return {"sum": a + b}

        @tool(effect="reversible")
        async def shout(text: str) -> str:
            return text.upper()

        box = ToolBox([add, shout])
        result = await box.call("add", {"a": 2, "b": 3})
        self.assertTrue(result.ok)
        self.assertEqual(json.loads(result.content), {"sum": 5})
        self.assertEqual((await box.call("shout", {"text": "hi"})).content, "HI")
        self.assertEqual(box.names(), ["add", "shout"])

    async def test_failures_never_raise(self):
        @tool
        def boom(x: int) -> int:
            raise RuntimeError("kaput")

        @tool
        def polite(x: int) -> int:
            raise ToolError("not found: 7")

        box = ToolBox([boom, polite])
        unknown = await box.call("nope", {})
        self.assertFalse(unknown.ok)
        self.assertIn("unknown tool", unknown.error)
        invalid = await box.call("boom", {"x": "one", "y": 2})
        self.assertIn("invalid input", invalid.error)
        self.assertIn("input.y is not a known field", invalid.error)
        self.assertIn("must be a JSON object", (await box.call("boom", [1])).error)
        crashed = await box.call("boom", {"x": 1})
        self.assertEqual(crashed.error, "RuntimeError: kaput")
        self.assertEqual(json.loads(crashed.content), {"error": "RuntimeError: kaput"})
        self.assertEqual((await box.call("polite", {"x": 1})).error, "not found: 7")

    async def test_only_reversible_tools_are_retried(self):
        counts = {"read": 0, "write": 0}

        @tool(effect="reversible")
        def flaky_read() -> str:
            counts["read"] += 1
            if counts["read"] < 3:
                raise RetryableToolError("busy")
            return "data"

        @tool
        def flaky_write() -> str:
            counts["write"] += 1
            raise RetryableToolError("busy")

        box = ToolBox([flaky_read, flaky_write])
        read_result = await box.call("flaky_read", {})
        self.assertTrue(read_result.ok)
        self.assertEqual(read_result.attempts, 3)
        write_result = await box.call("flaky_write", {})
        self.assertFalse(write_result.ok)
        self.assertEqual(counts["write"], 1)

    async def test_timeout(self):
        @tool(effect="reversible", timeout=0.05)
        async def slow() -> str:
            await asyncio.sleep(5)
            return "late"

        started = time.monotonic()
        result = await ToolBox([slow]).call("slow", {})
        self.assertLess(time.monotonic() - started, 2)
        self.assertIn("timed out", result.error)
        self.assertEqual(result.attempts, 1)

    async def test_duplicate_names_and_truncation(self):
        @tool(effect="reversible")
        def big() -> str:
            return "x" * 50000

        box = ToolBox([big])
        with self.assertRaises(ValueError):
            box.register(big)
        content = (await box.call("big", {})).content
        self.assertLess(len(content), 21000)
        self.assertIn("truncated 30000 characters", content)


class TestAudit(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = os.path.join(self.dir.name, "logs", "audit.jsonl")

    def test_redaction(self):
        clean = redact(
            {
                "headers": {"x-api-key": "abc", "Authorization": "Bearer zzz"},
                "apiKey": "abc",
                "max_tokens": 100,
                "usage": {"input_tokens": 5},
                "text": "my key is sk-ant-api03-FAKEFAKEFAKE1234 ok",
                "url": "https://user:pw@host/path?api_key=SECRET&x=1",
                "nested": [{"password": "p"}],
                "source": {"data": "A" * 1000},
            }
        )
        self.assertEqual(clean["headers"], {"x-api-key": REDACTED, "Authorization": REDACTED})
        self.assertEqual(clean["apiKey"], REDACTED)
        self.assertEqual(clean["max_tokens"], 100)
        self.assertEqual(clean["usage"], {"input_tokens": 5})
        self.assertEqual(clean["text"], f"my key is {REDACTED} ok")
        self.assertEqual(clean["url"], f"https://{REDACTED}@host/path?api_key={REDACTED}&x=1")
        self.assertEqual(clean["nested"], [{"password": REDACTED}])
        self.assertEqual(clean["source"]["data"]["chars"], 1000)

    def test_long_strings_are_summarised(self):
        clean = redact({"body": "y" * 5000}, maxStringChars=100)
        self.assertEqual(clean["body"]["chars"], 5000)
        self.assertEqual(len(clean["body"]["excerpt"]), 100)
        self.assertEqual(len(clean["body"]["sha256"]), 64)

    def test_chain_verifies_and_continues_after_reopen(self):
        log = AuditLog(self.path)
        log.bind(session="s1")
        log.record({"kind": "a"})
        log.record({"kind": "b", "apiKey": "nope"})
        again = AuditLog(self.path)
        again.record({"kind": "c"})
        records = list(read(self.path))
        self.assertEqual([r["seq"] for r in records], [1, 2, 3])
        self.assertEqual(records[0]["session"], "s1")
        self.assertEqual(records[1]["apiKey"], REDACTED)
        self.assertEqual(records[2]["prev_hash"], records[1]["hash"])
        report = verify(self.path)
        self.assertTrue(report)
        self.assertEqual(report.records, 3)

    def _tampered(self, mutate):
        log = AuditLog(self.path)
        for kind in ("a", "b", "c"):
            log.record({"kind": kind})
        with open(self.path) as f:
            lines = f.read().splitlines()
        with open(self.path, "w") as f:
            f.write("\n".join(mutate(lines)) + "\n")
        return verify(self.path)

    def test_detects_an_edited_record(self):
        report = self._tampered(lambda ls: [ls[0], ls[1].replace('"kind":"b"', '"kind":"x"'), ls[2]])
        self.assertFalse(report)
        self.assertIn("line 2: content does not match its hash", report.problems)

    def test_detects_a_removed_record(self):
        report = self._tampered(lambda ls: [ls[0], ls[2]])
        self.assertFalse(report)
        self.assertTrue(any("removed or reordered" in p for p in report.problems))

    def test_detects_a_truncated_line(self):
        report = self._tampered(lambda ls: [ls[0], ls[1], ls[2][:20]])
        self.assertFalse(report)
        self.assertTrue(any("not valid JSON" in p for p in report.problems))


class TestImagePreparation(unittest.TestCase):
    def setUp(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow not installed")
        self.Image = Image
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)

    def _image(self, name, size=(64, 48), mode="RGB", **save):
        path = os.path.join(self.dir.name, name)
        self.Image.new(mode, size, "white").save(path, **save)
        return path

    def test_small_png_is_passed_through_unchanged(self):
        path = self._image("a.png")
        att = inputFileManager.toAttachment(path)
        self.assertEqual((att.media_type, att.kind, att.name), ("image/png", "image", "a.png"))
        import base64

        with open(path, "rb") as f:
            self.assertEqual(base64.b64decode(att.data), f.read())

    def test_oversized_image_is_downscaled(self):
        att = inputFileManager.toAttachment(self._image("big.png", size=(4000, 1000)))
        import base64, io

        with self.Image.open(io.BytesIO(base64.b64decode(att.data))) as img:
            self.assertEqual(max(img.size), inputFileManager.MAX_IMAGE_EDGE)
        self.assertEqual(att.media_type, "image/jpeg")

    def test_bmp_is_converted_and_alpha_keeps_png(self):
        self.assertEqual(inputFileManager.toAttachment(self._image("a.bmp")).media_type, "image/jpeg")
        rgba = inputFileManager.toAttachment(self._image("a.tiff", mode="RGBA"))
        self.assertEqual(rgba.media_type, "image/png")

    def test_text_files_are_not_attachments(self):
        path = os.path.join(self.dir.name, "notes.txt")
        with open(path, "w") as f:
            f.write("hi")
        self.assertIsNone(inputFileManager.toAttachment(path))
        self.assertIn("[Image]", inputFileManager.extract(self._image("a.webp")))

    def test_collect_respects_model_capabilities(self):
        image = self._image("a.png")
        text = os.path.join(self.dir.name, "n.txt")
        open(text, "w").close()
        attachments, notes = inputFileManager.collectAttachments([image, text], lambda kind: True)
        self.assertEqual(len(attachments), 1)
        self.assertIn("attached", notes[image])
        attachments, notes = inputFileManager.collectAttachments([image], lambda kind: False)
        self.assertEqual(attachments, [])
        self.assertIn("no configured model accepts image", notes[image])

    def test_decompose_marks_native_files(self):
        image = self._image("a.png")
        _, notes = inputFileManager.collectAttachments([image], lambda kind: True)
        text, _ = inputFileManager.decomposeSync([image], len)
        self.assertIn("no OCR", text)
        noted, _ = asyncio.run(inputFileManager.decompose([image], len, notes))
        self.assertNotIn("no OCR", noted)
        self.assertIn("native_input", noted)


def reply(text="", calls=None, stop=None, tokens=10):
    calls = [ToolCall(*c) for c in (calls or [])]
    return Response(
        text=text,
        tool_calls=calls,
        stop_reason=stop or (STOP_TOOL_CALLS if calls else "end"),
        usage=Usage(input_tokens=tokens, output_tokens=5, known=True, requests=1),
        model="m",
    )


class TestNativeToolLoop(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        registry = os.path.join(self.dir.name, "skills.json")
        with open(registry, "w") as f:
            f.write("{}")
        self.registry = registry
        self.requests = []

    def agent(self, script, **kwargs):
        agent = AgentClient(self.registry, self.dir.name, MODEL, **kwargs)
        script = list(script)

        async def fake_chat(request, **_):
            # Snapshot: the loop keeps appending to the same message list.
            self.requests.append(
                {"tool_choice": request.tool_choice, "messages": list(request.messages), "request": request}
            )
            self.assertEqual(request.validate(), [])
            item = script.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

        agent._router.chat = fake_chat
        return agent

    async def test_tool_round_trip(self):
        @tool(effect="reversible")
        def add(a: int, b: int) -> int:
            "Add two numbers."
            return a + b

        events = []
        agent = self.agent(
            [reply("Adding.", [("c1", "add", {"a": 2, "b": 3})]), reply("The sum is 5.")],
            tools=[add],
            onEvent=events.append,
        )
        result = await agent.ask("add 2 and 3", systemPrompt="be exact")
        self.assertEqual((result["status"], result["answer"], result["iterations"]), ("done", "The sum is 5.", 2))
        self.assertEqual(result["tool_calls"][0]["output"], "5")
        self.assertEqual(result["reasoning"], "Adding.")
        self.assertEqual(result["model"], "m")
        second = self.requests[1]["messages"]
        self.assertEqual([m.role for m in second], ["user", "assistant", "tool"])
        self.assertEqual((second[2].tool_call_id, second[2].content, second[2].is_error), ("c1", "5", False))
        request = self.requests[0]["request"]
        self.assertIn("be exact", request.system)
        self.assertEqual([t.name for t in request.tools], ["add"])
        self.assertIn("[TASK]\nadd 2 and 3", request.messages[0].content)
        self.assertIn("tool_result", {e["type"] for e in events})

    async def test_custom_tools_select_the_native_loop(self):
        @tool
        def noop() -> str:
            return ""

        self.assertTrue(AgentClient(self.registry, self.dir.name, MODEL, tools=[noop])._useNativeTools())
        self.assertFalse(AgentClient(self.registry, self.dir.name, MODEL)._useNativeTools())
        self.assertTrue(AgentClient(self.registry, self.dir.name, MODEL, toolProtocol="native")._useNativeTools())
        with self.assertRaises(ValueError):
            AgentClient(self.registry, self.dir.name, MODEL, tools=[noop], toolProtocol="json")

    async def test_irreversible_tools_need_approval_reversible_do_not(self):
        ran = []

        @tool(effect="reversible")
        def look() -> str:
            ran.append("look")
            return "seen"

        @tool
        def pay(amount: int) -> str:
            ran.append("pay")
            return "paid"

        asked = []

        def approve(action):
            asked.append(action)
            return False

        agent = self.agent(
            [reply("", [("c1", "look", {}), ("c2", "pay", {"amount": 9})]), reply("Could not pay.")],
            tools=[look, pay],
            onApprove=approve,
        )
        result = await agent.ask("look then pay 9")
        self.assertEqual(ran, ["look"])
        self.assertEqual(asked, [{"type": "tool", "name": "pay", "input": {"amount": 9}, "effect": IRREVERSIBLE}])
        denied = self.requests[1]["messages"][3]
        self.assertTrue(denied.is_error)
        self.assertIn("denied", denied.content)
        self.assertEqual([c["ok"] for c in result["tool_calls"]], [True, False])

    async def test_tool_errors_go_back_to_the_model(self):
        @tool(effect="reversible")
        def fragile(x: int) -> int:
            raise ToolError("x must be positive")

        agent = self.agent(
            [reply("", [("c1", "fragile", {"x": -1})]), reply("", [("c2", "missing", {})]), reply("Gave up.")],
            tools=[fragile],
        )
        result = await agent.ask("try")
        self.assertEqual(result["status"], "done")
        first, second = self.requests[1]["messages"][2], self.requests[2]["messages"][4]
        self.assertEqual((first.is_error, json.loads(first.content)), (True, {"error": "x must be positive"}))
        self.assertIn("unknown tool", second.content)

    async def test_tool_budget_forces_an_answer(self):
        count = {"n": 0}

        @tool(effect="reversible")
        def step() -> int:
            count["n"] += 1
            return count["n"]

        agent = self.agent(
            [
                reply("", [("c1", "step", {}), ("c2", "step", {}), ("c3", "step", {})]),
                reply("Done after two."),
            ],
            tools=[step],
            maxToolCalls=2,
        )
        result = await agent.ask("go")
        self.assertEqual(count["n"], 2)
        self.assertEqual(self.requests[1]["tool_choice"], "none")
        refused = self.requests[1]["messages"][4]
        self.assertTrue(refused.is_error)
        self.assertIn("budget exhausted", refused.content)
        self.assertEqual(result["answer"], "Done after two.")

    async def test_last_iteration_disallows_tools(self):
        @tool(effect="reversible")
        def step() -> int:
            return 1

        agent = self.agent(
            [reply("first", [("c1", "step", {})]), reply("still going", [("c2", "step", {})])],
            tools=[step],
            maxIterations=2,
        )
        result = await agent.ask("go")
        self.assertEqual(self.requests[1]["tool_choice"], "none")
        self.assertEqual(result["status"], "max_iterations")
        self.assertEqual(result["answer"], "still going")

    async def test_refusal_truncation_and_errors(self):
        agent = self.agent([reply("", stop=STOP_FILTERED)], toolProtocol="native")
        self.assertEqual((await agent.ask("x"))["status"], "refused")

        agent = self.agent([reply("partial", stop=STOP_MAX_TOKENS)], toolProtocol="native")
        result = await agent.ask("x")
        self.assertEqual((result["status"], result["answer"]), ("incomplete", "partial"))

        agent = self.agent([AllModelsFailedError(["m: HTTP 500"])], toolProtocol="native")
        result = await agent.ask("x")
        self.assertEqual(result["status"], "error")
        self.assertIn("All LLM endpoints failed", result["error"])

    async def test_builtin_tools_and_result_fields(self):
        target = os.path.join(self.dir.name, "f.txt")
        with open(target, "w") as f:
            f.write("hello world\n")
        approvals = []
        agent = self.agent(
            [
                reply("", [("c1", "run_python", {"code": "print(6*7)"})]),
                reply("", [("c2", "edit_file", {"path": target, "old": "world", "new": "there"})]),
                reply("", [("c3", "edit_file", {"path": target, "old": "absent", "new": "x"})]),
                reply("All done."),
            ],
            toolProtocol="native",
            enableCodeExecution=True,
            enableFileEdit=True,
            onApprove=lambda action: approvals.append(action["type"]) or True,
        )
        self.assertEqual(agent._getToolBox().names(), ["run_python", "edit_file"])
        result = await agent.ask("do it")
        self.assertEqual(result["commands"][0]["stdout"].strip(), "42")
        self.assertEqual(result["files_changed"], [target])
        self.assertIn("+hello there", result["diffs"][0]["diff"])
        with open(target) as f:
            self.assertEqual(f.read(), "hello there\n")
        self.assertEqual(approvals, ["execute", "edit_file", "edit_file"])
        failed_edit = self.requests[3]["messages"][-1]
        self.assertTrue(failed_edit.is_error)
        self.assertIn("matched 0 times", failed_edit.content)

    async def test_long_conversations_are_compacted(self):
        @tool(effect="reversible")
        def dump() -> str:
            return "data " * 400

        agent = self.agent(
            # tokens=400: what a real provider would report for the prompt so far
            [
                reply("", [("c1", "dump", {})], tokens=400),
                reply("", [("c2", "dump", {})], tokens=400),
                reply("Finished."),
            ],
            tools=[dump],
            contextWindowSize=300,
        )

        async def fake_connect(prompt, jsonMode=False):
            self.assertIn("[TRANSCRIPT]", prompt)
            return "summary: dumped data twice"

        agent._connect = fake_connect
        result = await agent.ask("collect")
        self.assertEqual(result["status"], "done")
        compacted = self.requests[1]["messages"]
        self.assertEqual([m.role for m in compacted], ["user", "user"])
        self.assertIn("summary: dumped data twice", compacted[1].content)

    async def test_usage_and_audit_are_recorded(self):
        @tool(effect="reversible")
        def ping() -> str:
            return "pong"

        path = os.path.join(self.dir.name, "audit.jsonl")
        agent = self.agent([reply("", [("c1", "ping", {})]), reply("ok")], tools=[ping], auditLog=path)
        result = await agent.ask("ping it with key sk-ant-api03-FAKEFAKEFAKE5678")
        self.assertIn("usage", result)
        kinds = [r["kind"] for r in read(path)]
        self.assertEqual(kinds, ["task_start", "tool", "task_end"])
        self.assertTrue(verify(path))
        with open(path) as f:
            self.assertNotIn("sk-ant-api03-FAKEFAKEFAKE5678", f.read())

    async def test_images_are_attached_to_the_task(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow not installed")
        image = os.path.join(self.dir.name, "pic.png")
        Image.new("RGB", (32, 32), "red").save(image)
        agent = self.agent([reply("A red square.")], toolProtocol="native")
        await agent.ask("what is this?", [image])
        first = self.requests[0]["messages"][0]
        self.assertEqual([a.kind for a in first.attachments], ["image"])
        self.assertIn("native_input", first.content)

        off = self.agent([reply("no idea")], toolProtocol="native", multimodal=False)
        await off.ask("what is this?", [image])
        self.assertEqual(self.requests[-1]["messages"][0].attachments, [])


if __name__ == "__main__":
    unittest.main()
