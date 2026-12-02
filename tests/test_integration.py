"""End-to-end integration tests against the REAL LLM / embedding endpoints.

These tests are intentionally NOT mocked. They exercise the whole pipeline
(skill retrieval -> prompt build -> token-aware routing -> iteration loop ->
answer extraction) using ``config/api.local.json`` and the ``EMBEDDING_API``
from ``.env``.

They are skipped automatically when the project is not configured, so a fresh
clone of the template still produces a green run. To run only this suite:

    python -m unittest tests.test_integration -v

Note: these consume real API quota and depend on the configured endpoints being
reachable and within rate limits.
"""

import os
import sys
import shutil
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tests.live_api import live_api_available, live_models, SKIP_REASON, ROOT
from disesfgewuAgent.agent import AgentClient
from disesfgewuAgent.llmRouter import llmRouter

API_CONFIG = os.path.join(ROOT, "config", "api.local.json")
SKILLS_CONFIG = os.path.join(ROOT, "config", "skills.json")
SKILLS_DIR = os.path.join(ROOT, "skills")


def _model_with_protocol(router: llmRouter, protocol: str):
    for name, api in router._api["models"].items():
        if api.get("protocol") == protocol:
            return name
    return None


@unittest.skipUnless(live_api_available(), SKIP_REASON)
class TestAgentEndToEnd(unittest.IsolatedAsyncioTestCase):
    """Drives the full AgentClient against live models."""

    def _agent(self, context_window: int = 32000) -> AgentClient:
        return AgentClient(
            SKILLS_CONFIG,
            SKILLS_DIR,
            API_CONFIG,
            contextWindowSize=context_window,
            historyDir=os.path.join(ROOT, "history"),
        )

    async def test_simple_answer_is_correct(self):
        async with self._agent() as agent:
            result = await agent.ask(
                "What is the capital of Japan? Reply with one word."
            )
        self.assertEqual(result["status"], "done")
        self.assertIn("tokyo", result["answer"].lower())
        print(f"\n[e2e simple] {result['answer'][:120]}")

    async def test_arithmetic_answer(self):
        async with self._agent() as agent:
            result = await agent.ask("What is 21 + 21? Reply with just the number.")
        self.assertIn("42", result["answer"])
        print(f"\n[e2e arithmetic] {result['answer'][:120]}")

    async def test_reuse_same_client_for_independent_tasks(self):
        async with self._agent() as agent:
            first = await agent.ask("Reply with exactly the word: alpha")
            history_after_first = list(agent._history)

            second = await agent.ask("What is 10 minus 4? Reply with just the number.")

        self.assertGreater(len(first["answer"]), 0)
        self.assertIn("6", second["answer"])
        # State was reset before the second task: history reflects the second
        # run only, not the accumulation of both.
        self.assertGreater(len(history_after_first), 0)
        self.assertLessEqual(len(agent._history), agent._maxIterations)
        print(f"\n[e2e reuse] first={first['answer'][:40]!r} "
              f"second={second['answer'][:40]!r}")

    async def test_answer_uses_file_content(self):
        work_dir = tempfile.mkdtemp()
        try:
            file_path = os.path.join(work_dir, "secret.txt")
            with open(file_path, "w", encoding="utf-8") as f:
                f.write("The launch code is BLUE-42. Keep it confidential.")

            async with self._agent() as agent:
                result = await agent.ask(
                    "What is the launch code mentioned in the file?",
                    inputFiles=[file_path],
                )
            self.assertIn("42", result["answer"])
            print(f"\n[e2e file] {result['answer'][:120]}")
        finally:
            shutil.rmtree(work_dir)

    async def test_skill_retrieval_populates_cache(self):
        async with self._agent() as agent:
            await agent._getInputs("How should I conduct a thorough code review?")
            self.assertTrue(agent._skillCache.startswith("[SKILLS]"))
            self.assertGreater(agent._skillCacheToken, 0)
            print(f"\n[e2e skills] {agent._skillCacheToken} skill tokens injected")

    async def test_sql_skill(self):
        async with self._agent() as agent:
            result = await agent.ask(
                "Write a SQL query returning the top 3 customers by total order "
                "amount, from customers(id, name) and orders(customer_id, amount). "
                "Return only the SQL."
            )
        answer = result["answer"].lower()
        self.assertIn("select", answer)
        self.assertIn("join", answer)
        self.assertIn("group by", answer)
        print(f"\n[e2e sql] {result['answer'][:160]}")

    async def test_computation_skill(self):
        agent = AgentClient(
            SKILLS_CONFIG,
            SKILLS_DIR,
            API_CONFIG,
            historyDir=os.path.join(ROOT, "history"),
            enableCodeExecution=True,
        )
        async with agent:
            result = await agent.ask(
                "Calculate 2 to the power of 20 and report the exact result."
            )
        self.assertIn("1048576", result["answer"])
        print(f"\n[e2e computation] {result['answer'][:80]}")

    async def test_writes_runs_and_explains_code(self):
        agent = AgentClient(
            SKILLS_CONFIG,
            SKILLS_DIR,
            API_CONFIG,
            historyDir=os.path.join(ROOT, "history"),
            enableCodeExecution=True,
        )
        async with agent:
            result = await agent.ask(
                'Write and RUN Python to compute the sum of integers from 1 to '
                '100. Use status "execute" to actually run it, then report the '
                "numeric result."
            )
        self.assertIn("5050", result["answer"])
        self.assertGreater(len(result["commands"]), 0)  # it actually ran code
        print(f"\n[e2e code-exec] {result['answer'][:160]}")

    async def test_agent_uses_shell(self):
        agent = AgentClient(
            SKILLS_CONFIG,
            SKILLS_DIR,
            API_CONFIG,
            historyDir=os.path.join(ROOT, "history"),
            enableShell=True,
        )
        async with agent:
            result = await agent.ask(
                'Use the shell (execute with language "shell") to run exactly: '
                "echo ROUTER_MARKER_42 -- then report what it printed."
            )
        self.assertIn("ROUTER_MARKER_42", result["answer"])
        print(f"\n[e2e shell] {result['answer'][:120]}")

    async def test_agent_edits_a_file(self):
        work_dir = tempfile.mkdtemp()
        try:
            path = os.path.join(work_dir, "mod.py")
            with open(path, "w", encoding="utf-8") as f:
                f.write("def add(a, b):\n    return a + b\n")

            agent = AgentClient(
                SKILLS_CONFIG,
                SKILLS_DIR,
                API_CONFIG,
                historyDir=os.path.join(ROOT, "history"),
                enableCodeExecution=True,
            )
            async with agent:
                result = await agent.ask(
                    f"Edit the file at {path}: add a function subtract(a, b) that "
                    "returns a - b, keeping the existing add(). Actually apply the "
                    "change to the file on disk, then confirm."
                )

            with open(path, encoding="utf-8") as f:
                content = f.read()
            self.assertIn("subtract", content)
            self.assertIn("a - b", content)
            self.assertIn("def add", content)  # existing code preserved
            print(f"\n[e2e edit] {result['answer'][:120]}")
        finally:
            shutil.rmtree(work_dir)

    async def test_edit_file_action_returns_diff(self):
        work_dir = tempfile.mkdtemp()
        try:
            path = os.path.join(work_dir, "conf.py").replace("\\", "/")
            with open(path, "w", encoding="utf-8") as f:
                f.write("VERSION = 1\n")

            agent = AgentClient(
                SKILLS_CONFIG,
                SKILLS_DIR,
                API_CONFIG,
                historyDir=os.path.join(ROOT, "history"),
                mode="coding",
                enableFileEdit=True,
            )
            async with agent:
                result = await agent.ask(
                    f'Edit the file "{path}". Emit exactly one edit_file action '
                    f'that replaces the snippet "VERSION = 1" with "VERSION = 2", '
                    f"then finish with done."
                )

            with open(path, encoding="utf-8") as f:
                content = f.read()
            self.assertIn("VERSION = 2", content)
            # the fixed-schema result carries the change + a diff
            self.assertTrue(result["diffs"])
            self.assertIn("VERSION = 2", result["diffs"][0]["diff"])
            print(f"\n[e2e edit_file diff]\n{result['diffs'][0]['diff']}")
        finally:
            shutil.rmtree(work_dir)

    async def test_context_manager_closes_router(self):
        agent = self._agent()
        async with agent:
            await agent.ask("Reply with exactly: ok")
        client = agent._router._asyncClient
        self.assertTrue(client is None or client.is_closed)


@unittest.skipUnless(live_api_available(), SKIP_REASON)
class TestRouterEndToEnd(unittest.IsolatedAsyncioTestCase):
    """Drives the multi-protocol router directly against live models."""

    async def asyncSetUp(self):
        self.router = llmRouter(API_CONFIG)

    async def asyncTearDown(self):
        await self.router.close()

    async def test_openai_protocol_model(self):
        name = _model_with_protocol(self.router, "openai")
        if not name:
            self.skipTest("no openai-protocol model configured")
        result = await self.router.connect("Reply with exactly: ok", modelName=name)
        self.assertIsInstance(result, str)
        self.assertGreater(len(result.strip()), 0)
        print(f"\n[e2e openai:{name}] {result[:80]}")

    async def test_anthropic_protocol_model(self):
        name = _model_with_protocol(self.router, "anthropic")
        if not name:
            self.skipTest("no anthropic-protocol model configured")
        result = await self.router.connect("Reply with exactly: ok", modelName=name)
        self.assertIsInstance(result, str)
        self.assertGreater(len(result.strip()), 0)
        print(f"\n[e2e anthropic:{name}] {result[:80]}")

    async def test_default_priority_failover(self):
        # No modelName -> walks the priority list; succeeds on the first model
        # that is reachable and within rate limits.
        result = await self.router.connect("Reply with exactly: ok")
        self.assertIsInstance(result, str)
        self.assertGreater(len(result.strip()), 0)

    async def test_parallel_calls_share_one_client(self):
        import asyncio

        names = live_models(self.router)
        if not names:
            self.skipTest("no live model configured")
        results = await asyncio.gather(
            self.router.connect("Reply 'one'.", modelName=names[0]),
            self.router.connect("Reply 'two'.", modelName=names[-1]),
        )
        self.assertEqual(len(results), 2)
        for r in results:
            self.assertIsInstance(r, str)
            self.assertGreater(len(r.strip()), 0)



@unittest.skipUnless(live_api_available(), SKIP_REASON)
class TestNativeToolsEndToEnd(unittest.IsolatedAsyncioTestCase):
    """The native tool-calling loop, image input and the audit log, live."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def _agent(self, **kwargs) -> AgentClient:
        return AgentClient(SKILLS_CONFIG, SKILLS_DIR, API_CONFIG, maxIterations=10, **kwargs)

    async def test_custom_tools_with_approval(self):
        from disesfgewuAgent.tools import tool

        stock = {"widget": 14, "gadget": 0}
        orders = []

        @tool(effect="reversible")
        def check_stock(item: str) -> dict:
            "Look up how many units of an item are in stock."
            return {"item": item, "units": stock.get(item.lower(), 0)}

        @tool
        def place_order(item: str, quantity: int) -> dict:
            "Place a purchase order for an item. This spends money."
            orders.append((item.lower(), quantity))
            return {"order_id": "PO-1001"}

        asked = []
        audit_path = os.path.join(self.tmp, "audit.jsonl")
        async with self._agent(
            tools=[check_stock, place_order],
            onApprove=lambda action: asked.append(action) or True,
            auditLog=audit_path,
        ) as agent:
            result = await agent.ask(
                "Check stock for widget and gadget. For any item with zero stock, "
                "place an order for 20 units. Then say which order id you got."
            )
        self.assertEqual(result["status"], "done", result.get("error"))
        self.assertEqual(orders, [("gadget", 20)])
        self.assertIn("PO-1001", result["answer"])
        # only the irreversible tool went through the approval gate
        self.assertEqual([a.get("name") for a in asked], ["place_order"])
        self.assertGreater(result["usage"]["input_tokens"], 0)
        self.assertGreaterEqual(result["usage"]["requests"], 2)

        from disesfgewuAgent.audit import read, verify

        self.assertTrue(verify(audit_path))
        kinds = {r["kind"] for r in read(audit_path)}
        self.assertEqual(kinds, {"task_start", "model", "tool", "task_end"})
        with open(audit_path, encoding="utf-8") as f:
            self.assertNotIn("sk-ant-", f.read())
        print(f"\n[e2e native tools] {result['answer'][:120]} | usage {result['usage']}")

    async def test_denied_tool_is_not_run(self):
        from disesfgewuAgent.tools import tool

        sent = []

        @tool
        def send_email(to: str, body: str) -> str:
            "Send an email."
            sent.append(to)
            return "sent"

        async with self._agent(tools=[send_email], onApprove=lambda action: False) as agent:
            result = await agent.ask("Email bob@example.com the text 'hello'.")
        self.assertEqual(sent, [])
        self.assertEqual(result["status"], "done")
        self.assertFalse(result["tool_calls"][0]["ok"])

    async def test_native_code_execution(self):
        async with self._agent(toolProtocol="native", enableCodeExecution=True) as agent:
            result = await agent.ask(
                "Use run_python to compute 12345 * 6789 and report the product."
            )
        self.assertEqual(result["status"], "done", result.get("error"))
        self.assertTrue(result["commands"])
        self.assertIn("83810205", result["answer"].replace(",", ""))

    def _shapes(self, name, size=(640, 240)):
        from PIL import Image, ImageDraw

        img = Image.new("RGB", size, "white")
        draw = ImageDraw.Draw(img)
        w, h = size
        draw.rectangle([w * 0.06, h * 0.17, w * 0.31, h * 0.83], fill="green")
        draw.ellipse([w * 0.69, h * 0.17, w * 0.94, h * 0.83], fill="purple")
        path = os.path.join(self.tmp, name)
        img.save(path)
        return path

    async def test_image_input_native_loop(self):
        router = llmRouter(API_CONFIG)
        if not router.supports("image"):
            self.skipTest("no configured model accepts images")
        path = self._shapes("shapes.png")
        async with self._agent(toolProtocol="native") as agent:
            result = await agent.ask(
                "What two shapes are in the image, and what colour is each?", [path]
            )
        answer = result["answer"].lower()
        self.assertEqual(result["status"], "done", result.get("error"))
        for word in ("green", "purple"):
            self.assertIn(word, answer)
        print(f"\n[e2e image native] {result['answer'][:160]}")

    async def test_large_bmp_image_json_loop(self):
        router = llmRouter(API_CONFIG)
        if not router.supports("image"):
            self.skipTest("no configured model accepts images")
        # 4000x1500 BMP: too large and the wrong format for any provider, so it
        # has to be converted and downscaled on the way in.
        path = self._shapes("big.bmp", size=(4000, 1500))
        async with self._agent() as agent:
            result = await agent.ask(
                "What colour is the circle in the image? Reply with one word.", [path]
            )
        self.assertEqual(result["status"], "done", result.get("error"))
        self.assertIn("purple", result["answer"].lower())


if __name__ == "__main__":
    unittest.main()
