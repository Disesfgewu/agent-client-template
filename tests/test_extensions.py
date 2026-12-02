"""Offline tests for MCP (client + server), retrieval, the LangGraph glue and HTML reading."""

import asyncio
import json
import os
import sys
import tempfile
import textwrap
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from disesfgewuAgent.inputFileManager import inputFileManager
from disesfgewuAgent.llmRouter import llmRouter
from disesfgewuAgent.mcp import MCPClient, MCPError, MCPServer
from disesfgewuAgent.rag import KnowledgeBase, LocalVectorStore, PgVectorStore, chunkText
from disesfgewuAgent.tools import IRREVERSIBLE, REVERSIBLE, ToolError

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SERVER_SCRIPT = textwrap.dedent(
    """
    import sys
    sys.path.insert(0, {root!r})
    from disesfgewuAgent.mcp import MCPServer
    from disesfgewuAgent.tools import ToolError
    server = MCPServer("inventory", instructions="Stock tools.")

    @server.tool(effect="reversible")
    def check_stock(item: str) -> int:
        "Units of an item in stock."
        print("a tool that prints must not break the protocol")
        return {{"widget": 0, "gadget": 12}}.get(item, 0)

    @server.tool
    async def place_order(item: str, quantity: int = 1) -> dict:
        "Order units of an item."
        if quantity > 100:
            raise ToolError("too many")
        return {{"ordered": quantity, "item": item}}

    server.run()
    """
)


def run(coro):
    return asyncio.run(coro)


def make_server():
    server = MCPServer("demo", version="2.0", instructions="hello")

    @server.tool(effect="reversible")
    def add(a: int, b: int) -> int:
        "Add two numbers."
        return a + b

    @server.tool
    def fail() -> str:
        "Always fails."
        raise ToolError("nope")

    return server


class TestMcpServerProtocol(unittest.TestCase):
    def call(self, server, method, params=None, id_=1):
        message = {"jsonrpc": "2.0", "id": id_, "method": method}
        if params is not None:
            message["params"] = params
        return run(server.handle(message))

    def test_initialize_negotiates_version(self):
        server = make_server()
        reply = self.call(server, "initialize", {"protocolVersion": "2025-03-26"})
        self.assertEqual(reply["result"]["protocolVersion"], "2025-03-26")
        self.assertEqual(reply["result"]["serverInfo"], {"name": "demo", "version": "2.0"})
        self.assertEqual(reply["result"]["instructions"], "hello")
        reply = self.call(server, "initialize", {"protocolVersion": "1999-01-01"})
        self.assertEqual(reply["result"]["protocolVersion"], "2025-06-18")

    def test_list_and_call(self):
        server = make_server()
        tools = self.call(server, "tools/list")["result"]["tools"]
        self.assertEqual([t["name"] for t in tools], ["add", "fail"])
        self.assertEqual(tools[0]["inputSchema"]["required"], ["a", "b"])
        result = self.call(server, "tools/call", {"name": "add", "arguments": {"a": 2, "b": 3}})["result"]
        self.assertEqual(result, {"content": [{"type": "text", "text": "5"}], "isError": False})

    def test_tool_failures_are_results_not_protocol_errors(self):
        server = make_server()
        result = self.call(server, "tools/call", {"name": "fail"})["result"]
        self.assertTrue(result["isError"])
        self.assertEqual(result["content"][0]["text"], "nope")
        result = self.call(server, "tools/call", {"name": "add", "arguments": {"a": "x"}})["result"]
        self.assertTrue(result["isError"])
        self.assertIn("invalid input", result["content"][0]["text"])

    def test_protocol_errors(self):
        server = make_server()
        self.assertEqual(self.call(server, "tools/call", {"name": "ghost"})["error"]["code"], -32602)
        self.assertEqual(self.call(server, "no/such")["error"]["code"], -32601)
        self.assertEqual(self.call(server, "tools/list", [1])["error"]["code"], -32602)
        self.assertEqual(run(server.handle("junk"))["error"]["code"], -32600)
        self.assertIsNone(run(server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"})))
        self.assertEqual(self.call(server, "ping")["result"], {})

    def test_add_with_a_name(self):
        server = MCPServer("s")
        server.add(lambda x: x, name="echo", description="Echo.")
        self.assertEqual(server.toolNames(), ["echo"])


class TestMcpStdioRoundTrip(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.script = os.path.join(self.tmp.name, "server.py")
        with open(self.script, "w") as f:
            f.write(SERVER_SCRIPT.format(root=ROOT))

    def tearDown(self):
        self.tmp.cleanup()

    def test_client_talks_to_server(self):
        async def go():
            async with MCPClient("inv", command=[sys.executable, self.script], reversible=["check_stock"]) as client:
                tools = await client.tools()
                self.assertEqual(
                    [(t.name, t.effect) for t in tools],
                    [("inv_check_stock", REVERSIBLE), ("inv_place_order", IRREVERSIBLE)],
                )
                self.assertEqual(client.serverInfo["name"], "inventory")
                self.assertEqual(await client.callTool("check_stock", {"item": "gadget"}), "12")
                self.assertEqual(json.loads(await tools[1].func(item="bolt", quantity=2)), {"ordered": 2, "item": "bolt"})
                with self.assertRaises(ToolError):
                    await client.callTool("place_order", {"item": "x", "quantity": 500})
                many = await asyncio.gather(*[client.callTool("check_stock", {"item": "gadget"}) for _ in range(10)])
                self.assertEqual(many, ["12"] * 10)

        run(go())

    def test_client_survives_a_new_event_loop(self):
        client = MCPClient("inv", command=[sys.executable, self.script])
        self.assertEqual(run(client.callTool("check_stock", {"item": "gadget"})), "12")
        self.assertEqual(run(client.callTool("check_stock", {"item": "widget"})), "0")
        run(client.close())

    def test_allow_list_and_no_prefix(self):
        async def go():
            async with MCPClient("inv", command=[sys.executable, self.script], allow=["check_stock"], prefix=False) as client:
                return [t.name for t in await client.tools()]

        self.assertEqual(run(go()), ["check_stock"])

    def test_child_does_not_inherit_secrets(self):
        script = os.path.join(self.tmp.name, "env.py")
        with open(script, "w") as f:
            f.write(
                f"import sys, os\nsys.path.insert(0, {ROOT!r})\n"
                "from disesfgewuAgent.mcp import MCPServer\ns = MCPServer('e')\n"
                "@s.tool\ndef seen(name: str) -> str:\n    return os.environ.get(name, '<unset>')\ns.run()\n"
            )
        os.environ["FAKE_SECRET_FOR_TEST"] = "hunter2"
        try:
            async def go():
                async with MCPClient("e", command=[sys.executable, script], env={"GIVEN": "yes"}) as client:
                    return await client.callTool("seen", {"name": "FAKE_SECRET_FOR_TEST"}), await client.callTool("seen", {"name": "GIVEN"})

            self.assertEqual(run(go()), ("<unset>", "yes"))
        finally:
            del os.environ["FAKE_SECRET_FOR_TEST"]

    def test_bad_command_and_arguments(self):
        with self.assertRaises(MCPError):
            run(MCPClient("x", command=["/no/such/program"]).connect())
        with self.assertRaises(ValueError):
            MCPClient("x")
        with self.assertRaises(ValueError):
            MCPClient("x", command=["a"], url="http://b")
        with self.assertRaises(ValueError):
            MCPClient("x", command="python server.py")


class TestMcpHttp(unittest.TestCase):
    def setUp(self):
        import threading

        self.httpd = make_server().httpServer(port=0, token="s3cret")
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/mcp"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def test_round_trip_with_token(self):
        async def go():
            async with MCPClient("d", url=self.url, headers={"Authorization": "Bearer s3cret"}) as client:
                return [t.name for t in await client.tools()], await client.callTool("add", {"a": 20, "b": 22})

        self.assertEqual(run(go()), (["d_add", "d_fail"], "42"))

    def test_rejects_missing_token_and_foreign_origin(self):
        import httpx

        ping = {"jsonrpc": "2.0", "id": 1, "method": "ping"}
        self.assertEqual(httpx.post(self.url, json=ping).status_code, 401)
        good = {"Authorization": "Bearer s3cret"}
        self.assertEqual(httpx.post(self.url, json=ping, headers=good).status_code, 200)
        self.assertEqual(
            httpx.post(self.url, json=ping, headers={**good, "Origin": "https://evil.example"}).status_code, 403
        )
        self.assertEqual(
            httpx.post(self.url, json=ping, headers={**good, "Origin": "http://localhost:3000"}).status_code, 200
        )
        with self.assertRaises(MCPError):
            run(MCPClient("d", url=self.url).connect())


def fake_embed(texts, kind="passage"):
    """Deterministic bag-of-words vectors: shared words -> similar vectors."""
    import hashlib

    vectors = []
    for text in texts:
        vector = [0.0] * 64
        for word in "".join(c.lower() if c.isalnum() else " " for c in text).split():
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % 64] += 1.0
        vectors.append(vector)
    return vectors


class TestRetrieval(unittest.TestCase):
    def test_chunking(self):
        self.assertEqual(chunkText(""), [])
        self.assertEqual(chunkText("short"), ["short"])
        text = "\n\n".join(f"Paragraph {i} " + "word " * 60 for i in range(20))
        chunks = chunkText(text, size=800, overlap=100)
        self.assertGreater(len(chunks), 5)
        self.assertTrue(all(len(c) <= 800 for c in chunks))
        for i in range(20):
            self.assertTrue(any(f"Paragraph {i} " in c for c in chunks))
        self.assertTrue(all(len(c) <= 50 for c in chunkText("x" * 500, size=50, overlap=10)))

    def test_local_store_search_persist_and_replace(self):
        with tempfile.TemporaryDirectory() as folder:
            kb = KnowledgeBase(LocalVectorStore(folder), embedder=fake_embed)
            run(kb.addText("The refund window is thirty days from delivery.", source="policy.md"))
            run(kb.addText("Our office cat is called Biscuit.", source="team.md"))
            hits = run(kb.search("how long is the refund window", k=1))
            self.assertEqual(hits[0].source, "policy.md")
            self.assertGreater(hits[0].score, 0.3)
            self.assertEqual(run(kb.search("cat", source="policy.md"))[0].source, "policy.md")

            again = KnowledgeBase(LocalVectorStore(folder), embedder=fake_embed)
            self.assertEqual(len(again.store), 2)
            self.assertEqual(run(again.search("office cat name", k=1))[0].source, "team.md")
            run(again.addText("Our office cat is called Marmalade.", source="team.md"))
            self.assertEqual(len(again.store), 2)
            self.assertIn("Marmalade", run(again.search("office cat name", k=1))[0].text)
            self.assertEqual(run(again.search("   ")), [])

    def test_files_and_tool(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "page.html")
            with open(path, "w") as f:
                f.write("<html><script>var secret=1</script><body><h1>Shipping</h1><p>Orders ship in two days.</p></body></html>")
            kb = KnowledgeBase(embedder=fake_embed)
            self.assertEqual(run(kb.addFiles([path])), 1)
            entry = kb.asTool()
            self.assertEqual((entry.name, entry.effect), ("search_knowledge", REVERSIBLE))
            text = run(entry.func(query="when do orders ship"))
            self.assertIn("[1] source: page.html", text)
            self.assertIn("two days", text)
            self.assertNotIn("secret", text)
            self.assertEqual(KnowledgeBase.format([]), "No matching passages.")

    def test_model_and_dimension_mismatch_are_refused(self):
        class Named:
            def __init__(self, model):
                self.model = model

            def embed(self, texts, kind):
                return fake_embed(texts)

        store = LocalVectorStore()
        run(KnowledgeBase(store, embedder=Named("model-a")).addText("hello world", "a"))
        with self.assertRaises(ValueError):
            run(KnowledgeBase(store, embedder=Named("model-b")).search("hello"))
        with self.assertRaises(ValueError):
            store.add([{"id": "z", "text": "t"}], [[1.0, 2.0]])

    def test_pgvector_identifiers_are_checked(self):
        for bad in ("x; DROP TABLE y", "a b", "1abc", 'q"uote', ""):
            with self.assertRaises(ValueError):
                PgVectorStore("postgresql://localhost/db", table=bad)
        with self.assertRaises(ValueError):
            PgVectorStore("postgresql://localhost/db", textColumn="body)--")
        with self.assertRaises(ValueError):
            PgVectorStore("postgresql://localhost/db", distance="manhattan")
        PgVectorStore("postgresql://localhost/db", table="public.docs", metadataColumn=None)


class TestHtmlReading(unittest.TestCase):
    def test_drops_code_keeps_structure(self):
        html = (
            "<html><head><title>My  Page</title><style>.a{color:red}</style></head><body>"
            "<script>alert('x')</script><h2>Prices</h2><p>See <a href='https://e.example/p'>the list</a> &amp; more</p>"
            "<ul><li>one</li><li>two</li></ul><table><tr><th>Region</th><th>Uptime</th></tr>"
            "<tr><td>eu</td><td>99.9%</td></tr></table></body></html>"
        )
        text = inputFileManager.htmlToText(html)
        self.assertTrue(text.startswith("title: My Page"))
        self.assertIn("## Prices", text)
        self.assertIn("the list (https://e.example/p) & more", text)
        self.assertIn("- one\n- two", text)
        self.assertIn("Region | Uptime\neu | 99.9%", text)
        self.assertNotIn("alert", text)
        self.assertNotIn("color:red", text)

    def test_non_html_is_left_alone(self):
        self.assertEqual(inputFileManager.htmlToText(""), "")
        self.assertEqual(inputFileManager.htmlToText("<script>only()</script>"), "<script>only()</script>")


class TestRouterAcrossEventLoops(unittest.TestCase):
    def test_client_is_rebuilt_for_a_new_loop(self):
        router = llmRouter([{
            "provider": "x", "protocol": "openai", "endpointUrl": "http://127.0.0.1:9/v1/chat/completions",
            "modelName": "m", "maxInputToken": 1000, "maxOutputToken": 100, "apiKey": "k",
        }])
        first = run(router._getClient())
        second = run(router._getClient())
        self.assertIsNot(first, second)

        async def same():
            return await router._getClient() is await router._getClient()

        self.assertTrue(run(same()))


try:
    import langgraph  # noqa: F401

    HAS_LANGGRAPH = True
except ImportError:
    HAS_LANGGRAPH = False


class FakeAgent:
    def __init__(self, status="done"):
        self.status = status
        self.seen = []

    async def ask(self, task, inputFiles=None):
        self.seen.append((task, inputFiles))
        return {"status": self.status, "answer": task.upper(), "error": "boom" if self.status != "done" else ""}


class TestGraphNodes(unittest.TestCase):
    def test_agent_node_renders_state(self):
        from disesfgewuAgent.graph import agentNode

        agent = FakeAgent()
        node = agentNode(agent, "Summarise {topic} for {who}{missing}", output="draft", files="docs", details="info")
        update = run(node({"topic": "tides", "who": "kids", "docs": ["a.pdf"]}))
        self.assertEqual(update["draft"], "SUMMARISE TIDES FOR KIDS")
        self.assertEqual(update["info"]["status"], "done")
        self.assertEqual(agent.seen, [("Summarise tides for kids", ["a.pdf"])])
        self.assertEqual(run(agentNode(agent, lambda s: s["x"] * 2)({"x": "ab"}))["output"], "ABAB")
        # No attribute access into state values through the template.
        self.assertEqual(run(agentNode(agent, "{x.__class__} {x}")({"x": "v"}))["output"], "{X.__CLASS__} V")

    def test_unfinished_agent_stops_the_graph(self):
        from disesfgewuAgent.graph import agentNode

        with self.assertRaises(RuntimeError):
            run(agentNode(FakeAgent("max_iterations"))({"input": "x"}))

    @unittest.skipUnless(HAS_LANGGRAPH, "langgraph not installed")
    def test_pipeline_runs_in_order(self):
        from typing import TypedDict

        from disesfgewuAgent.graph import agentNode, pipeline

        class State(TypedDict, total=False):
            input: str
            draft: str
            output: str

        app = pipeline(
            State,
            ("first", agentNode(FakeAgent(), "one {input}", output="draft")),
            ("second", agentNode(FakeAgent(), "two {draft}", output="output")),
        )
        self.assertEqual(run(app.ainvoke({"input": "go"}))["output"], "TWO ONE GO")
        with self.assertRaises(ValueError):
            pipeline(State)


if __name__ == "__main__":
    unittest.main()
