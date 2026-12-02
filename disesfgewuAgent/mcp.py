"""Model Context Protocol: use other people's tools, and publish your own.

Two halves, no dependency beyond httpx:

* :class:`MCPClient` connects to an MCP server (a local command over stdio, or
  a URL over Streamable HTTP) and turns its tools into :class:`Tool` objects an
  agent can call.
* :class:`MCPServer` publishes plain Python functions as an MCP server::

      server = MCPServer("inventory")

      @server.tool
      def check_stock(item: str) -> int:
          "Units of an item in stock."
          return 12

      server.run()                         # stdio
      server.run(transport="http", port=8765)

Tools that come from a server are treated as *irreversible* (they ask for
approval and are never retried) unless you name them in ``reversible=`` - a
server's own "read only" hint is advice from the server, not a guarantee.
"""

import asyncio
import inspect
import json
import logging
import os
import re
import sys
import threading
from typing import Any, Callable, Dict, Iterable, List, Optional

import httpx

from disesfgewuAgent.tools import IRREVERSIBLE, REVERSIBLE, Tool, ToolBox, ToolError, tool as _tool

logger = logging.getLogger("disesfgewuAgent.mcp")

PROTOCOL_VERSION = "2025-06-18"
SUPPORTED_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
MAX_LINE_BYTES = 32 * 1024 * 1024

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603


class MCPError(Exception):
    """The server answered with an error, or the connection failed."""

    def __init__(self, message: str, code: int = 0, data: Any = None):
        super().__init__(message)
        self.code = code
        self.data = data


def _content_text(result: dict) -> str:
    """The text of a tools/call result, with non-text items described."""
    parts = []
    for item in result.get("content") or []:
        kind = item.get("type")
        if kind == "text":
            parts.append(item.get("text", ""))
        elif kind == "resource":
            resource = item.get("resource") or {}
            parts.append(resource.get("text") or f"[resource {resource.get('uri', '')}]")
        elif kind == "resource_link":
            parts.append(f"[resource link {item.get('uri', '')}]")
        else:
            parts.append(f"[{kind or 'unknown'} content, {item.get('mimeType', 'no type')}, not shown]")
    text = "\n".join(p for p in parts if p)
    if not text and result.get("structuredContent") is not None:
        text = json.dumps(result["structuredContent"], ensure_ascii=False)
    return text


def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", name)


# --------------------------------------------------------------------------- #
# Client
# --------------------------------------------------------------------------- #
class MCPClient:
    """One connection to an MCP server.

    Give ``command`` (a list: program and arguments) for a local server, or
    ``url`` for a remote one::

        async with MCPClient("files", command=["python", "server.py"]) as mcp:
            tools = await mcp.tools()
            text = await mcp.callTool("read", {"path": "notes.md"})

    ``env`` is added to a minimal environment for the child process; the parent
    environment (and the API keys in it) is not inherited unless
    ``inheritEnv=True``.
    """

    def __init__(
        self,
        name: str,
        command: Optional[List[str]] = None,
        url: Optional[str] = None,
        env: Optional[Dict[str, str]] = None,
        cwd: Optional[str] = None,
        headers: Optional[Dict[str, str]] = None,
        timeout: float = 60.0,
        reversible: Iterable[str] = (),
        allow: Optional[Iterable[str]] = None,
        prefix: bool = True,
        inheritEnv: bool = False,
    ):
        if bool(command) == bool(url):
            raise ValueError("give exactly one of command= or url=")
        if isinstance(command, str):
            raise ValueError("command must be a list, e.g. ['python', 'server.py']")
        self.name = name
        self._command = list(command) if command else None
        self._url = url
        self._env = dict(env or {})
        self._cwd = cwd
        self._headers = dict(headers or {})
        self._timeout = timeout
        self._reversible = set(reversible)
        self._allow = set(allow) if allow is not None else None
        self._prefix = prefix
        self._inheritEnv = inheritEnv

        self._loop = None
        self._proc = None
        self._reader: Optional[asyncio.Task] = None
        self._pending: Dict[int, asyncio.Future] = {}
        self._nextId = 0
        self._writeLock: Optional[asyncio.Lock] = None
        self._http: Optional[httpx.AsyncClient] = None
        self._sessionId = ""
        self._version = PROTOCOL_VERSION
        self._connected = False
        self.serverInfo: dict = {}
        self.instructions = ""

    # -- lifecycle ---------------------------------------------------------- #
    async def connect(self) -> "MCPClient":
        loop = asyncio.get_running_loop()
        if self._connected and self._loop is loop and self._alive():
            return self
        # A pipe or HTTP connection belongs to the loop that opened it.
        self._dropConnection()
        self._loop = loop
        self._writeLock = asyncio.Lock()
        if self._command:
            await self._spawn()
        else:
            self._http = httpx.AsyncClient(
                timeout=httpx.Timeout(self._timeout, connect=15.0), follow_redirects=False
            )
        try:
            result = await self._request(
                "initialize",
                {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "disesfgewuAgent", "version": "1"},
                },
            )
            version = result.get("protocolVersion", PROTOCOL_VERSION)
            if version not in SUPPORTED_VERSIONS:
                raise MCPError(f"{self.name}: server speaks unsupported MCP version {version!r}")
            self._version = version
            self.serverInfo = result.get("serverInfo") or {}
            self.instructions = result.get("instructions") or ""
            await self._notify("notifications/initialized")
        except BaseException:
            await self.close()
            raise
        self._connected = True
        return self

    def _alive(self) -> bool:
        if self._command:
            return self._proc is not None and self._proc.returncode is None
        return self._http is not None and not self._http.is_closed

    def _dropConnection(self) -> None:
        self._connected = False
        self._sessionId = ""
        for future in self._pending.values():
            if not future.done():
                try:
                    future.set_exception(MCPError(f"{self.name}: connection closed"))
                except Exception:
                    pass
        self._pending = {}
        if self._proc is not None and self._proc.returncode is None:
            try:
                self._proc.kill()
            except Exception:
                pass
        self._proc = None
        self._reader = None
        self._http = None

    async def close(self) -> None:
        same_loop = self._loop is asyncio.get_running_loop()
        proc, reader, http = self._proc, self._reader, self._http
        if same_loop:
            if proc is not None and proc.returncode is None:
                try:
                    proc.stdin.close()
                    await asyncio.wait_for(proc.wait(), 3.0)
                except Exception:
                    try:
                        proc.kill()
                        await proc.wait()
                    except Exception:
                        pass
            if reader is not None:
                reader.cancel()
            if http is not None and not http.is_closed:
                if self._sessionId:
                    try:
                        await http.delete(self._url, headers=self._httpHeaders())
                    except Exception:
                        pass
                await http.aclose()
            self._proc = None
        self._dropConnection()

    async def __aenter__(self):
        return await self.connect()

    async def __aexit__(self, *args):
        await self.close()

    # -- stdio transport ---------------------------------------------------- #
    async def _spawn(self) -> None:
        if self._inheritEnv:
            env = dict(os.environ)
        else:
            keep = ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "SYSTEMROOT", "USERPROFILE", "APPDATA")
            env = {k: os.environ[k] for k in keep if k in os.environ}
        env.update(self._env)
        try:
            self._proc = await asyncio.create_subprocess_exec(
                *self._command,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
                env=env,
                cwd=self._cwd,
                limit=MAX_LINE_BYTES,
            )
        except (OSError, ValueError) as e:
            raise MCPError(f"{self.name}: could not start {self._command[0]!r}: {e}") from e
        self._reader = asyncio.ensure_future(self._readLoop(self._proc))

    async def _readLoop(self, proc) -> None:
        reason = "server closed the connection"
        try:
            while True:
                line = await proc.stdout.readline()
                if not line:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    message = json.loads(line)
                except ValueError:
                    continue  # a server that logs to stdout; skip the noise
                if isinstance(message, dict):
                    await self._dispatch(message)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            reason = f"read failed: {e}"
        for future in self._pending.values():
            if not future.done():
                future.set_exception(MCPError(f"{self.name}: {reason}"))

    async def _dispatch(self, message: dict) -> None:
        if "method" in message:
            if "id" in message:  # a request from the server
                if message["method"] == "ping":
                    reply = {"jsonrpc": "2.0", "id": message["id"], "result": {}}
                else:
                    reply = {
                        "jsonrpc": "2.0",
                        "id": message["id"],
                        "error": {"code": METHOD_NOT_FOUND, "message": "not supported by this client"},
                    }
                await self._send(reply)
            return
        future = self._pending.get(message.get("id"))
        if future is not None and not future.done():
            future.set_result(message)

    async def _send(self, message: dict) -> None:
        data = json.dumps(message, ensure_ascii=False, separators=(",", ":")).encode() + b"\n"
        async with self._writeLock:
            try:
                self._proc.stdin.write(data)
                await self._proc.stdin.drain()
            except (ConnectionError, OSError, AttributeError) as e:
                raise MCPError(f"{self.name}: server is not running ({e})") from e

    # -- http transport ----------------------------------------------------- #
    def _httpHeaders(self) -> dict:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            **self._headers,
        }
        if self._sessionId:
            headers["Mcp-Session-Id"] = self._sessionId
        if self._connected or self._sessionId:
            headers["MCP-Protocol-Version"] = self._version
        return headers

    async def _post(self, message: dict) -> Optional[dict]:
        wanted = message.get("id")
        try:
            async with self._http.stream(
                "POST", self._url, json=message, headers=self._httpHeaders()
            ) as response:
                session = response.headers.get("mcp-session-id")
                if session:
                    self._sessionId = session
                if response.status_code == 202 or wanted is None and response.status_code < 300:
                    return None
                if response.status_code >= 400:
                    body = (await response.aread()).decode("utf-8", "replace")[:500]
                    raise MCPError(f"{self.name}: HTTP {response.status_code}: {body}")
                if "text/event-stream" in response.headers.get("content-type", ""):
                    data: List[str] = []
                    async for line in response.aiter_lines():
                        if line.startswith("data:"):
                            data.append(line[5:].lstrip(" "))
                        elif not line and data:
                            try:
                                event = json.loads("\n".join(data))
                            except ValueError:
                                event = None
                            data = []
                            if isinstance(event, dict) and event.get("id") == wanted and "method" not in event:
                                return event
                    raise MCPError(f"{self.name}: stream ended without a response")
                return json.loads(await response.aread())
        except httpx.HTTPError as e:
            raise MCPError(f"{self.name}: {type(e).__name__}: {e}") from e
        except ValueError as e:
            raise MCPError(f"{self.name}: server sent invalid JSON") from e

    # -- requests ----------------------------------------------------------- #
    async def _request(self, method: str, params: Optional[dict] = None) -> dict:
        self._nextId += 1
        request_id = self._nextId
        message = {"jsonrpc": "2.0", "id": request_id, "method": method}
        if params is not None:
            message["params"] = params
        if self._command:
            future = self._loop.create_future()
            self._pending[request_id] = future
            try:
                await self._send(message)
                reply = await asyncio.wait_for(future, self._timeout)
            except asyncio.TimeoutError:
                raise MCPError(f"{self.name}: {method} timed out after {self._timeout:g}s") from None
            finally:
                self._pending.pop(request_id, None)
        else:
            reply = await self._post(message)
            if reply is None:
                raise MCPError(f"{self.name}: no response to {method}")
        if reply.get("error"):
            error = reply["error"]
            raise MCPError(
                f"{self.name}: {error.get('message', 'error')}", error.get("code", 0), error.get("data")
            )
        result = reply.get("result")
        return result if isinstance(result, dict) else {}

    async def _notify(self, method: str) -> None:
        message = {"jsonrpc": "2.0", "method": method}
        if self._command:
            await self._send(message)
        else:
            await self._post(message)

    async def listTools(self) -> List[dict]:
        """The server's tool definitions (name, description, inputSchema)."""
        await self.connect()
        found, cursor = [], None
        for _ in range(100):
            result = await self._request("tools/list", {"cursor": cursor} if cursor else {})
            found.extend(result.get("tools") or [])
            cursor = result.get("nextCursor")
            if not cursor:
                break
        return found

    async def callTool(self, name: str, arguments: Optional[dict] = None) -> str:
        """Call a tool and return its text. A tool-level failure raises ToolError."""
        await self.connect()
        try:
            result = await self._request("tools/call", {"name": name, "arguments": arguments or {}})
        except MCPError as e:
            raise ToolError(str(e)) from e
        text = _content_text(result)
        if result.get("isError"):
            raise ToolError(text or "the tool reported an error")
        return text

    async def tools(self) -> List[Tool]:
        """The server's tools as :class:`Tool` objects, ready for an agent."""
        made = []
        for definition in await self.listTools():
            remote = definition.get("name") or ""
            if not remote or (self._allow is not None and remote not in self._allow):
                continue
            local = _safe_name(f"{self.name}_{remote}" if self._prefix else remote)[:64]

            async def call(_remote=remote, **arguments):
                return await self.callTool(_remote, arguments)

            schema = definition.get("inputSchema")
            if not isinstance(schema, dict) or schema.get("type") != "object":
                schema = {"type": "object", "properties": {}}
            made.append(
                Tool(
                    name=local,
                    func=call,
                    description=(definition.get("description") or "").strip()[:4000],
                    input_schema=schema,
                    effect=REVERSIBLE if remote in self._reversible else IRREVERSIBLE,
                    timeout=self._timeout + 5,
                )
            )
        return made


async def mcpTools(name: str, **kwargs) -> List[Tool]:
    """Connect to a server and return its tools. The connection stays open
    for as long as the tools are in use."""
    return await MCPClient(name, **kwargs).tools()


# --------------------------------------------------------------------------- #
# Server
# --------------------------------------------------------------------------- #
class MCPServer:
    """Publish Python functions as an MCP server.

    ``@server.tool`` takes the same options as :func:`disesfgewuAgent.tool`
    (the schema comes from the type hints, the description from the
    docstring). ``server.add(agent)`` publishes a whole agent as one tool.
    """

    def __init__(self, name: str, version: str = "0.1.0", instructions: str = "", toolTimeout: float = 120.0):
        self.name = name
        self.version = version
        self.instructions = instructions
        self._box = ToolBox([], defaultTimeout=toolTimeout, maxRetries=0)

    # -- registration ------------------------------------------------------- #
    def tool(self, func: Optional[Callable] = None, **options):
        """Decorator: register a function as a tool. Returns the function."""

        def wrap(f: Callable):
            self._box.register(_tool(f, **options))
            return f

        return wrap(func) if func is not None else wrap

    def add(self, item, name: str = "", description: str = "") -> "MCPServer":
        """Add a ``Tool``, a function, or an ``AgentClient`` (as one tool)."""
        if hasattr(item, "ask") and inspect.iscoroutinefunction(getattr(item, "ask")):
            agent = item

            async def ask(task: str) -> str:
                result = await agent.ask(task)
                if result.get("status") != "done":
                    raise ToolError(result.get("error") or f"agent stopped: {result.get('status')}")
                return str(result.get("answer", ""))

            item = Tool(
                name=name or "ask_agent",
                func=ask,
                description=description or "Give a task to the agent and get its answer.",
                input_schema={
                    "type": "object",
                    "properties": {"task": {"type": "string", "description": "What to do."}},
                    "required": ["task"],
                },
            )
        elif name or description:
            if not isinstance(item, Tool):
                item = _tool(item, name=name or None)
            item = Tool(
                name or item.name, item.func, description or item.description,
                item.input_schema, item.effect, item.timeout,
            )
        self._box.register(item)
        return self

    def toolNames(self) -> List[str]:
        return self._box.names()

    # -- protocol ----------------------------------------------------------- #
    @staticmethod
    def _error(request_id, code: int, message: str) -> dict:
        return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}

    async def handle(self, message: Any) -> Optional[Any]:
        """Answer one JSON-RPC message (or batch). None means "no reply"."""
        if isinstance(message, list):
            if not message:
                return self._error(None, INVALID_REQUEST, "empty batch")
            replies = [r for r in [await self.handle(m) for m in message] if r is not None]
            return replies or None
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            return self._error(None, INVALID_REQUEST, "not a JSON-RPC 2.0 message")
        method = message.get("method")
        if not isinstance(method, str):
            return None  # a response to something we never asked; ignore
        if "id" not in message:
            return None  # notification
        request_id = message["id"]
        params = message.get("params")
        if params is None:
            params = {}
        if not isinstance(params, dict):
            return self._error(request_id, INVALID_PARAMS, "params must be an object")
        try:
            result = await self._call(method, params)
        except MCPError as e:
            return self._error(request_id, e.code or INTERNAL_ERROR, str(e))
        except Exception as e:
            logger.exception("MCP request failed")
            return self._error(request_id, INTERNAL_ERROR, type(e).__name__)
        return {"jsonrpc": "2.0", "id": request_id, "result": result}

    async def _call(self, method: str, params: dict) -> dict:
        if method == "initialize":
            asked = params.get("protocolVersion")
            result = {
                "protocolVersion": asked if asked in SUPPORTED_VERSIONS else PROTOCOL_VERSION,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": self.name, "version": self.version},
            }
            if self.instructions:
                result["instructions"] = self.instructions
            return result
        if method == "ping":
            return {}
        if method == "tools/list":
            return {
                "tools": [
                    {
                        "name": spec.name,
                        "description": spec.description,
                        "inputSchema": spec.input_schema or {"type": "object", "properties": {}},
                    }
                    for spec in self._box.specs()
                ]
            }
        if method == "tools/call":
            name = params.get("name")
            if not isinstance(name, str) or name not in self._box:
                raise MCPError(f"unknown tool: {name!r}", INVALID_PARAMS)
            arguments = params.get("arguments")
            result = await self._box.call(name, {} if arguments is None else arguments)
            text = result.content if result.ok else result.error
            return {"content": [{"type": "text", "text": text}], "isError": not result.ok}
        if method in ("resources/list", "prompts/list", "resources/templates/list"):
            key = {"resources/templates/list": "resourceTemplates"}.get(method, method.split("/")[0])
            return {key: []}
        raise MCPError(f"method not found: {method}", METHOD_NOT_FOUND)

    # -- stdio -------------------------------------------------------------- #
    async def serveStdio(self, stdin=None, stdout=None) -> None:
        """Serve newline-delimited JSON-RPC until the input closes."""
        source = stdin or sys.stdin.buffer
        sink = stdout or sys.stdout.buffer
        redirected = stdout is None
        saved = sys.stdout
        if redirected:
            # A tool that print()s would corrupt the protocol stream.
            sys.stdout = sys.stderr
        loop = asyncio.get_running_loop()
        lock = asyncio.Lock()
        tasks = set()

        async def reply(message):
            answer = await self.handle(message)
            if answer is not None:
                data = json.dumps(answer, ensure_ascii=False, separators=(",", ":")).encode() + b"\n"
                async with lock:
                    await loop.run_in_executor(None, lambda: (sink.write(data), sink.flush()))

        try:
            while True:
                line = await loop.run_in_executor(None, source.readline)
                if not line:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    message = json.loads(line)
                except ValueError:
                    message = None
                    data = json.dumps(self._error(None, PARSE_ERROR, "invalid JSON")).encode() + b"\n"
                    async with lock:
                        sink.write(data)
                        sink.flush()
                if message is not None:
                    task = asyncio.ensure_future(reply(message))
                    tasks.add(task)
                    task.add_done_callback(tasks.discard)
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
        finally:
            if redirected:
                sys.stdout = saved

    # -- http --------------------------------------------------------------- #
    def httpServer(self, host: str = "127.0.0.1", port: int = 8765, path: str = "/mcp", token: str = ""):
        """A ready-to-run ``http.server`` instance (call ``serve_forever()``).

        Requests from a browser page on another origin are refused, which is
        what stops a web page from driving a server bound to localhost. Pass
        ``token`` to require ``Authorization: Bearer <token>``; do that before
        binding to anything other than localhost.
        """
        import hmac
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        server = self
        loop = asyncio.new_event_loop()
        threading.Thread(target=loop.run_forever, daemon=True).start()
        local = {"127.0.0.1", "localhost", "::1", "[::1]"}

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):
                logger.debug("mcp http: " + fmt, *args)

            def _send(self, status: int, body: Optional[dict] = None):
                data = json.dumps(body).encode() if body is not None else b""
                self.send_response(status)
                if data:
                    self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _allowed(self) -> bool:
                origin = self.headers.get("Origin")
                if origin:
                    origin_host = re.sub(r"^[a-z]+://", "", origin).rsplit(":", 1)[0] if "]" not in origin else re.sub(r"^[a-z]+://", "", origin).split("]")[0] + "]"
                    request_host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
                    if origin_host not in local and origin_host != request_host:
                        self._send(403, {"error": "origin not allowed"})
                        return False
                if token:
                    given = self.headers.get("Authorization", "")
                    if not hmac.compare_digest(given.encode(), f"Bearer {token}".encode()):
                        self._send(401, {"error": "unauthorized"})
                        return False
                return True

            def do_POST(self):
                if self.path.split("?")[0] != path:
                    return self._send(404, {"error": "not found"})
                if not self._allowed():
                    return
                try:
                    length = int(self.headers.get("Content-Length") or 0)
                except ValueError:
                    length = -1
                if length < 0 or length > MAX_LINE_BYTES:
                    return self._send(413, {"error": "bad length"})
                try:
                    message = json.loads(self.rfile.read(length))
                except ValueError:
                    return self._send(400, MCPServer._error(None, PARSE_ERROR, "invalid JSON"))
                answer = asyncio.run_coroutine_threadsafe(server.handle(message), loop).result()
                if answer is None:
                    return self._send(202)
                self._send(200, answer)

            def do_GET(self):
                self._send(405, {"error": "this server does not open a stream"})

            def do_DELETE(self):
                self._send(405, {"error": "sessions are not used"})

        httpd = ThreadingHTTPServer((host, port), Handler)
        httpd.daemon_threads = True
        if host not in local and not token:
            logger.warning("MCP server on %s has no token: anyone who can reach it can call its tools", host)
        return httpd

    def run(self, transport: str = "stdio", host: str = "127.0.0.1", port: int = 8765, path: str = "/mcp", token: str = "") -> None:
        """Serve until stopped. ``transport`` is "stdio" or "http"."""
        if transport == "stdio":
            asyncio.run(self.serveStdio())
        elif transport == "http":
            httpd = self.httpServer(host, port, path, token)
            try:
                httpd.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                httpd.server_close()
        else:
            raise ValueError("transport must be 'stdio' or 'http'")
