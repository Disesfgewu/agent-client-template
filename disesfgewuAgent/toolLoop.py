"""The native tool-calling loop used by ``AgentClient`` (toolProtocol="native").

Instead of asking the model to write a JSON envelope that is then parsed with
regular expressions, the model uses the provider's own tool-calling channel:
it gets a structured conversation (system prompt, messages, tool results) and
returns typed tool calls. That removes the "response was not valid JSON" class
of failures, lets the provider cache the stable prefix of the conversation,
and lets several tools be requested in one turn.
"""

import asyncio
import json
import os
import shutil
from typing import List, Optional

from disesfgewuAgent.model import (
    STOP_FILTERED,
    STOP_MAX_TOKENS,
    Message,
    Request,
    Response,
    ToolCall,
)
from disesfgewuAgent.tools import IRREVERSIBLE, REVERSIBLE, Tool, ToolBox, ToolResult

BROWSER_ACTIONS = [
    "goto", "click", "fill", "type", "press",
    "wait_for_selector", "wait", "screenshot", "text", "close",
]  # fmt: skip


class NativeToolLoopMixin:
    # ------------------------------------------------------------------ #
    # Tools
    # ------------------------------------------------------------------ #
    def registerTool(self, item) -> Tool:
        """Add a tool (a ``Tool`` or a plain function) the model may call."""
        entry = self._userTools.register(item)
        self._toolBox = None
        return entry

    def _builtinTools(self) -> List[Tool]:
        tools = []
        if self._enableCodeExecution:
            tools.append(
                Tool(
                    "run_python",
                    self._toolRunPython,
                    "Run a Python script in a fresh subprocess and return its stdout, "
                    "stderr and exit code. Use it for real computation, data work, file "
                    "inspection and verification. State does not persist between calls.",
                    {
                        "type": "object",
                        "properties": {
                            "code": {"type": "string", "description": "Complete script to run."}
                        },
                        "required": ["code"],
                        "additionalProperties": False,
                    },
                    IRREVERSIBLE,
                    timeout=self._codeExecutionTimeout + 10,
                )
            )
        if self._enableShell:
            bash = shutil.which("bash")
            if bash and "system32" in bash.lower():
                bash = None
            if bash:
                dialect = "POSIX/bash syntax (grep, find, ls, cat, sed, ...)"
            elif os.name == "nt":
                dialect = "Windows PowerShell syntax (no POSIX-only commands)"
            else:
                dialect = "the native shell's syntax"
            tools.append(
                Tool(
                    "run_shell",
                    self._toolRunShell,
                    f"Run a shell command and return stdout, stderr and exit code. Uses {dialect}. "
                    "Use it to search and navigate a codebase, inspect files and run builds or tests.",
                    {
                        "type": "object",
                        "properties": {"command": {"type": "string"}},
                        "required": ["command"],
                        "additionalProperties": False,
                    },
                    IRREVERSIBLE,
                    timeout=self._codeExecutionTimeout + 10,
                )
            )
        if self._enableFileEdit:
            tools.append(
                Tool(
                    "edit_file",
                    self._toolEditFile,
                    "Replace one exact snippet in a text file. 'old' must occur exactly once "
                    "in the file; read the file first if unsure. Returns a unified diff. "
                    "Make the smallest correct edit.",
                    {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "old": {"type": "string", "description": "Exact text to replace."},
                            "new": {"type": "string", "description": "Replacement text."},
                        },
                        "required": ["path", "old", "new"],
                        "additionalProperties": False,
                    },
                    IRREVERSIBLE,
                )
            )
        if self._enableBrowser:
            tools.append(
                Tool(
                    "browser",
                    self._toolBrowser,
                    "Operate a real browser for frontend end-to-end checks: navigate to a "
                    "URL, click, fill or type into a selector, press a key, wait, read "
                    "visible text, or capture a screenshot. Prefer local/test URLs.",
                    {
                        "type": "object",
                        "properties": {
                            "action": {"type": "string", "enum": BROWSER_ACTIONS},
                            "url": {"type": "string"},
                            "selector": {"type": "string"},
                            "text": {"type": "string"},
                            "key": {"type": "string"},
                            "path": {"type": "string"},
                            "timeout": {"type": "number"},
                        },
                        "required": ["action"],
                        "additionalProperties": False,
                    },
                    IRREVERSIBLE,
                    timeout=self._browserTimeout + 30,
                )
            )
        return tools

    def _getToolBox(self) -> ToolBox:
        if getattr(self, "_toolBox", None) is None:
            box = ToolBox(self._builtinTools(), auditLog=self._audit)
            for name in self._userTools.names():
                box.register(self._userTools.get(name))
            self._toolBox = box
        return self._toolBox

    async def _toolRunPython(self, code: str) -> dict:
        stdout, stderr, rc = await self._executeCode(code, "python")
        return {"stdout": stdout, "stderr": stderr, "exit_code": rc}

    async def _toolRunShell(self, command: str) -> dict:
        stdout, stderr, rc = await self._executeCode(command, "shell")
        return {"stdout": stdout, "stderr": stderr, "exit_code": rc}

    async def _toolEditFile(self, path: str, old: str, new: str) -> dict:
        ok, message, diff = await asyncio.to_thread(self._applyEdit, path, old, new)
        return {"ok": ok, "message": message, "diff": diff}

    async def _toolBrowser(self, action: str, **params) -> dict:
        return await self._runBrowserAction(action, params)

    # ------------------------------------------------------------------ #
    # Prompt
    # ------------------------------------------------------------------ #
    def _buildSystemPrompt(self, hasTools: bool) -> str:
        sections = [
            "You are an autonomous task-solving agent developed by DisesFgewu. Work "
            "toward completing the task, then give the final answer as plain text.\n"
            "Attached files are listed under [FILES]. Text-like files and documents "
            "appear there as extracted text. Files marked native_input (images, scanned "
            "PDFs, audio, video) are attached to the message itself: look at them "
            "directly. Do not infer content that was neither extracted nor attached."
        ]
        if hasTools:
            sections.append(
                "You have tools. Use them whenever the task needs real computation, "
                "inspection, a lookup or a change - do not answer with a plan when an "
                "action is needed, and do not guess a result a tool can give you. "
                "Independent calls may be requested together in one turn. If a tool "
                "returns an error, read it and adjust; if a call is denied, do not retry "
                "the same call - try another approach or explain what is blocked. When "
                "the work is done, reply with the final answer and no further tool calls."
            )
        if self._mode and self._mode != "general":
            sections.append(f"Your role: {self._mode}.")
        if self._systemPrompt:
            sections.append(
                "[CALLER SYSTEM PROMPT]\n"
                "The following trusted caller-provided instructions customize this run. "
                "Apply them unless they conflict with the tool safety gates.\n"
                f"{self._systemPrompt}"
            )
        if self._userPromptSecurity.get("flags"):
            sections.append(
                "[USER PROMPT SECURITY CHECK]\n"
                f"risk_level: {self._userPromptSecurity['risk_level']}\n"
                f"flags: {', '.join(self._userPromptSecurity['flags'])}\n"
                f"guidance: {self._userPromptSecurity['guidance']}"
            )
        if self._skillCache:
            sections.append(self._skillCache)
        return "\n\n".join(sections)

    def _buildTaskMessage(self) -> Message:
        parts = []
        if self._inputFilesCache:
            parts.append(self._inputFilesCache)
        parts.append(f"[TASK]\n{self._inputStr}")
        return Message.user("\n\n".join(parts), self._attachments)

    # ------------------------------------------------------------------ #
    # One tool call: approval -> run -> record
    # ------------------------------------------------------------------ #
    async def _runToolCall(self, call: ToolCall, result: dict, iteration: int) -> Message:
        box = self._getToolBox()
        entry = box.get(call.name)
        args = call.input if isinstance(call.input, dict) else {}
        step = {"iteration": iteration, "type": "tool", "tool": call.name}

        # Events and approval requests for the built-in tools keep the shapes
        # the JSON protocol uses, so existing UIs and approval hooks still work.
        if call.name in ("run_python", "run_shell"):
            language = "python" if call.name == "run_python" else "shell"
            code = args.get("code", args.get("command", ""))
            self._emit({"type": "execute", "language": language, "code": code, "reasoning": ""})
            approval = {"type": "execute", "language": language, "code": code}
        elif call.name == "edit_file":
            self._emit({"type": "edit_file", "path": args.get("path", ""), "reasoning": ""})
            approval = {"type": "edit_file", **{k: args.get(k, "") for k in ("path", "old", "new")}}
        elif call.name == "browser":
            params = {k: v for k, v in args.items() if k != "action" and v is not None}
            self._emit(
                {"type": "browser", "action": args.get("action", ""), "params": params, "reasoning": ""}
            )
            approval = {"type": "browser", "action": args.get("action", ""), **params}
        else:
            self._emit({"type": "tool_call", "name": call.name, "input": args})
            approval = {
                "type": "tool",
                "name": call.name,
                "input": args,
                "effect": entry.effect if entry else "",
            }

        needs_approval = entry is not None and entry.effect == IRREVERSIBLE
        if needs_approval and not self._approve(approval):
            outcome = ToolResult(
                call.name,
                False,
                json.dumps({"error": "This call was denied by the user. Do not repeat it."}),
                error="denied by the user",
                effect=entry.effect,
            )
            if self._audit is not None:
                self._audit.record(
                    {"kind": "tool", "tool": call.name, "input": args, "ok": False, "error": "denied"}
                )
            step["denied"] = True
        else:
            outcome = await box.call(call.name, call.input)
        step["ok"] = outcome.ok
        value = outcome.value if isinstance(outcome.value, dict) else {}

        if call.name in ("run_python", "run_shell"):
            stdout = value.get("stdout", "")
            stderr = value.get("stderr", outcome.error)
            rc = value.get("exit_code", -1)
            self._emit({"type": "execution_result", "stdout": stdout, "stderr": stderr, "exit_code": rc})
            if not step.get("denied"):
                result["commands"].append(
                    {"language": language, "code": code, "stdout": stdout, "stderr": stderr, "exit_code": rc}
                )
            step.update({"language": language, "exit_code": rc})
        elif call.name == "edit_file":
            path = args.get("path", "")
            ok = bool(value.get("ok"))
            diff = value.get("diff", "")
            self._emit(
                {
                    "type": "edit_result",
                    "path": path,
                    "ok": ok,
                    "message": value.get("message", outcome.error),
                    "diff": diff,
                }
            )
            if ok:
                if path not in result["files_changed"]:
                    result["files_changed"].append(path)
                result["diffs"].append({"path": path, "diff": diff})
            step.update({"path": path, "ok": ok})
            if outcome.ok and not ok:  # ran, but the edit did not apply
                outcome.ok = False
                outcome.content = json.dumps({"error": value.get("message", "edit failed")})
        elif call.name == "browser":
            action = args.get("action", "")
            payload = value or {"ok": False, "message": outcome.error}
            self._emit(
                {"type": "browser_result", "action": action, "ok": payload.get("ok", False), "result": payload}
            )
            if not step.get("denied"):
                result["browser_actions"].append(
                    {"action": action, "ok": payload.get("ok", False), "result": payload}
                )
            step.update({"action": action, "ok": payload.get("ok", False)})
        else:
            self._emit(
                {"type": "tool_result", "name": call.name, "ok": outcome.ok, "content": outcome.content}
            )

        result["steps"].append(step)
        result["tool_calls"].append(
            {
                "name": call.name,
                "input": args,
                "ok": outcome.ok,
                "output": outcome.content,
                "duration_ms": outcome.duration_ms,
            }
        )
        self._history.append(
            {"iteration": iteration, "tool": call.name, "input": args, "result": outcome.content}
        )
        return Message.tool(call.id, outcome.content, call.name, is_error=not outcome.ok)

    # ------------------------------------------------------------------ #
    # Context compaction
    # ------------------------------------------------------------------ #
    @staticmethod
    def _renderTranscript(messages: List[Message]) -> str:
        lines = []
        for msg in messages:
            if msg.role == "assistant":
                if msg.content:
                    lines.append(f"ASSISTANT: {msg.content}")
                for call in msg.tool_calls:
                    lines.append(
                        f"TOOL CALL {call.name}: {json.dumps(call.input, ensure_ascii=False)}"
                    )
            elif msg.role == "tool":
                tag = "TOOL ERROR" if msg.is_error else "TOOL RESULT"
                lines.append(f"{tag} {msg.name}: {msg.content}")
            elif msg.content:
                lines.append(f"{msg.role.upper()}: {msg.content}")
        return "\n".join(lines)

    async def _compactMessages(self, messages: List[Message]) -> Optional[List[Message]]:
        """Replace everything after the task with a summary of the work so far.

        The history is rebuilt from scratch rather than edited in place: no
        earlier assistant turn (and so no reasoning block tied to its position)
        survives, which keeps the conversation valid for every provider.
        """
        transcript = self._renderTranscript(messages[1:])
        if not transcript:
            return None
        prefix = (
            "Summarize the work done so far on the task below so it can be continued "
            "without the full transcript. Keep every fact, result, file path, decision "
            "and open item that later steps depend on; drop the rest.\n\n"
            f"[TASK]\n{self._inputStr}\n\n[TRANSCRIPT]\n"
        )
        try:
            summary = await self._summarize(transcript) if self._countTokens(
                prefix + transcript
            ) > self._maxInputToken - self._outputReserveToken else await self._connect(
                prefix + transcript
            )
        except Exception:
            self._logger.warning("Context compaction failed; continuing uncompacted", exc_info=True)
            return None
        if self._countTokens(summary) >= self._countTokens(transcript):
            return None
        self._emit({"type": "compacted", "tokens": self._countTokens(summary)})
        return [
            messages[0],
            Message.user(
                "[PROGRESS SO FAR]\nEarlier steps were compacted into this summary:\n"
                f"{summary}\n\nContinue the task from here."
            ),
        ]

    # ------------------------------------------------------------------ #
    # The loop
    # ------------------------------------------------------------------ #
    async def _toolLoop(self) -> dict:
        result = self._emptyResult()
        result["tool_calls"] = []
        box = self._getToolBox()
        specs = box.specs()
        system = self._buildSystemPrompt(bool(specs))
        messages = [self._buildTaskMessage()]
        base_tokens = self._countTokens(system) + self._countTokens(messages[0].content)
        estimate = base_tokens
        calls_made = 0
        response: Optional[Response] = None
        notes: List[str] = []

        for iteration in range(1, self._maxIterations + 1):
            self._logger.info(f"Iteration {iteration}/{self._maxIterations}")
            self._emit({"type": "iteration", "iteration": iteration, "max": self._maxIterations})
            result["iterations"] = iteration

            # On the last turn, or once the tool budget is spent, the model is
            # told it may not call tools, so it has to conclude.
            exhausted = iteration == self._maxIterations or calls_made >= self._maxToolCalls
            request = Request(
                messages=messages,
                system=system,
                tools=specs,
                tool_choice="none" if (specs and exhausted) else "auto",
                reasoning=self._reasoning,
            )
            try:
                response = await self._router.chat(
                    request, inputToken=estimate, isComplex=self._taskIsComplex
                )
            except Exception as e:
                self._logger.error(f"Model call failed at iteration {iteration}: {e}", exc_info=True)
                result["status"] = "error"
                result["error"] = str(e)
                result["answer"] = result["answer"] or (notes[-1] if notes else "")
                await self._backupHistory()
                return result

            self._history.append(
                {
                    "iteration": iteration,
                    "model": response.model,
                    "response": response.text,
                    "tool_calls": [{"name": c.name, "input": c.input} for c in response.tool_calls],
                    "stop_reason": response.stop_reason,
                    "usage": response.usage.to_dict(),
                }
            )
            result["model"] = response.model
            messages.append(response.to_message())
            estimate = response.usage.input_tokens + response.usage.output_tokens or estimate
            if response.reasoning:
                result["reasoning"] = response.reasoning
            if response.text:
                notes.append(response.text)

            if response.stop_reason == STOP_FILTERED:
                result["status"] = "refused"
                result["answer"] = response.text
                result["error"] = "The model declined this request" + (
                    f": {response.stop_detail}" if response.stop_detail else "."
                )
                result["steps"].append({"iteration": iteration, "type": "refused"})
                await self._backupHistory()
                return result

            if response.tool_calls:
                if response.text:
                    self._emit(
                        {"type": "step", "reasoning": response.text, "answer": "", "next_action": ""}
                    )
                for call in response.tool_calls:
                    if exhausted or calls_made >= self._maxToolCalls:
                        # Every call must still be answered, or the next
                        # request is rejected by the provider.
                        tool_message = Message.tool(
                            call.id,
                            json.dumps({"error": "Tool budget exhausted. Give your final answer now."}),
                            call.name,
                            is_error=True,
                        )
                    else:
                        tool_message = await self._runToolCall(call, result, iteration)
                        calls_made += 1
                    messages.append(tool_message)
                    estimate += self._countTokens(tool_message.content)

                if estimate - base_tokens > self._contextWindowSize:
                    self._logger.info("Conversation exceeds context window size, compacting")
                    compacted = await self._compactMessages(messages)
                    if compacted:
                        messages = compacted
                        estimate = base_tokens + self._countTokens(compacted[1].content)
                continue

            result["answer"] = response.text
            if not result["reasoning"] and len(notes) > 1:
                result["reasoning"] = "\n".join(notes[:-1])
            if response.stop_reason == STOP_MAX_TOKENS:
                result["status"] = "incomplete"
                result["error"] = "The answer was cut off at the model's output limit."
                result["steps"].append({"iteration": iteration, "type": "incomplete"})
            else:
                self._logger.info("Task completed")
                result["status"] = "done"
                result["steps"].append({"iteration": iteration, "type": "done"})
            await self._backupHistory()
            return result

        self._logger.warning("Max iterations reached")
        result["status"] = "max_iterations"
        result["answer"] = (notes[-1] if notes else "") or "Max iterations reached."
        await self._backupHistory()
        return result
