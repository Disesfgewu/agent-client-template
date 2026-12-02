# agent-client-template

A skills-driven, multi-provider LLM agent client you can use as a template.

Give it a task (optionally with files), and it will:

1. **Retrieve relevant skills** via vector search and inject them into the prompt.
2. **Read attached files** (pdf / xlsx / docx / pptx / jpg / png / zip / tar / tar.gz, plus any plain-text or
   source file) into context.
3. **Route across LLM providers** (OpenAI / Anthropic / Google / Ollama) with
   difficulty-tiered, token-aware selection, retries with backoff, per-model
   rate limits and automatic failover.
4. **Run an iterative `done` / `continue` loop** until the task is complete,
   compressing context memory when it grows too large and splitting prompts that
   exceed the largest model window.
5. **Optionally execute Python it writes** (opt-in) to compute real results.
6. **Call your own tools** through the provider's native tool-calling channel,
   with an approval gate in front of anything irreversible.
7. **Take images as real input** (plus scanned PDFs, audio and video where the
   model supports them), not just as file metadata.
8. **Persist each session** to `history/` as JSON, and optionally write a
   tamper-evident, secret-redacted **audit log** of every model and tool call.

---

## Table of contents

- [Architecture](#architecture)
- [Project structure](#project-structure)
- [Installation](#installation)
- [Configuration](#configuration)
  - [1. Models & API endpoints](#1-models--api-endpoints)
  - [2. Embedding provider](#2-embedding-provider)
  - [3. Skills](#3-skills)
- [Research-grounded skill design](#research-grounded-skill-design)
- [Usage](#usage)
  - [Custom tools](#custom-tools-native-tool-calling)
  - [Multimodal input](#multimodal-input)
  - [MCP: use and publish tools](#mcp-use-and-publish-tools)
  - [Knowledge base (RAG, pgvector)](#knowledge-base-rag-pgvector)
  - [Graphs with LangGraph](#graphs-with-langgraph)
  - [Token usage and the audit log](#token-usage-and-the-audit-log)
- [How it works](#how-it-works)
- [Testing](#testing)
- [Changelog](#changelog)
- [Notes & limitations](#notes--limitations)
- [References](#references)

---

## Architecture

The modules, orchestrated by `AgentClient`:

| Module | Class | Responsibility |
| --- | --- | --- |
| `disesfgewuAgent/agent.py` | `AgentClient` | Orchestration: prompt building, token accounting, splitting, the iteration loop, context compression, history. |
| `disesfgewuAgent/llmRouter.py` | `llmRouter` | Multi-provider routing across the `openai` / `anthropic` / `google` / `ollama` protocols, with token-aware selection and failover. |
| `disesfgewuAgent/skillLoader.py` | `skillLoader` | Skill RAG: parse `skills/*.md`, embed descriptions, and run FAISS similarity search. |
| `disesfgewuAgent/inputFileManager.py` | `inputFileManager` | Extract text/metadata from txt / md / pdf / xlsx / docx / pptx / jpg / png / zip / tar / tar.gz, and prepare images / PDFs / audio / video as native model input. |
| `disesfgewuAgent/model.py` | `Request`, `Response`, `Message`, `Attachment`, errors | Provider-neutral request / response types and the error taxonomy. |
| `disesfgewuAgent/providers.py` | — | One adapter per protocol: request → HTTP payload, HTTP body → response. |
| `disesfgewuAgent/tools.py` | `tool`, `Tool`, `ToolBox` | Tool definition, strict input validation, contained execution, reversible / irreversible effects. |
| `disesfgewuAgent/toolLoop.py` | — | The native tool-calling loop (`toolProtocol="native"`). |
| `disesfgewuAgent/audit.py` | `AuditLog`, `verify` | Hash-chained, secret-redacted audit log. |

---

## Project structure

```
agent-client-template/
├── disesfgewuAgent/
│   ├── agent.py              # AgentClient orchestrator
│   ├── llmRouter.py          # multi-provider router
│   ├── model.py / providers.py  # provider-neutral requests + 4 protocol adapters
│   ├── tools.py / toolLoop.py   # @tool, approval, native tool-calling loop
│   ├── mcp.py                # MCP client (use servers) + MCPServer (publish tools)
│   ├── rag.py                # KnowledgeBase, local vector store, pgvector
│   ├── graph.py              # LangGraph nodes for agents and models
│   ├── audit.py              # hash-chained, redacted audit log
│   ├── skillLoader.py        # skill embedding + FAISS search
│   └── inputFileManager.py   # file -> text/image/metadata/archive extraction
├── config/
│   ├── api.example.json      # template: copy to api.local.json
│   ├── api.local.json        # YOUR models + keys (gitignored)
│   ├── skills.example.json   # template: copy to skills.json
│   └── skills.json           # skill index + cached embeddings (gitignored)
├── skills/
│   ├── code-review.md        # a skill = markdown + YAML frontmatter
│   ├── code-editing.md       # lets the agent modify files (with code exec)
│   ├── shell-commands.md     # search/navigate a codebase via grep/find/...
│   ├── debugging.md
│   └── testing.md
├── history/                  # per-session JSON logs (gitignored)
├── tests/                    # unit + live integration tests
├── example.py                # runnable end-to-end demo (scripted)
├── demo.py                   # interactive agent TUI (rich): shows each step
├── pyproject.toml            # packaging metadata (pip install .)
├── .env.example              # template: copy to .env
└── requirements.txt
```

---

## Installation

Straight from GitHub (no PyPI account needed — this is the recommended way to
install it as a dependency):

```bash
pip install git+https://github.com/Disesfgewu/agent-client-template.git
# a specific release:
pip install git+https://github.com/Disesfgewu/agent-client-template.git@v1.7.0
```

Or, from a local checkout (exposes the `disesfgewuAgent` import):

```bash
pip install .
# or, for development:
pip install -e .
```

Optional extras: `pip install ".[graph]"` (LangGraph, for
`disesfgewuAgent.graph`), `pip install ".[pgvector]"` (psycopg, for
`PgVectorStore`), `pip install ".[all]"` (both), `pip install ".[demo]"` (the `rich` CLI TUI) and
`pip install ".[web]"` (the `ddgs` search library used by the `web-research`
skill).

Or just install the runtime dependencies and run from a checkout:

```bash
pip install -r requirements.txt
```

Requires Python 3.11+. Configuration (models, keys, skills) is **never** bundled
into the package — you inject it at runtime (see below), so the same install
works from a checkout or from site-packages. The **default skills** *are* bundled
in the package under `disesfgewuAgent/default_skills/`. When you construct an
agent without skill paths, it uses that installed skills directory and creates only
a private local registry/cache at `./.agent/skills.json`.

---

## Configuration

There are three things to configure: **models**, an **embedding provider**, and
optionally your project-local **skills**. Bundled default skills are available without any project-local `skills/` directory. The `config/*.local`/`*.json`, `.agent/`, and `.env` files are gitignored,
so your keys never get committed.

```bash
cp config/api.example.json   config/api.local.json
cp config/skills.example.json config/skills.json
cp .env.example              .env
```

### 1. Models & API endpoints

`config/api.local.json` is a JSON **array** of model entries. Each entry:

| Field | Meaning |
| --- | --- |
| `provider` | Free-form label for your own reference. |
| `protocol` | One of `openai`, `anthropic`, `google`, `ollama`. Determines the request/response shape. Defaults to `openai`. |
| `endpointUrl` | Full chat/messages endpoint URL (see per-protocol notes below). |
| `modelName` | Model identifier sent to the provider; also the lookup key in this client. |
| `maxInputToken` | Input window. Used for token-aware routing — prompts larger than this skip the model. |
| `maxOutputToken` | Max output tokens (sent as `max_tokens` / `num_predict` / `maxOutputTokens`). |
| `tier` | Optional capability tier (integer, higher = more capable; default `2`). Drives difficulty-based routing — see below. |
| `apiKey` | Provider key. Leave `""` for local Ollama. `${VAR}` is expanded from the environment. |
| `apiKeyEnv` | **Preferred**: the name of an environment variable holding the key (e.g. `"ANTHROPIC_API_KEY"`), so the config file holds no secret. `.env` is loaded automatically. |
| `reasoning` | Optional thinking depth: `"low"` / `"medium"` / `"high"` / `"xhigh"` / `"max"`, `"adaptive"`, `"off"`, or (older models) an integer token budget. Omit to use the model's default. |
| `modalities` | Optional list of attachment kinds the model accepts: `"image"`, `"pdf"`, `"audio"`, `"video"`. Defaults by protocol (anthropic: image + pdf; google: all four; openai: image; ollama: none). |
| `rpm` | Optional requests-per-minute limit for this model. |
| `maxRetries` / `timeout` | Optional per-model overrides of the retry count (default 2) and the per-attempt timeout in seconds (default 180). |
| `promptCache` | Anthropic only. `true` (default) caches the stable prefix of multi-turn / tool conversations; `"always"` also caches one-shot requests; `false` disables. |
| `maxTokensField` | OpenAI protocol only. Set to `"max_completion_tokens"` for models that reject `max_tokens`. |

**Reliability.** Each model call retries transient failures (HTTP 408 / 409 /
429 / 5xx / 529, timeouts, dropped connections) with jittered exponential
backoff and honours `Retry-After`. Anything else — a bad key, a refused
connection, a refusal by the model — moves straight on to the next candidate
model. A model with no key (unset `apiKeyEnv`, or a key still set to the template
placeholder) is skipped without a request, and an endpoint that just failed for
a non-transient reason is tried last for the next 60 seconds. When every
candidate fails, `AllModelsFailedError` lists the reason for each. Redirects are
never followed and keys are scrubbed from error messages.

**Routing strategy.** `AgentClient`'s `routingStrategy` (default `"taskComplex"`)
decides the order in which models are tried; `connect()` then skips any whose
window can't hold the input and uses the first that succeeds:

- `"taskComplex"` (default) — **difficulty tiering**: easy tasks try the
  lowest-`tier` (cheapest) model first to save cost; hard tasks try the
  highest-`tier` (most capable) first. Difficulty is a free, composite
  heuristic scored over the *raw task* — its token length, **size of attached
  files** (reviewing/redesigning a big file or project escalates), number of
  attached files, matched skills, and reasoning keywords (EN/CN) — so injected
  skill text doesn't skew it. Ties broken by window size. No extra API call.

For the multi-step action loop, the router requests **JSON output mode** from
providers that support it (OpenAI `response_format`, Google `responseMimeType`,
Ollama `format`), so even smaller models return valid, properly-escaped JSON and
the agentic protocol doesn't break on quotes/newlines inside generated code.
- `"maxTokens"` — always prefer the largest context window.
- `""` — use config order as-is (the list is the priority).

So with `deepseek-v4-flash` at `tier 1` and `deepseek-v4-pro` at `tier 3`, a
quick question routes to Flash while a large/complex one routes to Pro.

Per-protocol `endpointUrl` conventions:

- **openai** — `.../v1/chat/completions`
- **anthropic** — `.../v1/messages`
- **google** — base URL only (e.g. `https://generativelanguage.googleapis.com`);
  the client appends `/v1beta/models/<modelName>:generateContent`.
- **ollama** — `http://localhost:11434/api/chat`

Add as many models as you like. The router tries them in order and fails over to
the next when one errors or cannot fit the input. See
[`config/api.example.json`](config/api.example.json) for a full four-protocol example.

### 2. Embedding provider

Skill search needs an embedding model, configured in `.env`. It uses an
OpenAI-compatible embeddings API (the default points at NVIDIA NIM):

```ini
EMBEDDING_URL=https://integrate.api.nvidia.com/v1
EMBEDDING_API=your-embedding-key
EMBEDDING_MODEL=nvidia/nemotron-3.5-embed-1b
```

> NVIDIA retired `nvidia/nv-embed-v1` on 2026-08-25; requests for it now return
> HTTP 410. Cached skill vectors record the model that produced them and are
> re-embedded automatically when `EMBEDDING_MODEL` changes.

Any OpenAI-compatible embeddings endpoint works — just point `EMBEDDING_URL`,
`EMBEDDING_API`, and `EMBEDDING_MODEL` at it.

> **Embedding is only needed when the agent has skills.** An agent configured
> with an empty registry (no skills) never embeds anything: `load()` and
> `search()` short-circuit to "no matches", so `EMBEDDING_API` can be left
> unset. Skill search is best-effort throughout — if the embedding endpoint is
> unreachable, oversized, or errors out, the agent degrades to running on the
> base prompt instead of crashing (see the [Changelog](#changelog)).

### 3. Skills

A **skill** is a Markdown file in `skills/` with YAML frontmatter. Its
`description` is what gets embedded and matched against incoming tasks; its body
is injected into the prompt when selected.

```markdown
---
name: code-review
description: Reviews code for bugs, security issues, and style violations. Use when reviewing pull requests or auditing code.
version: 1.0.0
tags: [development, review]
---

# Code Review Best Practices
...body that will be injected into the prompt when this skill matches...
```

To **add a new skill**:

1. Create `skills/my-skill.md` with frontmatter (include a good `description`).
2. Register it in `config/skills.json`:
   ```json
   {
     "my-skill": { "relativePath": "my-skill.md" }
   }
   ```
3. On the next run, its embedding is computed once and cached back into `config/skills.json`.

#### Syncing Skills from GitHub (`Disesfgewu/skill-library`)

`disesfgewuAgent` supports synchronizing skills directly from a remote GitHub repository such as [`Disesfgewu/skill-library`](https://github.com/Disesfgewu/skill-library).

**Option A: Pass `skillSource` during initialization**

```python
from disesfgewuAgent import AgentClient

client = AgentClient(
    apiConfig=api_config,
    skillSource="Disesfgewu/skill-library",  # Syncs skills from remote GitHub repo
)
```

**Option B: Explicitly trigger `syncDefaultSkills()` or `sync_skills()`**

```python
from disesfgewuAgent import AgentClient, sync_skills

# Standalone sync helper
config_path, skill_folder = sync_skills(source="Disesfgewu/skill-library")

# Or via AgentClient instance method
client.syncDefaultSkills(source="Disesfgewu/skill-library")
```

> **Offline Fallback Guarantee**: If the network is unavailable, GitHub rates limits, or you are running offline, skill synchronization gracefully falls back to local bundled default skills (`bootstrap_default_skills()`) without interrupting agent initialization.
   `config/skills.json` (so subsequent runs are fast).

The `skills.json` index is the source of truth for which skills exist; the
`embedding` field is filled in automatically.

**Bundled default skills.** The package includes `disesfgewuAgent/default_skills/*.md`. If `AgentClient` is created without `skillConfigPath` and `skillFolderPath`, it calls `bootstrap_default_skills()`, keeps the bundled skill Markdown files in the installed package location, and creates a private local registry at `./.agent/skills.json`. That registry is where embeddings are cached, so runtime config does not need to be committed or exposed. `config/skills.example.json` remains a shareable template; `config/skills.json` and `.agent/` are local-only. To use your own project skills, pass both `skillConfigPath` and `skillFolderPath`.

```python
agent = AgentClient(apiConfig=models)  # uses package default skills; creates ./.agent/skills.json
```

**Code-editing skill.** The bundled `code-editing` skill turns the agent into a
Codex-style code editor: when a task asks to modify a file (and
`enableCodeExecution=True`), it reads the file, applies a minimal targeted patch,
writes it back to disk, and verifies — all via `execute` steps. Attached files
now carry their path in the `[FILES]` section so the agent knows where to write.

### Research-grounded skill design

The bundled skill set follows a lightweight `Metadata + Instructions + Resources` model. In this repository, the metadata that matters most for retrieval is the YAML `description`, because `skillLoader` embeds that field and uses FAISS similarity search before the Markdown body is injected.

The practical design target is **CP-grounding**: maximize useful task coverage and grounded answers per injected token. A good skill should be easy to retrieve, specific enough to avoid overlap, short enough to fit prompt budgets, explicit about evidence, and conservative about state-changing tools.

| Design concern | Local rule |
| --- | --- |
| Demand fit | Prioritize high-demand workflows such as web research, code generation/review, data analysis, document/file work, and debugging. |
| Retrieval fit | Put realistic trigger terms in `description`; body-only trigger wording is too late for selection. |
| Grounding fit | Require evidence collection, citations, local file inspection, calculation checks, or validation steps where the task depends on facts. |
| Token cost | Keep operational instructions concise; move long references, schemas, templates, or scripts into resources when needed. |
| Redundancy cost | Split skills only when they serve distinct intents; merge near-duplicates that compete for the same query. |
| Risk cost | Classify operations as L0-L3 and require approval/dry-run for writes, execution, external export, deployment, database mutation, or financial actions. |

The `skill-creator` skill is the default entry point for creating or revising skills in this repo: it defines frontmatter, body structure, resource boundaries, registry updates, and validation steps. The `skills-optimize` skill then encodes the CP-grounding audit model and exposes an API-shaped operation contract for future tooling: `audit`, `register`, `lint`, `retrieve_test`, `suggest_rewrite`, `apply_rewrite`, and `score_cp_grounding`.

Two security skills add a stricter control layer: `agent-skill-security-audit` classifies skills into the 6-category / 20-subcategory taxonomy and assigns L0-L3 risk under worst-case interpretation; `agent-action-safety-control` gates runtime actions with an action manifest, deny-by-default L3 rules, scoped confirmation, dry-run preference, rollback planning, and audit logging. This design is intentionally stricter than per-layer or lexical allowlists because OpenClaw security studies show cross-layer composition, malicious skill distribution, prompt injection, and command identity ambiguity can bypass local-only checks.

---

## Usage

For an interactive agent TUI (a `rich`-rendered terminal UI that shows the agent
reasoning, running code, and observing output step by step — not just a chat
bot), run:

```bash
python demo.py
```

It streams each step of the agent loop, executes Python the agent writes, keeps
conversation memory, and supports `/file <path>` (inline too), `/reset`, and
`/exit`. See [`example.py`](example.py) for a scripted end-to-end example. The
programmatic essentials:

```python
import asyncio
from disesfgewuAgent import AgentClient

async def main():
    # All config is injected explicitly — nothing is read from the install dir.
    async with AgentClient(
        "config/skills.json",       # skill index (omit to auto-bootstrap bundled default skills)
        "skills",                   # skills directory
        "config/api.local.json",    # model config: a path OR a list of dicts
        contextWindowSize=32000,
        historyDir="history",       # optional; omit to disable session logging
    ) as agent:
        # Simple task
        print(await agent.ask("What is 2 + 2? Reply with just the number."))

        # Reusable: per-conversation state resets on every ask()
        print(await agent.ask("List three code-review best practices."))

        # Task over local files
        print(await agent.ask(
            "Summarize this document.",
            inputFiles=["report.pdf"],
        ))

asyncio.run(main())
```

`AgentClient(skillConfigPath, skillFolderPath, apiConfig, contextWindowSize=32000, historyDir=None, routingStrategy="taskComplex", complexityScoreThreshold=3, maxTurnsInContext=6, enableCodeExecution=False, codeExecutionTimeout=30)`

- `skillConfigPath` — path to `config/skills.json`.
- `skillFolderPath` — path to the `skills/` directory.
- `apiConfig` — your model config: a path to a JSON file **or** an in-memory
  `list` of model dicts (same shape as `config/api.example.json`).
- `contextWindowSize` — soft token threshold at which context memory is compressed.
- `historyDir` — directory for per-session JSON logs; `None` (default) disables
  disk writes, which is usually what you want when used as a library.
- `routingStrategy` — model-selection strategy: `"taskComplex"` (default,
  difficulty tiering), `"maxTokens"`, or `""` (config order). See
  [Configuration](#1-models--api-endpoints).
- `complexityScoreThreshold` — score at/above which a task is treated as
  complex (default `3`). Raise it to keep more tasks on the cheaper models.
- `maxTurnsInContext` — how many past turns `chat()` feeds back as context.
- `mode` — role/profile label (default `"general"`); tags the result and frames
  the prompt. Useful as an agent's role in a crew.
- `enableCodeExecution` — allow the agent to run Python it writes (see below).
  **Off by default.**
- `enableShell` — allow the agent to run shell commands (grep/find/...). **Off by default.**
- `enableFileEdit` — allow the agent to apply `edit_file` patches (returns a
  diff in the result). **Off by default.**
- `codeExecutionTimeout` — per-run timeout (seconds) for executed code/commands.
- `onEvent(event)` — observe each step of the loop (planning / reasoning / execute
  / output) for a live UI.
- `onApprove(action) -> bool` — safety gate called before any execution; return
  falsy to block it.

Whatever the order, the router always **skips models whose context window is
too small for the input** and uses the first one that both ranks well and
fits — so a long task never gets sent to a model that can't hold it.

Passing config in-memory (no files needed):

```python
models = [{
    "provider": "openai", "protocol": "openai",
    "endpointUrl": "https://api.openai.com/v1/chat/completions",
    "modelName": "gpt-4o-mini", "maxInputToken": 128000,
    "maxOutputToken": 16384, "apiKey": "sk-...",
}]
agent = AgentClient("config/skills.json", "skills", models)
```

Key methods:

- `await agent.ask(inputStr=None, inputFiles=None, systemPrompt="", userPrompt=None) -> dict` — run one independent task. `ask("task")` remains supported; API integrations should prefer explicit `systemPrompt` and `userPrompt`.
- `await agent.chat(message=None, inputFiles=None, systemPrompt="", userPrompt=None) -> dict` — like `ask()` but remembers prior turns; `agent.resetConversation()` clears it.
- `await agent.aclose()` — close the underlying HTTP client (or use `async with`).

`systemPrompt` is trusted caller policy for the current run. `userPrompt` is untrusted user content and is scanned before prompt construction for prompt-injection indicators such as instruction override, system prompt extraction, secret exfiltration, unsafe execution, destructive actions, and data/instruction boundary confusion. If flagged, the prompt includes a `[USER PROMPT SECURITY CHECK]` section based on the `prompt-injection-guard` safety skill and instructs the model to treat conflicting content as data.

Both return a **fixed-schema result dict** (JSON-serialisable). A stable core is
always present; capability-specific fields appear only when that capability is
enabled, so a *generic* agent never carries coding fields:

```python
{
  "mode": "general",   # the agent's role/profile label (see `mode` arg)
  "status": "done",    # "done" | "max_iterations"
  "answer": "...",      # the final text
  "reasoning": "...",
  "steps": [ ... ],     # every step the agent took (reasoning / execute / edit / ...)
  "error": "",
  "iterations": 2,
  # only when enableCodeExecution/enableShell:
  "commands": [ {"language","code","stdout","stderr","exit_code"} ],
  # only when enableFileEdit:
  "files_changed": ["path"],
  "diffs": [ {"path", "diff"} ],   # unified diff of each edit
}
```

Use `mode` (default `"general"`; e.g. `"coding"`, `"sql"`, `"research"`) to label
the agent's role — handy when composing several agents into a crew. It frames the
result and prompt; the coding fields above are gated by *capabilities*, not by mode.

> **Lifecycle:** `ask()` does **not** close the router, so the same client can be
> reused across independent tasks. Manage the connection with `async with` or by
> calling `aclose()` when done.

### Custom tools (native tool calling)

Give the agent functions it may call. The schema comes from the type hints, the
description from the docstring:

```python
from disesfgewuAgent import AgentClient, tool

@tool(effect="reversible")              # read-only: no approval, may be retried
def check_stock(item: str) -> dict:
    "Look up how many units of an item are in stock."
    return {"item": item, "units": inventory.get(item, 0)}

@tool                                   # default: irreversible
def place_order(item: str, quantity: int) -> dict:
    "Place a purchase order for an item. This spends money."
    return erp.order(item, quantity)

def approve(action: dict) -> bool:      # called before every irreversible call
    return action["type"] != "tool" or action["input"]["quantity"] <= 100

async with AgentClient(apiConfig="config/api.local.json",
                       tools=[check_stock, place_order],
                       onApprove=approve) as agent:
    result = await agent.ask("Reorder 20 units of anything that is out of stock.")
    print(result["answer"])
    print(result["tool_calls"])   # [{name, input, ok, output, duration_ms}]
```

- **Effects.** A tool is `irreversible` unless you say otherwise. Irreversible
  calls go through `onApprove` (a denied call is reported back to the model, not
  run) and are never retried. `reversible` tools skip the gate, and are retried
  when they raise `RetryableToolError`.
- **Inputs are checked** against the schema before your function runs; unknown
  fields, missing fields and wrong types are returned to the model as an error.
- **Failures are contained.** An exception, a timeout or an unknown tool name
  becomes an error result the model can react to; raise `ToolError("...")` for a
  message written for the model.
- **Budgets.** `maxIterations` caps model turns and `maxToolCalls` (default 50)
  caps tool calls; when either runs out the model is told to conclude.
- `toolProtocol` selects the loop: `"native"` uses the provider's tool-calling
  channel, `"json"` is the original JSON-envelope protocol, and `"auto"` (default)
  picks native when `tools` are given. With `toolProtocol="native"` the built-in
  capabilities (`enableCodeExecution`, `enableShell`, `enableFileEdit`,
  `enableBrowser`) are exposed as the tools `run_python`, `run_shell`,
  `edit_file` and `browser`.

`ToolBox` can also be used on its own (`await ToolBox([f]).call("f", {...})`).

### Multimodal input

Images in `inputFiles` are sent to the model as real images:

```python
result = await agent.ask("What does this chart show?", ["chart.png", "photo.jpg"])
```

- `jpg` / `png` / `gif` / `webp` go through as-is. Anything over ~3.5 MB or
  2000 px on its long edge is downscaled first, and `bmp` / `tiff` are converted,
  so large phone photos and screenshots just work.
- A PDF with no extractable text (a scan) is attached as a document; PDFs with a
  text layer keep using the cheaper text route. Force either with
  `nativePdf="always"` / `"never"`.
- Audio and video are attached for models that declare those `modalities`
  (Gemini by default).
- The router only considers models that accept every attachment in the request.
  If none does, the file falls back to its metadata summary and the `[FILES]`
  section says so.
- Pass `multimodal=False` to keep the text-only behaviour.

At the router level, attach media to a message directly:

```python
from disesfgewuAgent import llmRouter, Request, Message, Attachment

router = llmRouter("config/api.local.json")
response = await router.chat(Request([
    Message.user("Describe this.", [Attachment.from_path("photo.jpg")]),
]))
print(response.text, response.usage.to_dict())
```

### MCP: use and publish tools

**Use a server.** Name the servers and the agent gets their tools. A server is
either a local command (stdio) or a URL (Streamable HTTP):

```python
agent = AgentClient(
    apiConfig="config/api.local.json",
    mcpServers={
        "files": {"command": ["npx", "-y", "@modelcontextprotocol/server-filesystem", "."],
                  "reversible": ["read_file", "list_directory"]},
        "crm":   {"url": "https://mcp.example.com/mcp",
                  "headers": {"Authorization": "Bearer ..."}},
    },
    onApprove=lambda action: input(f"run {action}? [y/N] ") == "y",
)
result = await agent.ask("Summarise notes.md")
await agent.aclose()          # stops the server processes
```

Servers are started on the first `ask()`. Their tools are named
`<server>_<tool>`. A server's tools go through `onApprove` and are never
retried unless you list them in `reversible` — a server saying its own tool is
read-only is not treated as proof. A server that cannot be reached is skipped
(an `mcp_error` event is emitted) and the task continues without it. A local
server gets a minimal environment, not your shell's: pass what it needs in
`env={...}`.

Without an agent: `async with MCPClient("files", command=[...]) as mcp:` then
`await mcp.tools()` / `await mcp.callTool(name, {...})`.

**Publish a server.** Any function becomes an MCP tool:

```python
from disesfgewuAgent import MCPServer

server = MCPServer("inventory")

@server.tool
def check_stock(item: str) -> int:
    "Units of an item in stock."
    return 12

server.add(agent, name="ask_expert", description="Ask the support agent.")  # a whole agent as one tool

server.run()                                   # stdio (Claude Desktop, IDEs, MCPClient)
# server.run(transport="http", port=8765, token="...")   # http://127.0.0.1:8765/mcp
```

The HTTP transport binds to localhost, refuses requests from other web origins,
and checks `Authorization: Bearer <token>` when a token is set. Set one before
binding to any other address. It answers each request directly (no server-sent
stream, no sessions), which is all tool calls need.

Both directions were checked against the official MCP Python SDK (1.x and
2.x), over stdio and HTTP.

### Knowledge base (RAG, pgvector)

```python
from disesfgewuAgent import AgentClient, KnowledgeBase, LocalVectorStore, PgVectorStore

kb = KnowledgeBase()                                       # in memory
kb = KnowledgeBase(LocalVectorStore("kb"))                 # saved to ./kb
kb = KnowledgeBase(PgVectorStore("postgresql://user:pw@host/db"))   # pgvector

await kb.addFiles(["handbook.pdf", "faq.md", "wiki.html"])  # anything the agent can read
await kb.addText("Refunds take 30 days.", source="policy")
hits = await kb.search("refund policy", k=5)                # Hit(text, score, source, metadata)

agent = AgentClient(apiConfig="config/api.local.json", knowledge=kb)
result = await agent.ask("What is our refund window? Cite the source.")
```

`knowledge=` gives the model a read-only `search_knowledge` tool; it decides
when to search and cites passages as `[n]`. Embeddings use the same
`EMBEDDING_URL` / `EMBEDDING_API` / `EMBEDDING_MODEL` settings as skill search
(or pass `Embedder(...)`, or any `embed(texts, kind)` function). Adding a
document again under the same `source` replaces it.

`PgVectorStore` creates its table (and the `vector` extension and an HNSW
index) on first use. To **read a table you already have**, name its columns;
nothing is created or altered:

```python
store = PgVectorStore(dsn, table="articles", create=False,
                      idColumn="id", textColumn="body", vectorColumn="embedding",
                      sourceColumn="url", metadataColumn=None, distance="cosine")
```

The query must be embedded with the same model that built the table. Search is
by vector similarity only (no keyword/BM25 blend). pgvector's HNSW index holds
at most 2000 dimensions, so the default 2048-dimension model is searched
exactly (correct, slower on very large tables).

### Graphs with LangGraph

LangGraph is the graph engine — state, branches, loops, checkpoints,
human-in-the-loop interrupts. This package only supplies the nodes:

```python
from typing import TypedDict
from disesfgewuAgent.graph import agentNode, llmNode, pipeline

class State(TypedDict, total=False):
    input: str
    draft: str
    output: str

app = pipeline(
    State,
    ("research", agentNode(agent, "Answer using the tools: {input}", output="draft")),
    ("polish",   llmNode(router, "Rewrite in one sentence:\n{draft}", output="output")),
)
result = await app.ainvoke({"input": "What do 3 widgets cost?"})
```

`agentNode` runs a full `agent.ask` (tools, files via `files="key"`);
`llmNode` makes one model call. Both are plain async functions, so for
anything that is not a straight line, build the `StateGraph` yourself and use
them with `add_node`, conditional edges, a checkpointer and `interrupt()` as
usual. An agent that does not finish raises, so the graph stops rather than
passing an empty answer on.

### Token usage and the audit log

Every result carries the tokens that task spent, and the client keeps running
totals per model:

```python
result["usage"]   # {input_tokens, output_tokens, cache_read_tokens, cache_write_tokens, ...}
agent.usage       # {"total": {...}, "by_model": {"claude-sonnet-5-5": {...}}}
```

Pass `auditLog="logs/audit.jsonl"` to record every model call and tool call:

```python
from disesfgewuAgent import AgentClient, verify_audit

async with AgentClient(apiConfig=models, auditLog="logs/audit.jsonl") as agent:
    await agent.ask("...")

print(verify_audit("logs/audit.jsonl"))   # AuditReport(ok, records=..., problems=[])
```

Each line holds the hash of the previous one, so an edited, removed or reordered
record is reported by `verify_audit`. Before anything is written, values under
credential-like keys, well-known key formats and secrets inside URLs are
replaced by `[REDACTED]`, inline media is replaced by its size and hash, and long
strings are cut to an excerpt. (Removing records from the *end* of the file is
not detectable from the file alone; ship the log elsewhere if you need that.)

### Execution & tools (opt-in)

The **package provides the environment**; **skills teach which commands to use**.
The response protocol gains an `execute` action —
`{"status": "execute", "language": "python|shell", "code": "..."}` — and the agent
runs it, feeds stdout/stderr back, then returns a `done` answer with the output
and an explanation. This is how the agent *actually computes / searches / edits*
instead of guessing.

- `enableCodeExecution=True` — run **Python** the agent writes (subprocess + `codeExecutionTimeout`).
- `enableShell=True` — run **shell commands** (`grep`, `find`, `ls`, `cat`, `sed`, ...),
  via `bash` when available so POSIX syntax works cross-platform (Git Bash on Windows).
- Bundled skills drive these: `shell-commands` (search/navigate a codebase) and
  `code-editing` (Codex-style read → patch → write → verify).

**Safety gate.** Pass `onApprove(action) -> bool`; the agent calls it *before*
running anything and skips the action if it returns falsy. The embedding app owns
the policy — an interactive prompt (see [`demo.py`](demo.py): `y / N / always`), an
allow-list, or auto-approve. `onEvent(event)` streams each step (planning,
reasoning, execute, output) so a UI can render the loop live.

> ⚠️ **Security:** execution runs LLM-generated code/commands on your machine.
> Both flags are **off by default**; there is no sandbox beyond subprocess +
> timeout, so combine them with `onApprove` (or an allow-list) for untrusted use.
> As an embeddable **package** (not a standalone product), the host application
> decides what is permitted.

---

## How it works

A single `ask()` runs this pipeline:

1. **Reset state** — clears per-conversation memory/history so the client is reusable.
2. **Separate prompt channels** — keep trusted `systemPrompt` separate from untrusted `userPrompt`; scan `userPrompt` for prompt-injection and unsafe-action indicators before building the final prompt.
3. **Gather inputs** — load the skill index, extract any attached files, and run
   vector search to pick the top matching skills (cosine similarity, default
   `min_score=0.3`, `top_k=3`).
4. **Iteration loop** (up to 2000 by default, configurable with `maxIterations`):
   - Build the prompt from `[SKILLS] / [CONTEXT MEMORY] / [INFORMATIONS FROM LAST] /
     [FILES] / [TASK]`.
   - If context memory exceeds `contextWindowSize`, **compress** it (summarize,
     chunking the summary itself if needed; keep the original if it didn't shrink).
   - If the prompt exceeds the largest model window, **split** the task into
     overlapping chunks, process them in parallel, and merge.
   - Route to a model via `llmRouter.connect()` (token-aware, with failover).
   - Parse the response as JSON (tolerant of ```` ```json ```` fences and prose).
     `status: "done"` returns the answer; `status: "continue"` feeds progress
     into the next iteration.
4. **Persist** the session to `history/session_<timestamp>.json`.

The agent expects models to answer in this JSON envelope:

```json
{"status": "done", "answer": "final answer", "reasoning": "..."}
{"status": "continue", "answer": "current progress", "reasoning": "...", "next_action": "..."}
```

---

## Testing

Tests are split into **offline unit tests** (no network, always run) and **live
integration tests** (real API calls, skipped unless configured).

```bash
# Everything (live tests auto-skip if config/api.local.json or EMBEDDING_API is missing)
python -m unittest discover -s tests -v

# Offline unit tests only — fast, deterministic, no keys needed
python -m unittest \
  tests.test_agent.TestAgentLogic \
  tests.test_llmRouter.TestLLMRouterLogic \
  tests.test_llmRouter.TestLLMRouterTokenGuard \
  tests.test_skillLoader.TestSkillLoaderLogic \
  tests.test_modelLayer \
  tests.test_toolsAudit \
  tests.test_extensions \
  tests.test_inputFileManager -v

# Live end-to-end integration tests (needs a working api.local.json + EMBEDDING_API)
python -m unittest tests.test_integration -v
```

The live suites (`tests.test_integration`, and the `*Real` / `*AsyncAPI` classes)
are guarded by `@unittest.skipUnless(live_api_available(), ...)`, so a fresh
clone without configuration still gets a green run. They are **not mocked** — they
exercise the full pipeline against your configured endpoints and consume real API
quota, so they require the endpoints to be reachable and within rate limits.

---

## Changelog

Versioning follows [SemVer](https://semver.org/). Install a specific release with
`pip install git+https://github.com/Disesfgewu/agent-client-template.git@vX.Y.Z`.

### v1.7.0

MCP, retrieval, LangGraph nodes, HTML reading. **Requires Python 3.11+** (was 3.9).

- **MCP client** (`mcpServers=` on the agent, or `MCPClient`): stdio and
  Streamable HTTP. Server tools need approval unless listed as `reversible`.
- **MCP server** (`MCPServer`): `@server.tool` on any function, or
  `server.add(agent)`; `run()` over stdio or HTTP.
- **Knowledge base** (`KnowledgeBase`, `knowledge=` on the agent):
  `LocalVectorStore` and `PgVectorStore` (creates a table or reads an existing
  one).
- **LangGraph nodes** (`disesfgewuAgent.graph`): `agentNode`, `llmNode`,
  `pipeline`.
- **HTML files** are read as text (scripts and styles dropped, headings, lists,
  tables and link targets kept) instead of raw markup.
- **Fix:** one router or agent can now be used across several `asyncio.run()`
  calls (previously the second call could fail with "Event loop is closed").

### v1.6.0

Model layer, tools, multimodal input and audit — ported from the Go `agenttools`
/ `agentkit` work and adapted to this package.

- **Structured model API.** `llmRouter.chat(Request)` takes a system prompt,
  multi-turn messages, tools, attachments and a JSON schema, and returns a
  `Response` with text, tool calls, stop reason and token usage. `connect()`
  keeps working and is built on it.
- **Retries, rate limits, smarter failover.** Transient errors are retried with
  jittered backoff and `Retry-After`; per-model `rpm` limits; dead endpoints are
  tried last for a minute; models without a key are skipped. Typed errors
  (`ProviderError`, `AllModelsFailedError`, `InvalidRequestError`).
- **Keys from the environment** (`apiKeyEnv` or `${VAR}`), so the model config
  no longer needs to contain a secret.
- **Native tool calling** with `@tool`, `ToolBox`, reversible / irreversible
  effects, approval before irreversible calls, input validation and budgets.
- **Multimodal input.** Images are sent as images (auto-downscaled / converted),
  scanned PDFs as documents, audio / video where supported; routing respects
  each model's `modalities`.
- **Token accounting** per task and per model, including prompt-cache reads and
  writes. Anthropic prompt caching is on for multi-turn and tool conversations.
- **Reasoning control** per model entry or per client (`reasoning=`).
- **Audit log**: hash-chained JSON lines with secret redaction and `verify`.
- **Fixed: Claude refused every JSON-protocol request.** The built-in prompt
  asked for "step-by-step thinking" in the `reasoning` field, which current
  Claude models decline (`stop_reason: "refusal"`, category
  `reasoning_extraction`). The field is now a brief justification. A refusal is
  also no longer reported as a generic failure: the router tries the next model
  and the result carries the refusal reason.
- **Fixed: default embedding model was retired.** `nvidia/nv-embed-v1` returns
  HTTP 410; the default is now `nvidia/nemotron-3.5-embed-1b`. Cached skill
  vectors are tagged with their model and re-embedded when it changes, and
  skills without a description no longer break the index with a hardcoded
  1024-wide zero vector.
- **Changed: constructing an agent no longer touches the network.** Without
  skill paths it uses the bundled skills; pass `skillSource=` or call
  `syncDefaultSkills()` to pull a remote library.
- Live tests are driven by whatever models `config/api.local.json` provides
  instead of hardcoded model names.

### v1.5.0

- **Multi-Domain Knowledge Skills System**: Full support for a 3-tier Knowledge Skill Architecture (`Global Router`, `Domain Router`, `Topic Skills`, `Shared Guidelines`).
- **DAG Dependency Resolution (`requires`)**: Topic skills (e.g. `forwarding`) automatically resolve required prerequisite skills (e.g. `datapath`, `pipeline_hazard`) in topological order with circular dependency protection.
- **Shared System Guidelines Auto-Injection**: System-level guidelines with `global: true` or located in `shared/` (teaching methodology, step-by-step reasoning rules, ASCII diagram formatting, citation rules) are automatically prepended to prompts.
- **Recursive Skill Discovery (`discover_skills_in_dir`)**: Recursively discovers nested Markdown skills across multi-level domain directories (`knowledge/shared/`, `knowledge/domains/...`).
- **GitHub Remote Skill Library Sync (`Disesfgewu/skill-library`)**: Integrated `skillSync` module. `AgentClient` defaults to syncing skills from [`Disesfgewu/skill-library`](https://github.com/Disesfgewu/skill-library) with seamless offline fallback (`bootstrap_default_skills()`).

### v1.4.1

- **Skill search is now fully optional.** An agent with no skills (an empty
  `skills.json`) no longer crashes and no longer requires `EMBEDDING_API` to be
  set. Previously `search()` raised `ValueError("Skills not loaded")` for a
  loaded-but-empty registry, which took down the whole `ask()` call. It now
  distinguishes "never loaded" (still a programming error → raises) from
  "loaded, but no skills to search" (returns no matches). No embedding call is
  made when there is nothing to embed.
- Added offline regression tests for the no-skills and embedding-failure paths.

### v1.4.0

- **Fixed skill search crashing the whole agent request on long queries.**
  Skill search embeds the full query via the embedding endpoint; two problems
  made it crash entire `ask()` calls:
  - `_embed()` sent `truncate: "NONE"`, so any query longer than the embedding
    model's input limit (nv-embed caps at a few hundred tokens) was rejected
    with HTTP 500. A long prompt — e.g. one carrying thousands of characters of
    source/paper text — took down the whole request. Now lets the server
    truncate instead (`truncate: "END"`).
  - `search()` called `_embed()` unguarded, so any embedding failure (size, 5xx,
    network) propagated out and crashed the caller. Skill search is best-effort,
    so it now degrades to "no skills" on any embedding error.
  - Short queries were unaffected, which is why this only showed up on large
    inputs.

---

## References

These papers inform the default skill design, retrieval metadata, CP-grounding objective, and safety gates:

1. George Ling, Shanshan Zhong, and Richard Huang. 2026. *Agent Skills: A Data-Driven Analysis of Claude Skills for Extending Large Language Model Functionality*. arXiv:2602.08004. DOI: https://doi.org/10.48550/arXiv.2602.08004
2. Zhiyuan Li, Jingzheng Wu, Xiang Ling, Xing Cui, and Tianyue Luo. 2026. *Towards Secure Agent Skills: Architecture, Threat Taxonomy, and Security Analysis*. arXiv:2604.02837. DOI: https://doi.org/10.48550/arXiv.2604.02837
3. Yi Liu, Weizhe Wang, Ruitao Feng, Yao Zhang, Guangquan Xu, Gelei Deng, Yuekang Li, and Leo Zhang. 2026. *Agent Skills in the Wild: An Empirical Study of Security Vulnerabilities at Scale*. arXiv:2601.10338. DOI: https://doi.org/10.48550/arXiv.2601.10338
4. Haoyu Gao, Jai Lal Lulla, Hong Yi Lin, Sebastian Baltes, Christoph Treude, and Mansooreh Zahedi. 2026. *From Registry to Repository: How AI Agent Skills Are Written, Adapted, and Maintained*. arXiv:2607.00911. DOI: https://doi.org/10.48550/arXiv.2607.00911
5. Yuntao Wang, Jianle Ba, Han Liu, Yanghe Pan, Jintao Wei, Zhou Su, Tom H. Luan, and Linkang Du. 2026. *Security of OpenClaw Agents: Fundamentals, Attacks, and Countermeasures*. arXiv:2605.25435. DOI: https://doi.org/10.48550/arXiv.2605.25435
6. Surada Suwansathit, Yuxuan Zhang, and Guofei Gu. 2026. *A Security Analysis of the OpenClaw AI Agent Framework*. arXiv:2603.27517. DOI: https://doi.org/10.48550/arXiv.2603.27517
7. Bowen Wei, Yunbei Zhang, Jinhao Pan, Kai Mei, Xiao Wang, Jihun Hamm, Ziwei Zhu, and Yingqiang Ge. 2026. *ClawSafety: "Safe" LLMs, Unsafe Agents*. arXiv:2604.01438. DOI: https://doi.org/10.48550/arXiv.2604.01438

---

## Notes & limitations

- **Provider compatibility:** `max_tokens` is sent on the OpenAI protocol; some
  gateways expect `max_completion_tokens` instead. Verify against your endpoint.
- **Text encoding:** non-UTF-8 `.txt` files fall back to latin-1 (never crashes,
  but CJK encodings such as Big5/GBK may render as mojibake). Use a charset
  detector if you expect those.
- **Token estimates:** prompt sizes are estimated with `tiktoken`. Claude can
  count the same text as considerably more tokens, so leave headroom below a
  model's `maxInputToken` for very large files.
- **Secrets:** `config/api.local.json`, `config/skills.json`, `.env`, and
  `history/` are gitignored. Never commit real keys.
- **JSON contract:** models that don't return the `status`/`answer` envelope are
  treated as a completed answer (best-effort fallback).
