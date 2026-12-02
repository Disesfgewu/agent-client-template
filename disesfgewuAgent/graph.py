"""LangGraph glue: use agents and models as graph nodes.

LangGraph already is the graph engine (state, branching, loops, checkpoints,
human-in-the-loop interrupts), so this module only adapts this package to it.
Needs ``pip install langgraph``.

    from typing import TypedDict
    from disesfgewuAgent.graph import agentNode, llmNode, pipeline

    class State(TypedDict, total=False):
        input: str
        draft: str
        output: str

    app = pipeline(
        State,
        ("write", agentNode(writer, "Write a short answer to: {input}", output="draft")),
        ("review", llmNode(router, "Tighten this text:\n{draft}", output="output")),
    )
    result = await app.ainvoke({"input": "Why is the sky blue?"})

For anything that is not a straight line, build the ``StateGraph`` yourself
and pass these nodes to ``add_node`` - they are ordinary async functions.
"""

import re
from typing import Any, Callable, Optional, Union

from disesfgewuAgent.model import Message, Request

Template = Union[str, Callable[[dict], str]]


_FIELD = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _render(template: Template, state: dict) -> str:
    if callable(template):
        return str(template(state))
    # Only plain "{key}" is replaced (missing keys become ""). Other braces -
    # JSON in a prompt, "{x.attr}" - are left exactly as written.
    return _FIELD.sub(lambda m: str(dict(state).get(m.group(1), "")), template)


def agentNode(
    agent,
    task: Template = "{input}",
    output: str = "output",
    files: Optional[str] = None,
    details: Optional[str] = None,
) -> Callable:
    """A node that runs ``agent.ask`` and writes the answer to ``state[output]``.

    ``task`` is a format string over the state (``"{input}"``) or a function
    of the state. ``files`` names a state key holding input file paths.
    ``details`` names a key that receives the full result dict (status,
    usage, executions). A task the agent does not finish raises, so the graph
    stops instead of passing an empty answer downstream.
    """

    async def node(state: dict) -> dict:
        result = await agent.ask(
            _render(task, state), inputFiles=list(state.get(files) or []) if files else None
        )
        if result.get("status") != "done":
            raise RuntimeError(
                f"agent stopped with status '{result.get('status')}': {result.get('error') or ''}".strip()
            )
        update = {output: result.get("answer", "")}
        if details:
            update[details] = result
        return update

    return node


def llmNode(router, prompt: Template = "{input}", output: str = "output", system: str = "", **options) -> Callable:
    """A node that makes one model call (no tools, no loop).

    ``options`` go to :class:`Request` - e.g. ``json_schema=...``,
    ``reasoning="low"``, ``max_output_tokens=...``.
    """

    async def node(state: dict) -> dict:
        response = await router.chat(
            Request(messages=[Message.user(_render(prompt, state))], system=system, **options)
        )
        return {output: response.text}

    return node


def pipeline(stateSchema: Any, *steps, checkpointer=None):
    """Compile ``(name, node)`` steps into a graph that runs them in order."""
    try:
        from langgraph.graph import END, START, StateGraph
    except ImportError as e:
        raise ImportError("graph support needs LangGraph: pip install langgraph") from e
    if not steps:
        raise ValueError("pipeline needs at least one step")
    graph = StateGraph(stateSchema)
    previous = START
    for name, node in steps:
        graph.add_node(name, node)
        graph.add_edge(previous, name)
        previous = name
    graph.add_edge(previous, END)
    return graph.compile(checkpointer=checkpointer)
