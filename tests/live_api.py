"""Shared helpers for gating integration tests on a configured live API.

Importing this module loads the project's ``.env`` so that ``EMBEDDING_API`` is
visible at class-decoration time (when ``skipUnless`` is evaluated). Tests that
hit real LLM / embedding endpoints decorate their class with::

    @unittest.skipUnless(live_api_available(), SKIP_REASON)

so a fresh clone of the template (no ``config/api.local.json``, no embedding
key) still produces a green unit-test run instead of a wall of errors.
"""

import os

from dotenv import load_dotenv

load_dotenv()

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
API_CONFIG = os.path.join(ROOT, "config", "api.local.json")


def live_api_available() -> bool:
    """True when both the model config and the embedding key are present."""
    return os.path.exists(API_CONFIG) and bool(os.getenv("EMBEDDING_API"))


SKIP_REASON = (
    "Live API not configured: copy config/api.example.json to "
    "config/api.local.json and set EMBEDDING_API in .env (see README)."
)


def live_models(router, protocol=None) -> list:
    """Configured models worth calling in a live test.

    Skips entries without a usable key and, unless TEST_LOCAL_MODELS=1, local
    endpoints (an Ollama entry in the config does not mean Ollama is running).
    """
    names = []
    for name, api in router._api["models"].items():
        if api.get("disabled"):
            continue
        if protocol and api.get("protocol") != protocol:
            continue
        url = api.get("endpointUrl", "")
        is_local = "localhost" in url or "127.0.0.1" in url
        if is_local and os.getenv("TEST_LOCAL_MODELS") != "1":
            continue
        names.append(name)
    return names
