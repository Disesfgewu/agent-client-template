"""disesfgewuAgent - a skills-driven, multi-provider LLM agent client."""

from disesfgewuAgent.agent import AgentClient
from disesfgewuAgent.audit import AuditLog, redact, verify as verify_audit
from disesfgewuAgent.defaultSkills import bootstrap_default_skills, get_default_skills_dir, discover_skills_in_dir
from disesfgewuAgent.llmRouter import llmRouter
from disesfgewuAgent.model import (
    AllModelsFailedError,
    Attachment,
    InvalidRequestError,
    LLMError,
    Message,
    ProviderError,
    Request,
    Response,
    ToolCall,
    ToolSpec,
    Usage,
)
from disesfgewuAgent.mcp import MCPClient, MCPError, MCPServer, mcpTools
from disesfgewuAgent.rag import Embedder, Hit, KnowledgeBase, LocalVectorStore, PgVectorStore, chunkText
from disesfgewuAgent.skillLoader import skillLoader
from disesfgewuAgent.inputFileManager import inputFileManager
from disesfgewuAgent.skillSync import sync_skills, SkillSyncer, SkillSyncError, DEFAULT_SKILL_LIBRARY_REPO
from disesfgewuAgent.tools import (
    IRREVERSIBLE,
    REVERSIBLE,
    RetryableToolError,
    Tool,
    ToolBox,
    ToolError,
    ToolResult,
    tool,
)

__version__ = "1.7.0"

__all__ = [
    "AgentClient",
    "bootstrap_default_skills",
    "get_default_skills_dir",
    "discover_skills_in_dir",
    "llmRouter",
    "skillLoader",
    "inputFileManager",
    "sync_skills",
    "SkillSyncer",
    "SkillSyncError",
    "DEFAULT_SKILL_LIBRARY_REPO",
    # model layer
    "Request",
    "Response",
    "Message",
    "Attachment",
    "ToolCall",
    "ToolSpec",
    "Usage",
    "LLMError",
    "InvalidRequestError",
    "ProviderError",
    "AllModelsFailedError",
    # tools
    "tool",
    "Tool",
    "ToolBox",
    "ToolResult",
    "ToolError",
    "RetryableToolError",
    "REVERSIBLE",
    "IRREVERSIBLE",
    # audit
    "AuditLog",
    "verify_audit",
    "redact",
    # MCP
    "MCPClient",
    "MCPServer",
    "MCPError",
    "mcpTools",
    # retrieval
    "KnowledgeBase",
    "LocalVectorStore",
    "PgVectorStore",
    "Embedder",
    "Hit",
    "chunkText",
    "__version__",
]
