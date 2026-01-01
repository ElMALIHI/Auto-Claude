"""
Simple Claude SDK Client Factory
================================

Factory for creating minimal AI clients for single-turn utility operations
like commit message generation, merge conflict resolution, and batch analysis.

Refactored to support multi-provider via AIClientFactory.
"""

from pathlib import Path

from agents.tools_pkg import get_agent_config, get_default_thinking_level
from core.ai_client import AIClient
from core.ai_factory import AIClientFactory
from core.auth import require_auth_token
from phase_config import get_thinking_budget


def create_simple_client(
    agent_type: str = "merge_resolver",
    model: str = "claude-haiku-4-5-20251001",
    system_prompt: str | None = None,
    cwd: Path | None = None,
    max_turns: int = 1,
    max_thinking_tokens: int | None = None,
) -> AIClient:
    """
    Create a minimal AI client for single-turn utility operations.

    Args:
        agent_type: Agent type from AGENT_CONFIGS. Determines available tools.
        model: Model ID to use (Claude, OpenAI, Gemini, etc.)
        system_prompt: Optional custom system prompt
        cwd: Working directory for file operations (optional)
        max_turns: Maximum conversation turns (default: 1)
        max_thinking_tokens: Override thinking budget

    Returns:
        Configured AIClient instance
    """
    # Get agent configuration (raises ValueError if unknown type)
    config = get_agent_config(agent_type)

    # Get tools from config
    allowed_tools = list(config.get("tools", []))

    # Determine thinking budget using the single source of truth (phase_config.py)
    if max_thinking_tokens is None:
        thinking_level = get_default_thinking_level(agent_type)
        max_thinking_tokens = get_thinking_budget(thinking_level)

    return AIClientFactory.create_client(
        model=model,
        system_prompt=system_prompt,
        cwd=cwd,
        max_turns=max_turns,
        max_thinking_tokens=max_thinking_tokens,
        allowed_tools=allowed_tools
    )
