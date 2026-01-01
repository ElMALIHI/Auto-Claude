"""
Claude Adapter
==============

Adapter for the Claude Agent SDK to match the AIClient interface.
"""

from pathlib import Path
from typing import AsyncGenerator, Any, List
import logging

from claude_agent_sdk import ClaudeAgentOptions, ClaudeSDKClient
from core.ai_client import AIClient
from core.auth import require_auth_token, get_sdk_env_vars
from agents.tools_pkg import get_agent_config

logger = logging.getLogger(__name__)

class ClaudeAdapter(AIClient):
    """Adapter for Claude SDK Client."""

    def __init__(
        self,
        model: str,
        system_prompt: str | None = None,
        cwd: Path | None = None,
        max_turns: int = 1,
        max_thinking_tokens: int | None = None,
        allowed_tools: List[str] | None = None,
        **kwargs
    ):
        self.model = model
        self.system_prompt = system_prompt
        self.cwd = cwd
        self.max_turns = max_turns
        self.max_thinking_tokens = max_thinking_tokens
        self.allowed_tools = allowed_tools or []
        
        # Initialize client
        self.client = self._create_client()

    def _create_client(self) -> ClaudeSDKClient:
        # Get authentication
        # Note: We might want to pass this in, but for now we follow simple_client pattern
        try:
            oauth_token = require_auth_token()
            import os
            os.environ["CLAUDE_CODE_OAUTH_TOKEN"] = oauth_token
        except Exception:
            logger.warning("No OAuth token found for Claude client")

        # Get environment variables for SDK
        sdk_env = get_sdk_env_vars()

        return ClaudeSDKClient(
            options=ClaudeAgentOptions(
                model=self.model,
                system_prompt=self.system_prompt,
                allowed_tools=self.allowed_tools,
                max_turns=self.max_turns,
                cwd=str(self.cwd.resolve()) if self.cwd else None,
                env=sdk_env,
                max_thinking_tokens=self.max_thinking_tokens,
                settings=kwargs.get("settings"),
            )
        )

    async def query(self, prompt: str) -> str:
        async with self.client:
             await self.client.query(prompt)
             return await self._collect_response()

    async def _collect_response(self) -> str:
        response_text = ""
        async for msg in self.client.receive_response():
            msg_type = type(msg).__name__
            if msg_type == "AssistantMessage":
                for content in msg.content:
                    if hasattr(content, "text"):
                        response_text += content.text
        return response_text

    async def receive_response(self) -> AsyncGenerator[Any, None]:
        # Direct pass-through of the SDK generator
        async for msg in self.client.receive_response():
            yield msg

    async def __aenter__(self):
        return await self.client.__aenter__()

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        return await self.client.__aexit__(exc_type, exc_val, exc_tb)
