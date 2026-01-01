"""
AI Client Factory
=================

Factory for creating the appropriate AI client adapter based on the model ID.
"""

import logging
import os
from pathlib import Path
from typing import Any

from core.ai_client import AIClient

# Import adapters (lazy import inside factory to avoid circular deps usually, but here top level is fine)
# We will implement these next

logger = logging.getLogger(__name__)

class AIClientFactory:
    """Factory for creating AI client adapters."""

    @staticmethod
    def create_client(
        model: str,
        system_prompt: str | None = None,
        cwd: Path | None = None,
        max_turns: int = 1,
        max_thinking_tokens: int | None = None,
        **kwargs
    ) -> AIClient:
        """
        Create an AI client for the specified model.

        Args:
            model: The model ID (e.g., 'claude-3-opus', 'gpt-4o', 'openrouter/...')
            system_prompt: Optional system prompt
            cwd: Working directory (mostly for Claude)
            max_turns: Max turns (mostly for Claude)
            max_thinking_tokens: Thinking budget (mostly for Claude)
            **kwargs: Additional provider-specific args

        Returns:
            configured AIClient instance
        """
        
        # OpenRouter Detection
        if model.startswith("openrouter/") or os.environ.get("OPENROUTER_API_KEY") and "openrouter" in model:
             # If explicit prefix OR model name implies OpenRouter and key is present
             from core.ai_clients.openai_adapter import OpenAIAdapter
             return OpenAIAdapter(
                 model=model.replace("openrouter/", ""), # Strip prefix for actual API call if needed, or keep it depending on OpenRouter needs. OpenRouter usually takes full "vendor/model"
                 # Actually OpenRouter expects "vendor/model", so if we passed "openrouter/anthropic/..." we should pass "anthropic/..."
                 # Let's assume the input model ID is exactly what OpenRouter wants if it has the prefix
                 api_key=os.environ.get("OPENROUTER_API_KEY"),
                 base_url="https://openrouter.ai/api/v1",
                 system_prompt=system_prompt,
                 **kwargs
             )
        
        # OpenAI Detection
        if model.startswith("gpt-"):
            from core.ai_clients.openai_adapter import OpenAIAdapter
            return OpenAIAdapter(
                model=model,
                api_key=os.environ.get("OPENAI_API_KEY"),
                system_prompt=system_prompt,
                **kwargs
            )
            
        # Gemini Detection
        if model.startswith("gemini-"):
            from core.ai_clients.gemini_adapter import GeminiAdapter
            return GeminiAdapter(
                model=model,
                api_key=os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"),
                system_prompt=system_prompt,
                **kwargs
            )

        # Default to Claude
        # We assume anything else is a Claude model ID
        from core.ai_clients.claude_adapter import ClaudeAdapter
        return ClaudeAdapter(
            model=model,
            system_prompt=system_prompt,
            cwd=cwd,
            max_turns=max_turns,
            max_thinking_tokens=max_thinking_tokens,
            **kwargs
        )
