"""
OpenAI Adapter
==============

Adapter for OpenAI and OpenRouter to match the AIClient interface.
"""

from typing import AsyncGenerator, Any
import logging
import os

from core.ai_client import AIClient

logger = logging.getLogger(__name__)

class OpenAIAdapter(AIClient):
    """Adapter for OpenAI/OpenRouter."""

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        system_prompt: str | None = None,
        **kwargs
    ):
        if not api_key:
            raise ValueError("API key is required for OpenAI/OpenRouter client")
            
        try:
            from openai import AsyncOpenAI
        except ImportError:
             raise ImportError("openai package is required. Install with 'pip install openai'")

        # Handle OpenRouter model IDs (e.g. "openrouter/anthropic/claude-3")
        # If the factory didn't strip it, we might get it here.
        # OpenRouter expects "vendor/model-name" usually.
        # If passed from factory logic, we assume `model` is correct for the API.
        self.model = model
        self.client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        self.system_prompt = system_prompt

    async def query(self, prompt: str) -> str:
        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": prompt})

        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=messages
            )
            return response.choices[0].message.content or ""
        except Exception as e:
            logger.error(f"OpenAI query failed: {e}")
            raise

    async def receive_response(self) -> AsyncGenerator[Any, None]:
        # TODO: Implement streaming for OpenAI if needed by the app
        # For now, simplistic implementation that assumes we might not stream or we adapt to SDK msg format
        # The current usage in simple_client seems to expect objects with .content list
        pass
        
    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.client.close()
