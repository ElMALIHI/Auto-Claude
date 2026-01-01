"""
Gemini Adapter
==============

Adapter for Google Gemini to match the AIClient interface.
"""

from typing import AsyncGenerator, Any
import logging
import os

from core.ai_client import AIClient

logger = logging.getLogger(__name__)

class GeminiAdapter(AIClient):
    """Adapter for Google Gemini."""

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        system_prompt: str | None = None,
        **kwargs
    ):
        if not api_key:
             raise ValueError("API key is required for Gemini client")
             
        try:
            import google.generativeai as genai
            self.genai = genai
        except ImportError:
            raise ImportError("google-generativeai package is required.")

        self.genai.configure(api_key=api_key)
        
        # Map model ID if needed, or use direct
        # e.g. gemini-1.5-pro -> models/gemini-1.5-pro usually
        if not model.startswith("models/") and not "gemini" in model:
             # Fallback guess
             self.model_name = f"models/{model}"
        else:
             self.model_name = model
             
        self.system_prompt = system_prompt
        
        # Configure the model
        self.model = self.genai.GenerativeModel(
            model_name=self.model_name,
            system_instruction=system_prompt
        )

    async def query(self, prompt: str) -> str:
        try:
            # Gemini async generation
            response = await self.model.generate_content_async(prompt)
            return response.text
        except Exception as e:
            logger.error(f"Gemini query failed: {e}")
            raise

    async def receive_response(self) -> AsyncGenerator[Any, None]:
        # Todo: Implement streaming
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        pass
