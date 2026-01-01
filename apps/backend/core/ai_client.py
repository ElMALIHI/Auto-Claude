"""
AI Client Abstraction
=====================

Defines the abstract base class for all AI provider adapters.
"""

from abc import ABC, abstractmethod
from typing import AsyncGenerator, Any

class AIClient(ABC):
    """Abstract base class for AI clients."""

    @abstractmethod
    async def query(self, prompt: str) -> str:
        """
        Send a query to the AI model and get the full response.

        Args:
            prompt: The prompt to send.

        Returns:
            The complete response text.
        """
        pass
    
    @abstractmethod
    def receive_response(self) -> AsyncGenerator[Any, None]:
        """
        Stream the response from the AI model.
        
        Yields:
             Response chunks (provider specific, usually normalized by the adapter is better but 
             keeping consistent with existing ClaudeSDKClient interface for now).
        """
        pass
    
    @abstractmethod
    async def __aenter__(self):
        """Async context manager entry."""
        pass

    @abstractmethod
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        pass
