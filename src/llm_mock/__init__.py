"""
llm-mock: Mock LLM API server for testing and development.

A lightweight mock server that simulates OpenAI and Anthropic APIs
for testing LLM applications without making real API calls.
"""

__version__ = "0.1.0"

from .server import create_app
from .fixtures import FixtureManager

__all__ = [
    "create_app",
    "FixtureManager",
]
