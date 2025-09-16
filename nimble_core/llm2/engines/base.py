"""Interfaces for plugging different LLM providers."""
from __future__ import annotations

from abc import ABC, abstractmethod

from nimble_core.llm2.domain import LLMInput, LLMOutput

__all__ = ["LLMEngine"]


class LLMEngine(ABC):
    """Abstract entry point for making requests to an LLM provider."""

    @abstractmethod
    def make_llm_request(self, llm_input: LLMInput) -> LLMOutput:
        """Execute the request and return a normalized :class:`LLMOutput`."""
