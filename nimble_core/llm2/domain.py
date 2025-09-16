"""Domain primitives shared by all LLM engines."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterable, Tuple, TypeVar

from pydantic import BaseModel, Field

from nimble_core.backend.domain import StrEnum
from nimble_core.backend.meta import ValueObject

__all__ = [
    "LLMRole",
    "LLMModel",
    "LLMContentType",
    "ILLMContent",
    "LLMTextContent",
    "LLMFileCategory",
    "LLMFileContent",
    "LLMMessage",
    "LLMInput",
    "LLMOutput",
]


class LLMRole(StrEnum):
    """Participants in a chat conversation."""

    system = "system"
    user = "user"
    assistant = "assistant"
    tool = "tool"


class LLMModel(StrEnum):
    """Supported model identifiers for the LangChain engine."""

    GEMINI_2_0_FLASH = "gemini-2.0-flash"
    GEMINI_2_5_FLASH_LITE = "gemini-2.5-flash-lite"
    GEMINI_2_5_FLASH = "gemini-2.5-flash"


class LLMContentType(StrEnum):
    """High-level type of a message content chunk."""

    TEXT = "text"
    FILE = "file"


class ILLMContent(ABC):
    """Base protocol for message content blocks."""

    @property
    @abstractmethod
    def content_type(self) -> LLMContentType:
        """Return the type of the content block."""


class LLMTextContent(ILLMContent, ValueObject):
    """Plain text content produced or consumed by the model."""

    text: str = Field(..., description="Textual payload of the message part.")

    @property
    def content_type(self) -> LLMContentType:  # pragma: no cover - trivial
        return LLMContentType.TEXT


class LLMFileCategory(StrEnum):
    """Simple classification for files shared with the model."""

    IMAGE = "image"
    PDF = "pdf"
    OTHER = "other"


class LLMFileContent(ILLMContent, ValueObject):
    """Reference to a file accessible by the model.

    The content only stores metadata (category + URL).  How the file is loaded is
    the responsibility of the engine implementation.
    """

    file_category: LLMFileCategory = Field(..., description="Kind of the file.")
    url: str = Field(..., description="URL pointing to the file location.")

    @property
    def content_type(self) -> LLMContentType:  # pragma: no cover - trivial
        return LLMContentType.FILE


ContentT = TypeVar("ContentT", bound=ILLMContent)


class LLMMessage(ValueObject):
    """Message exchanged with the LLM."""

    role: LLMRole
    contents: Tuple[ILLMContent, ...] = Field(default_factory=tuple)

    def iter_contents(self, content_type: type[ContentT]) -> Iterable[ContentT]:
        """Iterate over message contents filtered by type."""

        for item in self.contents:
            if isinstance(item, content_type):
                yield item


class LLMInput(ValueObject):
    """Full request sent to an LLM engine."""

    llm_model: LLMModel
    messages: Tuple[LLMMessage, ...] = Field(default_factory=tuple)
    expected_response_class: type[BaseModel] | None = None


class LLMOutput(ValueObject):
    """Response returned by an LLM engine."""

    message: LLMMessage
    structured_output: BaseModel | None = None

    def _post_init_validation(self) -> None:
        assert self.message.role == LLMRole.assistant, "LLM output must be from assistant"
