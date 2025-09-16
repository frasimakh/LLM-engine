"""LangChain-based implementation of :class:`LLMEngine`."""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any, Callable, Mapping, TypeAlias, cast

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

from langchain_google_genai import ChatGoogleGenerativeAI

from nimble_core.llm2.domain import (
    ILLMContent,
    LLMFileCategory,
    LLMFileContent,
    LLMInput,
    LLMMessage,
    LLMModel,
    LLMOutput,
    LLMRole,
    LLMTextContent,
)
from nimble_core.llm2.engines.base import LLMEngine

__all__ = ["LangChainLLMEngine"]


LangChainContent: TypeAlias = str | list[Mapping[str, Any]]
ModelSelector: TypeAlias = Callable[[LLMModel], BaseChatModel]


class LangChainLLMEngine(LLMEngine):
    """Adapter around LangChain chat models.

    The engine converts between the project's domain objects and the message
    format expected by LangChain 1.0.  It focuses on Gemini models but can be
    extended to other providers by tweaking :func:`_select_default_model`.
    """

    def __init__(self, model_selector: ModelSelector | None = None) -> None:
        self._model_selector = model_selector or self._select_default_model

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def make_llm_request(self, llm_input: LLMInput) -> LLMOutput:
        """Execute the request using LangChain and normalize the response."""

        chat_model = self._model_selector(llm_input.llm_model)
        lc_messages = [self._to_langchain_message(msg) for msg in llm_input.messages]

        ai_message, parsed_object = self._invoke_chat_model(
            chat_model=chat_model,
            messages=lc_messages,
            structured_schema=llm_input.expected_response_class,
        )

        return LLMOutput(
            message=self._ai_to_domain_message(ai_message),
            structured_output=parsed_object,
        )

    # ------------------------------------------------------------------
    # Model selection & invocation
    # ------------------------------------------------------------------
    @staticmethod
    def _select_default_model(model_id: LLMModel) -> BaseChatModel:
        """Instantiate the LangChain chat model for the requested id."""

        # ``ChatGoogleGenerativeAI`` relies on the ``GOOGLE_API_KEY`` env var.
        # Additional parameters (e.g. temperature, safety settings) can be passed
        # here if needed.
        return ChatGoogleGenerativeAI(model=model_id.value)

    def _invoke_chat_model(
        self,
        *,
        chat_model: BaseChatModel,
        messages: Sequence[BaseMessage],
        structured_schema: type[BaseModel] | None,
    ) -> tuple[AIMessage, BaseModel | None]:
        """Invoke the chat model, optionally parsing a structured response."""

        if structured_schema is None:
            ai_message = chat_model.invoke(messages)
            return ai_message, None

        runnable = chat_model.with_structured_output(structured_schema, include_raw=True)
        result: Mapping[str, Any] = runnable.invoke(messages)
        ai_message = _coerce_ai_message(result.get("raw"))
        parsed_object = result.get("parsed")
        return ai_message, parsed_object if isinstance(parsed_object, BaseModel) else None

    # ------------------------------------------------------------------
    # Conversion helpers
    # ------------------------------------------------------------------
    def _to_langchain_message(self, message: LLMMessage) -> BaseMessage:
        """Convert domain messages into LangChain messages."""

        content = self._to_langchain_content(message.contents)
        match message.role:
            case LLMRole.system:
                return SystemMessage(content=content)
            case LLMRole.assistant:
                return AIMessage(content=content)
            case _:
                # ``tool`` messages are degraded to ``HumanMessage`` for now. If
                # you start carrying ``tool_call_id`` information, update this to
                # use ``ToolMessage`` instead.
                return HumanMessage(content=content)

    def _to_langchain_content(self, parts: Sequence[ILLMContent]) -> LangChainContent:
        """Convert content blocks to the schema expected by LangChain."""

        if not parts:
            return ""

        lc_parts: list[Mapping[str, Any]] = []
        for part in parts:
            lc_parts.append(self._convert_content_part(part))

        # When there is only a single text block we can return a plain string,
        # allowing LangChain to treat it as a simple message.
        if len(lc_parts) == 1 and lc_parts[0].get("type") == "text":
            return cast(str, lc_parts[0]["text"])
        return list(lc_parts)

    @staticmethod
    def _convert_content_part(part: ILLMContent) -> Mapping[str, Any]:
        """Translate a single content block to LangChain's multimodal schema."""

        if isinstance(part, LLMTextContent):
            return {"type": "text", "text": part.text}

        if isinstance(part, LLMFileContent):
            if part.file_category == LLMFileCategory.IMAGE:
                return {
                    "type": "image_url",
                    "image_url": {"url": part.url},
                }
            return {
                "type": "text",
                "text": f"[file:{part.file_category.value}] {part.url}",
            }

        return {"type": "text", "text": str(part)}

    @staticmethod
    def _ai_to_domain_message(ai_message: AIMessage) -> LLMMessage:
        """Convert a LangChain ``AIMessage`` into the domain representation."""

        contents = list(_extract_text_contents(ai_message.content))
        if not contents:
            contents = [LLMTextContent(text=str(ai_message.content))]

        return LLMMessage(role=LLMRole.assistant, contents=tuple(contents))


# ----------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------

def _coerce_ai_message(value: Any) -> AIMessage:
    """Ensure a value returned from LangChain is an :class:`AIMessage`."""

    if isinstance(value, AIMessage):
        return value
    if isinstance(value, BaseMessage):  # pragma: no cover - defensive
        return AIMessage(content=value.content, additional_kwargs=value.additional_kwargs)
    raise TypeError("Expected LangChain to return an AIMessage when include_raw=True")


def _extract_text_contents(content: Any) -> Iterable[LLMTextContent]:
    """Yield :class:`LLMTextContent` instances from LangChain message content."""

    if isinstance(content, str):
        yield LLMTextContent(text=content)
        return

    if isinstance(content, list):
        for block in content:
            text = _try_extract_text(block)
            if text:
                yield LLMTextContent(text=text)
        return

    if text := _try_extract_text(content):
        yield LLMTextContent(text=text)


def _try_extract_text(block: Any) -> str | None:
    """Best effort conversion from LangChain content blocks to string."""

    if block is None:
        return None

    if isinstance(block, str):
        return block

    if isinstance(block, Mapping):
        block_type = block.get("type")
        if block_type == "text":
            return str(block.get("text", ""))
        if block_type == "tool_result":  # Observed with some providers
            return str(block.get("content", ""))
        if block_type == "output_text":
            return str(block.get("text", ""))

    # Some LangChain providers return lightweight objects with ``type``/``text``
    type_attr = getattr(block, "type", None)
    if type_attr == "text":
        return str(getattr(block, "text", ""))

    return None
