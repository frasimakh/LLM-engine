"""Pydantic helpers used across the project."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel

try:  # pragma: no cover - tiny compatibility shim
    from pydantic import ConfigDict  # type: ignore
except ImportError:  # pragma: no cover - Pydantic v1 fallback
    ConfigDict = None  # type: ignore


class ValueObject(BaseModel):
    """Immutable Pydantic model used for value objects.

    The helper keeps the domain entities concise and ensures immutability.  The
    implementation supports both Pydantic v1 (using the legacy ``Config``) and
    Pydantic v2 (using ``model_config``).
    """

    if ConfigDict is not None:  # Pydantic v2
        model_config = ConfigDict(  # type: ignore[call-arg]
            frozen=True,
            extra="forbid",
            arbitrary_types_allowed=True,
        )
    else:  # pragma: no cover - Pydantic v1
        class Config:
            allow_mutation = False
            frozen = True
            extra = "forbid"
            arbitrary_types_allowed = True

    def __init__(self, **data: Any):
        super().__init__(**data)
        if ConfigDict is None:  # Pydantic v1 path
            self._run_post_init_validation()

    def model_post_init(self, __context: Any) -> None:  # pragma: no cover - Pydantic v2 hook
        super_model_post_init = getattr(super(), "model_post_init", None)
        if callable(super_model_post_init):
            super_model_post_init(__context)
        self._run_post_init_validation()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _run_post_init_validation(self) -> None:
        validator = getattr(self, "_post_init_validation", None)
        if callable(validator):
            validator()
