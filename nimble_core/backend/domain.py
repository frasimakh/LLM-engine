"""Common domain helpers for backend primitives."""
from __future__ import annotations

from enum import Enum


class StrEnum(str, Enum):
    """Enum whose members behave like plain strings.

    ``enum.StrEnum`` is only available starting from Python 3.11.  This project
    aims to support slightly older interpreters as well, therefore we re-create
    the minimal behaviour we rely on: ``str`` compatibility and a useful
    ``__str__`` implementation.
    """

    def __str__(self) -> str:  # pragma: no cover - trivial
        return str(self.value)
