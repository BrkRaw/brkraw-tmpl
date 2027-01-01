"""Errors and findings of the library."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

ERROR = "error"
WARNING = "warning"


@dataclass(frozen=True)
class Finding:
    """One result of a check: ``level`` is ``"error"`` or ``"warning"``."""

    level: str
    message: str

    def __str__(self) -> str:
        return f"{self.level}: {self.message}"


class TemplateError(Exception):
    """Something the library refuses; the message says why and what to do."""


class CheckError(TemplateError):
    """The checks found errors; ``findings`` holds every finding."""

    def __init__(self, findings: Sequence[Finding]) -> None:
        self.findings: List[Finding] = list(findings)
        errors = [finding.message for finding in self.findings if finding.level == ERROR]
        super().__init__(
            "nothing was written; fix these and register again: " + "; ".join(errors)
        )
