"""Generic, IO-free audit reporting primitives shared by every validation layer.

Quality gates and diagnostic audits are *collectors* of typed findings with a
single pass/fail rule: a report passes iff it contains no ``error`` issues.
Concrete domain checks live in the consuming packages; this module owns only the
data model and serialization contract.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, TypedDict

if TYPE_CHECKING:
    from collections.abc import Sequence

Severity = Literal["info", "warning", "error"]


class AuditIssueDict(TypedDict):
    code: str
    severity: Severity
    count: int
    detail: str
    examples: list[str]


class AuditReportDict(TypedDict):
    stage: str
    passed: bool
    stats: dict[str, Any]
    issues: list[AuditIssueDict]


@dataclass(frozen=True, slots=True)
class AuditIssue:
    """One immutable audit finding (counts and up to five illustrative examples)."""

    code: str
    severity: Severity
    count: int
    detail: str
    examples: tuple[str, ...] = ()

    def to_dict(self) -> AuditIssueDict:
        return {
            "code": self.code,
            "severity": self.severity,
            "count": self.count,
            "detail": self.detail,
            "examples": list(self.examples),
        }


def issue(
    code: str, severity: Severity, count: int, detail: str, examples: Sequence[str] | None = None
) -> AuditIssue:
    """Typed constructor truncating example strings to at most five entries."""
    return AuditIssue(
        code=code, severity=severity, count=count, detail=detail, examples=tuple(examples or ())[:5]
    )


def add_issue(
    issues: list[AuditIssue],
    code: str,
    detail: str,
    *,
    severity: Severity = "error",
    count: int = 1,
    examples: Sequence[str] | None = None,
) -> None:
    """Append one issue with default ``severity='error'`` and ``count=1``."""
    issues.append(issue(code, severity, count, detail, examples))


def emit(
    issues: list[AuditIssue],
    code: str,
    count: int,
    detail: str,
    *,
    severity: Severity = "error",
    examples: Sequence[str] | None = None,
) -> None:
    """Append an issue only when its count is non-zero (the dominant audit pattern)."""
    if count:
        add_issue(issues, code, detail, severity=severity, count=count, examples=examples)


@dataclass
class AuditReport:
    """Collects typed issues and arbitrary scalar diagnostics for one audit stage."""

    stage: str
    issues: list[AuditIssue] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    def _keep_issue(self, severity: Severity, count: int) -> bool:
        return True

    def add(
        self,
        code: str,
        severity: Severity,
        count: int,
        detail: str,
        examples: Sequence[str] | None = None,
    ) -> None:
        if not self._keep_issue(severity, count):
            return
        self.issues.append(issue(code, severity, count, detail, examples))

    @property
    def errors(self) -> list[AuditIssue]:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def has_errors(self) -> bool:
        return any(i.severity == "error" for i in self.issues)

    @property
    def passed(self) -> bool:
        return not self.has_errors

    def issue_dicts(self) -> list[AuditIssueDict]:
        return [i.to_dict() for i in self.issues]

    def to_dict(self) -> AuditReportDict:
        return {
            "stage": self.stage,
            "passed": self.passed,
            "stats": self.stats,
            "issues": self.issue_dicts(),
        }
