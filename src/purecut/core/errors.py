"""Errors and process exit codes. Exit codes are part of the CLI contract."""

from __future__ import annotations

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2
EXIT_NEEDS_REVIEW = 3  # finished, but something still needs a human or agent decision
EXIT_MISSING_DEPENDENCY = 4
EXIT_INVALID_MEDIA = 5
EXIT_INVALID_EDL = 6
EXIT_VERIFY_FAILED = 7


class PureCutError(Exception):
    exit_code = EXIT_ERROR
    kind = "error"

    def __init__(self, message: str, hint: str | None = None, **details):
        super().__init__(message)
        self.message = message
        self.hint = hint
        self.details = details

    def to_dict(self) -> dict:
        out = {"error": self.kind, "message": self.message}
        if self.hint:
            out["hint"] = self.hint
        if self.details:
            out["details"] = self.details
        return out


class MissingDependency(PureCutError):
    exit_code = EXIT_MISSING_DEPENDENCY
    kind = "missing_dependency"


class InvalidMedia(PureCutError):
    exit_code = EXIT_INVALID_MEDIA
    kind = "invalid_media"


class InvalidEDL(PureCutError):
    exit_code = EXIT_INVALID_EDL
    kind = "invalid_edl"


class InvalidPolicy(PureCutError):
    exit_code = EXIT_USAGE
    kind = "invalid_policy"


class UsageError(PureCutError):
    exit_code = EXIT_USAGE
    kind = "usage"


class ProcessFailed(PureCutError):
    kind = "process_failed"
