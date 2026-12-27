"""The content policy: loading, validation and the parts nobody may switch off."""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from .errors import InvalidPolicy
from .schema import schema_errors

DEFAULT = Path(__file__).resolve().parent.parent / "policies" / "purecut-policy-v1.json"


@dataclass(frozen=True)
class Policy:
    data: dict
    sha256: str
    path: str

    @property
    def version(self) -> str:
        return self.data["version"]

    @property
    def id(self) -> str:
        return self.data["policy_id"]

    @property
    def rules(self) -> list[dict]:
        return self.data["rules"]

    @property
    def defaults(self) -> dict:
        return self.data["defaults"]

    def rule(self, rule_id: str) -> dict:
        return next(r for r in self.rules if r["id"] == rule_id)

    def rule_for(self, label: str) -> dict | None:
        return next((r for r in self.rules if label in r["labels"]), None)

    @property
    def preserved_labels(self) -> set[str]:
        return {label for r in self.rules for label in r.get("preserve_labels", [])} | {"safe"}

    @property
    def languages(self) -> tuple[str, ...]:
        return tuple(self.rule("R6")["language"]["languages"])

    def ref(self) -> dict:
        return {"id": self.id, "version": self.version, "sha256": self.sha256}


def load_policy(path: str | Path | None = None, *, censor_mode: str | None = None) -> Policy:
    src = Path(path) if path else DEFAULT
    try:
        data = json.loads(src.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        raise InvalidPolicy(f"Policy file not found: {src}") from None
    except json.JSONDecodeError as e:
        raise InvalidPolicy(f"{src.name} is not valid JSON: {e}") from None
    if censor_mode:
        data = copy.deepcopy(data)
        for r in data.get("rules", []):
            if r.get("id") == "R6":
                r.setdefault("language", {})["default_mode"] = censor_mode
    errors = schema_errors("policy", data) or _semantic_errors(data)
    if errors:
        raise InvalidPolicy(f"{src.name} is not a valid PureCut policy: {errors[0]}", errors=errors)
    digest = hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return Policy(data=data, sha256=digest, path=str(src))


def _semantic_errors(data: dict) -> list[str]:
    errors = []
    seen: dict[str, str] = {}
    for r in data["rules"]:
        if r["thresholds"]["review"] > r["thresholds"]["apply"]:
            errors.append(f"{r['id']}: thresholds.review must not be above thresholds.apply")
        if r["on_uncertain"]["mode"] == "apply_provisional" and not r["on_uncertain"].get("actions"):
            errors.append(f"{r['id']}: apply_provisional needs on_uncertain.actions")
        for label in r["labels"]:
            if label in seen:
                errors.append(f"label {label!r} is claimed by both {seen[label]} and {r['id']}")
            seen[label] = r["id"]
    r6 = next((r for r in data["rules"] if r["id"] == "R6"), None)
    types = {a["type"] for a in r6["actions"]} if r6 else set()
    if not r6 or "profanity" not in r6["labels"] or not {"mute_audio", "mask_subtitle"} <= types:
        errors.append("R6 is mandatory: profanity must be censored in audio (mute_audio) and subtitles (mask_subtitle)")
    elif r6["on_uncertain"]["mode"] == "flag_only":
        errors.append("R6 is mandatory: uncertain profanity must be censored and flagged, not only flagged")
    elif "language" not in r6:
        errors.append("R6 needs a language section")
    elif r6["thresholds"]["apply"] > 0.9 or r6["thresholds"]["review"] > 0.5:
        errors.append("R6 is mandatory: its thresholds are too high to censor reliably (apply <= 0.9, review <= 0.5)")
    return errors
