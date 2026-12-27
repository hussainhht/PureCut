"""Turns a request into an ordered plan of skills and commands.

An agent that supports skills can simply read the router skill and decide for itself. This
module gives every other agent, and scripts, the same answer in a structured form.
"""

from __future__ import annotations

import re
from pathlib import Path

from .registry import Found, discover, load_registry, skills_root

GOALS = {
    # goal: words that ask for it (English, Arabic)
    "language": r"profan|swear|curs(e|ing)|bad words?|language|mute|beep|bleep|subtitle|شتائم|شتيم|سباب|ألفاظ|الفاظ|كلام بذيء|كتم",
    "visual": r"kiss|nud|sex|intima|gore|blood|violen|behead|decapitat|blur|scene|visual|قبلة|قبلات|تقبيل|عري|عنف|\bال?دم\b|دماء|دموي|مشاهد|تمويه|تشويش",
    "story": r"summar|story card|text card|continuity|ملخص|تلخيص|بطاقة",
    "review": r"review|check the (findings|decisions)|confirm|approve|راجع|مراجعة",
    "verify": r"verif|double.?check|still (contains?|has)|is it clean|تحقق|تأكد",
    "render": r"render|export|encode|تصدير",
    "studio": r"studio|compare|side.by.side|قارن|مقارنة|ستوديو",
}
EVERYTHING = r"clean|family|kid|child|filter|safe|purecut|نظف|تنظيف|عائل|أطفال|اطفال"


def goals(request: str) -> list[str]:
    text = request.lower()
    found = [g for g, words in GOALS.items() if re.search(words, text)]
    content = [g for g in found if g in ("language", "visual")]
    only = re.search(r"\bonly\b|\bjust\b|فقط", text)
    if not found or (re.search(EVERYTHING, text) and not (only and content)):
        return ["visual", "language", "story", "review", "render", "verify"]
    if content:  # an edit always filters profanity (R6 has no off switch) and ends with a render and a check
        return [*(["visual"] if "visual" in content else []), "language", *(["story"] if "visual" in content else []), "review", "render", "verify"]
    return found


def route(request: str, video: str | None = None, project: Path | None = None) -> dict:
    registry = load_registry()
    wanted = goals(request)
    here = {f.name: f for f in discover(project)}
    skills = {s["name"]: s for s in registry["skills"]}
    steps, needs = [], set()
    for step in registry["pipeline"]:
        if step["goal"] != "always" and step["goal"] not in wanted:
            continue
        skill = skills[step["skill"]]
        name = f'"{video}"' if video else "VIDEO"
        flags = step.get("only", {}).get("language" if "visual" not in wanted else "visual" if "language" not in wanted else "", "")
        steps.append({
            "step": step["id"], "skill": skill["name"], "read": _where(skill["name"], here), "command": step["command"].replace("VIDEO", name) + flags,
            "after": [a for a in step["after"] if a in {s["step"] for s in steps}], "produces": step["produces"], "check": step["check"],
            "if_it_fails": step["fallback"],
        })  # fmt: skip
        needs.update(skill["dependencies"])
    extra = [
        {"skill": s["name"], "installed": s["name"] in here, "purpose": s["purpose"], "read": here[s["name"]].path if s["name"] in here else None}
        for s in registry["skills"] if s.get("optional") and set(s["provides"]) & {*wanted, "editor"}
    ]  # fmt: skip
    return {
        "request": request, "goals": wanted, "policy": registry["policy"], "steps": steps, "optional_skills": extra,
        "dependencies": sorted(needs), "rules": registry["rules"],
    }  # fmt: skip


def _where(name: str, here: dict[str, Found]) -> str:
    return here[name].path if name in here else str(skills_root() / name / "SKILL.md")
