"""Skill registry and discovery. Standard library only, so any agent can call it anywhere."""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

from ..core.errors import UsageError

# Folders that agents search for skills: (project-relative, home-relative)
AGENT_DIRS = {
    "agents": (".agents/skills", ".agents/skills"),  # Codex, Gemini CLI, OpenCode, Cursor, Copilot and others
    "claude": (".claude/skills", ".claude/skills"),  # Claude Code
    "gemini": (".gemini/skills", ".gemini/skills"),
    "opencode": (".opencode/skills", ".config/opencode/skills"),
}
INSTALL_TO = ("agents", "claude")


@dataclass(frozen=True)
class Found:
    name: str
    description: str
    path: str
    agent: str


def skills_root() -> Path:
    """Bundled skills: inside the installed package, or the repository's skills/ in a checkout."""
    packaged = Path(__file__).resolve().parent.parent / "_skills"
    checkout = Path(__file__).resolve().parents[3] / "skills"
    for root in (packaged, checkout):
        if (root / "registry.json").is_file():
            return root
    raise UsageError("The bundled skills are missing", hint="Reinstall PureCut")


def load_registry() -> dict:
    return json.loads((skills_root() / "registry.json").read_text(encoding="utf-8"))


def read_front_matter(path: Path) -> dict[str, str]:
    """Top-level `key: value` pairs of a SKILL.md header (enough for name and description)."""
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    m = re.match(r"---\s*\n(.*?)\n---\s*(\n|$)", text, re.S)
    out: dict[str, str] = {}
    key = None
    for line in (m.group(1).splitlines() if m else []):
        top = re.match(r"([A-Za-z][\w-]*):\s*(.*)$", line)
        if top:
            key, value = top.group(1), top.group(2).strip()
            out[key] = "" if value in (">", "|", ">-", "|-") else value.strip("'\"")
        elif key and line.startswith((" ", "\t")):  # folded or continued value
            out[key] = f"{out[key]} {line.strip()}".strip()
    return out


def discover(project: Path | None = None) -> list[Found]:
    """Skills that are installed where agents look, project first."""
    out, seen = [], set()
    for base, side in ((Path(project or Path.cwd()), 0), (Path.home(), 1)):
        for agent, dirs in AGENT_DIRS.items():
            for file in sorted((base / dirs[side]).glob("*/SKILL.md")):
                key = file.resolve()
                if key in seen:
                    continue
                seen.add(key)
                head = read_front_matter(file)
                if head.get("name"):
                    out.append(Found(head["name"], head.get("description", ""), str(file), agent))
    return out


def install(target: Path, agents: tuple[str, ...] = INSTALL_TO, *, user: bool = False, force: bool = False) -> list[str]:
    """Copy the bundled skills to the folders agents read. Existing folders are kept unless forced."""
    unknown = set(agents) - set(AGENT_DIRS)
    if unknown:
        raise UsageError(f"Unknown agent folder: {', '.join(sorted(unknown))}", hint=f"Choose from: {', '.join(AGENT_DIRS)}")
    base, done = (Path.home() if user else Path(target)), []
    for agent in agents:
        dest = base / AGENT_DIRS[agent][1 if user else 0]
        for skill in sorted(p.parent for p in skills_root().glob("*/SKILL.md")):
            to = dest / skill.name
            if to.exists():
                if not force:
                    done.append(f"kept      {to}")
                    continue
                if not (to / "SKILL.md").is_file():
                    raise UsageError(f"{to} exists and is not a skill folder; it was left alone")
                shutil.rmtree(to)
            shutil.copytree(skill, to)
            done.append(f"installed {to}")
    return done
