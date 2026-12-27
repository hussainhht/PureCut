"""Routing uses the real registry. Discovery and installation only see temporary skills."""

from pathlib import Path

import pytest

from purecut.core.errors import UsageError
from purecut.router import registry
from purecut.router.route import route


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    folder = tmp_path / "fake home"
    folder.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: folder))
    return folder


def skill(folder, text):
    folder.mkdir(parents=True)
    path = folder / "SKILL.md"
    path.write_text(text, encoding="utf-8-sig")
    return path


def test_registry_has_unique_skills_and_ordered_dependencies():
    doc = registry.load_registry()
    names = [s["name"] for s in doc["skills"]]
    assert len(set(names)) == len(names)
    assert {"purecut", "purecut-render", "purecut-language", "purecut-visual", "purecut-verify", "purecut-scenes", "purecut-violence", "purecut-story"} <= set(names)
    seen = set()
    for step in doc["pipeline"]:
        assert step["skill"] in names
        assert set(step["after"]) <= seen and step["id"] not in seen
        seen.add(step["id"])
    assert {"check", "draft", "analyze", "render", "verify"} <= seen


def test_discover_handles_front_matter_and_skips_broken_files(tmp_path, home):
    first = skill(tmp_path / ".agents/skills/a", "---\nname: 'alpha'\ndescription: >-\n  line one\n  line two\n---\nBody")
    second = skill(tmp_path / ".claude/skills/b", '---\nname: beta\ndescription: "مرحبا"\n---')
    skill(tmp_path / ".agents/skills/c", "name: no-header")
    skill(tmp_path / ".agents/skills/d", "---\nname: unterminated")
    skill(tmp_path / ".claude/skills/e", "---\ndescription: no name\n---")
    third = skill(home / ".config/opencode/skills/shared", "---\nname: shared\n---")
    assert registry.discover(tmp_path) == [
        registry.Found("alpha", "line one line two", str(first), "agents"),
        registry.Found("beta", "مرحبا", str(second), "claude"),
        registry.Found("shared", "", str(third), "opencode"),
    ]
    assert len(registry.discover(home)) == 1


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    root = tmp_path / "bundle"
    skill(root / "tiny", "---\nname: tiny\ndescription: local\n---")
    (root / "tiny/data.txt").write_text("one")
    monkeypatch.setattr(registry, "skills_root", lambda: root)
    return root


def test_install_preserves_existing_copies_unless_forced(bundle, tmp_path, home):
    project = tmp_path / "project"
    assert len(registry.install(project)) == 2
    assert {f.agent for f in registry.discover(project)} == {"agents", "claude"}
    assert not list(home.iterdir())
    existing = project / ".agents/skills/tiny/data.txt"
    assert existing.read_text() == "one"
    existing.write_text("local edits")
    assert all(row.startswith("kept") for row in registry.install(project))
    assert existing.read_text() == "local edits"
    registry.install(project, ("agents",), force=True)
    assert existing.read_text() == "one"
    registry.install(project, ("opencode",), user=True)
    assert (home / ".config/opencode/skills/tiny/data.txt").read_text() == "one"


def test_force_install_protects_unrelated_folder(bundle, tmp_path):
    project = tmp_path / "project"
    target = project / ".agents/skills/tiny"
    target.mkdir(parents=True)
    marker = target / "keep.txt"
    marker.write_text("mine")
    with pytest.raises(UsageError, match="not a skill"):
        registry.install(project, ("agents",), force=True)
    assert marker.read_text() == "mine"
    with pytest.raises(UsageError, match="Unknown agent"):
        registry.install(project, ("unknown",))


ALL = {"language", "visual", "story", "review", "render", "verify"}
WORDS = ALL - {"visual", "story"}


@pytest.mark.parametrize("prompt,wanted", [
    ("Make this movie family friendly", ALL),
    ("نظف الفيلم للعائلة", ALL),
    ("Just beep bad words for kids", WORDS),
    ("كتم الشتائم فقط", WORDS),
    ("Blur kissing and gore", ALL),  # R6 is mandatory: an edited film never keeps its profanity
    ("تمويه مشاهد الدم فقط", ALL),
    ("تقدم الفيلم خطوة إلى الأمام", ALL),
    ("Review the findings", {"review"}),
    ("راجع القرارات", {"review"}),
    ("Export the video", {"render"}),
    ("Write a summary card", {"story"}),
    ("Compare both versions side by side", {"studio"}),
    ("إزالة العنف", ALL),
    ("تحقق من النتيجة", {"verify"}),
])
def test_route_in_both_languages(tmp_path, prompt, wanted):
    doc = registry.load_registry()
    names = {s["name"] for s in doc["skills"]}
    local = skill(tmp_path / ".claude/skills/purecut", "---\nname: purecut\n---")
    video = str(tmp_path / "فيلم عائلي 01.mp4")
    result = route(prompt, video, tmp_path)
    assert set(result["goals"]) == wanted
    steps = result["steps"]
    assert [s["step"] for s in steps] == [s["id"] for s in doc["pipeline"] if s["goal"] in wanted | {"always"}]
    assert steps[0]["read"] == str(local)
    seen = set()
    for step in steps:
        assert step["skill"] in names and set(step["after"]) <= seen
        seen.add(step["step"])
        if step["step"] not in ("check", "studio"):
            assert f'"{video}"' in step["command"] and "VIDEO" not in step["command"]
    analyze = next(s["command"] for s in steps if s["step"] == "analyze")
    assert "--no-speech" not in analyze
    if "language" in wanted:
        assert ("--no-vision" in analyze) == ("visual" not in wanted)
    assert all(s["skill"] in names for s in result["optional_skills"])
