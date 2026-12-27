"""Model downloads: only the listed files are unpacked, and only from a file with the right checksum."""

import hashlib
import io
import tarfile
import zipfile

import pytest

from purecut.core import models
from purecut.core.errors import MissingDependency, PureCutError, UsageError


def archive(tmp_path, kind):
    path = tmp_path / f"m.{kind}"
    files = {"pkg/model.int8.onnx": b"weights" * 100, "pkg/tokens.txt": b"a 1\n", "pkg/../evil.txt": b"x", "pkg/run.sh": b"x"}
    if kind == "zip":
        with zipfile.ZipFile(path, "w") as z:
            for n, d in files.items():
                z.writestr(n, d)
    else:
        with tarfile.open(path, "w:bz2") as t:
            for n, d in files.items():
                info = tarfile.TarInfo(n)
                info.size = len(d)
                t.addfile(info, io.BytesIO(d))
    return path


@pytest.mark.parametrize("kind", ["zip", "tar.bz2"])
def test_archive_members(tmp_path, monkeypatch, kind):
    monkeypatch.setenv("PURECUT_HOME", str(tmp_path / "home"))
    path = archive(tmp_path, kind)
    data = path.read_bytes()
    f = models.ModelFile("model.onnx", path.as_uri(), len(data), hashlib.sha256(data).hexdigest(), member="model.int8.onnx", extra=(("tokens.txt", "tokens.txt"),))
    monkeypatch.setitem(models.MODELS, "t", models.Model("t", "test", "MIT", "local", (f,)))
    with pytest.raises(MissingDependency, match="not installed"):
        models.require("t")
    d = models.install("t")
    assert models.installed("t") and sorted(p.name for p in d.iterdir()) == ["model.onnx", "tokens.txt"]
    assert (d / "model.onnx").read_bytes() == b"weights" * 100
    (d / "tokens.txt").unlink()
    assert not models.installed("t")


def test_a_model_without_its_package_is_not_used(tmp_path, monkeypatch):
    """The files are there but onnxruntime is not: the other checks must still run."""
    from purecut.analyzers import align, speech, vision

    monkeypatch.setattr(models, "installed", lambda m: True)
    assert models.usable("nsfw-vit-tiny-384") == bool(models.find_spec("onnxruntime"))
    monkeypatch.setattr(models, "find_spec", lambda n: None)
    suite = vision.default_suite()
    assert suite.nsfw is suite.clip is suite.people is suite.exposed is None and "clip-vit-b32" in suite.missing
    assert speech.default_transcriber() is None and align.default_aligner("en") is None


def test_wrong_checksum_leaves_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("PURECUT_HOME", str(tmp_path / "home"))
    path = tmp_path / "x.bin"
    path.write_bytes(b"tampered")
    monkeypatch.setitem(models.MODELS, "t", models.Model("t", "test", "MIT", "local", (models.ModelFile("m", path.as_uri(), 8, "0" * 64),)))
    with pytest.raises(PureCutError, match="checksum"):
        models.install("t")
    assert not list((tmp_path / "home" / "models" / "t").iterdir())


def test_registry_is_pinned_and_restrictive_models_need_consent():
    for m in models.MODELS.values():
        assert m.license and all(f.url.startswith("https://") and f.size > 0 for f in m.files), m.id
        assert all(f.sha256 for f in m.files if f.size > 5_000_000), m.id
        assert not (m.default and m.notice), m.id
    with pytest.raises(UsageError, match="AGPL"):
        models.install("nudenet-320n")
