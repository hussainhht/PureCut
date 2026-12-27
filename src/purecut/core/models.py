"""Model registry and verified downloads.

Every file is pinned to a repository revision and a SHA-256. Nothing is downloaded without an
explicit `purecut models install`, and no model with a restrictive licence is ever a default.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
import tarfile
import urllib.request
import zipfile
from dataclasses import dataclass, field
from importlib.util import find_spec
from pathlib import Path

from .errors import MissingDependency, PureCutError, UsageError
from .proc import Progress, no_progress

HF = "https://huggingface.co/{repo}/resolve/{rev}/{file}"


@dataclass(frozen=True)
class ModelFile:
    name: str
    url: str
    size: int
    sha256: str | None = None  # None: small text file, checked by size
    member: str | None = None  # path inside a zip, wheel or tar archive
    extra: tuple[tuple[str, str], ...] = ()  # more (name, member) pairs taken from the same archive


@dataclass(frozen=True)
class Model:
    id: str
    purpose: str
    license: str
    source: str
    files: tuple[ModelFile, ...]
    default: bool = False
    notice: str = ""
    languages: tuple[str, ...] = field(default=())
    needs: tuple[str, ...] = ("onnxruntime",)  # Python packages that run it

    @property
    def size(self) -> int:
        return sum(f.size for f in self.files)


def _hf(repo: str, rev: str, files: list[tuple[str, str, int, str | None]]) -> tuple[ModelFile, ...]:
    return tuple(ModelFile(n, HF.format(repo=repo, rev=rev, file=f), size, sha) for n, f, size, sha in files)


def _whisper(name: str, rev: str, size: int, sha: str, config: int, default: bool = False) -> Model:
    repo = f"Systran/faster-whisper-{name}"
    return Model(
        id=f"whisper-{name}",
        purpose=f"Speech to text with word timestamps (Whisper {name}, multilingual)",
        license="MIT",
        source=f"https://huggingface.co/{repo}",
        default=default,
        needs=("faster_whisper",),
        files=_hf(repo, rev, [
            ("model.bin", "model.bin", size, sha),
            ("config.json", "config.json", config, None),
            ("tokenizer.json", "tokenizer.json", 2203239, None),
            ("vocabulary.txt", "vocabulary.txt", 459861, None),
        ]),
    )  # fmt: skip


MODELS: dict[str, Model] = {
    m.id: m
    for m in (
        Model(
            id="nsfw-vit-tiny-384",
            purpose="Whole-frame and per-person nudity/sexual-content score",
            license="Apache-2.0",
            source="https://huggingface.co/Marqo/nsfw-image-detection-384",
            default=True,
            files=_hf("KanariKanaru/nsfw-image-detection-384-onnx", "8edc47eedf74b30fd379673bc202fe3b754b1538",
                      [("model.onnx", "model.onnx", 22450633,
                        "e9350e576608afe4b57a089ffeb0ebafa1389cdcea4882dd61df28c45f1c24d2")]),
        ),
        Model(
            id="clip-vit-b32",
            purpose="Zero-shot scene understanding: kissing, intimacy, gore versus ordinary scenes",
            license="MIT",
            source="https://huggingface.co/Xenova/clip-vit-base-patch32",
            default=True,
            needs=("onnxruntime", "tokenizers"),
            files=_hf("Xenova/clip-vit-base-patch32", "6b7c523703ae26e39be4b03774966f8571c7f523", [
                ("vision.onnx", "onnx/vision_model_int8.onnx", 88648877,
                 "0ab0c1b3ace708e539633af1744d5a95247fe4e14d3e08ff197ef82a6cb9bd93"),
                ("text.onnx", "onnx/text_model_int8.onnx", 64070791,
                 "18845f2ccc35223bb7fec403383a131154b11ac0918df25cf51986df5efd3a21"),
                ("tokenizer.json", "tokenizer.json", 2224119, None),
            ]),
        ),
        Model(
            id="dfine-nano",
            purpose="Person boxes, used to localise a finding to one person instead of the whole frame",
            license="Apache-2.0",
            source="https://huggingface.co/onnx-community/dfine_n_coco-ONNX",
            default=True,
            files=_hf("onnx-community/dfine_n_coco-ONNX", "380d2839c327efaf65dd0fe0c2c10ab7fadd5473",
                      [("model.onnx", "onnx/model.onnx", 15258358,
                        "0f684f409618ee8a822410e754a29caa817d1aa16283ce89cad936d0a48e2f35")]),
        ),
        _whisper("tiny", "d90ca5fe260221311c53c58e660288d3deb8d356", 75538270,
                 "dcb76c6586fc06cbdac6dd21f14cfd129cc4cdd9dce19bf4ffa62e59cbe6e6d1", 2249),
        _whisper("base", "ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66", 145217532,
                 "d01c3014881c9c6f3133c182f3d2887eb6ca1c789a7538c5c007196857a0a6a9", 2309),
        _whisper("small", "536b0662742c02347bc0e980a01041f333bce120", 483546902,
                 "3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671", 2370, default=True),
        _whisper("medium", "08e178d48790749d25932bbc082711ddcfdfbc4f", 1527906378,
                 "9b45e1009dcc4ab601eff815b61d80e60ce3fd8c74c1a14f4a282258286b51ae", 2257),
        Model(
            id="align-omniasr",
            purpose="Writes down Hindi and Arabic speech, and finds exact word edges in English, Arabic and Hindi",
            license="Apache-2.0",
            source="https://github.com/facebookresearch/omnilingual-asr",
            default=True,
            languages=("en", "ar", "hi"),
            files=(ModelFile(
                "model.onnx",
                "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
                "sherpa-onnx-omnilingual-asr-1600-languages-300M-ctc-v2-int8-2026-02-05.tar.bz2",
                292313120,
                "951b32409aade32bd525310bb39e9666773ba3fc611a39e817f620936d76c631",
                member="model.int8.onnx",
                extra=(("tokens.txt", "tokens.txt"),),
            ),),
        ),
        Model(
            id="align-wav2vec2",
            purpose="Exact word edges in clean English speech (smaller alternative)",
            license="Apache-2.0",
            source="https://huggingface.co/facebook/wav2vec2-base-960h",
            languages=("en",),
            files=_hf("onnx-community/wav2vec2-base-960h-ONNX", "729c1a6730fb549c20a1c73a3d3f96f11020225e", [
                ("model.onnx", "onnx/model_int8.onnx", 95212776,
                 "2aa77535eea4282df0374ff011c330e7abd84010f5d0cc079e5ed6c8ede2b6c5"),
                ("vocab.json", "vocab.json", 358, "4178db26b3c7570f6a47f14ac6a1c7b32950b8c2800fb097287e53776934f1c5"),
            ]),
        ),
        Model(
            id="nudenet-320n",
            purpose="Tight boxes around exposed body parts (optional, better localisation)",
            license="AGPL-3.0 (upstream repository; the wheel metadata says MIT)",
            source="https://github.com/notAI-tech/NudeNet",
            notice=(
                "NudeNet is published under AGPL-3.0. PureCut never bundles or enables it by default. "
                "Install it only if those terms suit your use."
            ),
            files=(ModelFile(
                "320n.onnx",
                "https://files.pythonhosted.org/packages/1c/ee/1aa02d44ba958cc77e16ff1e41a0aac5e721037db7bf62b9c9d124917f87/"
                "nudenet-3.4.2-py3-none-any.whl",
                10595223,
                "5937dbd84e5d8e5de038f08ffea5a1bb50a08475776bf2b4795914ce0eaf0331",
                member="nudenet/320n.onnx",
            ),),
        ),
    )
}  # fmt: skip


def home() -> Path:
    if os.environ.get("PURECUT_HOME"):
        return Path(os.environ["PURECUT_HOME"])
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "purecut"


def model_dir(model_id: str) -> Path:
    return home() / "models" / model_id


def get(model_id: str) -> Model:
    if model_id not in MODELS:
        raise UsageError(f"Unknown model {model_id!r}", hint="Known models: " + ", ".join(MODELS))
    return MODELS[model_id]


def installed(model_id: str) -> bool:
    d = model_dir(model_id)
    return all((d / n).is_file() for f in get(model_id).files for n in (f.name, *(x for x, _ in f.extra)))


def usable(model_id: str) -> bool:
    """Installed, and the packages that run it are there too."""
    return installed(model_id) and all(find_spec(n) for n in get(model_id).needs)


def require(model_id: str) -> Path:
    if not installed(model_id):
        m = get(model_id)
        raise MissingDependency(
            f"Model {model_id} is not installed",
            hint=f"purecut models install {model_id}   ({m.size / 1e6:.0f} MB, {m.license})",
            model=model_id,
        )
    return model_dir(model_id)


def install(model_id: str, *, accept_license: bool = False, progress: Progress = no_progress) -> Path:
    m = get(model_id)
    if m.notice and not accept_license:
        raise UsageError(m.notice, hint=f"purecut models install {model_id} --accept-license")
    d = model_dir(model_id)
    d.mkdir(parents=True, exist_ok=True)
    done = 0
    for f in m.files:
        target = d / f.name
        if not target.is_file():
            _download(f, target, lambda n: progress("models", (done + n) / m.size, f"{model_id}/{f.name}"))
        done += f.size
    progress("models", 1.0, model_id)
    return d


def _download(f: ModelFile, target: Path, tick) -> None:
    tmp = target.with_name(target.name + ".part")
    h = hashlib.sha256()
    req = urllib.request.Request(f.url, headers={"User-Agent": "purecut-model-downloader"})
    n = 0
    try:
        with urllib.request.urlopen(req, timeout=60) as res, open(tmp, "wb") as out:
            while chunk := res.read(1 << 20):
                out.write(chunk)
                h.update(chunk)
                n += len(chunk)
                tick(n)
    except OSError as e:
        tmp.unlink(missing_ok=True)
        raise PureCutError(f"Download failed for {f.name}: {e}", hint="Check the connection and run it again.") from e
    if n != f.size or (f.sha256 and h.hexdigest() != f.sha256):
        tmp.unlink(missing_ok=True)
        raise PureCutError(f"{f.name}: checksum mismatch, the download was discarded", expected=f.sha256, got=h.hexdigest())
    if f.member:
        _unpack(f, tmp, target)
        tmp.unlink()
    else:
        os.replace(tmp, target)


def _unpack(f: ModelFile, archive: Path, target: Path) -> None:
    """Copy single files out of a checked archive, in one pass. Nothing else in it is written to disk."""
    wanted = {m: target.with_name(n) for n, m in f.extra} | {f.member: target}  # the main file last: it marks the model as complete
    parts = {m: p.with_name(p.name + ".tmp") for m, p in wanted.items()}
    left = set(wanted)
    zipped = zipfile.is_zipfile(archive)
    with zipfile.ZipFile(archive) if zipped else tarfile.open(archive, "r|*") as box:
        for entry in box.infolist() if zipped else box:
            name = entry.filename if zipped else entry.name
            member = next((m for m in left if name == m or name.endswith("/" + m)), None)
            if member is None:
                continue
            with box.open(entry) if zipped else box.extractfile(entry) as src, open(parts[member], "wb") as out:
                shutil.copyfileobj(src, out, 1 << 20)
            left.discard(member)
            if not left:
                break
    if left:
        raise PureCutError(f"{', '.join(sorted(left))} is not in the downloaded archive")
    for m, path in wanted.items():
        os.replace(parts[m], path)
