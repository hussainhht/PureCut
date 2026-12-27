"""Profanity detection in text, for transcripts and subtitles alike.

Works on whole sentences, not isolated words, so a word with an innocent meaning is judged by
its neighbours, and returns character spans so only the offending word is ever edited.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Iterator

DATA = Path(__file__).resolve().parent.parent / "lexicon"
FILES = {"en": "en.json", "ar": "ar.json", "ar-latn": "ar-latn.json", "hi": "hi.json", "hi-latn": "hi-latn.json"}

SCORE_STRONG = 0.97
SCORE_CONTEXT = 0.86
SCORE_UNSURE = 0.5

_ARABIC = re.compile(r"[\u0600-\u06ff\u0750-\u077f\ufb50-\ufdff\ufe70-\ufeff]")
_DEVANAGARI = re.compile(r"[\u0900-\u0963\u0966-\u097f]")
_NASAL = re.compile(r"[ङञणनम]\u094d(?=[क-ह])")  # रण्डी and रंडी are the same word
_MARKS = re.compile(r"[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed\u0640\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]")
_AR_MAP = str.maketrans(
    {"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ی": "ي", "ة": "ه", "ۀ": "ه", "ؤ": "و", "ئ": "ي",
     "گ": "ك", "ک": "ك", "چ": "ج", "پ": "ب", "ڤ": "ف", "ڨ": "ق", "ژ": "ز"}
)  # fmt: skip
_LEET = str.maketrans({"@": "a", "$": "s", "0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "!": "i", "+": "t"})
_TOKEN = re.compile(r"[\w*@$#!%&+\u0610-\u061a\u0640\u064b-\u065f\u0670\u0900-\u0963\u0966-\u097f\u200c\u200d]+(?:['’][^\W\d_]+)*")
_SPELLED = re.compile(r"(?<![\w])(?:[^\W\d_][ .\-_*]){2,}[^\W\d_](?![\w])")
_SENTENCE = re.compile(r"[.!?؟\n؛;:…।॥]+|--+|—")
_LITERAL_PAIRS = {"wetback", "wetbacks", "redskin", "redskins"}  # innocent when written as two words
_RUN = re.compile(r"(.)\1{2,}")


def is_arabic(text: str) -> bool:
    return bool(_ARABIC.search(text))


def normalise(token: str) -> str:
    """Canonical spelling: case, width, diacritics, tatweel and letter variants removed."""
    t = unicodedata.normalize("NFKC", token).casefold().replace("’", "'")
    t = _MARKS.sub("", t)
    if is_arabic(t):
        return t.translate(_AR_MAP)
    if _DEVANAGARI.search(t):  # vowel signs are marks too, so only the nukta goes
        t = unicodedata.normalize("NFD", t).replace("\u093c", "").replace("\u0901", "\u0902")
        return _NASAL.sub("\u0902", t)
    return "".join(c for c in unicodedata.normalize("NFD", t) if unicodedata.category(c) != "Mn")


def variants(token: str) -> list[str]:
    """Spellings to try, most literal first: as written, de-leeted, elongations collapsed."""
    base = normalise(token)
    seeds = [base]
    if any(c.isalpha() for c in base) and re.search(r"[@$0-9!+]", base) and not is_arabic(base):
        seeds.append(base.translate(_LEET))
    out: list[str] = []
    for s in seeds:
        for v in (s, _RUN.sub(r"\1\1", s), _RUN.sub(r"\1", s)):
            v = v.strip("!#%&+-_")
            for w in (v, v.rstrip("'"), v[:-2] if v.endswith("'s") else v):
                if w and w not in out:
                    out.append(w)
    return out


@dataclass(frozen=True)
class Entry:
    id: str
    lang: str
    forms: tuple[str, ...]
    mode: str
    category: str
    strong: bool
    default: str  # for context words: "flag" or "ignore"
    cue: tuple[re.Pattern, ...]
    deny: tuple[re.Pattern, ...]


@dataclass(frozen=True)
class Hit:
    start: int  # character span in the scanned text
    end: int
    text: str
    entry: str
    lang: str
    category: str
    certainty: str  # strong | context | unsure
    score: float

    @property
    def masked(self) -> str:
        """Safe to log: first character and length only."""
        return f"{self.text[:1]}{'*' * max(2, len(self.text) - 1)}"


class Lexicon:
    def __init__(self, languages: Iterable[str] = ("en", "ar", "ar-latn", "hi", "hi-latn"), terms: Iterable[str] = ()):
        self.languages = tuple(languages)
        self.words: dict[str, Entry] = {}
        self.phrases: dict[str, list[tuple[tuple[str, ...], Entry]]] = {}
        self.infix: list[tuple[str, Entry]] = []
        self.exact_ok: set[str] = set()  # exception words
        self.phrase_ok: list[tuple[str, ...]] = []
        self.maskable: list[tuple[str, Entry]] = []
        self.versions: dict[str, str] = {}
        self.ar_prefixes: tuple[str, ...] = ()
        self.ar_suffixes: tuple[str, ...] = ()
        for lang in self.languages:
            if lang not in FILES:
                raise ValueError(f"No lexicon for language {lang!r}; available: {', '.join(FILES)}")
            self._load(json.loads((DATA / FILES[lang]).read_text(encoding="utf-8")), lang)
        if terms:
            self._load({"entries": [{"f": [t], "c": "custom"} for t in terms]}, "user", prefix="user")

    def _load(self, data: dict, lang: str, prefix: str = "") -> None:
        self.versions[prefix or lang] = data.get("version", "0")
        suffixes = data.get("suffixes", [])
        if lang == "ar" and not prefix:
            self.ar_prefixes = tuple(data["prefixes"])
            self.ar_suffixes = tuple(data["suffixes"])
        for n, raw in enumerate(data["entries"]):
            entry = Entry(
                id=f"{prefix or lang}.{n:03d}",
                lang=lang,
                forms=tuple(raw["f"]),
                mode=raw.get("m", "word"),
                category=raw.get("c", "obscenity"),
                strong=raw.get("k", "strong") == "strong",
                default=raw.get("d", "flag"),
                cue=tuple(re.compile(p) for p in raw.get("cue", [])),
                deny=tuple(re.compile(p) for p in raw.get("not", [])),
            )
            for x in raw.get("x", []):
                parts = tuple(normalise(p) for p in x.split())
                self.exact_ok.add(parts[0]) if len(parts) == 1 else self.phrase_ok.append(parts)
            for form in entry.forms:
                parts = tuple(normalise(p) for p in form.split())
                if len(parts) > 1 or entry.mode == "phrase":
                    self.phrases.setdefault(parts[0], []).append((parts, entry))
                    continue
                form = parts[0]
                if entry.mode == "infix":
                    self.infix.append((form, entry))
                    continue
                for w in self._expand(form, raw, suffixes, lang):
                    self.words.setdefault(w, entry)
                if entry.strong and lang == "en" and 3 <= len(form) <= 12:
                    self.maskable.append((form, entry))
        for lst in self.phrases.values():
            lst.sort(key=lambda p: -len(p[0]))

    def _expand(self, form: str, raw: dict, suffixes: list[str], lang: str) -> Iterable[str]:
        yield form
        if raw.get("m") == "stem":
            for s in suffixes:
                yield form + s
                if form[-1:] == "e" and s[:1] in "ie":
                    yield form[:-1] + s
        if lang == "ar":
            tails = [form]
            if raw.get("s"):
                tails += [form + s for s in self.ar_suffixes]
                if form.endswith("ه"):  # ta marbuta opens before a suffix: قحبه -> قحبتك
                    tails += [form[:-1] + "ت" + s for s in self.ar_suffixes]
            yield from tails
            for p in self.ar_prefixes:
                if len(p) == 1 and (len(form) < 5 or not raw.get("p")):
                    continue
                for t in tails:
                    yield p + t

    # --- scanning ---

    def scan(self, text: str) -> list[Hit]:
        toks = [(m.start(), m.end(), m.group()) for m in _TOKEN.finditer(text)]
        if not toks:
            return []
        bounds = [m.start() for m in _SENTENCE.finditer(text)]
        sent = [sum(b <= s for b in bounds) for s, _, _ in toks] if len(bounds) < 400 else [0] * len(toks)
        forms = [variants(t) for _, _, t in toks]
        base = [f[0] if f else "" for f in forms]
        hits: list[Hit] = []
        used: set[int] = set()

        def add(i: int, j: int, entry: Entry, certainty: str, score: float) -> None:
            s, e = self._compound(text, toks[i][0], toks[j][1])
            e = len(text[:e].rstrip("!?&+-_%")) if text[e - 1 : e] in "!&+-_%" else e
            hits.append(Hit(s, e, text[s:e], entry.id, entry.lang, entry.category, certainty, score))
            used.update(range(i, j + 1))

        def judge(i: int, j: int, entry: Entry) -> tuple[str, float] | None:
            """How sure the words i..j are meant badly here, None when they are not."""
            if entry.strong and not entry.deny:
                return "strong", SCORE_STRONG
            left = " ".join(base[k] for k in range(max(0, i - 6), i) if sent[k] == sent[i])
            right = " ".join(base[k] for k in range(j + 1, min(len(toks), j + 5)) if sent[k] == sent[i])
            if any(p.search(left) or p.search(right) for p in entry.deny):
                return None
            if entry.strong:
                return "strong", SCORE_STRONG
            if any(p.search(left) or p.search(right) for p in entry.cue):
                return "context", SCORE_CONTEXT
            return ("unsure", SCORE_UNSURE) if entry.default == "flag" else None

        i = 0
        while i < len(toks):
            step = 1
            for n, entry in self._phrases_at(forms, sent, i):
                sure = judge(i, i + n - 1, entry)
                if sure:
                    add(i, i + n - 1, entry, *sure)
                    step = n
                    break
            i += step
        for i in range(len(toks) - 1):  # towel-head, gang bang: split compounds
            if i in used or i + 1 in used or not text[toks[i][1] : toks[i + 1][0]].strip(" -") == "":
                continue
            joined = base[i] + base[i + 1]
            entry = self.words.get(joined) if len(joined) >= 7 and joined not in _LITERAL_PAIRS else None
            if entry and entry.strong and entry.lang == "en" and entry.category != "insult":
                add(i, i + 1, entry, "strong", SCORE_STRONG)
        for i in range(len(toks)):
            if i in used or self._excepted(base, i):
                continue
            entry = self._word(forms[i])
            if entry is None:
                continue
            sure = judge(i, i, entry)
            if sure:
                add(i, i, entry, *sure)
        taken = [(h.start, h.end) for h in hits]
        for m in _SPELLED.finditer(text):  # f.u.c.k / f u c k
            if any(m.start() < e and s < m.end() for s, e in taken):
                continue
            joined = normalise(re.sub(r"[ .\-_*]", "", m.group()))
            entry = self.words.get(joined)
            if entry and entry.strong and len(joined) >= 3:
                hits.append(Hit(m.start(), m.end(), m.group(), entry.id, entry.lang, entry.category, "strong", SCORE_STRONG))
        return sorted(hits, key=lambda h: h.start)

    @staticmethod
    def _compound(text: str, s: int, e: int) -> tuple[int, int]:
        """Grow over a hyphenated compound so no recognisable half is left behind."""
        while s >= 2 and text[s - 1] == "-" and text[s - 2].isalpha():
            s -= 1
            while s > 0 and (text[s - 1].isalpha() or text[s - 1] == "'"):
                s -= 1
        while e + 1 < len(text) and text[e] == "-" and text[e + 1].isalpha():
            e += 1
            while e < len(text) and text[e].isalpha():
                e += 1
        return s, e

    def _word(self, forms: list[str]) -> Entry | None:
        for f in forms:
            if f in self.exact_ok:
                return None
            if f in self.words:
                return self.words[f]
        for f in forms:
            for part, entry in self.infix:
                if part in f:
                    return entry
            if "*" in f and f[:1].isalpha():
                hit = self._masked_form(f)
                if hit:
                    return hit
        return None

    def _masked_form(self, token: str) -> Entry | None:
        """f***, sh*t, b***h: already half-censored text still names the word."""
        if len(token) < 3 or token.count("*") == len(token):
            return None
        pattern = re.compile("^" + re.escape(token).replace(r"\*", "[a-z]") + "$")
        for form, entry in self.maskable:
            if abs(len(form) - len(token)) <= 3 and any(
                pattern.match(form + s) for s in ("", "s", "ed", "er", "ing", "in", "y", "ty")
            ):
                return entry
        return None

    def _phrases_at(self, forms: list[list[str]], sent: list[int], i: int) -> Iterator[tuple[int, Entry]]:
        for first in forms[i]:
            for key in (first, first[2:] if first.startswith("ال") else first, first[1:] if first[:1] == "و" else first):
                for parts, entry in self.phrases.get(key, ()):
                    n = len(parts)
                    if i + n <= len(forms) and sent[i] == sent[i + n - 1]:
                        if all(self._same(parts[k], forms[i + k]) for k in range(1, n)):
                            yield n, entry

    @staticmethod
    def _same(want: str, have: list[str]) -> bool:
        return want in have

    def _excepted(self, base: list[str], i: int) -> bool:
        for parts in self.phrase_ok:
            for off in range(len(parts)):
                j = i - off
                if j >= 0 and tuple(base[j : j + len(parts)]) == parts:
                    return True
        return False

    def mask(self, text: str, replacement: str = "***", min_score: float = 0.0) -> tuple[str, list[Hit]]:
        """Text with every hit replaced. The replacement length never hints at the word."""
        hits = [h for h in self.scan(text) if h.score >= min_score]
        out, pos = [], 0
        for h in hits:
            if h.start < pos:
                continue
            out += [text[pos : h.start], replacement]
            pos = h.end
        out.append(text[pos:])
        return "".join(out), hits

    def scan_words(self, words: list[str]) -> list[tuple[int, int, Hit]]:
        """Hits as inclusive word-index ranges, for time-stamped transcripts."""
        text, spans, pos = [], [], 0
        for w in words:
            w = w.strip()
            spans.append((pos, pos + len(w)))
            text.append(w)
            pos += len(w) + 1
        out = []
        for h in self.scan(" ".join(text)):
            idx = [k for k, (s, e) in enumerate(spans) if s < h.end and h.start < e]
            if idx:
                out.append((idx[0], idx[-1], h))
        return out


@lru_cache(maxsize=8)
def get_lexicon(languages: tuple[str, ...] = ("en", "ar", "ar-latn", "hi", "hi-latn"), terms: tuple[str, ...] = ()) -> Lexicon:
    return Lexicon(languages, terms)
