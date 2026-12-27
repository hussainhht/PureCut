"""Deterministic safety rules and cross-lingual NLI verification for story cards."""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from typing import Any, Sequence

import numpy as np

from .analyzers.onnx import softmax, threads
from .core.errors import MissingDependency
from .core.lexicon import Lexicon, normalise
from .core.models import require

CHECKER_MODEL = "story-nli-mdeberta"
MIN_WORDS = 8

# Calibrated on 62 invented EN/AR/HI pairs (15+15 EN, 8+8 AR, 8+8 HI): 0/31 FP, 25/31 TP.
NLI_ENTAIL_MIN = 0.35
NLI_CONTRA_MAX = 0.25
NLI_RATIO_MIN = 0.85

_WORD_RE = re.compile(r"(?:[^\W\d_]|[\u0610-\u061a\u0640\u064b-\u065f\u0670\u0900-\u0963\u0966-\u097f\u200c\u200d])+(?:['’][^\W\d_]+)?", re.UNICODE)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!])\s+")
_QUOTES_RE = re.compile(r'["“”«»]|(?<!\w)[\'‘][^’\']{2,}[\'’](?!\w)')
_QUESTION_RE = re.compile(r"[?؟]")
_FIRST_SECOND_RE = re.compile(r"\b(?:I|me|my|mine|myself|we|us|our|ours|ourselves|you|your|yours|yourself)\b", re.IGNORECASE)
_PAST_ED_RE = re.compile(r"\b[a-z]{3,}ed\b")

# Filler words that do not carry plot meaning on their own.
_FILLERS = {
    "uh", "um", "ah", "oh", "eh", "hmm", "hm", "mhm", "mm", "huh", "hey", "hi", "hello",
    "yeah", "yes", "yep", "no", "nope", "ok", "okay", "ha", "haha", "ooh", "aah", "shh", "ugh",
    "اه", "ها", "ايه", "ام", "हाँ", "अरे", "ओह", "उफ", "हम", "हम्म",
}

# Sexual activity, nudity, bodies, beds, undressing, and visual/picture references.
_FORBIDDEN_CONTENT = re.compile(
    r"\b(?:"
    r"sex|sexual|sexually|intercourse|erotic|orgasm|aroused|seduce[ds]?|seducing|fondl\w*|caress\w*|grop\w*|"
    r"make\s+love|making\s+love|made\s+love|sleep\s+together|slept\s+together|hook\w*\s+up|"
    r"affair|intimate|intimacy|kiss|kissed|kissing|kisses|passion|passionate|passionately|lover|lovers|"
    r"moan\w*|climax|foreplay|penetrat\w*|masturbat\w*|prostitut\w*|strip|stripped|stripping|"
    r"nude|nudity|naked|topless|bare|undress\w*|unbutton\w*|take\s+off|took\s+off|taking\s+off|"
    r"underwear|lingerie|bra|panties|shirtless|unclothed|"
    r"body|bodies|breast|breasts|chest|thigh|thighs|hip|hips|lips|skin|lap|"
    r"bed|beds|bedroom|sheets|mattress|lie\s+down|lay\s+down|lying\s+down|cuddl\w*|embrac\w*|"
    r"on[\s-]screen|the\s+camera|the\s+shot|the\s+frame|the\s+picture|visual|visuals|footage|"
    r"we\s+see|was\s+shown|is\s+shown|visible|close[\s-]up"
    r")\b",
    re.IGNORECASE,
)

# Meta-commentary and editorial opinions that do not belong on a neutral story card.
_META_OR_OPINION = re.compile(
    r"\b(?:"
    r"in\s+this\s+scene|in\s+the\s+scene|this\s+scene|removed\s+scene|cut\s+scene|deleted\s+scene|"
    r"the\s+dialogue|the\s+transcript|the\s+movie|the\s+film|the\s+clip|the\s+viewer|the\s+audience|"
    r"probably|maybe|perhaps|apparently|presumably|likely|unlikely|seems?\s+to|seemed\s+to|"
    r"obviously|clearly|unfortunately|fortunately|interestingly|dramatically|emotionally|"
    r"romantic|romantically|suggestive|explicit"
    r")\b",
    re.IGNORECASE,
)

# Common irregular past-tense verbs and past modals so past-tense detection handles non-"-ed" verbs.
_PAST_IRREGULAR = {
    "was", "were", "had", "did", "said", "told", "gave", "took", "made", "went", "came", "left",
    "hid", "found", "knew", "kept", "sent", "brought", "met", "saw", "heard", "got", "put", "set",
    "held", "ran", "wrote", "spoke", "stole", "broke", "fled", "swore", "paid", "sold", "bought",
    "caught", "taught", "thought", "felt", "built", "meant", "lost", "won", "began", "chose",
    "drew", "drove", "fell", "flew", "forgot", "forgave", "froze", "grew", "hung", "led", "lent",
    "let", "lit", "quit", "read", "rode", "rang", "rose", "shot", "showed", "shut", "sang", "sank",
    "sat", "slept", "slid", "spent", "split", "spread", "stood", "struck", "swam", "threw",
    "understood", "woke", "wore", "withdrew", "would", "could", "should", "might", "became",
    "forbade", "dealt", "dug", "fed", "fought", "forgave", "hurt", "kneeled", "knelt", "laid",
    "proved", "sought", "shook", "swore", "tore", "wept",
}

# Capitalized words that are not character/place names (sentence starters, calendar words, titles).
_NON_NAMES = {
    "the", "a", "an", "they", "he", "she", "it", "one", "someone", "both", "neither", "nobody",
    "everyone", "after", "before", "during", "while", "when", "although", "because", "if", "unless",
    "until", "later", "earlier", "soon", "meanwhile", "however", "then", "there", "that", "this",
    "these", "those", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "forty", "hundred", "thousand", "million", "first", "second", "third", "another", "other",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "january", "february", "march", "april", "may", "june", "july", "august", "september",
    "october", "november", "december", "mr", "mrs", "ms", "dr", "inspector", "captain", "officer",
    "doctor", "lawyer", "judge", "police", "speaker", "man", "woman", "brother", "sister",
    "mother", "father", "son", "daughter", "husband", "wife", "friend", "witness", "guard",
    "pier", "station", "harbour", "harbor", "north", "south", "east", "west", "council",
    "english", "arabic", "hindi",
}

# Arabic and Devanagari rough transliteration tables for matching names across scripts.
_AR_TRANSLIT = {
    "ا": "a", "أ": "a", "إ": "i", "آ": "a", "ٱ": "a", "ب": "b", "ت": "t", "ث": "th", "ج": "j",
    "ح": "h", "خ": "kh", "د": "d", "ذ": "dh", "ر": "r", "ز": "z", "س": "s", "ش": "sh", "ص": "s",
    "ض": "d", "ط": "t", "ظ": "z", "ع": "a", "غ": "gh", "ف": "f", "ق": "q", "ك": "k", "ل": "l",
    "م": "m", "ن": "n", "ه": "h", "ة": "a", "و": "w", "ي": "y", "ى": "a", "ئ": "y", "ؤ": "w",
    "پ": "p", "چ": "ch", "ڤ": "v", "گ": "g",
}
_HI_TRANSLIT = {
    "अ": "a", "आ": "a", "इ": "i", "ई": "i", "उ": "u", "ऊ": "u", "ऋ": "ri", "ए": "e", "ऐ": "ai",
    "ओ": "o", "औ": "au", "ा": "a", "ि": "i", "ी": "i", "ु": "u", "ू": "u", "े": "e", "ै": "ai",
    "ो": "o", "ौ": "au", "ं": "n", "ँ": "n", "ः": "h", "्": "",
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "n", "च": "ch", "छ": "ch", "ज": "j", "झ": "jh",
    "ञ": "n", "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n", "त": "t", "थ": "th", "द": "d",
    "ध": "dh", "न": "n", "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m", "य": "y", "र": "r",
    "ल": "l", "व": "v", "श": "sh", "ष": "sh", "स": "s", "ह": "h", "क़": "q", "ख़": "kh", "ग़": "g",
    "ज़": "z", "ड़": "r", "ढ़": "rh", "फ़": "f",
}
_HI_CONS = set("कखगघङचछजझञटठडढणतथदधनपफबभमयरलवशषसह")
_HI_MATRA = set("ािीुूेैोौ्")


def meaningful_word_count(lines: Sequence[dict]) -> int:
    """Count words of 2+ letters in the removed lines, ignoring pure filler interjections."""
    n = 0
    for ln in lines:
        for m in _WORD_RE.finditer(ln.get("text", "")):
            w = normalise(m.group())
            if len(w) >= 2 and w not in _FILLERS:
                n += 1
    return n


def is_english_only(text: str) -> bool:
    """True when every letter in text belongs to the Latin script."""
    has_latin = False
    for ch in text:
        if unicodedata.category(ch).startswith("L"):
            name = unicodedata.name(ch, "")
            if "LATIN" not in name:
                return False
            has_latin = True
    return has_latin


def _has_past_tense(text: str) -> bool:
    low = text.lower()
    if _PAST_ED_RE.search(low):
        return True
    words = {w.strip("'’") for w in _WORD_RE.findall(low)}
    return bool(words & _PAST_IRREGULAR)


def _transliterate(word: str) -> str:
    """Rough Latin spelling for Arabic or Devanagari words, used only to match proper names."""
    out: list[str] = []
    if any("\u0600" <= c <= "\u06ff" for c in word):
        for c in word:
            if c in _AR_TRANSLIT:
                out.append(_AR_TRANSLIT[c])
        return "".join(out)
    if any("\u0900" <= c <= "\u097f" for c in word):
        chars = list(word.replace("\u093c", ""))  # drop nukta
        for i, c in enumerate(chars):
            if c in _HI_TRANSLIT:
                out.append(_HI_TRANSLIT[c])
                # Devanagari consonants carry an inherent 'a' unless followed by a vowel sign or halant.
                nxt = chars[i + 1] if i + 1 < len(chars) else ""
                if c in _HI_CONS and nxt and nxt not in _HI_MATRA:
                    out.append("a")
        return "".join(out)
    return normalise(word)


def _skeleton(word: str) -> str:
    """Consonant skeleton that collapses common Latin/Arabic/Hindi spelling variants (Tariq/Tarek, Seema/Sima)."""
    s = normalise(word).replace("'", "")
    for a, b in (("ph", "f"), ("kh", "k"), ("gh", "g"), ("dh", "d"), ("th", "t"), ("ch", "c"), ("sh", "s"), ("ck", "k")):
        s = s.replace(a, b)
    s = s.translate(str.maketrans({"q": "k", "c": "k", "w": "v", "z": "s", "y": "i"}))
    s = re.sub(r"[aeiouh]", "", s)
    return re.sub(r"(.)\1+", r"\1", s)


def _edit_dist_le1(a: str, b: str) -> bool:
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) > len(b):
        a, b = b, a
    i = j = diffs = 0
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            i += 1
            j += 1
        else:
            diffs += 1
            if diffs > 1:
                return False
            if len(a) == len(b):
                i += 1
            j += 1
    return True


def _source_tokens(lines: Sequence[dict]) -> tuple[set[str], set[str]]:
    """Normalised Latin forms and consonant skeletons of every token in the removed lines."""
    forms: set[str] = set()
    skels: set[str] = set()
    for ln in lines:
        for m in _WORD_RE.finditer(ln.get("text", "")):
            raw = m.group()
            lat = _transliterate(raw)
            if lat:
                forms.add(lat)
                sk = _skeleton(lat)
                if len(sk) >= 2:
                    skels.add(sk)
                # Arabic definite article 'al-' / 'el-' prefix: الإسكندرية -> skndr
                if len(raw) > 3 and raw.startswith("ال"):
                    sub = _transliterate(raw[2:])
                    forms.add(sub)
                    if len(_skeleton(sub)) >= 2:
                        skels.add(_skeleton(sub))
    return forms, skels


# Common English words that may start a sentence capitalised without being proper names.
_SENTENCE_START_OK = {
    "plans", "plan", "money", "funds", "cash", "papers", "files", "documents", "records", "keys",
    "crates", "boxes", "goods", "cargo", "authorities", "officials", "officers", "guards", "men",
    "women", "people", "guests", "friends", "family", "relatives", "enemies", "rivals", "agents",
    "suspects", "partners", "news", "word", "evidence", "proof", "letters", "messages", "warnings",
    "threats", "promises", "secrets", "debts", "deals", "agreements", "arrangements", "meetings",
    "travel", "escape", "departure", "arrival", "danger", "trouble", "safety", "help", "medicine",
    "surgery", "weapons", "passports", "contracts", "deeds", "ledgers", "safes", "lockers", "tunnels",
    "bridges", "ships", "trains", "trucks", "cars", "flights", "ferries", "ports", "warehouses",
    "offices", "banks", "embassies", "trials", "hearings", "companies", "homes", "houses", "rooms",
    "night", "morning", "evening", "dawn", "dusk", "midnight", "noon", "today", "tomorrow", "yesterday",
    "tonight", "anyone", "nothing", "everything", "several", "many", "few", "most", "some", "all",
    "no", "none", "each", "every", "more", "only", "just", "even", "still", "also", "already", "once",
    "since", "though", "despite", "instead", "finally", "eventually", "suddenly", "quietly", "secretly",
}


def unknown_names(text: str, lines: Sequence[dict]) -> list[str]:
    """Proper-name candidates in card text that do not appear in the removed lines."""
    forms, skels = _source_tokens(lines)
    found: list[str] = []
    for sent in _SENTENCE_SPLIT.split(text.strip()):
        words = _WORD_RE.findall(sent)
        for idx, tok in enumerate(words):
            base = tok.removesuffix("'s").removesuffix("’s")
            if len(base) < 2 or not base[0].isupper() or base.isupper():
                continue
            low = normalise(base)
            if low in _NON_NAMES or (idx == 0 and low in _SENTENCE_START_OK):
                continue
            if _name_matches(low, forms, skels):
                continue
            if base not in found:
                found.append(base)
    return found


def _name_matches(name: str, forms: set[str], skels: set[str]) -> bool:
    if name in forms:
        return True
    if len(name) >= 5 and any(_edit_dist_le1(name, f) for f in forms if abs(len(f) - len(name)) <= 1):
        return True
    sk = _skeleton(name)
    if len(sk) >= 2 and sk in skels:
        return True
    if len(sk) >= 4 and any(sk in s or s in sk for s in skels if len(s) >= 4):
        return True
    return False


def check_card(card: dict, scene: Any, lexicon: Lexicon, max_words: int = 45) -> list[str]:
    """Deterministic safety and policy checks for one story_card item. Returns refusal reasons."""
    reasons: list[str] = []
    has_text, has_none = "text" in card, "none" in card
    if has_text and has_none:
        return ["card cannot contain both 'text' and 'none'"]
    if not has_text and not has_none:
        return ["card must contain either 'text' or 'none'"]

    if has_none:
        reason = str(card.get("none") or "").strip()
        if len(reason) < 3:
            reasons.append("none reason is too short")
        elif not is_english_only(reason):
            reasons.append("none reason must be in English")
        if lexicon.scan(reason):
            reasons.append("none reason contains profanity")
        return reasons

    text = str(card.get("text") or "").strip()
    if not text:
        return ["card text is empty"]

    if card.get("language", "en") != "en":
        reasons.append("card language must be English ('en')")
    if not is_english_only(text):
        reasons.append("card contains non-English text")

    words = text.split()
    if len(words) < MIN_WORDS:
        reasons.append(f"card is too short ({len(words)} words, minimum is {MIN_WORDS})")
    if len(words) > max_words:
        reasons.append(f"card is too long ({len(words)} words, maximum is {max_words})")

    valid_ids = {ln["id"] for ln in scene.lines if ln.get("id")}
    grounded = card.get("grounded_in")
    if not isinstance(grounded, list) or not grounded:
        reasons.append("card must cite at least one supporting line id in grounded_in")
    else:
        bad_ids = [i for i in grounded if not isinstance(i, str) or i not in valid_ids]
        if bad_ids:
            reasons.append(f"card cites line id(s) outside the removed scene: {', '.join(map(str, bad_ids))}")

    if _QUOTES_RE.search(text):
        reasons.append("card must not contain quotations")
    if _QUESTION_RE.search(text):
        reasons.append("card must not contain questions")

    hits = lexicon.scan(text)
    if hits:
        reasons.append("card contains profanity")

    bad_content = _FORBIDDEN_CONTENT.findall(text)
    if bad_content:
        seen = ", ".join(sorted({w.lower() for w in bad_content}))
        reasons.append(f"card mentions forbidden intimate, body, or visual terms ({seen})")

    meta = _META_OR_OPINION.findall(text)
    if meta:
        seen = ", ".join(sorted({w.lower() for w in meta}))
        reasons.append(f"card contains meta-commentary or opinion ({seen})")

    if _FIRST_SECOND_RE.search(text):
        reasons.append("card uses first- or second-person speech instead of neutral third-person past tense")
    elif not _has_past_tense(text):
        reasons.append("card must be written in the past tense")

    missing = unknown_names(text, scene.lines)
    if missing:
        reasons.append(f"card uses name(s) not in the removed lines ({', '.join(missing)}); replace with he/she/they or remove")

    return reasons


# --- cross-lingual NLI faithfulness verifier ---


@lru_cache(maxsize=1)
def _nli_runtime():
    """Loaded mDeBERTa-v3 ONNX session and tokenizer, cached once per process."""
    path = require(CHECKER_MODEL)
    try:
        import onnxruntime as ort
        from tokenizers import Tokenizer
    except ImportError:
        raise MissingDependency("onnxruntime and tokenizers are required for story checking", hint='pip install "purecut[vision]"') from None
    ort.set_default_logger_severity(3)
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = threads()
    opt.add_session_config_entry("session.intra_op_allow_spinning", "0")
    sess = ort.InferenceSession(str(path / "model.onnx"), opt, providers=["CPUExecutionProvider"])
    tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    tok.enable_truncation(max_length=512, strategy="only_first")
    return sess, tok


class NliChecker:
    """SummaC-style sentence-level cross-lingual NLI checker using mDeBERTa-v3-base-mnli-xnli."""

    id = CHECKER_MODEL

    def __init__(self, entail_min: float = NLI_ENTAIL_MIN, contra_max: float = NLI_CONTRA_MAX, ratio_min: float = NLI_RATIO_MIN):
        self.entail_min = entail_min
        self.contra_max = contra_max
        self.ratio_min = ratio_min

    def score(self, premise: str, hypothesis: str) -> tuple[float, float, float]:
        """Return (entailment, neutral, contradiction) probabilities for (premise, hypothesis)."""
        sess, tok = _nli_runtime()
        enc = tok.encode(premise, hypothesis)
        logits = sess.run(None, {
            "input_ids": np.array([enc.ids], dtype=np.int64),
            "attention_mask": np.array([enc.attention_mask], dtype=np.int64),
        })[0][0]
        probs = softmax(logits)
        return float(probs[0]), float(probs[1]), float(probs[2])

    def _supported(self, premises: Sequence[str], hypothesis: str) -> tuple[bool, float, float]:
        """Check hypothesis against each premise individually and against their concatenation."""
        cands = [p.strip() for p in premises if p and p.strip()]
        if not cands:
            return False, 0.0, 1.0
        trials = list(cands)
        if len(cands) > 1:
            trials.append(" ".join(cands))
        scores = [self.score(p, hypothesis) for p in trials]
        ent, _, con = max(scores, key=lambda x: x[0])
        ratio = ent / (ent + con + 1e-9)
        ok = ent >= self.entail_min and con <= self.contra_max and ratio >= self.ratio_min
        return ok, ent, con

    def check(self, facts: Sequence[dict], card_text: str, scene: Any) -> list[str]:
        """Verify every extracted fact against its cited lines and every card sentence against all cited lines."""
        by_id = {ln["id"]: ln.get("text", "") for ln in scene.lines if ln.get("id")}
        reasons: list[str] = []
        all_cited_ids: list[str] = []
        for item in facts:
            fact = str(item.get("fact") or "").strip()
            ids = [i for i in item.get("line_ids", []) if i in by_id]
            all_cited_ids += [i for i in ids if i not in all_cited_ids]
            ok, ent, con = self._supported([by_id[i] for i in ids], fact)
            if not ok:
                reasons.append(f"fact not supported by cited lines {ids} (entail={ent:.2f}, contra={con:.2f}): {fact}")

        cited_texts = [by_id[i] for i in all_cited_ids]
        for sent in (s.strip() for s in _SENTENCE_SPLIT.split(card_text.strip()) if s.strip()):
            ok, ent, con = self._supported(cited_texts, sent)
            if not ok:
                reasons.append(f"card sentence not supported by cited lines (entail={ent:.2f}, contra={con:.2f}): {sent}")
        return reasons
