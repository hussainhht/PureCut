import re

import pytest

from purecut.core.lexicon import Lexicon, normalise

LEX = Lexicon()


def found(text):
    return [h.text for h in LEX.scan(text)]


@pytest.mark.parametrize(
    "text,expected",
    [
        ("What the fuck is this?", ["fuck"]),
        ("You motherfucking liar", ["motherfucking"]),
        ("That's bullshit!", ["bullshit"]),
        ("mother-fucker", ["mother-fucker"]),
        ("fuuuuuck me", ["fuuuuuck"]),
        ("sh1t happens, a$$hole", ["sh1t", "a$$hole"]),
        ("Oh f*** you", ["f***"]),
        ("Such a b**ch", ["b**ch"]),
        ("f.u.c.k off", ["f.u.c.k"]),
        ("You son of a bitch.", ["son of a bitch"]),
        ("You dumb idiot", ["dumb", "idiot"]),
        ("Go to hell, damn it", ["Go to hell", "damn"]),
        ("Shut up, you pig!", ["pig"]),
        ("a gang bang, towel-head", ["gang bang", "towel-head"]),
    ],
)
def test_english_hits(text, expected):
    assert found(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "We need to assess the assassin's class passage in Scunthorpe.",
        "Fukushima and Matsushita sell shiitake and cockpits in Sussex.",
        "The dog chased the pig past the farm.",
        "Uncle Dick arrived in Essex with a cocktail and a peacock.",
        "He graduated magna cum laude.",
        "The pack ass carried water.",
        "Hello Nick, nice analysis of the title and the arsenal.",
        "There is a chink in the armour.",
        "Therapist, grapefruit, button, constitution, document, circumstance.",
        "The tennis balls and golf balls were mixed nuts.",
        "His back was a wet back, and his red skin burned.",
        "The bandage soaked up the blood; suck the venom out.",
    ],
)
def test_english_innocent(text):
    assert found(text) == []


@pytest.mark.parametrize(
    "text,expected",
    [
        ("يا كلب", ["يا كلب"]),
        ("يا ابن الكلب تعال", ["ابن الكلب"]),
        ("كُسّ أمّك", ["كُسّ أمّك"]),
        ("شو هالخرا", ["هالخرا"]),
        ("إنت شرموطة", ["شرموطة"]),
        ("والشرموطة راحت", ["والشرموطة"]),
        ("گحبة", ["گحبة"]),
        ("ينعل أبوك", ["ينعل أبوك"]),
        ("أيها الوغد الحقير", ["الوغد", "الحقير"]),
        ("اللعنة!", ["اللعنة"]),
        ("أنت حمار", ["أنت حمار"]),
        ("كسمك يا متناك", ["كسمك", "متناك"]),
        ("شـــرمـــوطة", ["شـــرمـــوطة"]),
        ("بوس طيزو", ["طيزو"]),
        ("هالزب الكس", ["هالزب", "الكس"]),
    ],
)
def test_arabic_hits(text, expected):
    assert found(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "الأستاذ فخري كسر الكأس وكسب المباراة",  # Fakhri, broke, won
        "إيريك وإيرين سافرا إلى إيران",  # Eric, Irene, Iran
        "أبلة نادية ومرة أخرى في الآخرة",  # Miss Nadia, once again, afterlife
        "هذا الكلب جميل والحمار في الحقل",  # this dog is nice, the donkey is in the field
        "وصل الجندي بزي رسمي وقدم الزبيب للزبون",  # in uniform, raisins, customer
        "حافظ على بنيك وكن فخورا",  # look after your sons
        "كسول ولكن مكسب كبير فخرا لنا",
        "نيكولا ونيكول أصدقاء",
        "القائد خول له الصلاحيات المخولة",
        "خولة تحب الزامل اليمني",
    ],
)
def test_arabic_innocent(text):
    assert found(text) == []


def test_arabizi():
    assert found("ya kalb kosomak") == ["ya kalb", "kosomak"]
    assert found("enta 3ars, a7a") == ["3ars", "a7a"]


def test_uncertain_words_are_marked_not_hidden():
    hit = LEX.scan("Nice to meet you Dick, sorry about the prick.")
    assert {h.certainty for h in hit} == {"unsure"}
    assert LEX.scan("Don't be such a dick")[0].certainty == "context"


def test_mask_leaves_neighbours_and_hides_length():
    text, hits = LEX.mask("Get the fucking car, John!")
    assert text == "Get the *** car, John!"
    assert len(hits) == 1
    assert LEX.mask("يا ابن الكلب اذهب")[0] == "يا *** اذهب"
    assert "uck" not in hits[0].masked


def test_masking_is_idempotent():
    once, _ = LEX.mask("You fucking son of a bitch, يا شرموطة")
    twice, hits = LEX.mask(once)
    assert once == twice and hits == []


def test_word_indices_for_transcripts():
    words = [" You", " son", " of", " a", " bitch,", " get", " out."]
    assert [(a, b) for a, b, _ in LEX.scan_words(words)] == [(1, 4)]


def test_normalise_arabic():
    assert normalise("أُمّةٌ") == "امه"
    assert not re.search(r"[\u064b-\u065f]", normalise("شَرْمُوطَة"))


def test_custom_terms():
    lex = Lexicon(terms=["zorblat", "go frob yourself"])
    assert lex.mask("You ZORBLAT, go frob yourself now!")[0] == "You ***, *** now!"
    assert not Lexicon().scan("You zorblat")


HINDI_YES = [
    ("तू एक चूतिया है।", 1), ("साला कुत्ता!", 1), ("उस रण्डी को मार डालो", 1), ("कमीने, रुक जा", 1), ("हरामज़ादे!", 1), ("भाड़ में जाओ", 1),
    ("तेरी माँ की आँख", 1), ("हराम की औलाद", 1), ("मादरचोद", 1), ("वह वेश्या थी", 1), ("अबे साले चुप", 1), ("यह नाजायज़ बेटा है", 1),
    ("हराम की पैदाइश तो हो तुम", 1), ("मेरी बात सुन लो हराम के", 1),
    ("yeh saala kutta hai", 1), ("tu randi hai", 1), ("bhosdike", 1),
]
HINDI_NO = [
    "लंदन और लंडन एक ही शहर हैं", "धियो यो नः प्रचोदयात्", "यह रानी का साला है", "पिछले साले की बात नहीं, दो साल पहले", "कुत्ते को खाना दो", "गांडीव अर्जुन का धनुष था",
    "कमीशन मिला", "वह मेरे साले हैं", "उसने छक्का मारा", "राजा हाथ देखना चाहता है", "हम यहां से जाएंगे", "Randi moved to Lund", "la sala es grande", "The gand is here",
    "जानवर भाग गया", "नाजायज़ फायदा मत उठाओ", "हराम की कमाई मत खाओ", "यह हराम का पैसा है",
]


@pytest.mark.parametrize("text,n", HINDI_YES)
def test_hindi_profanity(text, n):
    hits = LEX.scan(text)
    assert len(hits) == n, [h.masked for h in hits]
    assert all(h.lang.startswith("hi") for h in hits)


@pytest.mark.parametrize("text", HINDI_NO)
def test_innocent_hindi(text):
    assert LEX.scan(text) == []


def test_context_rules_apply_to_phrases():
    (sure,), (maybe,) = LEX.scan("हराम के, तू"), LEX.scan("वह हराम के रास्ते पर है")
    assert sure.certainty in ("context", "unsure") and maybe.certainty == "unsure"
    assert LEX.scan("हराम के पैसे") == []


def test_hindi_word_span_covers_vowel_signs_and_nukta():
    text = "अरे हरामज़ादी, सुन"
    masked, _ = LEX.mask(text)
    assert masked == "अरे ***, सुन"
