import pysubs2

from purecut import demo
from purecut.core.lexicon import get_lexicon
from purecut.core.timeline import CardItem, SourceItem, Timeline
from purecut.editors.subtitles import card_ass, edit, load_file, mask_text, save, scan

LEX = get_lexicon()
SAME = Timeline([SourceItem(0, 100, 0, 2400)], 100)


def test_masking_keeps_markup_and_text():
    out, hits = mask_text(r"{\an8}What the <i>fuck</i> is\Nthat?", LEX)
    assert out == r"{\an8}What the <i>***</i> is\Nthat?" and len(hits) == 1
    out, hits = mask_text("sh<i>it</i> happens", LEX)  # a tag inside the word does not hide it
    assert "sh" not in out and "it</i>" not in out and "happens" in out and hits
    assert mask_text("Good morning.", LEX) == ("Good morning.", [])


def test_arabic_legacy_encoding_and_masking(tmp_path):
    p = tmp_path / "m.ar.srt"
    p.write_bytes("1\n00:00:01,000 --> 00:00:02,000\nيا كلب اخرج من هنا\n\n2\n00:00:03,000 --> 00:00:04,000\nصباح الخير يا صديقي\n".encode("cp1256"))
    f = load_file(p)
    assert f.encoding == "cp1256" and f.language == "ar"
    subs, res = edit(f, SAME, LEX)
    assert res.masked == 1 and "كلب" not in subs[0].text and "اخرج من هنا" in subs[0].text and subs[1].text == "صباح الخير يا صديقي"
    save(subs, tmp_path / "out.srt")
    assert "***" in (tmp_path / "out.srt").read_text(encoding="utf-8")


def test_cues_follow_cuts_and_cards(tmp_path):
    p = demo.make_subtitles(tmp_path / "a.en.srt", [(1, 2, "one"), (9, 12, "across the cut"), (13, 14, "gone"), (19.9, 22, "tail"), (30, 31, "last")])
    tl = Timeline([SourceItem(0, 10, 0, 240), CardItem(4, "x", "d1", at=10), SourceItem(20, 100, 480, 2400)], 100)
    subs, res = edit(load_file(p), tl, LEX)
    got = [(round(e.start / 1000, 2), round(e.end / 1000, 2), e.plaintext) for e in subs]
    assert got == [(1, 2, "one"), (9, 10, "across the cut"), (14, 16, "tail"), (24, 25, "last")]
    assert res.removed == 1


def test_scan_reports_hits_without_leaking(tmp_path):
    p = demo.make_subtitles(tmp_path / "a.srt", [(1, 2, "Holy shit!"), (3, 4, "Hello")])
    rows = scan(load_file(p), LEX)
    assert len(rows) == 1 and "shit" not in rows[0][2][0].masked


def test_ass_round_trip_and_card(tmp_path):
    subs = pysubs2.SSAFile()
    subs.styles["Fancy"] = pysubs2.SSAStyle(fontname="Arial", fontsize=33)
    subs.append(pysubs2.SSAEvent(1000, 2000, r"{\pos(10,10)}bullshit", style="Fancy"))
    subs.append(pysubs2.SSAEvent(1000, 2000, r"{\p1}m 0 0 l 100 0 100 100{\p0}", style="Fancy"))
    p = tmp_path / "x.ass"
    subs.save(str(p))
    out, res = edit(load_file(p), SAME, LEX)
    assert out.styles["Fancy"].fontsize == 33 and out[0].text == r"{\pos(10,10)}***" and out[1].text.startswith(r"{\p1}m 0 0")
    text = card_ass("ملخص قصير للمشهد {bad}", 1280, 720, 5, "ar")
    assert "Dialogue:" in text and "{bad}" not in text
