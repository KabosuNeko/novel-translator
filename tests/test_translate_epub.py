"""External regression tests for translate_epub.py.

These pin the observable behavior of the module's pure functions and the
cloud failover chain. They live OUTSIDE the translation script so slop
cleanup of translate_epub.py cannot silently weaken them. Run with:
    .venv/bin/python -m unittest discover -s tests
"""
import os
import tempfile
import unittest
import zipfile

from bs4 import BeautifulSoup

import translate_epub as te


class TestInlineProtect(unittest.TestCase):
    def test_roundtrip(self):
        inner = "Hello <i>world</i>, <b>bold</b> end."
        text, okp = te.protect_inline(inner)
        self.assertTrue(okp)
        self.assertIn("[[i]]world[[/i]]", text)
        self.assertIn("[[b]]bold[[/b]]", text)
        restored, okr = te.restore_sentinels(text)
        self.assertTrue(okr)
        self.assertIn("<i>world</i>", restored)
        self.assertIn("<b>bold</b>", restored)

    def test_source_has_brackets_skips(self):
        src = "weird [[b> and ]] text"
        text, okp = te.protect_inline(src)
        self.assertFalse(okp)
        self.assertEqual(text, src)

    def test_unbalanced_falls_back(self):
        restored, ok = te.restore_sentinels("[[i]]only open")
        self.assertFalse(ok)


class TestChunking(unittest.TestCase):
    def test_chunks_respect_max_size(self):
        raw = ["x" * 400, "y" * 500, "z" * 400]
        soup = BeautifulSoup("<p>" + "</p><p>".join(raw) + "</p>", "html.parser")
        blocks = list(te.iter_blocks(soup))
        chunks = te.build_chunks(blocks, 800)
        self.assertEqual(len(chunks), 3)
        for c in chunks:
            self.assertLessEqual(sum(len(b.get_text(" ", strip=False)) for b in c), 800)


class TestCastParse(unittest.TestCase):
    def test_cast_timeline(self):
        always, phases = te.parse_cast("# c\nA\tx\n@ch1-3\told\n@ch4+\tnew\n@ch7\tsingle\n")
        self.assertEqual(len(always), 1)
        self.assertEqual(len(phases), 3)
        full1, hint1 = te.cast_for_chapter(always, phases, 1)
        full4, hint4 = te.cast_for_chapter(always, phases, 4)
        full7, hint7 = te.cast_for_chapter(always, phases, 7)
        self.assertIn("old", full1)
        self.assertIn("A\tx", hint1)
        self.assertIn("new", full4)
        self.assertIn("A\tx", hint4)
        self.assertIn("single", full7)
        self.assertNotIn("old", full4)
        self.assertNotIn("new", full1)


class TestEpubRoundTrip(unittest.TestCase):
    def test_read_write_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            samp = os.path.join(tmp, "s.epub")
            te.make_sample(samp, "en")
            book = te.read_epub(samp)
            self.assertEqual(len(book["spine"]), 2)
            out = os.path.join(tmp, "out.epub")
            te.write_epub(book, out, {})
            with zipfile.ZipFile(out) as z:
                self.assertIsNone(z.testzip())
                self.assertEqual(z.namelist()[0], "mimetype")

    def test_zh_sample_reads(self):
        with tempfile.TemporaryDirectory() as tmp:
            samp = os.path.join(tmp, "zh.epub")
            te.make_sample(samp, "zh")
            book = te.read_epub(samp)
            self.assertEqual(len(book["spine"]), 2)
            chap1 = book["entries"]["OEBPS/chap1.xhtml"].decode("utf-8")
            self.assertIn("第一章", chap1)
            self.assertIn("清晨", chap1)


class TestCloudChain(unittest.TestCase):
    def test_chain_rotation(self):
        delays = {"openrouter": 2.0, "groq": 3.0}
        self.assertEqual(
            [p for p, _ in te._cloud_chain("openrouter", delays)],
            ["openrouter", "groq"],
        )
        self.assertEqual(
            [p for p, _ in te._cloud_chain("groq", delays)],
            ["groq", "openrouter"],
        )

    def test_translate_failover_to_backendrequest(self):
        """All cloud providers failing must raise BackendRequest (never
        silently fall back to a local model)."""
        original = {
            name: getattr(te, name)
            for name in ("_translate_openrouter", "_translate_groq")
        }

        def boom(*args, **kwargs):
            raise te.BackendRequest("kaput")

        te._translate_openrouter = boom
        te._translate_groq = boom
        try:
            with self.assertRaises(te.BackendRequest) as ctx:
                te.translate("m", "s", "u", temperature=0, max_tokens=1,
                             timeout=1, provider="openrouter")
            self.assertIn("ollama", str(ctx.exception))
        finally:
            for name, fn in original.items():
                setattr(te, name, fn)

    def test_translate_ollama_refuses_failover_off(self):
        """provider='ollama' must call the local backend even when cloud
        backends would fail; it is never an automatic fallback target."""
        calls = []

        def fake_ollama(**kwargs):
            calls.append(kwargs)
            return "translated"

        te._translate_ollama = fake_ollama
        try:
            result = te.translate("gemma4:e4b", "s", "u", temperature=0,
                                  max_tokens=1, timeout=5, provider="ollama")
            self.assertEqual(result, "translated")
            self.assertEqual(len(calls), 1)
        finally:
            del te._translate_ollama


def _metadata_book():
    """Minimal EPUB in memory with per-book toc/ncx/opf + publisher page.

    chapter EN label ("Chapter 1: Leah") deliberately mismatches the NCX label
    ("Chapter 1: Rhea") to pin the chapter-number matching in _ncx_label_text.
    """
    opf = """<?xml version='1.0' encoding='utf-8'?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:title>EXP Is Golden: Volume 1</dc:title>
    <dc:language>en</dc:language>
  </metadata>
  <manifest>
    <item id="cov" href="cover.xhtml" media-type="application/xhtml+xml"/>
    <item id="toc" href="toc.xhtml" media-type="application/xhtml+xml"/>
    <item id="c1" href="chap1.xhtml" media-type="application/xhtml+xml"/>
    <item id="cr" href="copyright.xhtml" media-type="application/xhtml+xml"/>
    <item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>
  </manifest>
  <spine>
    <itemref idref="cov"/>
    <itemref idref="toc"/>
    <itemref idref="c1"/>
    <itemref idref="cr"/>
  </spine>
</package>"""
    ncx = """<?xml version='1.0' encoding='utf-8'?>
<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">
  <head/>
  <docTitle><text>EXP Is Golden: Volume 1</text></docTitle>
  <navMap>
    <navPoint id="np-cov"><navLabel><text>Cover</text></navLabel><content src="cover.xhtml"/></navPoint>
    <navPoint id="np-ch1"><navLabel><text>Chapter 1: Rhea</text></navLabel><content src="chap1.xhtml"/></navPoint>
    <navPoint id="np-cr"><navLabel><text>Copyright</text></navLabel><content src="copyright.xhtml"/></navPoint>
  </navMap>
</ncx>"""
    toc_en = ("<html xmlns='http://www.w3.org/1999/xhtml'><body><nav><ol>"
              "<li><a>Cover</a></li><li><a>Chapter 1: Leah</a></li>"
              "</ol></nav></body></html>")
    entries = {
        "mimetype": b"application/epub+zip",
        "META-INF/container.xml": b"""<?xml version='1.0' encoding='utf-8'?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
  <rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles>
</container>""",
        "OEBPS/content.opf": opf.encode(),
        "OEBPS/toc.xhtml": toc_en.encode(),
        "OEBPS/toc.ncx": ncx.encode(),
        "OEBPS/cover.xhtml": b"<html xmlns='http://www.w3.org/1999/xhtml'><body><p>cover</p></body></html>",
        "OEBPS/chap1.xhtml": b"<html xmlns='http://www.w3.org/1999/xhtml'><body><p>ch1</p></body></html>",
        "OEBPS/copyright.xhtml": b"<html xmlns='http://www.w3.org/1999/xhtml'><body><p>(c) publisher</p></body></html>",
    }
    return {"entries": entries,
            "spine": ["OEBPS/toc.xhtml", "OEBPS/chap1.xhtml", "OEBPS/copyright.xhtml"],
            "opf_name": "OEBPS/content.opf", "lang": "en"}


class TestLocalizeTitle(unittest.TestCase):
    def test_volume_markers(self):
        self.assertEqual(te.localize_title("EXP Is Golden: Volume 1"), "EXP Is Golden: Tập 1")
        self.assertEqual(te.localize_title("My Book Vol. 3"), "My Book Tập 3")
        self.assertEqual(te.localize_title("My Book vol. 3"), "My Book Tập 3")
        self.assertEqual(te.localize_title("小説 第2巻"), "小説 Tập 2")
        self.assertEqual(te.localize_title("凡人修仙传 第2卷"), "凡人修仙传 Tập 2")

    def test_keeps_series_name(self):
        self.assertEqual(te.localize_title("The Pale Woman"), "The Pale Woman")
        self.assertEqual(te.localize_title("Untitled"), "Untitled")


class TestNcxLabelText(unittest.TestCase):
    def test_exact_match_wins(self):
        en2vi = {"Cover": "Bìa", "Chapter 1: Leah": "Chương 1: Rhea"}
        self.assertEqual(te._ncx_label_text("Cover", en2vi, "vi"), "Bìa")

    def test_chapter_number_fallback(self):
        en2vi = {"Chapter 1: Leah": "Chương 1: Rhea"}
        self.assertEqual(te._ncx_label_text("Chapter 1: Rhea", en2vi, "vi"), "Chương 1: Rhea")
        self.assertEqual(te._ncx_label_text("第一章", {}, "vi"), "Chương 1")
        self.assertEqual(te._ncx_label_text("第 3 章", {}, "vi"), "Chương 3")

    def test_fallback_table_and_keep(self):
        self.assertEqual(te._ncx_label_text("Map", {}, "vi"), "Bản đồ")
        self.assertEqual(te._ncx_label_text("目录", {}, "vi"), "Mục lục")
        self.assertEqual(te._ncx_label_text("Weird Label", {}, "vi"), "Weird Label")


class TestLocalizeMeta(unittest.TestCase):
    def test_localizes_metadata_files(self):
        book = _metadata_book()
        changed = {
            "OEBPS/toc.xhtml": ("<html xmlns='http://www.w3.org/1999/xhtml'><body><nav><ol>"
                                "<li><a>Bìa</a></li><li><a>Chương 1: Rhea</a></li>"
                                "</ol></nav></body></html>").encode(),
        }
        te.localize_meta(book, changed, "vi")

        oroot = te.ET.fromstring(book["entries"]["OEBPS/content.opf"])
        ns = "{http://purl.org/dc/elements/1.1/}"
        self.assertEqual(oroot.find(f".//{ns}title").text, "EXP Is Golden: Tập 1")

        nroot = te.ET.fromstring(book["entries"]["OEBPS/toc.ncx"])
        texts = [el.text for el in nroot.iter(f"{{{te.NCX_NS}}}text")]
        self.assertEqual(texts[0], "EXP Is Golden: Tập 1")  # docTitle
        self.assertEqual(
            texts[1:], ["Bìa", "Chương 1: Rhea", "Bản quyền"]
        )  # navLabels cover/chapter/copyright


class TestStripPublisher(unittest.TestCase):
    def test_strips_manifest_spine_ncx_and_files(self):
        book = _metadata_book()
        changed = {}
        removed = te.strip_publisher(book, changed, ("copyright",))
        self.assertEqual(removed, ["OEBPS/copyright.xhtml"])
        self.assertNotIn("OEBPS/copyright.xhtml", book["entries"])

        oroot = te.ET.fromstring(book["entries"]["OEBPS/content.opf"])
        self.assertNotIn("cr", [it.get("id") for it in oroot.findall(".//{*}manifest/{*}item")])
        self.assertNotIn("cr", [ref.get("idref") for ref in oroot.findall(".//{*}spine/{*}itemref")])

        nroot = te.ET.fromstring(book["entries"]["OEBPS/toc.ncx"])
        n = f"{{{te.NCX_NS}}}"
        self.assertNotIn("copyright.xhtml",
                         [c.get("src") for c in nroot.iter(n + "content")])

    def test_no_match_noop(self):
        book = _metadata_book()
        removed = te.strip_publisher(book, {}, ("about-the-author",))
        self.assertEqual(removed, [])
        self.assertIn("OEBPS/copyright.xhtml", book["entries"])

    def test_roundtrip_after_strip(self):
        book = _metadata_book()
        te.strip_publisher(book, {}, ("copyright",))
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "out.epub")
            te.write_epub(book, out, {})
            with zipfile.ZipFile(out) as z:
                self.assertIsNone(z.testzip())
                self.assertNotIn("OEBPS/copyright.xhtml", z.namelist())

    def test_strips_publisher_named_images_only(self):
        """Keyword match covers image files (publisher logo/banner), but not
        content images whose basename carries no keyword."""
        book = _metadata_book()
        book["entries"]["OEBPS/images/logo.png"] = b"\x89PNG-logo"
        book["entries"]["OEBPS/images/hero.jpg"] = b"\xff\xd8-hero"
        book["entries"]["OEBPS/images/banner.png"] = b"\x89PNG-banner"
        it = [
            '<item id="lg" href="images/logo.png" media-type="image/png"/>',
            '<item id="hj" href="images/hero.jpg" media-type="image/jpeg"/>',
            '<item id="bn" href="images/banner.png" media-type="image/png"/>',
        ]
        path = "OEBPS/content.opf"
        oroot = te.ET.fromstring(book["entries"][path])
        manifest = oroot.find(".//{*}manifest")
        for tag in it:
            item = te.ET.fromstring(tag)
            manifest.append(item)
        book["entries"][path] = te.ET.tostring(oroot, encoding="utf-8", xml_declaration=True)

        removed = te.strip_publisher(book, {}, ("logo", "banner"))

        self.assertEqual(sorted(removed), sorted([
            "OEBPS/images/logo.png", "OEBPS/images/banner.png"]))
        self.assertNotIn("OEBPS/images/logo.png", book["entries"])
        self.assertNotIn("OEBPS/images/banner.png", book["entries"])
        self.assertIn("OEBPS/images/hero.jpg", book["entries"])

        oroot = te.ET.fromstring(book["entries"][path])
        ids = [it.get("id") for it in oroot.findall(".//{*}manifest/{*}item")]
        self.assertNotIn("lg", ids)
        self.assertNotIn("bn", ids)
        self.assertIn("hj", ids)


class TestDivFallbackBlocks(unittest.TestCase):
    def test_text_only_leaf_divs_yield(self):
        html = ("<div><p>Para</p></div>"
                "<div>Bare paragraph</div>"
                "<div><div>Nested bare</div></div>")
        blocks = list(te.iter_blocks(BeautifulSoup(html, "html.parser")))
        got = [(b.name, b.get_text(" ", strip=True)) for b in blocks]
        self.assertEqual(got, [
            ("p", "Para"),
            ("div", "Bare paragraph"),
            ("div", "Nested bare"),
        ])

    def test_container_never_double_yields(self):
        soup = BeautifulSoup("<div><p>Only para</p></div>", "html.parser")
        blocks = list(te.iter_blocks(soup))
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0].name, "p")


class TestInlineNesting(unittest.TestCase):
    def test_ruby_nesting_roundtrip(self):
        src = '<ruby>確<rt>たし</rt></ruby>です'
        text, okp = te.protect_inline(src)
        self.assertTrue(okp)
        self.assertIn("[[ruby]]", text)
        self.assertIn("[[rt]]たし[[/rt]]", text)
        html, okr = te.restore_sentinels(text)
        self.assertTrue(okr)
        self.assertIn("<ruby>", html)

    def test_anchor_keeps_href(self):
        src = '<a href="chap1.xhtml" id="c1">Chapter One</a>'
        text, okp = te.protect_inline(src)
        self.assertTrue(okp)
        self.assertIn('[[a href="chap1.xhtml" id="c1"]]Chapter One[[/a]]', text)
        html, ok = te.restore_sentinels(text)
        self.assertTrue(ok)
        node = te.sanitize_inner(html)[0]
        self.assertEqual(node.get("href"), "chap1.xhtml")
        self.assertEqual(node.get("id"), "c1")

    def test_span_class_whitelist(self):
        src = '<span class="red" data-x="1">hi</span>'
        text, okp = te.protect_inline(src)
        self.assertTrue(okp)
        html, _ = te.restore_sentinels(text)
        node = te.sanitize_inner(html)[0]
        self.assertEqual(node.get("class"), ["red"])
        self.assertIsNone(node.get("data-x"))


if __name__ == "__main__":
    unittest.main()