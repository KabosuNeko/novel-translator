"""External regression tests for translate_epub.py.

These pin the observable behavior of the module's pure functions and the
no-silent-failover guarantee. They live OUTSIDE the translation script so slop
cleanup of translate_epub.py cannot silently weaken them. Run with:
    .venv/bin/python -m unittest discover -s tests
"""
import contextlib
import datetime
import io
import json
import os
import tempfile
import types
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

    def test_chunks_respect_max_words(self):
        soup = BeautifulSoup(
            "<p>" + "word " * 1000 + "</p><p>" + "word " * 1000 + "</p>", "html.parser")
        blocks = list(te.iter_blocks(soup))
        chunks = te.build_chunks(blocks, 10 ** 6, 1500)
        self.assertEqual(len(chunks), 2)

    def test_count_words_cjk(self):
        self.assertEqual(te._count_words("hello world"), 2)
        self.assertEqual(te._count_words("第一章"), 3)  # 3 CJK chars, no space
        self.assertEqual(te._count_words("第一章 朝"), 4)  # 4 CJK chars

    def test_single_block_over_limit_is_split(self):
        """One oversized paragraph must be split into <=max_words parts, never
        sent whole (a 7000-word <p> used to become a single 7000-word chunk)."""
        soup = BeautifulSoup("<p>" + "word " * 7000 + "</p>", "html.parser")
        blocks = list(te.iter_blocks(soup))
        chunks = te.build_chunks(blocks, 10 ** 6, 2500, soup)
        words = [sum(te._count_words(b.get_text(" ", strip=False)) for b in c)
                 for c in chunks]
        self.assertEqual(len(chunks), 3)
        self.assertTrue(all(w <= 2500 for w in words), words)
        # parts are spliced into the soup so translated content survives
        self.assertEqual(len(soup.find_all("p")), 3)

    def test_split_never_tears_sentences(self):
        """Splitting cuts at sentence boundaries: no sentence may be split
        across two requests (that would lose the model's context)."""
        sent = ("a " * 49 + "Stop. ") * 60  # 60 sentences x 50 words = 3000
        soup = BeautifulSoup("<p>" + sent + "</p>", "html.parser")
        chunks = te.build_chunks(list(te.iter_blocks(soup)), 16000, 2500, soup)
        texts = [" ".join(b.get_text(" ", strip=False) for b in c).rstrip()
                 for c in chunks]
        self.assertEqual(len(chunks), 2)
        for t in texts:
            self.assertTrue(t.endswith("Stop."), t[-30:])
            self.assertEqual(t.count("Stop.") * 50, len(t.split()))


class TestCastParse(unittest.TestCase):
    def test_cast_timeline(self):
        always, phases, povs = te.parse_cast("# c\nA\tx\n@ch1-3\told\n@ch4+\tnew\n@ch7\tsingle\n@pov ch1-3: Kazuma (xưng tôi)\n")
        self.assertEqual(len(always), 1)
        self.assertEqual(len(phases), 3)
        self.assertEqual(len(povs), 1)
        full1, hint1 = te.cast_for_chapter(always, phases, 1, povs)
        full4, hint4 = te.cast_for_chapter(always, phases, 4, povs)
        full7, hint7 = te.cast_for_chapter(always, phases, 7, povs)
        self.assertIn("old", full1)
        self.assertIn("A\tx", hint1)
        self.assertIn("Kazuma", hint1)
        self.assertIn("new", full4)
        self.assertIn("A\tx", hint4)
        self.assertNotIn("Kazuma", hint4)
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
    def test_translate_openrouter_failure(self):
        """OpenRouter failing must propagate (never silently fall back to a
        local model)."""
        original = te._translate_openrouter

        def boom(*args, **kwargs):
            raise te.BackendRequest("kaput")

        te._translate_openrouter = boom
        try:
            with self.assertRaises(te.BackendRequest):
                te.translate("m", "s", "u", temperature=0, max_tokens=1,
                             timeout=1, provider="openrouter")
        finally:
            te._translate_openrouter = original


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


class TestNestedBlockDedup(unittest.TestCase):
    def test_wrapper_with_nested_blocks_yields_inner_only(self):
        """<blockquote><p>x</p></blockquote> must send x once (the inner p), not
        twice (wrapper + inner): a nested paragraph used to be paid for twice."""
        soup = BeautifulSoup(
            "<blockquote><p>One.</p><p>Two.</p></blockquote>"
            "<ul><li><p>Three.</p></li></ul>", "html.parser")
        got = [(b.name, b.get_text(" ", strip=True)) for b in te.iter_blocks(soup)]
        self.assertEqual(got, [("p", "One."), ("p", "Two."), ("p", "Three.")])

    def test_wrapper_with_own_text_wins_over_nested(self):
        """A wrapper that carries its own text is the block to translate, and
        its nested blocks are skipped so nothing is sent twice."""
        soup = BeautifulSoup("<li>Label <p>detail</p></li>", "html.parser")
        got = [(b.name, b.get_text(" ", strip=True)) for b in te.iter_blocks(soup)]
        self.assertEqual(got, [("li", "Label detail")])

    def test_nested_tag_survives_the_rewrite(self):
        """The inner p must still exist after the in-place rewrite, otherwise
        paragraph breaks inside a blockquote get flattened."""
        soup = BeautifulSoup("<blockquote><p>One.</p><p>Two.</p></blockquote>",
                             "html.parser")
        for block in te.iter_blocks(soup):
            for child in list(block.contents):
                child.extract()
            block.append("translated")
        self.assertEqual(len(soup.find("blockquote").find_all("p")), 2)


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


class TestOpaquePlaceholders(unittest.TestCase):
    """Atomic elements (img/br/svg/...) are sent to the model as [[#N tag]] and
    put back as the ORIGINAL node: the model can neither delete them nor
    rewrite a src/path, and attributes it never saw survive untouched."""

    def _rewrite(self, inner_html, translated):
        soup = BeautifulSoup(f"<p>{inner_html}</p>", "html.parser")
        block = soup.find("p")
        table = {}
        text, ok = te.protect_inline("".join(str(c) for c in block.contents), table)
        self.assertTrue(ok)
        te.rewrite_block(block, translated, table)
        return text, block

    def test_atomic_tags_become_placeholders(self):
        text, _ = self._rewrite('Line one<br/>Line two <img src="ill1.jpg" alt="art"/>', "x")
        self.assertEqual(text, 'Line one[[#0 br]]Line two [[#1 img]]')

    def test_original_node_restored_verbatim(self):
        _text, block = self._rewrite('<img src="ill1.jpg" alt="art" data-x="1"/>', "[VI] [[#0 img]]")
        img = block.find("img")
        self.assertEqual(img["src"], "ill1.jpg")
        self.assertEqual(img["alt"], "art")
        self.assertEqual(img["data-x"], "1")     # not dropped by sanitizing

    def test_br_keeps_the_two_lines(self):
        _text, block = self._rewrite("Line one<br/>Line two", "[VI] Line one [[#0 br]] Line two")
        self.assertEqual(len(block.find_all("br")), 1)
        self.assertEqual(block.get_text(" ", strip=True), "[VI] Line one Line two")

    def test_dropped_placeholder_is_simply_absent(self):
        _text, block = self._rewrite('a<img src="i.png"/>b', "[VI] ab")
        self.assertIsNone(block.find("img"))
        self.assertEqual(block.get_text(strip=True), "[VI] ab")

    def test_doubled_placeholder_yields_two_nodes(self):
        _text, block = self._rewrite('<img src="i.png"/>', "[[#0 img]] and [[#0 img]]")
        self.assertEqual(len(block.find_all("img")), 2)

    def test_inline_token_across_a_placeholder_survives(self):
        """<i>a <img/> b</i> must stay italic, with the image still inside."""
        _text, block = self._rewrite('<i>a <img src="i.png"/> b</i>',
                                     "[[i]][VI] a [[#0 img]] b[[/i]]")
        italic = block.find("i")
        self.assertIsNotNone(italic)
        self.assertEqual(len(italic.find_all("img")), 1)

    def test_svg_keeps_its_geometry(self):
        _text, block = self._rewrite('<svg viewBox="0 0 10 10"><circle r="4"/></svg>',
                                     "[[#0 svg]]")
        svg = block.find("svg")
        self.assertEqual(svg["viewbox"], "0 0 10 10")
        self.assertEqual(len(svg.find_all("circle")), 1)

    def test_source_with_brackets_skips_protection(self):
        soup = BeautifulSoup("<p>a <br/> b [[x]]</p>", "html.parser")
        block = soup.find("p")
        text, ok = te.protect_inline("".join(str(c) for c in block.contents), {})
        self.assertFalse(ok)
        self.assertNotIn("[[#", text)


def _doc_args(**over):
    """Namespace with the args translate_document reads, for stub-backed runs."""
    base = dict(src="en", dst="vi", model="m", temperature=0.38, max_tokens=100,
                timeout=1, retries=0, provider="openrouter",
                openrouter_delay=0.0, deepseek_delay=0.0, cache_dir="", no_cache=True,
                chunk_size=16000, chunk_words=2500, hint_once_per_chunk=False,
                qa_chapter=False, qa_fix=True, qa_model=None, batch=True,
                batch_poll=1, batch_timeout=10)
    base.update(over)
    return types.SimpleNamespace(**base)


def _echo_translate(sent):
    """Stub backend: echoes every item with a [VI] prefix and records them."""
    def fake(model, system, user, temperature, max_tokens, timeout, json_mode=False,
             provider="openrouter", openrouter_delay=0.0, deepseek_delay=0.0):
        items = json.loads(user)["b"]
        sent.extend(items)
        return json.dumps({"t": ["[VI] " + s for s in items]})
    return fake


class TestTranslateDocumentIntegration(unittest.TestCase):
    """One run of the whole block -> chunk -> JSON -> rewrite path with a
    stubbed backend: every text sent once, formatting and structure intact."""

    HTML = ("<html><body><h1>Chapter 1</h1>"
            "<p>Line one<br/>Line two</p>"
            '<p>Before <img src="ill1.jpg" alt="art"/> after</p>'
            "<blockquote><p>Quoted.</p></blockquote>"
            "<table><tr><th>Name</th><td>Value</td></tr></table>"
            "</body></html>")

    def _run(self, body=None, **over):
        sent = []
        old = te.translate
        te.translate = _echo_translate(sent)
        try:
            out = te.translate_document(
                {"entries": {"c.xhtml": (body or self.HTML).encode()}}, "c.xhtml",
                _doc_args(**over), "", "", "")
        finally:
            te.translate = old
        return sent, BeautifulSoup(out, "html.parser")

    def test_each_text_sent_once_and_structure_kept(self):
        sent, soup = self._run()
        text_items = [s for s in sent if not s.startswith("art")]
        self.assertEqual(len(text_items), len(set(text_items)), text_items)
        # Atomic elements travel as opaque placeholders, so the model never sees
        # (and can never rewrite) a src path or the alt text.
        self.assertTrue(any("[[#0 br]]" in s for s in sent), sent)
        self.assertTrue(any("[[#0 img]]" in s for s in sent), sent)
        self.assertFalse(any("ill1.jpg" in s for s in sent), sent)

        self.assertEqual(len(soup.find_all("br")), 1)
        self.assertEqual(soup.find("img")["src"], "ill1.jpg")
        self.assertIn("[VI] Name", soup.find("th").get_text())
        self.assertIn("[VI] Value", soup.find("td").get_text())
        self.assertIn("[VI] Quoted.", soup.find("blockquote").get_text())
        self.assertNotIn("HƯỚNG DẪN", str(soup))
        self.assertEqual(soup.find("h1").get_text(), "[VI] Chapter 1")


class TestChunkSeamContext(unittest.TestCase):
    """Each chunk is translated on its own, so the second one is sent with the
    source tail of the first (marked, never translated, stripped from output)."""

    def _two_chunks(self, **over):
        body = ("<html><body><p>" + "word " * 60 + "</p><p>" + "other " * 60 + "</p></body></html>")
        opts = dict(chunk_words=60)
        opts.update(over)
        sent = []
        old = te.translate
        te.translate = _echo_translate(sent)
        try:
            out = te.translate_document({"entries": {"c.xhtml": body.encode()}},
                                        "c.xhtml", _doc_args(**opts), "", "", "")
        finally:
            te.translate = old
        return sent, out

    def test_second_chunk_carries_the_previous_tail(self):
        sent, out = self._two_chunks()
        self.assertEqual(len(sent), 2)
        self.assertFalse(sent[0].startswith(te.CTX_PREFIX))
        self.assertTrue(sent[1].startswith(te.CTX_PREFIX), sent[1][:40])
        self.assertIn("word", sent[1])
        self.assertNotIn("NGỮ CẢNH TRƯỚC", out)      # marker never lands in the EPUB

    def test_single_chunk_gets_no_context_marker(self):
        sent, _out = self._two_chunks(chunk_words=100000, chunk_size=10 ** 6)
        self.assertEqual(len(sent), 2)
        self.assertFalse(any(te.CTX_PREFIX in s for s in sent))

    def test_marker_is_fully_stripped_when_the_tail_has_a_placeholder(self):
        """A tail carrying [[#0 br]] used to cut the marker-strip regex short and
        leak the context into the next chunk's translation."""
        body = ('<html><body><p>' + "word " * 40 + "ZEBRA<br/></p>"
                "<p>" + "other " * 60 + "</p></body></html>")
        sent = []
        old = te.translate
        te.translate = _echo_translate(sent)
        try:
            out = te.translate_document({"entries": {"c.xhtml": body.encode()}},
                                        "c.xhtml", _doc_args(chunk_words=60), "", "", "")
        finally:
            te.translate = old
        self.assertTrue(any(te.CTX_PREFIX in s for s in sent))
        second_para = out.split("<p>")[2]          # only the second chunk's block
        self.assertNotIn("ZEBRA", second_para)     # context text never lands there
        self.assertNotIn("NGỮ CẢNH TRƯỚC", second_para)   # nor a half-stripped marker
        self.assertNotIn(")", second_para)


class TestCastHintPlacement(unittest.TestCase):
    DIALOGUE = ('<html><body><p>He said: "one"</p><p>She said: "two"</p></body></html>')

    def _run(self, **over):
        sent = []
        old = te.translate
        te.translate = _echo_translate(sent)
        try:
            te.translate_document({"entries": {"c.xhtml": self.DIALOGUE.encode()}},
                                  "c.xhtml", _doc_args(**over), "", "", "RULES")
        finally:
            te.translate = old
        return sent

    def test_hint_sits_next_to_every_dialogue_block_by_default(self):
        sent = self._run()
        self.assertEqual(sum(s.startswith(te.HINT_PREFIX) for s in sent), 2)

    def test_hint_once_per_chunk_option(self):
        sent = self._run(hint_once_per_chunk=True)
        self.assertEqual(sum(s.startswith(te.HINT_PREFIX) for s in sent), 1)


class TestQaLoop(unittest.TestCase):
    REPORT = json.dumps([
        {"severity": "HIGH", "type": "UNTRANSLATED", "src": "Kazuma",
         "dst": "Kazuma", "detail": "tên riêng chưa dịch"},
        {"severity": "low", "type": "STYLE", "src": "a", "dst": "b", "detail": "nhẹ"},
    ])

    def test_only_high_findings_drive_the_fix(self):
        high = te.qa_high_errors(self.REPORT)
        self.assertEqual([f["type"] for f in high], ["UNTRANSLATED"])
        self.assertIn("[UNTRANSLATED] Kazuma => Kazuma", te.format_qa_findings(high))

    def test_broken_report_never_triggers_a_fix(self):
        for bad in ("KHÔNG CÓ LỖI", "", "{", '{"a": 1}', "null", "[]"):
            self.assertEqual(te.qa_high_errors(bad), [])

    def test_fix_round_bypasses_cache_and_reaches_the_prompt(self):
        """A chapter already in cache is re-translated when findings are passed
        (that is the whole point of the fix round)."""
        with tempfile.TemporaryDirectory() as tmp:
            cache = os.path.join(tmp, "cache")
            os.makedirs(cache)
            with open(os.path.join(cache, "c.xhtml.html"), "w", encoding="utf-8") as f:
                f.write("<p>cached</p>")
            prompts = []
            sent = []
            echo = _echo_translate(sent)

            def spy(**kw):
                prompts.append(kw["system"])
                return echo(**kw)

            old = te.translate
            te.translate = spy
            try:
                book = {"entries": {"c.xhtml": b"<html><body><p>hello</p></body></html>"}}
                args = _doc_args(cache_dir=cache, no_cache=False)
                self.assertEqual(
                    te.translate_document(book, "c.xhtml", args, "", "", ""), "<p>cached</p>")
                out = te.translate_document(book, "c.xhtml", args, "", "", "",
                                            qa_findings="- [UNTRANSLATED] Kazuma => Kazuma")
                self.assertIn("[VI] hello", out)
                self.assertIn("LỖI QA CẦN SỬA", prompts[-1])
                self.assertIn("Kazuma", prompts[-1])
            finally:
                te.translate = old


class TestQaTerms(unittest.TestCase):
    def test_write_qa_terms_dedupes_and_is_append_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = json.dumps([
                {"severity": "HIGH", "type": "GLOSSARY", "src": "Turbo Zone",
                 "dst": "Vùng Turbo", "detail": "thuật ngữ"},
                {"severity": "LOW", "type": "STYLE", "src": "ignored", "dst": "x", "detail": ""},
            ])
            self.assertEqual(te.write_qa_terms(tmp, "c1.xhtml", report), 1)
            self.assertEqual(te.write_qa_terms(tmp, "c1.xhtml", report), 0)
            with open(os.path.join(tmp, te.QA_TERMS_FILE), encoding="utf-8") as f:
                text = f.read()
            self.assertIn("GLOSSARY\tTurbo Zone\tVùng Turbo", text)
            self.assertNotIn("ignored", text)
            self.assertIn("c1.xhtml", text)

    def test_unparseable_report_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(te.write_qa_terms(tmp, "c1.xhtml", "KHÔNG CÓ LỖI"), 0)
            self.assertFalse(os.path.exists(os.path.join(tmp, te.QA_TERMS_FILE)))


class TestStripPublisherNav(unittest.TestCase):
    NAV = ("<html xmlns='http://www.w3.org/1999/xhtml'><body><nav epub:type='toc'><ol>"
           "<li><a href='c1.xhtml'>Chapter 1</a></li>"
           "<li><a href='copyright.xhtml'>Copyright</a></li></ol></nav></body></html>")

    def _book(self, nav=None):
        return {"entries": {"OEBPS/nav.xhtml": (nav or self.NAV).encode(),
                            "OEBPS/c1.xhtml": b"<html><body><p>c1</p></body></html>",
                            "OEBPS/copyright.xhtml": b"<html><body><p>(c)</p></body></html>"},
                "opf_name": "OEBPS/content.opf", "spine": [], "lang": "en"}

    def test_dangling_nav_link_is_removed(self):
        """A stripped page left a dead <a> in the nav document (reader menu +
        EPUBCheck RSC-012)."""
        book = self._book()
        te.strip_publisher(book, {}, ("copyright",))
        nav = book["entries"]["OEBPS/nav.xhtml"].decode()
        self.assertNotIn("copyright.xhtml", nav)
        self.assertIn("c1.xhtml", nav)

    def test_translated_nav_document_is_cleaned_too(self):
        book = self._book()
        changed = {"OEBPS/nav.xhtml": self.NAV.encode()}
        te.strip_publisher(book, changed, ("copyright",))
        self.assertNotIn("copyright.xhtml", changed["OEBPS/nav.xhtml"].decode())


class TestBlockTagCoverage(unittest.TestCase):
    def test_table_and_details_text_is_translated(self):
        """th/caption/summary carry real text (LN stat screens); if they are not
        blocks, that text is never sent and stays in the source language."""
        soup = BeautifulSoup(
            "<table><caption>Stats</caption><tr><th>Name</th><td>1</td></tr></table>"
            "<details><summary>More</summary><p>Body</p></details>", "html.parser")
        got = [b.get_text(" ", strip=True) for b in te.iter_blocks(soup)]
        self.assertEqual(got, ["Stats", "Name", "1", "More", "Body"])


class TestVerticalLayoutNormalization(unittest.TestCase):
    """A Japanese book is packaged vertically (writing-mode + rtl spine); the
    Vietnamese output must come out horizontal/ltr or readers honor the
    publisher CSS and show translated text in vertical columns."""

    def _book(self, css, progression="rtl"):
        opf = ('<?xml version="1.0" encoding="utf-8"?><package '
               'xmlns="http://www.idpf.org/2007/opf" version="3.0"><metadata/>'
               '<manifest><item id="c" href="a.css" media-type="text/css"/></manifest>'
               f'<spine page-progression-direction="{progression}">'
               '<itemref idref="x"/></spine></package>')
        return {"entries": {"OEBPS/content.opf": opf.encode(), "OEBPS/a.css": css.encode()},
                "opf_name": "OEBPS/content.opf", "spine": [], "lang": "ja"}

    def test_vertical_source_normalized_once(self):
        book = self._book("html { writing-mode: vertical-rl; }")
        n1, flipped = te.normalize_vertical_layout(book, "vi")
        n2, _ = te.normalize_vertical_layout(book, "vi")
        css = book["entries"]["OEBPS/a.css"].decode()
        self.assertEqual((n1, n2), (1, 0))              # idempotent via marker
        self.assertTrue(flipped)
        self.assertIn(te.VERTICAL_CSS_MARKER, css)
        self.assertIn("writing-mode: horizontal-tb !important", css)
        self.assertIn('page-progression-direction="ltr"',
                      book["entries"]["OEBPS/content.opf"].decode())

    def test_horizontal_book_untouched(self):
        book = self._book("p { margin: 0; }", progression="ltr")
        self.assertEqual(te.normalize_vertical_layout(book, "vi"), (0, False))
        self.assertNotIn(te.VERTICAL_CSS_MARKER, book["entries"]["OEBPS/a.css"].decode())

    def test_rtl_target_skipped(self):
        book = self._book("html { writing-mode: vertical-rl; }")
        self.assertEqual(te.normalize_vertical_layout(book, "ar"), (0, False))
        self.assertNotIn(te.VERTICAL_CSS_MARKER, book["entries"]["OEBPS/a.css"].decode())

    def test_rtl_spine_alone_triggers(self):
        """rtl page flow is itself proof of a vertical book (CSS may be inline)."""
        book = self._book("p { margin: 0; }")
        n, flipped = te.normalize_vertical_layout(book, "vi")
        self.assertEqual((n, flipped), (1, True))

    def test_inline_style_also_counts_as_vertical(self):
        """A book can carry the vertical declaration in style="" instead of CSS."""
        book = self._book("p { margin: 0; }", progression="ltr")
        book["entries"]["OEBPS/c1.xhtml"] = (
            b'<html><body style="writing-mode: vertical-rl"><p>x</p></body></html>')
        n, flipped = te.normalize_vertical_layout(book, "vi")
        self.assertEqual((n, flipped), (1, False))
        self.assertIn(te.VERTICAL_CSS_MARKER, book["entries"]["OEBPS/a.css"].decode())


class TestBatchApi(unittest.TestCase):
    """The async batch path: request shape, polling, and mapping results back."""

    def test_batch_model_variant(self):
        self.assertEqual(te.batch_model_name("deepseek/deepseek-v4.1-flash"),
                         "deepseek/deepseek-v4.1-flash:batch")
        self.assertEqual(te.batch_model_name("x:batch"), "x:batch")

    def test_submit_body_order_and_provider_pin(self):
        """`requests` must be the last field: the API stream-parses the body."""
        seen = {}

        def fake_call(method, url, payload=None, timeout=120):
            seen.update(method=method, url=url, payload=payload)
            return {"id": "batch_1", "status": "validating"}

        old = te._batch_call
        te._batch_call = fake_call
        try:
            te.batch_submit("m", [{"custom_id": "0:0", "body": {}}], "StreamLake")
        finally:
            te._batch_call = old
        self.assertEqual(seen["method"], "POST")
        self.assertTrue(seen["url"].endswith("/api/v1/batches"))
        self.assertEqual(list(seen["payload"])[-1], "requests")
        self.assertEqual(list(seen["payload"])[:2], ["endpoint", "model"])
        self.assertEqual(seen["payload"]["model"], "m:batch")
        self.assertEqual(seen["payload"]["endpoint"], "/v1/chat/completions")
        self.assertEqual(seen["payload"]["provider"], {"only": ["StreamLake"]})

    def test_wait_polls_until_terminal(self):
        seq = [{"status": "in_progress"}, {"status": "completed", "results": []}]
        urls = []

        def fake_call(method, url, payload=None, timeout=120):
            urls.append(url)
            return seq.pop(0)

        old_call, old_sleep = te._batch_call, te.time.sleep
        te._batch_call, te.time.sleep = fake_call, lambda _s: None
        try:
            obj = te.batch_wait("batch_9", poll=1, timeout=10)
        finally:
            te._batch_call, te.time.sleep = old_call, old_sleep
        self.assertEqual(obj["status"], "completed")
        self.assertEqual(len(urls), 2)
        self.assertTrue(urls[0].endswith("/api/v1/batches/batch_9"))

    def test_wait_gives_up_after_timeout(self):
        old_call, old_sleep = te._batch_call, te.time.sleep
        te._batch_call, te.time.sleep = lambda *a, **k: {"status": "in_progress"}, lambda _s: None
        try:
            with self.assertRaises(te.BackendRequest):
                te.batch_wait("b", poll=1, timeout=0)
        finally:
            te._batch_call, te.time.sleep = old_call, old_sleep


class TestBatchBookFlow(unittest.TestCase):
    """One book through the batch path with a faked batch API: results map back
    to chapters, caches get written, and a failed item falls back to sync."""

    BOOK = {"entries": {"OEBPS/c1.xhtml": b"<html><body><p>One.</p></body></html>",
                        "OEBPS/c2.xhtml": b"<html><body><p>Two.</p></body></html>"},
            "spine": ["OEBPS/c1.xhtml", "OEBPS/c2.xhtml"],
            "opf_name": "OEBPS/content.opf", "lang": "en"}

    def _run(self, fail_first=False):
        submitted = {}
        sent = []

        def fake_submit(model, requests, provider=None, timeout=300):
            submitted["model"] = model
            submitted["requests"] = requests
            return {"id": "batch_1", "status": "validating"}

        def fake_wait(batch_id, poll=60, timeout=86400):
            results = []
            for r in submitted["requests"]:
                if fail_first and r["custom_id"] == "0:0":
                    results.append({"custom_id": r["custom_id"], "response": None,
                                    "error": {"message": "boom"}})
                    continue
                items = json.loads(r["body"]["messages"][1]["content"])["b"]
                results.append({"custom_id": r["custom_id"],
                                "response": {"status_code": 200, "body": {"choices": [
                                    {"message": {"content": json.dumps(
                                        {"t": ["[BATCH] " + s for s in items]})}}]}}})
            return {"id": batch_id, "status": "completed", "results": results,
                    "usage": {"prompt_tokens": 100, "completion_tokens": 40, "cost": 0.0021}}

        old_submit, old_wait, old_translate = te.batch_submit, te.batch_wait, te.translate
        te.batch_submit, te.batch_wait = fake_submit, fake_wait
        te.translate = _echo_translate(sent)
        with tempfile.TemporaryDirectory() as tmp:
            args = _doc_args(cache_dir=tmp, no_cache=False)
            try:
                changed = te.translate_book_batch(self.BOOK, args, "", [], [], [], "")
            finally:
                te.batch_submit, te.batch_wait, te.translate = old_submit, old_wait, old_translate
            cached = sorted(os.listdir(tmp))
        return changed, submitted, sent, cached

    def test_results_map_back_and_caches_are_written(self):
        changed, submitted, _sent, cached = self._run()
        self.assertEqual(sorted(changed), ["OEBPS/c1.xhtml", "OEBPS/c2.xhtml"])
        self.assertIn("[BATCH] One.", changed["OEBPS/c1.xhtml"].decode())
        self.assertIn("[BATCH] Two.", changed["OEBPS/c2.xhtml"].decode())
        self.assertEqual(sorted(cached), ["OEBPS__c1.xhtml.html", "OEBPS__c2.xhtml.html"])
        self.assertEqual([r["custom_id"] for r in submitted["requests"]], ["0:0", "1:0"])
        body = submitted["requests"][0]["body"]
        self.assertNotIn("model", body)        # batch-level fields stay out
        self.assertNotIn("provider", body)
        self.assertEqual(body["response_format"], {"type": "json_object"})
        self.assertEqual(body["reasoning"], {"enabled": False})

    def test_failed_item_is_retried_on_the_sync_api(self):
        changed, _submitted, sent, _cached = self._run(fail_first=True)
        self.assertIn("[VI] One.", changed["OEBPS/c1.xhtml"].decode())   # sync retry
        self.assertIn("[BATCH] Two.", changed["OEBPS/c2.xhtml"].decode())
        self.assertTrue(sent)

    def test_pinned_submit_falls_back_to_unpinned(self):
        """Not every host serves a :batch endpoint, so a pinned submit may 404;
        the run must retry without the pin instead of dying."""
        attempts = []
        old_submit, old_wait, old_lock = te.batch_submit, te.batch_wait, dict(te.OPENROUTER_LOCK)
        te.OPENROUTER_LOCK.update(provider="StreamLake", enabled=True)

        def fake_submit(model, requests, provider=None, timeout=300):
            attempts.append(provider)
            if provider:
                raise te.BackendRequest("OpenRouter batch HTTP 404: no batch endpoint")
            return {"id": "batch_2", "status": "validating"}

        te.batch_submit, te.batch_wait = fake_submit, lambda *a, **k: {
            "status": "completed", "results": [], "usage": None}
        sent = []
        old_translate = te.translate
        te.translate = _echo_translate(sent)     # keep the sync retry off the network
        try:
            with tempfile.TemporaryDirectory() as tmp:
                te.translate_book_batch(self.BOOK, _doc_args(cache_dir=tmp, no_cache=False),
                                        "", [], [], [], "")
        finally:
            te.batch_submit, te.batch_wait, te.translate = old_submit, old_wait, old_translate
            te.OPENROUTER_LOCK.update(old_lock)
        self.assertEqual(attempts, ["StreamLake", None])

    def test_model_without_batch_variant_gets_a_hint(self):
        """The default model has no ':batch' endpoint; the failure must name
        concrete alternatives instead of a bare 400."""
        old_submit, old_lock = te.batch_submit, dict(te.OPENROUTER_LOCK)
        te.OPENROUTER_LOCK.update(provider="StreamLake", enabled=True)

        def fake_submit(model, requests, provider=None, timeout=300):
            raise te.BackendRequest("OpenRouter batch HTTP 400: no batch endpoint for model")

        te.batch_submit = fake_submit
        err = io.StringIO()
        try:
            with contextlib.redirect_stderr(err), tempfile.TemporaryDirectory() as tmp:
                with self.assertRaises(te.BackendRequest):
                    te.translate_book_batch(self.BOOK, _doc_args(cache_dir=tmp, no_cache=False),
                                            "", [], [], [], "")
        finally:
            te.batch_submit = old_submit
            te.OPENROUTER_LOCK.update(old_lock)
        self.assertIn("deepseek/deepseek-v4.1-flash", err.getvalue())
        self.assertIn(":batch", err.getvalue())

    def test_batch_usage_is_accounted(self):
        saved = dict(te.USAGE)
        for k in te.USAGE:
            te.USAGE[k] = 0 if k != "cost" else 0.0
        try:
            self._run()
            self.assertEqual(te.USAGE["requests"], 2)     # 2 chunk requests
            self.assertAlmostEqual(te.USAGE["cost"], 0.0021)
        finally:
            te.USAGE.update(saved)


class TestListModels(unittest.TestCase):
    """--list-models reads the public catalogue so the model pick comes from
    live prices; output price decides the bill, so 'cheap' sorts on it."""

    PAYLOAD = {"data": [
        {"id": "a/newest", "created": 300, "context_length": 1000,
         "pricing": {"prompt": "0.000001", "completion": "0.000002"}},
        {"id": "b/mid:batch", "created": 200, "context_length": 2000,
         "pricing": {"prompt": "0.0000005", "completion": "0.0000002"}},
        {"id": "b/mid", "created": 200, "context_length": 2000,
         "pricing": {"prompt": "0.000001", "completion": "0.0000004"}},
        {"id": "openrouter/auto", "created": 100, "context_length": 2000,
         "pricing": {"prompt": "-1000000", "completion": "-1000000"}},
    ]}

    def _run(self, pattern="", sort="new"):
        class FakeResp:
            def __enter__(self_inner):
                return self_inner

            def __exit__(self_inner, *a):
                return False

            def read(self_inner):
                return json.dumps(self.PAYLOAD).encode()

        old = te.urllib.request.urlopen
        te.urllib.request.urlopen = lambda *a, **k: FakeResp()
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                te.list_models(pattern, sort)
        finally:
            te.urllib.request.urlopen = old
        return out.getvalue()

    def test_newest_first_and_batch_flag(self):
        out = self._run()
        lines = out.strip().splitlines()
        self.assertTrue(lines[1].startswith("a/newest"))
        self.assertIn("b/mid ", out)                  # base model marked batch-capable
        self.assertIn("yes", out)
        self.assertNotIn("openrouter/auto", out)      # dynamic-pricing router skipped

    def test_cheapest_sorts_on_output_price(self):
        out = self._run(sort="cheap")
        self.assertTrue(out.strip().splitlines()[1].startswith("b/mid"))

    def test_pattern_filter_and_no_match(self):
        self.assertNotIn("a/newest", self._run(pattern="b/"))
        self.assertIn("no model matches", self._run(pattern="zzz"))


class TestSidecarFiles(unittest.TestCase):
    """cast/glossary/instructions beside the EPUB are picked up automatically,
    so a series does not need three flags on every run."""

    def _tree(self, tmp, names):
        for name in names:
            with open(os.path.join(tmp, name), "w", encoding="utf-8") as f:
                f.write("x\ty\n")
        return os.path.join(tmp, "Book Volume 1.epub")

    def test_per_volume_beats_series_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            epub = self._tree(tmp, ["cast.txt", "Book Volume 1.cast.txt"])
            got = te.resolve_sidecar("cast", epub, None)
            self.assertEqual(os.path.basename(got), "Book Volume 1.cast.txt")

    def test_series_file_used_when_no_volume_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            epub = self._tree(tmp, ["glossary.txt"])
            self.assertEqual(os.path.basename(te.resolve_sidecar("glossary", epub, None)),
                             "glossary.txt")

    def test_explicit_flag_wins_and_missing_is_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            epub = self._tree(tmp, ["cast.txt"])
            self.assertEqual(te.resolve_sidecar("cast", epub, "/elsewhere/my.txt"),
                             "/elsewhere/my.txt")
            self.assertIsNone(te.resolve_sidecar("instructions", epub, None))

    def test_load_sidecars_fills_args_and_respects_no_sidecar(self):
        with tempfile.TemporaryDirectory() as tmp:
            epub = self._tree(tmp, ["cast.txt", "instructions.txt"])
            args = _doc_args(input=epub, cast=None, glossary=None, instructions=None,
                             no_sidecar=False)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                te.load_sidecars(args)
            self.assertEqual(os.path.basename(args.cast), "cast.txt")
            self.assertEqual(os.path.basename(args.instructions), "instructions.txt")
            self.assertIsNone(args.glossary)
            self.assertIn("[sidecar]", out.getvalue())

            args.no_sidecar = True
            args.cast = None
            te.load_sidecars(args)
            self.assertIsNone(args.cast)


class TestCostAccounting(unittest.TestCase):
    """The run reports what it really spent: OpenRouter returns a dollar cost,
    DeepSeek returns tokens only."""

    def setUp(self):
        self._saved = dict(te.USAGE)
        for k in te.USAGE:
            te.USAGE[k] = 0 if k != "cost" else 0.0

    def tearDown(self):
        te.USAGE.update(self._saved)

    def test_openrouter_usage_with_cost(self):
        te._account_usage({"prompt_tokens": 1000, "completion_tokens": 200, "cost": 0.0123,
                           "prompt_tokens_details": {"cached_tokens": 800}})
        self.assertEqual((te.USAGE["requests"], te.USAGE["input"], te.USAGE["cached"],
                          te.USAGE["output"]), (1, 1000, 800, 200))
        self.assertAlmostEqual(te.USAGE["cost"], 0.0123)
        self.assertIn("$0.0123", te.usage_summary())

    def test_deepseek_usage_with_cache_hit_tokens(self):
        te._account_usage({"prompt_tokens": 500, "completion_tokens": 50,
                           "prompt_cache_hit_tokens": 400, "prompt_cache_miss_tokens": 100})
        self.assertEqual(te.USAGE["cached"], 400)
        self.assertEqual(te.USAGE["cost"], 0.0)
        self.assertNotIn("$", te.usage_summary())

    def test_garbage_and_empty_usage_is_ignored(self):
        for bad in (None, "x", 7, {}):
            te._account_usage(bad)
        self.assertEqual(te.USAGE["requests"], 0)
        self.assertEqual(te.usage_summary(), "")


class TestDeepSeekPeak(unittest.TestCase):
    """Peak tokens cost double, so the run warns when it starts inside a peak
    window: 01:00-04:00 and 06:00-10:00 UTC, Mon-Fri."""

    def _ts(self, y, m, d, h):
        return datetime.datetime(y, m, d, h, 30, tzinfo=datetime.timezone.utc).timestamp()

    def test_weekday_peak_windows(self):
        # 2026-10-05 is a Monday
        self.assertTrue(te.is_deepseek_peak(self._ts(2026, 10, 5, 1)))
        self.assertTrue(te.is_deepseek_peak(self._ts(2026, 10, 5, 6)))
        self.assertFalse(te.is_deepseek_peak(self._ts(2026, 10, 5, 4)))
        self.assertFalse(te.is_deepseek_peak(self._ts(2026, 10, 5, 10)))
        self.assertFalse(te.is_deepseek_peak(self._ts(2026, 10, 5, 12)))

    def test_weekend_is_always_off_peak(self):
        # 2026-10-10 is a Saturday, 2026-10-11 a Sunday
        self.assertFalse(te.is_deepseek_peak(self._ts(2026, 10, 10, 2)))
        self.assertFalse(te.is_deepseek_peak(self._ts(2026, 10, 11, 7)))


class TestOpenRouterPayload(unittest.TestCase):
    def test_sample_params_and_provider_lock(self):
        pl = te._openrouter_payload("deepseek/deepseek-v4-flash-0731", "s", "u", 0.38, 200, False)
        self.assertEqual(pl["top_p"], 0.88)
        self.assertEqual(pl["frequency_penalty"], 0.05)
        self.assertEqual(pl["presence_penalty"], 0.0)
        self.assertEqual(pl["reasoning"], {"enabled": False})
        self.assertEqual(pl["provider"], {"order": [te.OPENROUTER_PROVIDER],
                                          "allow_fallbacks": False})

    def test_json_mode_and_lock_disable(self):
        pl = te._openrouter_payload("m", "s", "u", 0.38, 200, True)
        self.assertEqual(pl["response_format"], {"type": "json_object"})
        old = te.OPENROUTER_LOCK["enabled"]
        te.OPENROUTER_LOCK["enabled"] = False
        try:
            pl = te._openrouter_payload("m", "s", "u", 0.38, 200, False)
            self.assertNotIn("provider", pl)
        finally:
            te.OPENROUTER_LOCK["enabled"] = old


class TestQaReview(unittest.TestCase):
    def test_qa_review_document_calls_translate(self):
        calls = []

        def fake_translate(model, system, user, temperature, max_tokens, timeout,
                           json_mode=False, provider="openrouter",
                           openrouter_delay=0.0, **kwargs):
            calls.append((system, user, temperature, max_tokens))
            return "KHÔNG CÓ LỖI"

        old = te.translate
        te.translate = fake_translate
        try:
            report = te.qa_review_document("src text", "dst text", "gl", "cast",
                                           "ins", "m", 0.38, 12000, 60, 4096,
                                           "openrouter")
            self.assertEqual(report, "KHÔNG CÓ LỖI")
            sys_p, user, temp, max_tokens = calls[0]
            self.assertIn("QA/QC", sys_p)
            self.assertIn("SOURCE:\nsrc text", user)
            self.assertIn("dst text", user)
            self.assertIn("GLOSSARY:\ngl", user)
            self.assertEqual(temp, 0.1)
            self.assertEqual(max_tokens, 8000)
        finally:
            te.translate = old

    def test_qa_caps_long_chapters(self):
        long_src = "x" * 60000

        def fake_translate(model, system, user, temperature, max_tokens, timeout,
                           json_mode=False, provider="openrouter",
                           openrouter_delay=0.0, **kwargs):
            self.assertLessEqual(len(user), 50000 * 2 + 2000)
            self.assertIn("truncated", user)
            return "KHÔNG CÓ LỖI"

        old = te.translate
        te.translate = fake_translate
        try:
            te.qa_review_document(long_src, "short dst", "", "", "", "m", 0.38,
                                  12000, 60, 4096, "openrouter")
        finally:
            te.translate = old


class TestStripFurigana(unittest.TestCase):
    def test_strip_furigana_html(self):
        html = '<p><ruby>漢字<rt>かんじ</rt><rp>(</rp></ruby>と<ruby>文<rt>ふみ</rt></ruby>字</p>'
        soup = te.strip_furigana(html)
        self.assertNotIn("かんじ", str(soup))
        self.assertNotIn("ふみ", str(soup))
        self.assertIn("漢字と文字", soup.get_text())


class TestImgAltTranslation(unittest.TestCase):
    def test_img_alt_extracted_and_translated(self):
        html = '<div><p>Story</p><img src="ill.jpg" alt="A brave knight" title="Cover art"/></div>'
        soup = BeautifulSoup(html, "html.parser")

        def fake_translate(model, system, user, temperature, max_tokens, timeout,
                           json_mode=False, provider="openrouter",
                           openrouter_delay=0.0, **kwargs):
            return '{"t": ["Một hiệp sĩ dũng cảm", "Ảnh bìa"]}'

        old = te.translate
        te.translate = fake_translate
        try:
            n = te.translate_img_attrs(soup, "m", "s", "fs", 0.38, 1000, 60, 1, 4096, "openrouter")
            self.assertEqual(n, 2)
            img = soup.find("img")
            self.assertEqual(img["alt"], "Một hiệp sĩ dũng cảm")
            self.assertEqual(img["title"], "Ảnh bìa")
        finally:
            te.translate = old


class TestCompactJsonSchema(unittest.TestCase):
    def test_translate_chunk_compact_json(self):
        def fake_translate(model, system, user, temperature, max_tokens, timeout,
                           json_mode=False, provider="openrouter",
                           openrouter_delay=0.0, **kwargs):
            req = json.loads(user)
            self.assertIn("b", req)
            self.assertEqual(req["b"], ["Hello", "World"])
            return '{"t": ["Xin chào", "Thế giới"]}'

        old = te.translate
        te.translate = fake_translate
        try:
            out = te.translate_chunk("m", "s", "fs", ["Hello", "World"], 0.38, 1000, 60, 1, 4096, "openrouter")
            self.assertEqual(out, ["Xin chào", "Thế giới"])
        finally:
            te.translate = old


class TestDeepSeekPayload(unittest.TestCase):
    def test_payload_structure_and_json_mode(self):
        pl = te._deepseek_payload("deepseek-v4-flash", "system prompt", "user prompt", 0.38, 12000, True)
        self.assertEqual(pl["model"], "deepseek-v4-flash")
        self.assertEqual(pl["temperature"], 0.38)
        self.assertEqual(pl["max_tokens"], 8192)  # capped at 8192
        self.assertEqual(pl["response_format"], {"type": "json_object"})
        self.assertEqual(pl["thinking"], {"type": "disabled"})  # reasoning off
        self.assertEqual(pl["top_p"], 0.88)
        self.assertEqual(pl["frequency_penalty"], 0.05)
        self.assertEqual(pl["presence_penalty"], 0.0)
        self.assertEqual(len(pl["messages"]), 2)
        self.assertEqual(pl["messages"][0], {"role": "system", "content": "system prompt"})
        self.assertEqual(pl["messages"][1], {"role": "user", "content": "user prompt"})

    def test_payload_plain_mode(self):
        pl = te._deepseek_payload("deepseek-v4-flash", "s", "u", 0.38, 2000, False)
        self.assertNotIn("response_format", pl)
        self.assertEqual(pl["max_tokens"], 2000)


class TestDeepSeekProvider(unittest.TestCase):
    def test_translate_routes_to_deepseek(self):
        called = []

        def fake_translate_deepseek(model, system, user, temperature, max_tokens, timeout, json_mode=False, delay=0.0):
            called.append((model, system, user, temperature, max_tokens, json_mode, delay))
            return "Bản dịch DeepSeek"

        old = te._translate_deepseek
        te._translate_deepseek = fake_translate_deepseek
        try:
            res = te.translate("deepseek-v4-flash", "sys", "usr", 0.38, 4000, 60,
                               json_mode=True, provider="deepseek", deepseek_delay=0.5)
            self.assertEqual(res, "Bản dịch DeepSeek")
            self.assertEqual(len(called), 1)
            self.assertEqual(called[0], ("deepseek-v4-flash", "sys", "usr", 0.38, 4000, True, 0.5))
        finally:
            te._translate_deepseek = old


if __name__ == "__main__":
    unittest.main()