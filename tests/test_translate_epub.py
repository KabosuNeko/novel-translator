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
    def test_chain_openrouter_only(self):
        """OpenRouter is the only cloud backend; the chain never includes
        another provider, so a provider swap can never happen mid-run."""
        self.assertEqual(
            [p for p, _ in te._cloud_chain("openrouter", {"openrouter": 2.0})],
            ["openrouter"],
        )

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
                           json_mode=False, num_ctx=4096, provider="openrouter",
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
                           json_mode=False, num_ctx=4096, provider="openrouter",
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
                           json_mode=False, num_ctx=4096, provider="openrouter",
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
                           json_mode=False, num_ctx=4096, provider="openrouter",
                           openrouter_delay=0.0, **kwargs):
            req = json.loads(user)
            self.assertIn("b", req)
            self.assertEqual(req["b"], ["Hello", "World"])
            return '{"t": ["Xin chào", "Thế giới"]}'

        import json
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