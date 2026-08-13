#!/usr/bin/env python3
# noqa: SIZE_OK — standalone single-responsibility CLI (translate EPUB via
# cloud/Ollama backends). Kept as one file per AGENTS.md convention.
"""Batch-translate EPUB novels (English/Japanese/Chinese -> Vietnamese).

Reads an EPUB, extracts chapter text, translates it via OpenRouter
(or a local Ollama model), and writes a new EPUB preserving the original
structure: images, CSS, fonts and inline text formatting
(italic/bold/underline/sup/sub) are kept.

Design notes:
- Chunks of consecutive paragraphs are sent as a JSON array and the model
  must answer with a parallel JSON array, which keeps block boundaries exact.
- Inline formatting is protected with [[tag]]...[[/tag]] tokens; the model
  preserves them and they are converted back to real tags afterwards.
- Each chapter is cached so an interrupted run can resume.

Primary language pairs: English -> Vietnamese, Japanese -> Vietnamese,
Chinese -> Vietnamese.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

from bs4 import BeautifulSoup

DEFAULT_MODEL = "gemma4:e4b"
DEFAULT_PROVIDER = "openrouter"
# OpenRouter is the only cloud backend. Ollama is never an automatic
# fallback — it runs only when provider=='ollama' is requested.
OLLAMA_URL = "http://localhost:11434"
CHAT_URL = OLLAMA_URL + "/api/chat"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
# deepseek v4-flash 0731: re-post-trained official build (31/07), 1M ctx,
# output cap 384K. "0731" beats the bare alias which tracks the older preview;
# reasoning is disabled in the payload (thinking burns the JSON answer budget).
DEFAULT_OPENROUTER_MODEL = "deepseek/deepseek-v4-flash-0731"
DEEPSEEK_URL = "https://api.deepseek.com/chat/completions"
# Official DeepSeek API: "deepseek-v4-flash" always serves the latest build
# (currently the 0731 re-post-train). The legacy "deepseek-chat" name maps to
# it today but is scheduled for removal, so never use it.
DEFAULT_DEEPSEEK_MODEL = "deepseek-v4-flash"
# OpenRouter endpoint-provider lock: only this provider is used and endpoint
# fallback is forbidden, so a mid-run provider swap can never change
# context/quality. Default "StreamLake" (JSON round-trip compatible, 60 tps
# measured, ~40 % off list price); DeepSeek official is the only one
# guaranteed to run the 0731 build. Override via --or-provider,
# disable via --no-or-lock.
OPENROUTER_PROVIDER = "StreamLake"
OPENROUTER_LOCK = {"provider": OPENROUTER_PROVIDER, "enabled": True}
# Extra sampling params for OpenRouter requests (chosen setup: temperature 0.38
# is the CLI default; these keep output consistent for long translation runs).
OPENROUTER_SAMPLE_PARAMS = {"top_p": 0.88, "frequency_penalty": 0.05,
                            "presence_penalty": 0.0}
ENV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")

# Reading-comfort CSS appended to every stylesheet of the output EPUB (unless
# --no-relax-css). Mirrors the Anoseka reader layout the user prefers: block
# spacing between paragraphs, no first-line indent, relaxed line-height, soft
# side margins. Appended AFTER the publisher CSS so equal-specificity rules win
# in cascade; class-based rules (e.g. .section-marking, .noindent) still win.
READING_CSS_MARKER = "/* ---- reading-layout (anoseka) ---- */"
READING_CSS = READING_CSS_MARKER + """
body {
  line-height: 1.4;
  margin-left: 5pt;
  margin-right: 5pt;
}
p {
  margin: 1em 0;
  text-indent: 0;
}
h1, h2, h3, h4 {
  text-indent: 0;
  text-align: left;
  line-height: 1.3;
  margin-top: 1.2em;
  margin-bottom: 0.6em;
}
"""


def load_env(path: str = ENV_PATH) -> None:
    """Load KEY=VALUE lines from .env into os.environ (never overwrite)."""
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


load_env()

def _collect_env_keys(prefix: str) -> list:
    """Return API keys from env vars starting with `prefix`.

    Ordered deterministically: un-suffixed / `_1` first, then `_2`, `_3`, ...
    so the primary (e.g. paid) key is used before aux/free ones instead of
    relying on the arbitrary `os.environ` dict order.
    """
    def _rank(item):
        rest = item[0][len(prefix):].lstrip("_")
        return (0 if not rest else int(rest), item[0])

    entries = []
    for k, v in os.environ.items():
        if k.startswith(prefix) and v:
            for s in v.split(","):
                if s.strip():
                    entries.append((k, s.strip()))
    entries.sort(key=_rank)
    return [val for _name, val in entries]


OPENROUTER_KEYS = _collect_env_keys("OPENROUTER_API_KEY")
_OPENROUTER_KEY_IDX = 0
DEEPSEEK_KEYS = _collect_env_keys("DEEPSEEK_API_KEY")
_DEEPSEEK_KEY_IDX = 0

# --parallel translates chapters in threads; key selection/rotation is shared
# global state, so it must be atomic to avoid two threads using the same key.
_KEY_LOCK = threading.Lock()


def _openrouter_key() -> str:
    global _OPENROUTER_KEY_IDX
    with _KEY_LOCK:
        if not OPENROUTER_KEYS:
            raise RuntimeError(
                "OPENROUTER_API_KEY is not set. Add it to .env as OPENROUTER_API_KEY=... "
                "(get one at https://openrouter.ai/settings/keys)"
            )
        if _OPENROUTER_KEY_IDX >= len(OPENROUTER_KEYS):
            _OPENROUTER_KEY_IDX = 0
        return OPENROUTER_KEYS[_OPENROUTER_KEY_IDX]


def _rotate_openrouter_key() -> None:
    global _OPENROUTER_KEY_IDX
    with _KEY_LOCK:
        _OPENROUTER_KEY_IDX += 1


def _deepseek_key() -> str:
    global _DEEPSEEK_KEY_IDX
    with _KEY_LOCK:
        if not DEEPSEEK_KEYS:
            raise RuntimeError(
                "DEEPSEEK_API_KEY is not set. Add it to .env as DEEPSEEK_API_KEY=... "
                "(get one at https://platform.deepseek.com/api_keys)"
            )
        if _DEEPSEEK_KEY_IDX >= len(DEEPSEEK_KEYS):
            _DEEPSEEK_KEY_IDX = 0
        return DEEPSEEK_KEYS[_DEEPSEEK_KEY_IDX]


def _rotate_deepseek_key() -> None:
    global _DEEPSEEK_KEY_IDX
    with _KEY_LOCK:
        _DEEPSEEK_KEY_IDX += 1

INLINE_TAGS = ("a", "i", "em", "b", "strong", "u", "sup", "sub", "ruby", "rt", "rp", "span", "code")
KEEP_ATTRS = {
    "a": ("href", "id", "title"),
    "span": ("class",),
}
SENTINEL = "[["
SENTINEL_CLOSE = "]]"
TOKEN_RE = re.compile(r"\[\[([a-z]+)([^\]]*)\]\](.*?)\[\[/\1\]\]", re.DOTALL)
TOKEN_OPEN_RE = re.compile(r"\[\[([a-z]+)[^\]]*\]\]")

LANGS = {
    "en": "English",
    "ja": "Japanese",
    "zh": "Chinese",
    "ko": "Korean",
    "vi": "Vietnamese",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
    "ru": "Russian",
}


def lang_name(code: str) -> str:
    return LANGS.get(code.lower(), code)


def resolve_href(base_dir: str, href: str) -> str:
    """Resolve an OPF-relative href (with #fragment, ./, ../) to a zip entry name."""
    href = href.split("#")[0].lstrip("/")
    parts = (base_dir.split("/") if base_dir else []) + href.split("/")
    out = []
    for p in parts:
        if p in ("", "."):
            continue
        if p == "..":
            if out:
                out.pop()
        else:
            out.append(p)
    return "/".join(out)


def read_epub(path: str) -> dict:
    """Read an EPUB into memory.

    Returns {entries: {zip_name: bytes}, spine: [zip_name, ...], opf_name,
    lang: dc:language or None}.
    """
    with zipfile.ZipFile(path) as z:
        entries = {n: z.read(n) for n in z.namelist()}

    container = entries.get("META-INF/container.xml")
    if container is None:
        raise ValueError("Not a valid EPUB: missing META-INF/container.xml")
    croot = ET.fromstring(container)
    rootfile = croot.find(".//{urn:oasis:names:tc:opendocument:xmlns:container}rootfile")
    if rootfile is None:
        rootfile = croot.find(".//rootfile")
    if rootfile is None:
        raise ValueError("Not a valid EPUB: container.xml has no rootfile")
    opf_name = rootfile.get("full-path")
    opf = entries.get(opf_name)
    if opf is None:
        raise ValueError(f"Not a valid EPUB: missing OPF {opf_name}")

    oroot = ET.fromstring(opf)
    base_dir = os.path.dirname(opf_name)

    manifest = {}
    for item in oroot.findall(".//{*}manifest/{*}item"):
        manifest[item.get("id")] = item.get("href")

    spine_names = []
    for ref in oroot.findall(".//{*}spine/{*}itemref"):
        href = manifest.get(ref.get("idref"))
        if href:
            spine_names.append(resolve_href(base_dir, href))

    lang = None
    lang_el = oroot.find(".//{*}metadata/{*}language")
    if lang_el is not None and (lang_el.text or "").strip():
        lang = lang_el.text.strip()[:2]

    return {"entries": entries, "spine": spine_names, "opf_name": opf_name, "lang": lang}


def write_epub(book: dict, out_path: str, changed: dict[str, bytes]) -> None:
    """Write a new EPUB from the original entries, replacing changed ones."""
    names = list(book["entries"].keys())
    mimetype_name = "mimetype" if "mimetype" in book["entries"] else None

    def writestr(zf, name: str, data: bytes, force_store: bool):
        zi = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
        zf.writestr(zi, data, compress_type=zipfile.ZIP_STORED if force_store else zipfile.ZIP_DEFLATED)

    with zipfile.ZipFile(out_path, "w") as z:
        if mimetype_name:
            writestr(z, mimetype_name, book["entries"][mimetype_name], force_store=True)
        for name in names:
            if name == mimetype_name:
                continue
            writestr(z, name, changed.get(name, book["entries"][name]), force_store=False)

    with zipfile.ZipFile(out_path) as z:
        if z.testzip() is not None:
            raise RuntimeError("output EPUB corrupted")


def apply_reading_css(book: dict) -> int:
    """Append READING_CSS to every stylesheet in the book so the output reads
    airier (paragraph gaps, no text-indent, relaxed line-height) like Anoseka.

    Idempotent (marker check), so re-running or applying to an already-relaxed
    EPUB never double-appends. Returns the number of stylesheets touched.
    """
    n = 0
    for name in list(book["entries"]):
        if not name.lower().endswith(".css"):
            continue
        css = book["entries"][name].decode("utf-8", errors="replace")
        if READING_CSS_MARKER in css:
            continue
        book["entries"][name] = (css.rstrip() + "\n" + READING_CSS).encode("utf-8")
        n += 1
    return n


def set_epub_lang(book: dict, dst_lang: str) -> None:
    """Best-effort: set <dc:language> in content.opf to the target language."""
    opf = book["entries"].get(book["opf_name"])
    if not opf:
        return
    try:
        ns = "{http://purl.org/dc/elements/1.1/}"
        oroot = ET.fromstring(opf)
        for lang_el in oroot.findall(f".//{ns}language"):
            lang_el.text = dst_lang
        book["entries"][book["opf_name"]] = ET.tostring(oroot, encoding="utf-8", xml_declaration=True)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Metadata localization + publisher-page cleanup (runs before the final EPUB is
# written, so every file in the package is translated, not just the spine).
# ---------------------------------------------------------------------------

NCX_NS = "http://www.daisy.org/z3986/2005/ncx/"

# Genre-NEUTRAL nav labels (book furniture, not series terms): used only as a
# fallback when no translated TOC page exists to borrow the labels from.
FALLBACK_VI_LABELS = {
    "Cover": "Bìa",
    "Title": "Bìa",
    "Table of Contents": "Mục lục",
    "Contents": "Mục lục",
    "Prologue": "Mở đầu",
    "Epilogue": "Lời kết",
    "Afterword": "Lời bạt",
    "Author's Afterword": "Lời bạt của tác giả",
    "Illustrations": "Minh hoạ",
    "Color Illustration(s)": "Minh hoạ màu",
    "Map": "Bản đồ",
    "Copyright": "Bản quyền",
    "Sign-Up": "Trang đăng ký",
    "Sign-up": "Trang đăng ký",
    "Sign up": "Trang đăng ký",
    # Chinese (simplified/traditional) nav labels, same book-furniture role.
    "封面": "Bìa",
    "目录": "Mục lục",
    "目錄": "Mục lục",
    "序章": "Mở đầu",
    "尾声": "Lời kết",
    "尾聲": "Lời kết",
    "后记": "Lời bạt",
    "後記": "Lời bạt",
    "插图": "Minh hoạ",
    "插圖": "Minh hoạ",
    "彩插": "Minh hoạ màu",
    "版权": "Bản quyền",
    "版權": "Bản quyền",
}


def localize_title(title: str) -> str:
    """Localize only the volume marker of a book title, keeping the series name.

    Genre-agnostic: only handles the universal volume phrasing
    ("Volume N" / "Vol. N" in EN, "第N巻" in JA, "第N卷" in ZH -> "Tập N");
    everything else is left untouched because a series name must never be
    rewritten by a rules table.
    """
    t = re.sub(r"\b(?:Volume|Vol\.?)\s+(\d+)\b", r"Tập \1", title, flags=re.IGNORECASE)
    t = re.sub(r"第\s*(\d+)\s*[巻卷]", r"Tập \1", t)
    return t


# CJK chapter labels use Chinese numerals ("第一章" = chapter 1) which a digit
# regex cannot map; this converts the numeral between 第 and 章 (1..9999).
_CN_NUMERALS = {"零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
                "六": 6, "七": 7, "八": 8, "九": 9}
_CN_UNITS = {"十": 10, "百": 100, "千": 1000}


def _cn_numeral_to_arabic(s: str) -> str | None:
    total = 0
    cur = 0
    for ch in s:
        if ch in _CN_NUMERALS:
            cur = _CN_NUMERALS[ch]
        elif ch in _CN_UNITS:
            total += (cur or 1) * _CN_UNITS[ch]
            cur = 0
        else:
            return None
    return str(total + cur) if s else None


def _ncx_label_text(label: str, en2vi: dict, dst: str) -> str:
    """Translate one toc.ncx navLabel.

    Exact match wins, then "Chapter N" / "第N章" (Latin or Chinese numerals)
    is matched by its number against the translated TOC labels (covers
    EN/NCX label mismatches like the community rename of a character), then
    the static genre-neutral table. Labels that still can't be translated
    are kept unchanged rather than invented.
    """
    if label in en2vi:
        return en2vi[label]
    m = re.match(r"^第\s*([零一二三四五六七八九十百千两]+)\s*章", label)
    if m and _cn_numeral_to_arabic(m.group(1)) is not None:
        label = "第" + _cn_numeral_to_arabic(m.group(1)) + "章"
    m = re.match(r"^(?:Chapter|Chương)\s+(\d+)", label, re.IGNORECASE)
    if not m:
        m = re.match(r"^第\s*(\d+)\s*章", label)
    if m:
        num = m.group(1)
        for en, vi in en2vi.items():
            em = re.match(r"^(?:Chapter|Chương)\s+(\d+)", en, re.IGNORECASE)
            if em and em.group(1) == num:
                return vi
        if dst.lower().startswith("vi"):
            return "Chương " + num
    if dst.lower().startswith("vi"):
        return FALLBACK_VI_LABELS.get(label, label)
    return label


def _toc_label_pairs(book: dict, changed: dict) -> tuple:
    """Return (en_labels, vi_labels) from the translated TOC page, if any.

    The TOC is a usual-spine page, so when translated its label list lines up
    positionally with the original; using it keeps every genre consistent
    (the model settled the labels once, the NCX reuses them).
    """
    for name in book["spine"]:
        if "toc" not in os.path.basename(name).lower():
            continue
        if name not in book["entries"] or name not in changed:
            continue
        en_html = book["entries"][name].decode("utf-8", errors="replace")
        vi_html = changed[name]
        if isinstance(vi_html, bytes):
            vi_html = vi_html.decode("utf-8", errors="replace")
        en_li = [li.get_text(" ", strip=True) for li in BeautifulSoup(en_html, "html.parser").find_all("li")]
        vi_li = [li.get_text(" ", strip=True) for li in BeautifulSoup(vi_html, "html.parser").find_all("li")]
        if en_li and len(en_li) == len(vi_li):
            return en_li, vi_li
    return [], []


def localize_meta(book: dict, changed: dict, dst: str) -> None:
    """Translate the sidecar metadata files (toc.ncx labels, OPF title) too.

    Runs right before the output is written so almost every file shipped in
    the EPUB is in the target language, not only the spine content: the nav
    labels borrow the already-translated TOC page (exact + chapter-number
    matching), the <dc:title>/<docTitle> only gets volume markers localized.
    """
    en_labels, vi_labels = _toc_label_pairs(book, changed)
    en2vi = dict(zip(en_labels, vi_labels)) if en_labels else {}

    opf = book["entries"].get(book["opf_name"])
    if opf:
        try:
            ns = "{http://purl.org/dc/elements/1.1/}"
            oroot = ET.fromstring(opf)
            for title_el in oroot.findall(f".//{ns}title"):
                if title_el.text:
                    title_el.text = localize_title(title_el.text)
            book["entries"][book["opf_name"]] = ET.tostring(oroot, encoding="utf-8", xml_declaration=True)
        except Exception:
            pass

    ncx_name = next((n for n in book["entries"] if n.lower().endswith(".ncx")), None)
    if ncx_name:
        try:
            nroot = ET.fromstring(book["entries"][ncx_name])
            for nav_label in nroot.iter(f"{{{NCX_NS}}}navLabel"):
                text_el = nav_label.find(f"{{{NCX_NS}}}text")
                if text_el is not None and text_el.text:
                    text_el.text = _ncx_label_text(text_el.text, en2vi, dst)
            doc_title = nroot.find(f"{{{NCX_NS}}}docTitle/{{{NCX_NS}}}text")
            if doc_title is not None and doc_title.text:
                doc_title.text = localize_title(doc_title.text)
            book["entries"][ncx_name] = ET.tostring(nroot, encoding="utf-8", xml_declaration=True)
        except Exception:
            pass

    _localize_nav(book, changed, en2vi, dst)


def _localize_nav(book: dict, changed: dict, en2vi: dict, dst: str) -> None:
    """Localize the EPUB3 nav document (nav.xhtml) that some publishers use
    INSTEAD of toc.ncx; readers navigate via its <a> labels, so the labels
    must be translated and their hrefs kept. Nav documents in the spine were
    already translated as content by translate_document, so they are skipped.
    """
    for name, data in list(book["entries"].items()):
        if name in changed:
            continue
        lower = name.lower()
        if not lower.endswith((".xhtml", ".html", ".htm")):
            continue
        if 'epub:type="toc"' not in data.decode("utf-8", errors="replace"):
            continue
        try:
            soup = BeautifulSoup(data.decode("utf-8", errors="replace"), "html.parser")
            nav = soup.find("nav", attrs={"epub:type": "toc"}) or soup.find("nav", id="toc")
            if nav is None:
                continue
            for li in nav.find_all("li"):
                a = li.find("a")
                if a and a.get_text(" ", strip=True):
                    a.string = _ncx_label_text(a.get_text(" ", strip=True), en2vi, dst)
            book["entries"][name] = str(soup).encode("utf-8")
        except Exception:
            pass


DEFAULT_STRIP_KEYWORDS = ("copyright", "signup", "sign-up", "colophon", "credit", "logo", "banner")


def strip_publisher(book: dict, changed: dict, keywords: tuple = DEFAULT_STRIP_KEYWORDS) -> list:
    """Drop publisher boilerplate from the final package: credit/copyright/
    sign-up pages AND their images (a publisher's logo/banner usually carries
    the publisher's name or a keyword like logo/banner/credit in its filename),
    plus the OPF manifest + spine + toc.ncx references, so the EPUB stays valid.

    Match is a lowercase substring test on basename of pages and image files,
    so any publisher's naming style is handled without series-specific rules.
    """
    keywords = tuple(k.strip().lower() for k in keywords if k.strip())
    if not keywords:
        return []
    PUB_IMAGES = (".jpg", ".jpeg", ".png", ".gif", ".webp", ".svg", ".avif")
    targets = []
    for name in book["entries"]:
        low = name.lower()
        if not (low.endswith((".xhtml", ".html", ".htm")) or low.endswith(PUB_IMAGES)):
            continue
        base = os.path.basename(name).lower()
        if any(k in base for k in keywords):
            targets.append(name)
    if not targets:
        return []
    for name in targets:
        book["entries"].pop(name, None)
        changed.pop(name, None)

    opf_name = book["opf_name"]
    opf = book["entries"].get(opf_name)
    if opf:
        try:
            oroot = ET.fromstring(opf)
            base_dir = os.path.dirname(opf_name)
            manifest = oroot.find(".//{*}manifest")
            spine = oroot.find(".//{*}spine")
            drop_ids = set()
            if manifest is not None:
                for it in list(manifest.findall("{*}item")):
                    if resolve_href(base_dir, it.get("href") or "") in targets:
                        drop_ids.add(it.get("id"))
                        manifest.remove(it)
            if spine is not None:
                for ref in list(spine.findall("{*}itemref")):
                    if ref.get("idref") in drop_ids:
                        spine.remove(ref)
            book["entries"][opf_name] = ET.tostring(oroot, encoding="utf-8", xml_declaration=True)
        except Exception:
            pass

    for name in list(book["entries"]):
        if not name.lower().endswith(".ncx"):
            continue
        try:
            nroot = ET.fromstring(book["entries"][name])
            nav_map = nroot.find(f"{{{NCX_NS}}}navMap")
            if nav_map is None:
                continue
            base_dir = os.path.dirname(opf_name)
            for point in list(nav_map.findall(f"{{{NCX_NS}}}navPoint")):
                content = point.find(f"{{{NCX_NS}}}content")
                if content is not None and resolve_href(base_dir, content.get("src") or "") in targets:
                    nav_map.remove(point)
            book["entries"][name] = ET.tostring(nroot, encoding="utf-8", xml_declaration=True)
        except Exception:
            pass
    return targets


BLOCK_TAGS = ("p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "blockquote", "td", "dt", "dd", "figcaption")


def iter_blocks(soup: BeautifulSoup):
    for tag in soup.find_all(BLOCK_TAGS):
        if tag.get_text(" ", strip=False).strip():
            yield tag
    for div in soup.find_all("div"):
        if div.find(BLOCK_TAGS) or div.find("div"):
            continue
        if div.get_text(" ", strip=False).strip():
            yield div


def strip_furigana(html_or_soup):
    """Remove <rt>/<rp> (furigana readings) from ruby markup before
    sending to the LLM. Keeps the base kanji text and unwraps <ruby>."""
    if isinstance(html_or_soup, str):
        if "<rt" not in html_or_soup and "<rp" not in html_or_soup and "<ruby" not in html_or_soup:
            return BeautifulSoup(html_or_soup, "html.parser")
        soup = BeautifulSoup(html_or_soup, "html.parser")
    else:
        soup = html_or_soup
    for tag in soup.find_all(["rt", "rp"]):
        tag.decompose()
    for tag in soup.find_all("ruby"):
        tag.unwrap()
    return soup


def protect_node(node) -> str:
    """Recursively convert one DOM node into text with inline tokens.

    Inline tags become [[tag attr=".."]]...[[/tag]] so nesting (ruby, a>img,
    spans) survives; everything else keeps its text but loses the tag.
    """
    if isinstance(node, str):
        return node
    name = node.name.lower()
    if name in INLINE_TAGS:
        parts = []
        for k, v in node.attrs.items():
            if k not in KEEP_ATTRS.get(name, ()):
                continue
            # BeautifulSoup stores class/rel as lists -> join to one value so the
            # sentinel regex ([^\]]*) never sees a stray ']' inside the attr.
            if isinstance(v, list):
                v = " ".join(v)
            parts.append(f' {k}="{v}"')
        inner = "".join(protect_node(c) for c in node.contents)
        return f"{SENTINEL}{name}{''.join(parts)}{SENTINEL_CLOSE}{inner}{SENTINEL}/{name}{SENTINEL_CLOSE}"
    return "".join(protect_node(c) for c in node.contents)


def protect_inline(inner_html: str) -> tuple[str, bool]:
    """Replace inline tag pairs with [[tag attr=".."]]...[[/tag]] tokens.

    Returns (text, ok). ok=False when the source already contains [[ or ]]
    so nothing is protected (avoids corrupting the text).
    """
    if SENTINEL in inner_html or SENTINEL_CLOSE in inner_html:
        return BeautifulSoup(inner_html, "html.parser").get_text(" ", strip=False), False
    soup = BeautifulSoup(inner_html, "html.parser")
    return "".join(protect_node(c) for c in soup.contents), True


def restore_sentinels(text: str) -> tuple[str, bool]:
    """Convert [[attr]]...[[/tag]] tokens back into real tags.

    Runs repeatedly until stable so nested tokens (ruby>rt, a>span) are all
    unwound. Returns (html, ok); ok=False when the token balance is broken so
    the caller can retry the chunk or drop the formatting.
    """
    opens = TOKEN_OPEN_RE.findall(text)
    closes = re.findall(r"\[\[/([a-z]+)\]\]", text)
    if len(opens) != len(closes):
        return text, False

    def repl(m):
        attrs = m.group(2).strip()
        return f"<{m.group(1)}{(' ' + attrs) if attrs else ''}>{m.group(3)}</{m.group(1)}>"

    prev = None
    while prev != text:
        prev = text
        text = TOKEN_RE.sub(repl, text)
    if TOKEN_OPEN_RE.search(text) or re.search(r"\[\[/([a-z]+)\]\]", text):
        return text, False
    return text.replace("[[", "").replace("]]", ""), True


def sanitize_inner(html_str: str):
    """Parse translated inner HTML; keep only allowed inline tags and whitelist
    attributes. Everything else is unwrapped to its text.

    Returns a list of BeautifulSoup nodes ready to append into a block.
    """
    soup = BeautifulSoup(html_str, "html.parser")
    for tag in soup.find_all(True):
        name = tag.name.lower()
        if name in INLINE_TAGS:
            keep = KEEP_ATTRS.get(name, ())
            for attr in list(tag.attrs):
                if attr not in keep:
                    del tag[attr]
        else:
            tag.unwrap()
    return list(soup.contents)


_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff]")
# Sentence-ending punctuation: cutting at these boundaries keeps every chunk
# starting/ending on a whole sentence, so the model never loses context to a
# sentence split across two requests.
_SENT_END_RE = re.compile(r"[.!?。！？…»\"'”’)\]]$")


def _count_words(text: str) -> int:
    """Approximate word count for chunk limits: whitespace-separated non-CJK
    tokens plus each CJK character counts as one word (CJK text has no
    spaces, so split() alone would undercount a whole sentence as a word)."""
    return sum(1 for tok in text.split() if not _CJK_RE.search(tok)) \
        + len(_CJK_RE.findall(text))


def _split_block(block, soup, max_chars: int, max_words: int) -> list:
    """Split one oversized block into same-tag parts spliced into the soup.

    Cuts only between children, or between words inside a bare text node, so
    inline tags are never torn apart; each part becomes its own chunk below.
    """
    parts = []
    cur = soup.new_tag(block.name)
    cur.attrs = dict(block.attrs)
    cur_len = cur_w = 0
    for child in list(block.children):
        if isinstance(child, str):
            text = child
            while text:
                words = text.split(" ")
                limit_w = max_words - cur_w if (max_words and cur_w) else (max_words or 10 ** 9)
                limit_c = max_chars - cur_len
                if len(words) == 1 and _count_words(words[0]) > limit_w:
                    # Whitespace-free text (CJK) splits(" ") into one giant
                    # "word"; cut it by characters, preferring the last
                    # sentence-ending mark inside the window.
                    n_cut = max(1, min(limit_w, limit_c))
                    ends = [mm.end() for mm in
                            re.finditer(r"[。！？….!?]", words[0][:n_cut])]
                    if ends:
                        n_cut = ends[-1]
                    cur.append(words[0][:n_cut])
                    cur_len += n_cut
                    cur_w += n_cut
                    text = words[0][n_cut:]
                else:
                    take, best = 0, 0
                    acc_w = acc_c = 0
                    for wd in words:
                        nw = acc_w + _count_words(wd)
                        nc = acc_c + (1 if acc_c else 0) + len(wd)
                        if (acc_w and nw > limit_w) or nc > limit_c:
                            break
                        acc_w, acc_c = nw, nc
                        take += 1
                        if _SENT_END_RE.search(wd):
                            best = take
                    if best:
                        # Cut at the last whole sentence inside the limit
                        # instead of mid-sentence, so no sentence is split
                        # across two requests (context stays intact).
                        take = best
                        acc_w = acc_c = 0
                        for wd in words[:take]:
                            acc_w += _count_words(wd)
                            acc_c += (1 if acc_c else 0) + len(wd)
                    if take == 0:
                        take = 1
                        acc_w, acc_c = _count_words(words[0]), len(words[0])
                    cur.append(" ".join(words[:take]))
                    cur_len += acc_c + 1
                    cur_w += acc_w
                    text = " ".join(words[take:])
                if not text:
                    break
                parts.append(cur)
                cur = soup.new_tag(block.name)
                cur.attrs = dict(block.attrs)
                cur_len = cur_w = 0
        else:
            child_len = len(child.get_text(" ", strip=False))
            child_w = _count_words(child.get_text(" ", strip=False))
            if cur_len and (cur_len + child_len > max_chars
                            or (max_words and cur_w + child_w > max_words)):
                parts.append(cur)
                cur = soup.new_tag(block.name)
                cur.attrs = dict(block.attrs)
                cur_len = cur_w = 0
            cur.append(child)
            cur_len += child_len
            cur_w += child_w
    if cur.contents and (cur.get_text(" ", strip=True) or cur.find_all(True)):
        parts.append(cur)
    if not parts:
        parts.append(cur)
    block.insert_after(*parts)
    block.decompose()
    return parts


def build_chunks(blocks: list, max_chars: int, max_words: int = 0,
                 soup=None) -> list[list]:
    """Group blocks into chunks bounded by max_chars and (if >0) max_words.

    Both limits apply; a chunk closes when adding the next block would exceed
    either. A single block already above a limit is split into same-tag parts
    (needs `soup`) so no request ever exceeds them, even for one huge
    paragraph. Keeping requests bounded by source words (default 2500 via
    --chunk-words) matters for CJK sources, where 8000 chars is ~8000 words.
    """
    chunks, cur, cur_len, cur_words = [], [], 0, 0
    for b in blocks:
        n = len(b.get_text(" ", strip=False))
        w = _count_words(b.get_text(" ", strip=False))
        if not cur and (n > max_chars or (max_words and w > max_words)) and soup is not None:
            for part in _split_block(b, soup, max_chars, max_words):
                chunks.append([part])
            continue
        if cur and (cur_len + n > max_chars or (max_words and cur_words + w > max_words)):
            chunks.append(cur)
            cur, cur_len, cur_words = [], 0, 0
        cur.append(b)
        cur_len += n
        cur_words += w
    if cur:
        chunks.append(cur)
    return chunks


class ServerError(RuntimeError):
    pass


class ModelNotFound(RuntimeError):
    pass


class BackendRequest(RuntimeError):
    pass


def _cloud_chain(provider: str, delays: dict) -> list[tuple[str, float]]:
    """Cloud providers to try for a requested provider (openrouter or deepseek).

    Ollama is handled by the caller. `delays` maps provider name to its pacing delay.
    """
    if provider == "deepseek":
        return [("deepseek", delays.get("deepseek", 0.0))]
    return [("openrouter", delays.get("openrouter", 0.0))]


def translate(model: str, system: str, user: str, temperature: float, max_tokens: int,
              timeout: int, json_mode: bool = False, num_ctx: int = 4096,
              provider: str = DEFAULT_PROVIDER,
              openrouter_delay: float = 0.0,
              deepseek_delay: float = 0.0) -> str:
    """Translate a single prompt via OpenRouter, DeepSeek API, or locally with Ollama.

    The local Ollama model is NEVER an automatic fallback — it runs only when
    provider=='ollama' is requested.
    """
    if provider == "ollama":
        return _translate_ollama(model=model, system=system, user=user,
                                 temperature=temperature, max_tokens=max_tokens,
                                 timeout=timeout, json_mode=json_mode, num_ctx=num_ctx)
    if provider == "deepseek":
        return _translate_deepseek(model=model, system=system, user=user,
                                   temperature=temperature, max_tokens=max_tokens,
                                   timeout=timeout, json_mode=json_mode,
                                   delay=deepseek_delay)
    return _translate_openrouter(model=model, system=system, user=user,
                                 temperature=temperature, max_tokens=max_tokens,
                                 timeout=timeout, json_mode=json_mode,
                                 delay=openrouter_delay)


def _deepseek_payload(model: str, system: str, user: str, temperature: float,
                      max_tokens: int, json_mode: bool) -> dict:
    """Build the DeepSeek API request body.

    Thinking mode is ENABLED by default on the official API and would burn the
    output budget on chain-of-thought (and can leave content empty), so it is
    pinned off explicitly, same as OpenRouter's reasoning.enabled=false.
    """
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": temperature,
        "max_tokens": min(max_tokens, 8192),
        "thinking": {"type": "disabled"},
        "top_p": 0.88,
        "frequency_penalty": 0.05,
        "presence_penalty": 0.0,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    return payload


def _translate_deepseek(model: str, system: str, user: str, temperature: float,
                        max_tokens: int, timeout: int, json_mode: bool = False,
                        delay: float = 0.0) -> str:
    """Call DeepSeek official API (https://api.deepseek.com)."""
    last_err = None
    nkeys = max(1, len(DEEPSEEK_KEYS))
    for _ in range(3):
        for _ in range(nkeys):
            if delay:
                time.sleep(delay)
            key = _deepseek_key()
            _rotate_deepseek_key()
            payload = _deepseek_payload(model, system, user, temperature,
                                        max_tokens, json_mode)
            req = urllib.request.Request(
                DEEPSEEK_URL,
                data=json.dumps(payload).encode(),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": "Bearer " + key,
                    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) Mozilla/5.0",
                },
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    data = json.loads(resp.read().decode())
                return data["choices"][0]["message"]["content"]
            except urllib.error.HTTPError as e:
                body = e.read().decode(errors="replace")
                try:
                    err_msg = json.loads(body).get("error", {}).get("message", "")
                except Exception:
                    err_msg = ""
                if e.code == 429:
                    last_err = BackendRequest(f"DeepSeek rate limit (429): {err_msg[:200]}")
                    if "balance" in err_msg.lower() or "quota" in err_msg.lower():
                        raise BackendRequest(last_err.args[0] + " (insufficient balance/quota)")
                    retry_header = e.headers.get("Retry-After") if hasattr(e, "headers") and e.headers else None
                    retry_sec = 10
                    if retry_header:
                        try:
                            retry_sec = int(float(retry_header))
                        except (ValueError, TypeError):
                            retry_sec = 10
                    time.sleep(min(max(1, retry_sec), 120))
                    continue
                if e.code in (500, 502, 503):
                    raise BackendRequest(f"DeepSeek backend error ({e.code}): {err_msg[:200]}")
                raise RuntimeError(f"DeepSeek HTTP {e.code}: {err_msg or body[:300]}") from e
            except urllib.error.URLError as e:
                raise ServerError(str(e)) from e
        time.sleep(2)
    raise last_err if last_err is not None else BackendRequest("DeepSeek: all keys failed")


def _translate_ollama(model: str, system: str, user: str, temperature: float, max_tokens: int,
                     timeout: int, json_mode: bool = False, num_ctx: int = 4096) -> str:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": temperature,
        "stream": False,
        "options": {
            # qwen3/gemma4 models default to a thinking mode that burns tokens on
            # "reasoning" and can crowd the answer out; disable it.
            "think": False,
            # Bigger context so the KV cache never clips a long chapter chunk.
            # Keep under ~4096 on small VRAM: gemma4 and other recent multimodal
            # archs hit llama.cpp's GGML_SCHED_MAX_SPLIT_INPUTS assert at 8192.
            "num_ctx": num_ctx,
            # Cap generation; the native API ignores a top-level max_tokens.
            "num_predict": max_tokens,
            # Small batch avoids llama.cpp's GGML_SCHED_MAX_SPLIT_INPUTS assert
            # on gemma4 and other recent multimodal architectures.
            "num_batch": 64,
        },
    }
    if json_mode:
        payload["format"] = "json"

    req = urllib.request.Request(
        CHAT_URL,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode())
        return data["message"]["content"]
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")
        if e.code == 404 or "model not found" in body.lower():
            raise ModelNotFound(model) from e
        if e.code in (502, 503):
            raise BackendRequest("Ollama backend busy") from e
        raise RuntimeError(f"Ollama HTTP {e.code}: {body[:300]}") from e
    except urllib.error.URLError as e:
        raise ServerError(str(e)) from e


def _openrouter_payload(model: str, system: str, user: str, temperature: float,
                        max_tokens: int, json_mode: bool) -> dict:
    """Build the OpenRouter request body (extracted so tests can pin it)."""
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        # Hybrid reasoning models (deepseek v3.x, etc.) default to
        # non-thinking on OpenRouter, but pin it off explicitly so a
        # provider override can never burn the output budget on
        # thinking tokens (which would truncate the JSON answer).
        "reasoning": {"enabled": False},
    }
    payload.update(OPENROUTER_SAMPLE_PARAMS)
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    if OPENROUTER_LOCK["enabled"]:
        payload["provider"] = {"order": [OPENROUTER_LOCK["provider"]],
                               "allow_fallbacks": False}
    # OpenAI-prefixed reasoning models wrap output in <thinking> blocks
    # unless told otherwise; other models may reject reasoning_effort.
    if model.startswith("openai/"):
        payload["reasoning_effort"] = "low"
    return payload


def _translate_openrouter(model: str, system: str, user: str, temperature: float,
                          max_tokens: int, timeout: int, json_mode: bool = False,
                          delay: float = 0.0) -> str:
    """Call the OpenRouter API (OpenAI-compatible chat/completions).

    OpenRouter free models (:free suffix) are paced by a per-model request/day
    budget. We sleep `delay` before each call to stay under it; on 429 we wait
    and retry. Free models can be temporarily offline, so a clear error is
    surfaced instead of silently degrading.
    """
    last_err = None
    nkeys = max(1, len(OPENROUTER_KEYS))
    for _ in range(3):
        for _ in range(nkeys):
            if delay:
                time.sleep(delay)
            key = _openrouter_key()
            _rotate_openrouter_key()
            payload = _openrouter_payload(model, system, user, temperature,
                                          max_tokens, json_mode)
            req = urllib.request.Request(
                OPENROUTER_URL,
                data=json.dumps(payload).encode(),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": "Bearer " + key,
                    "HTTP-Referer": "https://github.com/novel-translator",
                    "X-Title": "novel-translator",
                    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) Mozilla/5.0",
                },
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    data = json.loads(resp.read().decode())
                return data["choices"][0]["message"]["content"]
            except urllib.error.HTTPError as e:
                body = e.read().decode(errors="replace")
                try:
                    err_msg = json.loads(body).get("error", {}).get("message", "")
                except Exception:
                    err_msg = ""
                if e.code == 429:
                    last_err = BackendRequest(f"OpenRouter rate limit (429): {err_msg[:200]}")
                    if "per day" in err_msg:
                        raise BackendRequest(last_err.args[0] + " (daily quota exhausted)")
                    retry_header = e.headers.get("Retry-After") if hasattr(e, "headers") and e.headers else None
                    retry_sec = 60
                    if retry_header:
                        try:
                            retry_sec = int(float(retry_header))
                        except (ValueError, TypeError):
                            retry_sec = 60
                    time.sleep(min(max(1, retry_sec), 120))
                    continue
                if e.code in (500, 502, 503):
                    raise BackendRequest(f"OpenRouter backend error ({e.code}): {err_msg[:200]}")
                raise RuntimeError(f"OpenRouter HTTP {e.code}: {err_msg or body[:300]}") from e
            except urllib.error.URLError as e:
                raise ServerError(str(e)) from e
        time.sleep(5)
    raise last_err if last_err is not None else BackendRequest("OpenRouter: all keys failed")


def system_prompt(src: str, dst: str, glossary: str, cast: str, json_mode: bool, instructions: str = "") -> str:
    base = (
        f"You are a professional literary translator. Translate the text from "
        f"{lang_name(src)} to {lang_name(dst)}. "
    )
    if json_mode:
        base += (
            "The user sends a JSON object {\"b\": [\"text1\", \"text2\", ...]}. "
            "Return ONLY a JSON object {\"t\": [\"translation1\", \"translation2\", ...]} "
            "with a parallel array of translated strings matching the exact same length and order. "
            "Never merge, split, or drop items. Preserve [[tag]]...[[/tag]] tokens exactly inside text. "
            "Some texts start with [HƯỚNG DẪN XƯNG HÔ: ...] - that is an "
            "address-term instruction for this dialogue: apply it to your "
            "Vietnamese translation, do NOT translate it, do NOT copy it into "
            "the output. No other text."
        )
    else:
        base += (
            "Output ONLY the translation, no explanations, no quotes, no "
            "preamble. Preserve [[tag]]...[[/tag]] tokens exactly. "
            "Some inputs start with [HƯỚNG DẪN XƯNG HÔ: ...] - apply that "
            "address-term instruction to your Vietnamese translation, do NOT "
            "translate it, do NOT copy it into the output. "
            "Translate idiomatically: natural prose for the target language."
        )
    if glossary:
        base += "\n\nUse exactly these translations for names/terms (glossary):\n" + glossary
    if cast:
        base += (
            "\n\nCAST AND ADDRESS TERMS (use consistently in EVERY translation):\n"
            + cast
            + "\nThese address terms are MANDATORY rules, not suggestions. "
            "Each character MUST use exactly the terms listed for them. When a "
            "character is specified to address another with a formal/hierarchical "
            "term (ngài, chủ nhân, điện hạ, tiểu thư), you MUST use it and NEVER "
            "fall back to a casual pronoun like 'anh'/'cậu'/'nó'. Verify every "
            "piece of dialogue against the cast before outputting. Never switch "
            "address terms for the same character between translations."
        )
    if instructions:
        base += (
            "\n\nPROJECT INSTRUCTIONS (follow these throughout the whole work, "
            "they take priority over generic translation habits):\n"
            + instructions
        )
    return base


def translate_chunk(model, system, fallback_system, sources, temperature, max_tokens, timeout, retries, num_ctx, provider="ollama", openrouter_delay=0.0, deepseek_delay=0.0):
    """Translate a list of source strings; returns the same-length list.

    Uses a compact JSON round-trip ({"b": [...]}) -> ({"t": [...]}) so block
    boundaries survive with minimal token overhead. Falls back to translating
    each block individually if the JSON parse keeps failing.
    """
    user = json.dumps({"b": sources}, ensure_ascii=False)
    last_err = None

    for attempt in range(retries + 1):
        try:
            resp = translate(model=model, system=system, user=user,
                             temperature=temperature, max_tokens=max_tokens,
                             timeout=timeout, json_mode=True, num_ctx=num_ctx,
                             provider=provider,
                             openrouter_delay=openrouter_delay,
                             deepseek_delay=deepseek_delay)
            # Some models (e.g. deepseek-v3.2) wrap JSON answers in a ```json
            # code fence; strip it or json.loads fails at the first backtick.
            if resp.startswith("```"):
                resp = re.sub(r"^```[a-zA-Z]*\n?", "", resp).rstrip("`\n ")
            parsed = json.loads(resp)
            items = parsed.get("t")
            if items is None:
                items = parsed.get("translations")
            if items is None:
                items = parsed.get("b")

            if isinstance(items, list):
                if len(items) == len(sources) and all(isinstance(it, str) for it in items):
                    return items
                # Support dictionary list format [{"id": 0, "text": "..."}] or [{"translation": "..."}]
                if len(items) == len(sources) and all(isinstance(it, dict) for it in items):
                    by_id = {}
                    for idx, it in enumerate(items):
                        val = it.get("text") or it.get("translation") or it.get("t")
                        if "id" in it and isinstance(it["id"], int):
                            by_id[it["id"]] = val
                        else:
                            by_id[idx] = val
                    if all(i in by_id and by_id[i] is not None for i in range(len(sources))):
                        return [by_id[i] for i in range(len(sources))]
            last_err = ValueError(f"bad JSON shape: {resp[:120]!r}")
        except Exception as e:
            last_err = e
        time.sleep(0.5 * (2 ** attempt))

    # Last-resort fallback: one call per block with a plain prompt (no JSON
    # instruction, otherwise the model answers in JSON with fences again).
    print(f"  [warn] JSON chunking failed ({last_err}); falling back to per-block", file=sys.stderr)
    out = []
    for s in sources:
        try:
            resp = translate(model=model, system=fallback_system, user=s,
                             temperature=temperature, max_tokens=max_tokens,
                             timeout=timeout, num_ctx=num_ctx, provider=provider,
                             openrouter_delay=openrouter_delay,
                             deepseek_delay=deepseek_delay).strip()
            if resp.startswith("```"):
                resp = re.sub(r"^```[a-zA-Z]*\n?", "", resp).rstrip("`\n ")
            out.append(resp)
        except Exception as e:
            out.append(s)
            print(f"  [warn] block failed ({e}); kept source text", file=sys.stderr)
    return out


def parse_cast(text: str) -> tuple[list, list, list]:
    """Split cast file into (always-lines, phase-lines, pov-lines).

    Phase lines start with '@chRANGE' where RANGE is N, N-M or N+ (1-based
    chapter in spine order); they apply only to chapters in range.
    POV lines start with '@pov chRANGE: CharName (pronoun notes)'.
    """
    always, phases, povs = [], [], []
    for line in text.splitlines():
        line = line.rstrip()
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        m_pov = re.match(r"^@pov\s+ch(\d+)(?:-(\d+))?(\+)?[:\s]+(.+)$", line.strip(), re.IGNORECASE)
        if m_pov:
            start = int(m_pov.group(1))
            end = int(m_pov.group(2)) if m_pov.group(2) else (999999 if m_pov.group(3) else start)
            povs.append((start, end, m_pov.group(4).strip()))
            continue
        m = re.match(r"^@ch(\d+)(?:-(\d+))?(\+)?\s*(.+)$", line.strip())
        if m:
            start = int(m.group(1))
            end = int(m.group(2)) if m.group(2) else (999999 if m.group(3) else start)
            phases.append((start, end, m.group(4)))
        else:
            always.append(line)
    return always, phases, povs


def cast_for_chapter(always: list, phases: list, chapter_no: int, povs: list | None = None) -> tuple[str, str]:
    """Return (full_cast_text, dialogue_hint) for a 1-based chapter.

    The hint carries the address rules for EVERY character (always lines)
    plus the phase lines and active @pov for this chapter; it is inserted right
    before each dialogue block so even small models follow it.
    """
    lines = list(always)
    hints = list(always)
    for start, end, text in phases:
        if start <= chapter_no <= end:
            lines.append(text)
            hints.append(text)
    if povs:
        for start, end, pov_text in povs:
            if start <= chapter_no <= end:
                pov_line = f"POV nhân vật: {pov_text}"
                lines.append(pov_line)
                hints.append(pov_line)
    full = "\n".join(lines) + ("\n" if lines else "")
    hint = " ".join(hints)
    return full, hint


HINT_PREFIX = "[HƯỚNG DẪN XƯNG HÔ: "
HINT_SUFFIX = "] "


def translate_img_attrs(soup: BeautifulSoup, model: str, system: str, fallback_system: str,
                        temperature: float, max_tokens: int, timeout: int, retries: int,
                        num_ctx: int, provider: str, openrouter_delay: float = 0.0,
                        deepseek_delay: float = 0.0) -> int:
    """Extract and translate meaningful image alt and title attributes in the document."""
    imgs = soup.find_all("img")
    targets = []
    for img in imgs:
        for attr in ("alt", "title"):
            val = (img.get(attr) or "").strip()
            if val and not val.startswith(("http://", "https://", "data:", "../", "./")) and not any(val.lower().endswith(ext) for ext in (".jpg", ".jpeg", ".png", ".gif", ".webp", ".svg", ".avif")):
                targets.append((img, attr, val))
    if not targets:
        return 0
    sources = [val for _img, _attr, val in targets]
    translations = translate_chunk(
        model, system, fallback_system, sources, temperature, max_tokens,
        timeout, retries, num_ctx, provider, openrouter_delay, deepseek_delay
    )
    count = 0
    for (img, attr, _val), trans in zip(targets, translations):
        if trans and trans.strip():
            img[attr] = trans.strip()
            count += 1
    return count


def translate_document(book, doc_name, args, glossary_text, cast_text, cast_hint, instructions_text=""):
    html = book["entries"][doc_name].decode("utf-8", errors="replace")
    soup = BeautifulSoup(html, "html.parser")

    # Clean ruby/furigana bloat on Japanese/Chinese sources before extracting blocks
    if getattr(args, "src", None) in ("ja", "zh"):
        strip_furigana(soup)

    blocks = list(iter_blocks(soup))
    if not blocks:
        return None

    cache_path = os.path.join(args.cache_dir, doc_name.replace("/", "__") + ".html")
    if args.cache_dir and os.path.exists(cache_path) and not args.no_cache:
        with open(cache_path, "r", encoding="utf-8") as f:
            return f.read()

    system = system_prompt(args.src, args.dst, glossary_text, cast_text, json_mode=True, instructions=instructions_text)
    fallback_system = system_prompt(args.src, args.dst, glossary_text, cast_text, json_mode=False, instructions=instructions_text)
    for chunk in build_chunks(blocks, args.chunk_size, getattr(args, "chunk_words", 0), soup):
        sources = []
        for b in chunk:
            text, _ok = protect_inline("".join(str(c) for c in b.contents))
            # Put the address-term rule right next to dialogue so small models
            # cannot ignore it; the system prompt says not to echo it back.
            if cast_hint and ('"' in text or "“" in text or "「" in text):
                text = HINT_PREFIX + cast_hint + HINT_SUFFIX + text
            sources.append(text)
        translations = translate_chunk(
            args.model, system, fallback_system, sources, args.temperature,
            args.max_tokens, args.timeout, args.retries, args.num_ctx,
            getattr(args, "provider", "ollama"),
            getattr(args, "openrouter_delay", 0.0),
            getattr(args, "deepseek_delay", 0.0),
        )
        for block, translated in zip(chunk, translations):
            translated = re.sub(re.escape(HINT_PREFIX) + r"[^\]]*" + re.escape(HINT_SUFFIX), "", translated)
            restored_html, ok = restore_sentinels(translated)
            if not ok:
                restored_html = re.sub(r"\[\[/?[a-z]+[^\]]*\]\]", "", translated).replace("[[", "").replace("]]", "")
            for child in list(block.contents):
                child.extract()
            block.extend(sanitize_inner(restored_html))

    # Translate image alt/title captions if any
    translate_img_attrs(soup, args.model, system, fallback_system, args.temperature,
                        args.max_tokens, args.timeout, args.retries, args.num_ctx,
                        getattr(args, "provider", "ollama"),
                        getattr(args, "openrouter_delay", 0.0),
                        getattr(args, "deepseek_delay", 0.0))

    new_html = str(soup)

    if args.cache_dir and not args.no_cache:
        os.makedirs(args.cache_dir, exist_ok=True)
        with open(cache_path, "w", encoding="utf-8") as f:
            f.write(new_html)

    return new_html


# Per-chapter QA reviewer prompt: runs right after a chapter is translated, so
# errors are caught while the source is still in context, not after the whole
# volume. Kept in Vietnamese to match the translation workflow's QA language.
QA_SYSTEM_PROMPT = (
    "Bạn là chuyên gia QA/QC biên tập tiểu thuyết dịch. Người dùng gửi cặp "
    "SOURCE (ngôn ngữ gốc) và DST (bản dịch tiếng Việt) của MỘT CHƯƠNG.\n"
    "Kiểm tra BẢN DỊCH (DST) và trả về DUY NHẤT một JSON array chứa danh sách các lỗi tìm thấy:\n"
    "[\n"
    "  {\n"
    "    \"severity\": \"HIGH\" | \"LOW\",\n"
    "    \"type\": \"LEAK\" | \"UNTRANSLATED\" | \"GLOSSARY\" | \"PRONOUN\" | \"HALLUCINATION\" | \"MISTRANSLATION\" | \"STYLE\",\n"
    "    \"src\": \"câu gốc\",\n"
    "    \"dst\": \"câu dịch bị lỗi\",\n"
    "    \"detail\": \"mô tả ngắn về lỗi\"\n"
    "  }\n"
    "]\n\n"
    "Nếu bản dịch chuẩn xác và không có lỗi nào, trả về đúng JSON array rỗng: []\n\n"
    "CÁC TÀI LIỆU THAM CHIẾU (GLOSSARY, CAST, INSTRUCTIONS nếu có) chỉ dùng "
    "để kiểm tra BẢN DỊCH (DST). SOURCE là để đối chiếu nghĩa — KHÔNG dùng "
    "glossary/cast để kiểm tra SOURCE. Khi DST đã đúng theo glossary/cast "
    "thì đó KHÔNG phải là lỗi, bất kể SOURCE viết gì.\n"
    "Chỉ trả về JSON array, KHÔNG giải thích thêm, KHÔNG dùng markdown fence."
)


def qa_review_document(src_text: str, dst_text: str, glossary: str, cast: str,
                       instructions: str, model: str, temperature: float,
                       max_tokens: int, timeout: int, num_ctx: int,
                       provider: str, openrouter_delay: float = 0.0,
                       deepseek_delay: float = 0.0) -> str:
    """Ask the running LLM to QA-review one freshly translated chapter.

    Uses the same backend/model as the translation so the reviewer sees the
    chapter with the same context; temperature is lowered for stable verdicts.
    Returns structured JSON array string. Long chapters are capped.
    """
    def cap(text: str) -> str:
        return text if len(text) <= 50000 else text[:50000] + "\n...(truncated)"

    user = "SOURCE:\n" + cap(src_text) + "\n\nDST (bản dịch):\n" + cap(dst_text)
    if glossary:
        user += "\n\nGLOSSARY:\n" + glossary
    if cast:
        user += "\n\nCAST:\n" + cast
    if instructions:
        user += "\n\nINSTRUCTIONS:\n" + instructions
    resp = translate(model, QA_SYSTEM_PROMPT, user, 0.1, min(max_tokens, 8000),
                     timeout, json_mode=True, num_ctx=num_ctx,
                     provider=provider, openrouter_delay=openrouter_delay,
                     deepseek_delay=deepseek_delay)
    if resp.startswith("```"):
        resp = re.sub(r"^```[a-zA-Z]*\n?", "", resp).rstrip("`\n ")
    return resp.strip()


def main():
    p = argparse.ArgumentParser(description="Translate an EPUB novel with a local Ollama model.")
    p.add_argument("input", nargs="?", help="input .epub file")
    p.add_argument("--text", help="translate a single string to stdout and exit")
    p.add_argument("--src", default=None, help="source language code (default: from EPUB metadata, or 'en')")
    p.add_argument("--dst", default="vi", help="target language code (default: vi)")
    p.add_argument("--model", default=None, help=f"model name (default: {DEFAULT_OPENROUTER_MODEL} for openrouter, {DEFAULT_DEEPSEEK_MODEL} for deepseek, {DEFAULT_MODEL} for ollama)")
    p.add_argument("--provider", default=DEFAULT_PROVIDER, choices=["ollama", "openrouter", "deepseek"],
                   help="backend: openrouter (default, key from .env), deepseek (official API), or ollama (local)")
    p.add_argument("--openrouter-delay", type=float, default=1,
                   help="seconds to pace OpenRouter requests (default: 1.0; paid keys have no daily cap)")
    p.add_argument("--deepseek-delay", type=float, default=0.0,
                   help="seconds to pace DeepSeek requests (default: 0.0)")
    p.add_argument("--glossary", default=None, help="glossary file: lines 'term<TAB>translation', '#' comments")
    p.add_argument("--cast", default=None, help="cast file: one line per character, 'name<TAB>role + address terms used for/with them', '#' comments")
    p.add_argument("--instructions", default=None, help="instructions file: project-wide translation rules (tone, terminology, naming, P.O.V.) added to the system prompt, '#' comments")
    p.add_argument("--out", default=None, help="output EPUB path (default: <input_stem>_<dst>.epub)")
    p.add_argument("--parallel", type=int, default=1,
                   help="translate at most N chapters concurrently (default: 1; each chapter has its own cache file so threads never collide)")
    p.add_argument("--chunk-size", type=int, default=16000, help="max chars per translation chunk (hard ceiling; the effective limit is --chunk-words, which bounds source words per request)")
    p.add_argument("--chunk-words", type=int, default=2500,
                   help="max source words per translation chunk (default: 2500 = the 1500-2500 word sweet spot; CJK chars count as words; 0 disables and falls back to --chunk-size only)")
    p.add_argument("--temperature", type=float, default=0.38)
    p.add_argument("--max-tokens", type=int, default=12000)
    p.add_argument("--timeout", type=float, default=600, help="request timeout in seconds")
    p.add_argument("--or-provider", default=OPENROUTER_PROVIDER,
                   help=f"lock OpenRouter to this endpoint provider (default: %(default)s); use --no-or-lock to let OpenRouter route freely")
    p.add_argument("--no-or-lock", action="store_true",
                   help="disable the OpenRouter endpoint-provider lock (allow fallback between hosts)")
    p.add_argument("--no-qa-chapter", action="store_false", dest="qa_chapter", default=True,
                   help="skip the per-chapter LLM QA review (default: after each translated chapter, the same model reviews the fresh cache file and writes <doc>.qa.md next to it)")
    p.add_argument("--cache-dir", default=None, help="cache directory (default: <input_stem>_cache)")
    p.add_argument("--no-cache", action="store_true", help="disable chapter cache/resume")
    p.add_argument("--retries", type=int, default=3, help="API retries per chunk")
    p.add_argument("--num-ctx", type=int, default=4096, help="model context window; keep <=4096 on small VRAM")
    p.add_argument("--no-localize-meta", action="store_false", dest="localize_meta", default=True,
                   help="keep original toc.ncx labels and dc:title (no metadata localization before writing)")
    p.add_argument("--strip-publisher", nargs="?", const=",".join(DEFAULT_STRIP_KEYWORDS), default="",
                   metavar="KW1,KW2",
                   help="remove credit/copyright/logo pages AND images (publisher-named logo/banner/credit files) from the final EPUB. Flag alone -> default keyword list (%(const)s); pass your own comma-separated basename keywords for a custom list. Off unless this flag is given.")
    p.add_argument("--build-glossary", nargs="?", const="-", metavar="OUT",
                   help="extract proper nouns/terms from the first chapters, translate them, and write a 'term<TAB>translation' glossary to OUT (default: stdout, or a file path). Does not translate the EPUB.")
    p.add_argument("--dry-run", action="store_true", help="parse and rebuild EPUB without translating")
    p.add_argument("--self-test", action="store_true", help="run internal checks and exit")
    p.add_argument("--make-sample", choices=["en", "ja", "zh"], help="write a small sample EPUB for testing")
    p.add_argument("--no-relax-css", action="store_true",
                   help="keep the original publisher CSS untouched (default: append the Anoseka-style reading layout CSS)")
    p.add_argument("--apply-css", action="store_true",
                   help="append the reading layout CSS to an existing EPUB and write it out -- no translation. "
                        "Output defaults to overwriting the input; use --out to keep the input.")
    args = p.parse_args()

    if args.model is None:
        if args.provider == "openrouter":
            args.model = DEFAULT_OPENROUTER_MODEL
        elif args.provider == "deepseek":
            args.model = DEFAULT_DEEPSEEK_MODEL
        else:
            args.model = DEFAULT_MODEL

    # The provider lock is a fixed config set once before any thread starts;
    # worker threads only read this dict, so no _KEY_LOCK is needed here.
    OPENROUTER_LOCK["provider"] = args.or_provider
    OPENROUTER_LOCK["enabled"] = not args.no_or_lock

    if args.self_test:
        sys.exit(run_self_test())

    if args.make_sample:
        out = f"sample_{args.make_sample}.epub"
        make_sample(out, args.make_sample)
        print(f"Sample EPUB written to {out}")
        return

    if args.text:
        sys.exit(translate_text(args.text, args.src or "en", args.dst, args.model,
                                 args.temperature, args.max_tokens, args.timeout,
                                 args.glossary, args.cast, args.num_ctx,
                                 args.provider, openrouter_delay=args.openrouter_delay,
                                 deepseek_delay=args.deepseek_delay,
                                 instructions=args.instructions))

    if not args.input:
        p.error("need an input .epub (or --text/--self-test/--make-sample)")
    if not os.path.exists(args.input):
        p.error(f"input not found: {args.input}")

    try:
        book = read_epub(args.input)
    except (zipfile.BadZipFile, ValueError, ET.ParseError) as e:
        p.error(f"cannot read epub {args.input}: {e}")

    if args.apply_css:
        n_css = apply_reading_css(book) if not args.no_relax_css else 0
        out = args.out or args.input
        write_epub(book, out, {})
        print(f"Applied reading layout CSS to {n_css} stylesheet(s). Wrote {out}.")
        return

    src = args.src or book.get("lang") or "en"
    dst = args.dst or "vi"
    args.src, args.dst = src, dst

    out = args.out or f"{os.path.splitext(args.input)[0]}_{dst}.epub"
    if not args.cache_dir and not args.no_cache:
        args.cache_dir = f"{os.path.splitext(args.input)[0]}_{dst}_cache"

    if args.build_glossary is not None:
        term_lines = build_glossary(book, args)
        if args.build_glossary != "-":
            with open(args.build_glossary, "w", encoding="utf-8") as f:
                f.write("# generated by --build-glossary; review before using with --glossary\n")
                f.write("\n".join(term_lines) + ("\n" if term_lines else ""))
            print(f"Glossary written to {args.build_glossary} ({len(term_lines)} terms).")
        else:
            print("# generated by --build-glossary; review before using with --glossary")
            print("\n".join(term_lines))
        return

    glossary_text = ""
    if args.glossary:
        with open(args.glossary, encoding="utf-8") as f:
            glossary_text = "".join(
                line.rstrip() + "\n"
                for line in f
                if line.strip() and not line.lstrip().startswith("#")
            )

    cast_always, cast_phases, cast_povs = [], [], []
    if args.cast:
        with open(args.cast, encoding="utf-8") as f:
            cast_always, cast_phases, cast_povs = parse_cast(f.read())
    cast_text = "\n".join(cast_always) + ("\n" if cast_always else "")

    instructions_text = ""
    if args.instructions:
        with open(args.instructions, encoding="utf-8") as f:
            instructions_text = "".join(
                line.rstrip() + "\n"
                for line in f
                if line.strip() and not line.lstrip().startswith("#")
            )

    print(f"Book: {args.input} ({len(book['spine'])} documents), {lang_name(src)} -> {lang_name(dst)}, model {args.model}")

    if args.dry_run:
        for doc in book["spine"]:
            try:
                soup = BeautifulSoup(book["entries"][doc].decode("utf-8", errors="replace"), "html.parser")
                blocks = list(iter_blocks(soup))
                print(f"  [dry] {doc}: {len(blocks)} blocks, {len(build_chunks(blocks, args.chunk_size, args.chunk_words, soup))} chunks")
            except Exception as e:
                print(f"  [dry] {doc}: ERROR {e}")
        if not args.no_relax_css:
            apply_reading_css(book)
        write_epub(book, out, {})
        print(f"Dry-run OK. Wrote {out} (untranslated, structure preserved).")
        return

    t0 = time.time()
    changed = {}
    ok_docs = 0
    total = len(book["spine"])
    print_lock = threading.Lock()

    def _translate_one(doc, i):
        tb = time.time()
        try:
            cast_text, cast_hint = cast_for_chapter(cast_always, cast_phases, i, cast_povs)
            new_html = translate_document(book, doc, args, glossary_text, cast_text, cast_hint, instructions_text)
        except Exception as e:
            with print_lock:
                print(f"  [{i}/{total}] {doc}: FAILED ({e})", file=sys.stderr)
            return doc, None
        # QA is best-effort: a review failure must never fail the chapter that
        # already translated successfully (its cache file is already written).
        if new_html is not None and args.qa_chapter and args.cache_dir and not args.no_cache:
            qa_path_json = os.path.join(args.cache_dir, doc.replace("/", "__") + ".qa.json")
            qa_path_md = os.path.join(args.cache_dir, doc.replace("/", "__") + ".qa.md")
            if not os.path.exists(qa_path_json) and not os.path.exists(qa_path_md):
                try:
                    src_soup = BeautifulSoup(book["entries"][doc].decode("utf-8", errors="replace"),
                                             "html.parser")
                    report = qa_review_document(
                        src_soup.get_text("\n"), BeautifulSoup(new_html, "html.parser").get_text("\n"),
                        glossary_text, cast_text, instructions_text, args.model,
                        args.temperature, args.max_tokens, args.timeout, args.num_ctx,
                        args.provider, getattr(args, "openrouter_delay", 0.0),
                        getattr(args, "deepseek_delay", 0.0))
                    with open(qa_path_json, "w", encoding="utf-8") as f:
                        f.write(report + "\n")
                    with print_lock:
                        print(f"  [{i}/{total}] {doc}: QA written ({(time.time()-tb):.1f}s)")
                except Exception as e:
                    with print_lock:
                        print(f"  [{i}/{total}] {doc}: QA failed ({e})", file=sys.stderr)
        with print_lock:
            print(f"  [{i}/{total}] {doc}: done ({(time.time()-tb):.1f}s)")
        return doc, new_html

    if args.parallel > 1:
        with ThreadPoolExecutor(max_workers=args.parallel) as ex:
            futures = [ex.submit(_translate_one, doc, i)
                       for i, doc in enumerate(book["spine"], 1)]
            for fut in as_completed(futures):
                doc, new_html = fut.result()
                if new_html is not None:
                    changed[doc] = new_html.encode("utf-8")
                    ok_docs += 1
    else:
        for i, doc in enumerate(book["spine"], 1):
            doc, new_html = _translate_one(doc, i)
            if new_html is not None:
                changed[doc] = new_html.encode("utf-8")
                ok_docs += 1
    print(f"Translated {ok_docs}/{total} documents in {(time.time()-t0)/60:.1f} min.")

    try:
        set_epub_lang(book, dst)
        if not args.no_relax_css:
            n_css = apply_reading_css(book)
        if args.localize_meta:
            localize_meta(book, changed, dst)
        strip_kws = tuple(s.strip() for s in args.strip_publisher.split(",") if s.strip())
        stripped = strip_publisher(book, changed, strip_kws)
        write_epub(book, out, changed)
        extra = f", stripped {len(stripped)} publisher pages" if stripped else ""
        css_note = f", relaxed {n_css} stylesheet(s)" if not args.no_relax_css else ""
        print(f"Wrote {out} ({len(changed)} translated documents){extra}{css_note}.")
    except Exception as e:
        print(f"ERROR writing output EPUB: {e}", file=sys.stderr)
        sys.exit(1)


def translate_text(text, src, dst, model, temperature, max_tokens, timeout, glossary, cast, num_ctx, provider="ollama", openrouter_delay=0.0, deepseek_delay=0.0, instructions=None):
    gl = ""
    if glossary:
        with open(glossary, encoding="utf-8") as f:
            gl = "".join(
                line.rstrip() + "\n"
                for line in f
                if line.strip() and not line.lstrip().startswith("#")
            )
    ct = ""
    if cast:
        with open(cast, encoding="utf-8") as f:
            ct = "\n".join(parse_cast(f.read())[0])
    ins = ""
    if instructions:
        with open(instructions, encoding="utf-8") as f:
            ins = "".join(
                line.rstrip() + "\n"
                for line in f
                if line.strip() and not line.lstrip().startswith("#")
            )
    try:
        print(translate(model=model, system=system_prompt(src, dst, gl, ct, json_mode=False, instructions=ins),
                        user=text, temperature=temperature, max_tokens=max_tokens,
                        timeout=timeout, num_ctx=num_ctx, provider=provider,
                        openrouter_delay=openrouter_delay, deepseek_delay=deepseek_delay))
        return 0
    except ServerError as e:
        if provider in ("openrouter", "deepseek"):
            sys.stderr.write(f"Remote API unreachable ({e})\n")
        else:
            sys.stderr.write(f"Ollama server not running. Start it with: ollama serve ({e})\n")
        return 2
    except ModelNotFound as e:
        sys.stderr.write(f"Model {e} not found locally. Pull it with: ollama pull {e}\n")
        return 3


def build_glossary(book: dict, args) -> list:
    """Extract terms from the first real chapters and translate them, so a
    series glossary can be reviewed and fed back with --glossary.

    Two model calls per sampled chapter: (1) JSON list of source proper nouns/
    terms, (2) JSON translations of that list. Returns "term<TAB>translation"
    lines. No cache, no EPUB writes, no strip.
    """
    docs = []
    for name in book["spine"]:
        low = name.lower()
        if any(k in low for k in ("cover", "copyright", "signup", "colophon", "title", "toc", "nav")):
            continue
        docs.append(name)
        if len(docs) >= 3:
            break

    extract_sys = (
        f"Find the recurring proper nouns and terms in this {lang_name(args.src)} light "
        f"novel text: character names, place names, titles, ranks, item/skill names. "
        f"Reply with a JSON object {{\"terms\": [\"Exact Name\", ...]}} using the exact "
        f"source spelling, deduplicated, at most 40 entries. No other text."
    )
    translate_sys = (
        f"Translate each source term below to {lang_name(args.dst)}, keeping natural "
        f"name style (transliteration for names). Reply with a JSON object "
        f"{{\"translations\": [{{\"term\": \"source\", \"translation\": \"dst\"}}, ...]}} "
        f"with one entry per term, same order. No other text."
    )

    def call(sys_prompt, user):
        try:
            return translate(model=args.model, system=sys_prompt, user=user,
                             temperature=args.temperature, max_tokens=args.max_tokens,
                             timeout=args.timeout, json_mode=False, num_ctx=args.num_ctx,
                             provider=args.provider, openrouter_delay=getattr(args, "openrouter_delay", 0.0),
                             deepseek_delay=getattr(args, "deepseek_delay", 0.0))
        except ServerError as e:
            print(f"  [warn] glossary call failed: {e}", file=sys.stderr)
            return ""

    out = []
    seen = set()
    for name in docs:
        html = book["entries"][name].decode("utf-8", errors="replace")
        text = BeautifulSoup(html, "html.parser").get_text(" ", strip=True)
        if not text:
            continue
        resp = call(extract_sys, text[:6000])
        try:
            terms = json.loads(resp).get("terms") or []
        except Exception:
            print(f"  [warn] glossary extraction JSON for {name}: {resp[:120]!r}", file=sys.stderr)
            continue
        terms = [t for t in terms if t and t not in seen]
        if not terms:
            continue
        seen.update(terms)
        tr = call(translate_sys, "\n".join(terms))
        try:
            items = json.loads(tr).get("translations") or []
        except Exception:
            print(f"  [warn] glossary translation JSON for {name}: {tr[:120]!r}", file=sys.stderr)
            continue
        for it in items:
            src = (it.get("term") or "").strip()
            dst = (it.get("translation") or "").strip()
            if src and dst and "\t" not in src and "\t" not in dst:
                out.append(f"{src}\t{dst}")
    return out


def make_sample(out_path: str, lang_code: str) -> None:
    if lang_code == "ja":
        chapters = [
            ("第一章", "朝、私は目が覚めた。窓の外には<b>雪</b>が降っていた。それがすべての始まりだった。"),
            ("第二章", "彼女は<i>静かに</i>微笑んだ。「また明日ね」とささやいた。"),
        ]
    elif lang_code == "zh":
        chapters = [
            ("第一章", "清晨，我睁开了眼睛。窗外正下着<b>雪</b>。这就是一切的开端。"),
            ("第二章", "她<i>静静地</i>微笑着，低声说道：“明天见。”"),
        ]
    else:
        chapters = [
            ("Chapter One", "It was a dark and stormy night. <i>The wind howled</i> through the pines. She could only whisper: \"Don't go.\""),
            ("Chapter Two", "He opened the letter with <b>trembling</b> hands and read the first line."),
        ]

    opf = """<?xml version='1.0' encoding='utf-8'?>
<package xmlns="http://www.idpf.org/2007/opf" unique-identifier="id" version="3.0">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:title>Sample Novel</dc:title>
    <dc:language>{lang}</dc:language>
    <dc:identifier id="id">sample-1</dc:identifier>
  </metadata>
  <manifest>
    {manifest}
  </manifest>
  <spine>
    {spine}
  </spine>
</package>"""

    container = """<?xml version='1.0' encoding='utf-8'?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
  <rootfiles>
    <rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>
  </rootfiles>
</container>"""

    manifest_entries, spine_entries = [], []
    with zipfile.ZipFile(out_path, "w") as z:
        z.writestr(zipfile.ZipInfo("mimetype", (1980, 1, 1, 0, 0, 0)), "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        z.writestr("META-INF/container.xml", container)
        for i, (title, text) in enumerate(chapters, 1):
            fname = f"OEBPS/chap{i}.xhtml"
            body = f"<h1>{title}</h1><p>{text}</p>"
            xhtml = f"<?xml version='1.0' encoding='utf-8'?><html xmlns='http://www.w3.org/1999/xhtml'><head><title>{title}</title></head><body>{body}</body></html>"
            z.writestr(fname, xhtml)
            manifest_entries.append(f'<item id="c{i}" href="chap{i}.xhtml" media-type="application/xhtml+xml"/>')
            spine_entries.append(f'<itemref idref="c{i}"/>')
        z.writestr("OEBPS/content.opf", opf.format(lang=lang_code,
                   manifest="\n    ".join(manifest_entries), spine="\n    ".join(spine_entries)))


def run_self_test() -> int:
    ok = True

    def check(name, cond):
        nonlocal ok
        print(("PASS" if cond else "FAIL") + "  " + name)
        ok = ok and cond

    raw_blocks = ["x" * 400, "y" * 500, "z" * 400]
    soup = BeautifulSoup("<p>" + "</p><p>".join(raw_blocks) + "</p>", "html.parser")
    blocks = list(iter_blocks(soup))
    chunks = build_chunks(blocks, 800)
    check("chunk respects max size", all(sum(len(b.get_text(" ", strip=False)) for b in c) <= 800 for c in chunks) and len(chunks) == 3)

    inner = "Hello <i>world</i>, <b>bold</b> end."
    text, okp = protect_inline(inner)
    check("protect inline", okp and "[[i]]world[[/i]]" in text and "[[b]]bold[[/b]]" in text)
    restored, okr = restore_sentinels(text)
    check("restore inline", okr and "<i>world</i>" in restored and "<b>bold</b>" in restored)

    unbalanced, ok2 = restore_sentinels("[[i]]only open")
    check("unbalanced -> fallback", not ok2)

    src_with_brackets = "weird [[b> and ]] text"
    text2, ok3 = protect_inline(src_with_brackets)
    check("source has brackets -> no protect", not ok3 and text2 == src_with_brackets)

    gl = "Alice\tAlice\n\n# comment\nBob\tBố\n"
    lines = [l for l in gl.strip().split("\n") if l.strip() and not l.lstrip().startswith("#")]
    check("glossary parse", len(lines) == 2)

    check("instructions injected",
          "PROJECT INSTRUCTIONS" in system_prompt("en", "vi", "", "", False, "Tone: lighthearted.")
          and "PROJECT INSTRUCTIONS" not in system_prompt("en", "vi", "", "", False)
          and "lighthearted" in system_prompt("en", "vi", "", "", False, "Tone: lighthearted."))

    ruby_html = "<ruby>文<rt>ふみ</rt><rp>(</rp></ruby>字"
    stripped_soup = strip_furigana(ruby_html)
    check("strip furigana", "ふみ" not in str(stripped_soup) and "文字" in str(stripped_soup))

    always, phases, povs = parse_cast("# c\nA\tx\n@ch1-3\told\n@ch4+\tnew\n@ch7\tsingle\n@pov ch1-3: Kazuma (xưng tôi)\n")
    check("cast parse with @pov", len(always) == 1 and len(phases) == 3 and len(povs) == 1)
    full1, hint1 = cast_for_chapter(always, phases, 1, povs)
    full4, hint4 = cast_for_chapter(always, phases, 4, povs)
    full7, hint7 = cast_for_chapter(always, phases, 7, povs)
    check("cast timeline and pov",
          "old" in full1 and "A\tx" in hint1 and "Kazuma" in hint1
          and "new" in full4 and "A\tx" in hint4 and "Kazuma" not in hint4
          and "single" in full7 and "A\tx" in hint7
          and "old" not in full4 and "new" not in full1)

    pl = _openrouter_payload("deepseek/deepseek-v4-flash-0731", "s", "u", 0.38, 200, False)
    check("openrouter payload: sample params + provider lock",
          pl["top_p"] == 0.88 and pl["frequency_penalty"] == 0.05
          and pl["presence_penalty"] == 0.0 and pl["reasoning"] == {"enabled": False}
          and pl["provider"] == {"order": [OPENROUTER_PROVIDER], "allow_fallbacks": False})

    d_pl = _deepseek_payload("deepseek-chat", "s", "u", 0.38, 200, True)
    check("deepseek payload: json mode + max tokens",
          d_pl["model"] == "deepseek-chat" and d_pl["response_format"] == {"type": "json_object"}
          and d_pl["max_tokens"] == 200)

    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        samp = os.path.join(tmp, "s.epub")
        make_sample(samp, "en")
        book = read_epub(samp)
        check("ebook read spine", len(book["spine"]) == 2)
        out = os.path.join(tmp, "out.epub")
        write_epub(book, out, {})
        with zipfile.ZipFile(out) as z:
            check("out zip valid", z.testzip() is None and z.namelist()[0] == "mimetype")

        # apply_reading_css: appends once (marker) and is idempotent.
        css_book = {"entries": {"OEBPS/Styles/stylesheet.css": b"p { margin: 0; }"}}
        n1 = apply_reading_css(css_book)
        n2 = apply_reading_css(css_book)
        css = css_book["entries"]["OEBPS/Styles/stylesheet.css"].decode()
        check("relax css applied once", n1 == 1 and n2 == 0 and READING_CSS_MARKER in css
              and "margin: 1em 0" in css and "text-indent: 0" in css)

    print("SELF-TEST " + ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    main()