#!/usr/bin/env python3
# noqa: SIZE_OK — standalone single-responsibility CLI (translate EPUB via
# cloud backends). Kept as one file per AGENTS.md convention.
"""Batch-translate EPUB novels (English/Japanese/Chinese -> Vietnamese).

Reads an EPUB, extracts chapter text, translates it via OpenRouter or the
official DeepSeek API, and writes a new EPUB preserving the original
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
import copy
import datetime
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

from bs4 import BeautifulSoup, NavigableString

DEFAULT_PROVIDER = "openrouter"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
# Default model: the NEWEST build of the family this tool is tuned for.
# `deepseek-v4-flash-0731` is the retired 0731 re-post-train and had the most
# expensive output of the whole DeepSeek line ($1.28/M); `deepseek-v4.1-flash`
# is the current V4.1 build, accepts every sampling param we send, and has a
# `:batch` variant (so `--batch` works out of the box).
# Cheaper/newer alternatives (all batch-capable, see --list-models):
#   anthropic/claude-haiku-5.5  $0.10 / $0.50  (batch $0.05 / $0.25)
#   openai/gpt-6-luna           $0.10 / $0.50  (batch $0.05 / $0.25)
#   z-ai/glm-5.3-flash          $0.15 / $0.50  (batch $0.06 / $0.20)
#   xiaomi/mimo-v2.6-flash      $0.14 / $0.28
# Best-quality tier if money is not the constraint: anthropic/claude-sonnet-5.5
# or openai/gpt-6.1-sol ($2 / $10). Prices checked 2026-10-08.
DEFAULT_OPENROUTER_MODEL = "deepseek/deepseek-v4.1-flash"
DEEPSEEK_URL = "https://api.deepseek.com/chat/completions"
# Official DeepSeek API: "deepseek-flash" is the current name (DeepSeek-V4.1-
# Flash). The legacy names "deepseek-v4-flash"/"deepseek-chat" are still
# accepted but point at retired builds (served by V4.1-Flash, same price).
DEFAULT_DEEPSEEK_MODEL = "deepseek-flash"
# DeepSeek bills PEAK at double the off-peak rate, and the output rate is the
# expensive half ($0.60/M off-peak vs $1.20/M peak for flash). Peak is
# 01:00-04:00 and 06:00-10:00 UTC, Mon-Fri (off-peak: everything else, incl.
# weekends) — i.e. 08:00-11:00 and 13:00-17:00 Vietnam time. Driving a run
# outside those windows halves the bill for free.
DEEPSEEK_PEAK_UTC = ((1, 4), (6, 10))


def is_deepseek_peak(when: float | None = None) -> bool:
    """True inside DeepSeek's peak-price window (every token costs double)."""
    t = datetime.datetime.fromtimestamp(time.time() if when is None else when,
                                      datetime.timezone.utc)
    if t.weekday() >= 5:
        return False
    return any(start <= t.hour < end for start, end in DEEPSEEK_PEAK_UTC)


# Token/cost accounting for the run: every response already carries `usage`, so
# a run can report what it really spent instead of guessing from prompt size.
# OpenRouter reports a real dollar cost; DeepSeek reports tokens only.
USAGE = {"requests": 0, "input": 0, "cached": 0, "output": 0, "cost": 0.0}
_USAGE_LOCK = threading.Lock()


def _account_usage(usage, count: int = 1) -> None:
    if not isinstance(usage, dict):
        return

    def num(*keys) -> float:
        for k in keys:
            v = usage.get(k)
            if isinstance(v, (int, float)):
                return float(v)
        return 0.0

    cached = num("prompt_cache_hit_tokens", "cache_read_input_tokens")
    details = usage.get("prompt_tokens_details")
    if not cached and isinstance(details, dict) and isinstance(details.get("cached_tokens"), (int, float)):
        cached = float(details["cached_tokens"])
    input_t = num("prompt_tokens", "input_tokens", "prompt_eval_count")
    output_t = num("completion_tokens", "output_tokens", "eval_count")
    cost = num("cost")
    if not (input_t or output_t or cached or cost):
        return  # provider reported nothing: don't count it as a request
    with _USAGE_LOCK:
        USAGE["requests"] += max(1, int(count))
        USAGE["input"] += input_t
        USAGE["cached"] += cached
        USAGE["output"] += output_t
        USAGE["cost"] += cost


def usage_summary() -> str:
    """What this run actually spent ('' when no request was made)."""
    if not USAGE["requests"]:
        return ""
    text = (f"Usage: {USAGE['requests']} request(s), {int(USAGE['input']):,} in"
            f" ({int(USAGE['cached']):,} cached), {int(USAGE['output']):,} out")
    if USAGE["cost"]:
        text += f", ${USAGE['cost']:.4f}"
    return text

# OpenRouter endpoint-provider lock: only this provider is used and endpoint
# fallback is forbidden, so a mid-run provider swap can never change
# context/quality. Default "StreamLake" (JSON round-trip compatible, 60 tps
# measured). Override via --or-provider, disable via --no-or-lock.
OPENROUTER_PROVIDER = "StreamLake"
OPENROUTER_LOCK = {"provider": OPENROUTER_PROVIDER, "enabled": True}
# Extra sampling params for both cloud backends (chosen setup: temperature 0.38
# is the CLI default; these keep output consistent for long translation runs).
SAMPLE_PARAMS = {"top_p": 0.88, "frequency_penalty": 0.05,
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
# Elements that carry no translatable text of their own and must not be rebuilt
# from model output: the model gets an opaque [[#N tag]] placeholder and the
# ORIGINAL node is re-inserted by rewrite_block(). Sending the markup instead
# would let the model rewrite a src/href (broken image) and would let the
# in-place rewrite delete anything it could not round-trip (<br> glued two
# lines, <img>/<svg> vanished).
ATOMIC_TAGS = ("br", "wbr", "hr", "img", "svg", "math", "audio", "video",
               "object", "iframe", "embed", "canvas")
# Placeholder the model sees, and the private-use pair it is swapped for while
# the block text runs through restore/sanitize (PUA chars survive parsing and
# cannot appear in a novel, so nothing else is ever mistaken for one).
PLACEHOLDER_RE = re.compile(r"\[\[#(\d+)[^\]]*\]\]")
_PLACE_HOLD = re.compile("\ue000(\\d+)\ue001")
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


# A Japanese EPUB sets `writing-mode: vertical-rl` (usually on body or a wrapper
# class) and an rtl spine. The translation is Vietnamese — horizontal, ltr — so
# leaving those in makes readers that honor the publisher CSS show the
# translation in vertical columns and turn pages backwards. !important is
# required: the vertical declaration usually sits on a publisher class, whose
# specificity beats a plain element selector.
VERTICAL_CSS_MARKER = "/* ---- vertical -> horizontal (vi output) ---- */"
VERTICAL_CSS = VERTICAL_CSS_MARKER + """
html, body, body * {
  writing-mode: horizontal-tb !important;
  -epub-writing-mode: horizontal-tb !important;
  -webkit-writing-mode: horizontal-tb !important;
  text-combine-upright: none !important;
  -webkit-text-combine: none !important;
}
"""
_RTL_LANGS = ("ar", "he", "fa", "ur")


def _is_vertical_epub(book: dict) -> bool:
    """True when the book declares vertical writing anywhere: a stylesheet or an
    inline style (`writing-mode: vertical-rl` / `tb-rl`)."""
    for name, data in book["entries"].items():
        if not name.lower().endswith((".css", ".xhtml", ".html", ".htm")):
            continue
        if re.search(r"writing-mode\s*:\s*(vertical|tb-rl)",
                     data.decode("utf-8", errors="replace")):
            return True
    return False


def normalize_vertical_layout(book: dict, dst: str) -> tuple:
    """Make a vertical (Japanese) source package horizontal/ltr for an LTR
    target: append the VERTICAL_CSS override to every stylesheet and flip an
    rtl spine to ltr. No-op for a horizontal book (all EN sources) or an RTL
    target language, so nothing changes for the normal path.

    Returns (stylesheets_touched, progression_flipped).

    ponytail: EPUB dọc mà KHÔNG có stylesheet nào (dựng bằng style="" inline)
    -> không còn chỗ nối override; đường nâng cấp là chèn <style> vào từng doc.
    """
    if dst.lower()[:2] in _RTL_LANGS:
        return 0, False

    opf = book["entries"].get(book["opf_name"])
    flipped = False
    if opf:
        try:
            oroot = ET.fromstring(opf)
            spine = oroot.find(".//{*}spine")
            if spine is not None and (spine.get("page-progression-direction") or "").lower() == "rtl":
                spine.set("page-progression-direction", "ltr")
                book["entries"][book["opf_name"]] = ET.tostring(
                    oroot, encoding="utf-8", xml_declaration=True)
                flipped = True
        except Exception:
            pass

    if not (_is_vertical_epub(book) or flipped):
        return 0, flipped

    n = 0
    for name in list(book["entries"]):
        if not name.lower().endswith(".css"):
            continue
        css = book["entries"][name].decode("utf-8", errors="replace")
        if VERTICAL_CSS_MARKER in css:
            continue
        book["entries"][name] = (css.rstrip() + "\n" + VERTICAL_CSS).encode("utf-8")
        n += 1
    return n, flipped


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


def _is_nav_doc(data) -> bool:
    """True when the entry looks like an EPUB3 nav document (epub:type="toc"),
    single- or double-quoted."""
    text = data.decode("utf-8", errors="replace") if isinstance(data, bytes) else data
    return bool(re.search(r"""epub:type\s*=\s*["']toc["']""", text))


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
        if not _is_nav_doc(data):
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

    # The EPUB3 nav document is a TOC by links, so a stripped page leaves a
    # dangling <a> there (EPUBCheck RSC-012, and a dead entry in the reader's
    # menu). Drop the whole <li> of every link that pointed at a removed file.
    for name in list(book["entries"]) + [n for n in changed if n not in book["entries"]]:
        if not name.lower().endswith((".xhtml", ".html", ".htm")):
            continue
        data = changed.get(name, book["entries"].get(name))
        text = data.decode("utf-8", errors="replace") if isinstance(data, bytes) else data
        if not text or not _is_nav_doc(text):
            continue
        try:
            soup = BeautifulSoup(text, "html.parser")
            nav = soup.find("nav", attrs={"epub:type": "toc"}) or soup.find("nav", id="toc")
            if nav is None:
                continue
            dropped = False
            for a in nav.find_all("a", href=True):
                if resolve_href(os.path.dirname(name), a["href"]) in targets:
                    (a.find_parent("li") or a).decompose()
                    dropped = True
            if dropped:
                out = str(soup).encode("utf-8")
                if name in changed:
                    changed[name] = out
                else:
                    book["entries"][name] = out
        except Exception:
            pass
    return targets


BLOCK_TAGS = ("p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "blockquote",
              "td", "th", "caption", "dt", "dd", "figcaption", "summary")


def iter_blocks(soup: BeautifulSoup):
    """Yield every piece of block text exactly once.

    A wrapper that only holds other blocks (blockquote>p, li>p, td>p) is not
    yielded — its inner blocks are. Otherwise the same paragraph would be sent
    to the model twice (once inside the wrapper, once on its own) and the inner
    tag would be destroyed by the in-place rewrite of the wrapper. A wrapper
    that also carries its own text (`<li>label<p>desc</p></li>`) is yielded
    instead, and then its nested blocks are skipped for the same reason.
    """
    covered = set()
    for tag in soup.find_all(BLOCK_TAGS):
        if any(id(a) in covered for a in tag.parents):
            continue
        if tag.find(BLOCK_TAGS) and not any(
                isinstance(c, str) and c.strip() for c in tag.contents):
            continue
        if tag.get_text(" ", strip=False).strip():
            covered.add(id(tag))
            yield tag
    for div in soup.find_all("div"):
        if any(id(a) in covered for a in div.parents):
            continue
        if div.find(BLOCK_TAGS) or div.find("div"):
            continue
        if div.get_text(" ", strip=False).strip():
            covered.add(id(div))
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


def protect_node(node, table: dict) -> str:
    """Recursively convert one DOM node into text with inline tokens.

    Inline tags become [[tag attr=".."]]...[[/tag]] so nesting (ruby, a>img,
    spans) survives; an atomic tag (img/br/svg/...) becomes a [[#N tag]]
    placeholder and the node is kept in `table` for rewrite_block() to put back
    verbatim; everything else keeps its text but loses the tag.
    """
    if isinstance(node, str):
        return node
    name = node.name.lower()
    if name in ATOMIC_TAGS:
        idx = len(table)
        table[idx] = node
        return f"[[#{idx} {name}]]"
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
        inner = "".join(protect_node(c, table) for c in node.contents)
        return f"{SENTINEL}{name}{''.join(parts)}{SENTINEL_CLOSE}{inner}{SENTINEL}/{name}{SENTINEL_CLOSE}"
    return "".join(protect_node(c, table) for c in node.contents)


def protect_inline(inner_html: str, table: dict | None = None) -> tuple[str, bool]:
    """Replace inline tag pairs with [[tag attr=".."]]...[[/tag]] tokens and
    atomic tags with [[#N tag]] placeholders.

    `table` collects the atomic nodes (index -> node) so the caller can put the
    originals back; a throwaway table is used when the caller passes none.
    Returns (text, ok). ok=False when the source already contains [[ or ]]
    so nothing is protected (avoids corrupting the text).
    """
    if SENTINEL in inner_html or SENTINEL_CLOSE in inner_html:
        return BeautifulSoup(inner_html, "html.parser").get_text(" ", strip=False), False
    soup = BeautifulSoup(inner_html, "html.parser")
    if table is None:
        table = {}
    return "".join(protect_node(c, table) for c in soup.contents), True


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


def _splice_placeholders(node, table: dict) -> None:
    """Replace the PUA placeholder markers inside `node` with the original
    atomic nodes (copies, so a doubled placeholder yields two nodes)."""
    for child in list(node.children):
        if isinstance(child, str):
            if "\ue000" not in child:
                continue
            parts = _PLACE_HOLD.split(child)
            child.extract()
            for i, part in enumerate(parts):
                if i % 2:
                    orig = table.get(int(part))
                    if orig is not None:
                        node.append(copy.copy(orig))
                elif part:
                    node.append(NavigableString(part))
        else:
            _splice_placeholders(child, table)


def rewrite_block(block, translated: str, table: dict) -> None:
    """Replace a block's children with its translation.

    Atomic nodes were sent as [[#N tag]] and are put back as the ORIGINAL node
    (the model can never rewrite a src/href or shred an <svg>). The markers are
    swapped for a private-use pair first, so inline tokens keep working across a
    placeholder (`<i>a <img/> b</i>` stays italic).
    """
    translated = PLACEHOLDER_RE.sub(lambda m: "\ue000" + m.group(1) + "\ue001", translated)
    for child in list(block.contents):
        child.extract()
    html, ok = restore_sentinels(translated)
    if not ok:
        # Broken token balance: keep the text, drop the formatting.
        html = re.sub(r"\[\[/?[a-z]+[^\]]*\]\]", "", translated).replace("[[", "").replace("]]", "")
    for child in sanitize_inner(html):
        block.append(child)
    _splice_placeholders(block, table)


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


class BackendRequest(RuntimeError):
    pass


def translate(model: str, system: str, user: str, temperature: float, max_tokens: int,
              timeout: int, json_mode: bool = False,
              provider: str = DEFAULT_PROVIDER,
              openrouter_delay: float = 0.0,
              deepseek_delay: float = 0.0) -> str:
    """Translate a single prompt via OpenRouter or the DeepSeek API."""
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
    }
    payload.update(SAMPLE_PARAMS)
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
                _account_usage(data.get("usage"))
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
    payload.update(SAMPLE_PARAMS)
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


def _openrouter_headers(key: str) -> dict:
    """Headers for every OpenRouter call (sync and batch share them)."""
    return {
        "Content-Type": "application/json",
        "Authorization": "Bearer " + key,
        "HTTP-Referer": "https://github.com/novel-translator",
        "X-Title": "novel-translator",
        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) Mozilla/5.0",
    }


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
                headers=_openrouter_headers(key),
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    data = json.loads(resp.read().decode())
                _account_usage(data.get("usage"))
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
            "Never merge, split, or drop items. Preserve [[tag]]...[[/tag]] tokens exactly inside "
            "text, and keep every [[#N tag]] placeholder exactly where it is (it stands for an "
            "image or a line break that is re-inserted automatically - never translate, move or "
            "drop it). "
            "Some texts start with [HƯỚNG DẪN XƯNG HÔ: ...] (an address-term rule for that "
            "dialogue) or [NGỮ CẢNH TRƯỚC: ...] (the source text just before this chunk, for "
            "continuity): apply them to your Vietnamese translation, do NOT translate them, do "
            "NOT copy them into the output. No other text."
        )
    else:
        base += (
            "Output ONLY the translation, no explanations, no quotes, no "
            "preamble. Preserve [[tag]]...[[/tag]] tokens exactly, and keep every "
            "[[#N tag]] placeholder exactly where it is (image or line break, "
            "re-inserted automatically - never translate, move or drop it). "
            "Some inputs start with [HƯỚNG DẪN XƯNG HÔ: ...] (address-term rule) or "
            "[NGỮ CẢNH TRƯỚC: ...] (source text just before this chunk, for "
            "continuity): apply them to your Vietnamese translation, do NOT "
            "translate them, do NOT copy them into the output. "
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


def parse_chunk_answer(resp: str, sources: list) -> list | None:
    """Parse one chunk answer into a translation per source, or None.

    Accepts the compact {"t": [...]} shape, the older {"translations": [...]},
    a ```json fence, and a list of {id, text} dicts; anything else is None so
    the caller can retry or fall back.
    """
    if not isinstance(resp, str):
        return None
    # Some models (e.g. deepseek-v3.2) wrap JSON answers in a ```json code
    # fence; strip it or json.loads fails at the first backtick.
    if resp.startswith("```"):
        resp = re.sub(r"^```[a-zA-Z]*\n?", "", resp).rstrip("`\n ")
    try:
        parsed = json.loads(resp)
    except Exception:
        return None
    if not isinstance(parsed, dict):
        return None
    items = parsed.get("t")
    if items is None:
        items = parsed.get("translations")
    if items is None:
        items = parsed.get("b")
    if not isinstance(items, list) or len(items) != len(sources):
        return None
    if all(isinstance(it, str) for it in items):
        return items
    # Dictionary list format [{"id": 0, "text": "..."}] / [{"translation": "..."}]
    if all(isinstance(it, dict) for it in items):
        by_id = {}
        for idx, it in enumerate(items):
            val = it.get("text") or it.get("translation") or it.get("t")
            if isinstance(it.get("id"), int):
                by_id[it["id"]] = val
            else:
                by_id[idx] = val
        if all(by_id.get(i) is not None for i in range(len(sources))):
            return [by_id[i] for i in range(len(sources))]
    return None


def translate_chunk(model, system, fallback_system, sources, temperature, max_tokens, timeout, retries, provider=DEFAULT_PROVIDER, openrouter_delay=0.0, deepseek_delay=0.0):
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
                             timeout=timeout, json_mode=True,
                             provider=provider,
                             openrouter_delay=openrouter_delay,
                             deepseek_delay=deepseek_delay)
            items = parse_chunk_answer(resp, sources)
            if items is not None:
                return items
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
                             timeout=timeout, provider=provider,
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
# Chunk-seam context: the source tail of the previous chunk, sent with the first
# block of the next one so pronouns/address terms survive the boundary (each
# chunk is translated on its own, so the model would otherwise start cold).
CTX_PREFIX = "[NGỮ CẢNH TRƯỚC: "
CTX_SUFFIX = "] "
CTX_TAIL_CHARS = 200
# Both markers are instructions to the model, never part of the translation.
_STRIP_INPUT_MARKERS = re.compile(
    r"\[(?:HƯỚNG DẪN XƯNG HÔ|NGỮ CẢNH TRƯỚC):[^\]]*\]\s*")
# Placeholder/sentinel brackets are stripped from the context tail so the tail
# can never contain a ']' that would end the marker early.
_PLACEHOLDER_RE_FREE = re.compile(r"\[\[[^\]]*\]\]")


def translate_img_attrs(soup: BeautifulSoup, model: str, system: str, fallback_system: str,
                        temperature: float, max_tokens: int, timeout: int, retries: int,
                        provider: str, openrouter_delay: float = 0.0,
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
        timeout, retries, provider, openrouter_delay, deepseek_delay
    )
    count = 0
    for (img, attr, _val), trans in zip(targets, translations):
        if trans and trans.strip():
            img[attr] = trans.strip()
            count += 1
    return count


def _prepare_document(book, doc_name, args, glossary_text, cast_text, cast_hint, instructions_text,
                      qa_findings=""):
    """Parse one document into translation jobs.

    Returns (soup, jobs, system, fallback_system) where jobs is a list of
    (blocks, sources, tables) — one entry per chunk — or None when the document
    holds no translatable block. Shared by the sync and the batch path so both
    send byte-identical requests.
    """
    html = book["entries"][doc_name].decode("utf-8", errors="replace")
    soup = BeautifulSoup(html, "html.parser")

    # Clean ruby/furigana bloat on Japanese/Chinese sources before extracting blocks
    if getattr(args, "src", None) in ("ja", "zh"):
        strip_furigana(soup)

    blocks = list(iter_blocks(soup))
    if not blocks:
        return None

    # A QA fix round must re-translate, so its findings are folded into the
    # instructions instead of relying on the cached chapter.
    if qa_findings:
        instructions_text = instructions_text + QA_FIX_HEADER + qa_findings

    system = system_prompt(args.src, args.dst, glossary_text, cast_text, json_mode=True,
                           instructions=instructions_text)
    fallback_system = system_prompt(args.src, args.dst, glossary_text, cast_text, json_mode=False,
                                    instructions=instructions_text)
    once_per_chunk = getattr(args, "hint_once_per_chunk", False)
    jobs = []
    prev_tail = ""
    for chunk in build_chunks(blocks, args.chunk_size, getattr(args, "chunk_words", 0), soup):
        sources, tables, plain = [], [], []
        hinted = False
        for b in chunk:
            table = {}
            text, _ok = protect_inline("".join(str(c) for c in b.contents), table)
            # The context tail is re-injected into the prompt, so it must not
            # carry sentinel/placeholder brackets: a stray ']' would cut the
            # marker-strip regex short and leak the tail into the translation.
            plain.append(_PLACEHOLDER_RE_FREE.sub(" ", text).replace("]", ")"))
            # Put the address-term rule right next to dialogue so small models
            # cannot ignore it; the system prompt says not to echo it back.
            if cast_hint and not (once_per_chunk and hinted) and ('"' in text or "“" in text or "「" in text):
                text = HINT_PREFIX + cast_hint.replace("]", ")") + HINT_SUFFIX + text
                hinted = True
            sources.append(text)
            tables.append(table)
        if prev_tail and sources:
            sources[0] = CTX_PREFIX + prev_tail + CTX_SUFFIX + sources[0]
        jobs.append((chunk, sources, tables))
        # Context handed to the next chunk: the tail of what was just sent, cut
        # at a word boundary (the leading partial token is dropped).
        tail = " ".join(plain)[-CTX_TAIL_CHARS:].strip()
        prev_tail = tail.split(" ", 1)[1] if " " in tail else tail
    return soup, jobs, system, fallback_system


def apply_translations(chunk, sources, tables, translations) -> None:
    """Write one chunk's translations back into its blocks."""
    for block, translated, table in zip(chunk, translations, tables):
        rewrite_block(block, _STRIP_INPUT_MARKERS.sub("", translated), table)


def finish_document(soup, args, system, fallback_system, cache_path) -> str:
    """Translate image alt/title captions, serialize and cache the document."""
    translate_img_attrs(soup, args.model, system, fallback_system, args.temperature,
                        args.max_tokens, args.timeout, args.retries,
                        getattr(args, "provider", DEFAULT_PROVIDER),
                        getattr(args, "openrouter_delay", 0.0),
                        getattr(args, "deepseek_delay", 0.0))
    new_html = str(soup)
    if args.cache_dir and not args.no_cache:
        os.makedirs(args.cache_dir, exist_ok=True)
        with open(cache_path, "w", encoding="utf-8") as f:
            f.write(new_html)
    return new_html


def translate_document(book, doc_name, args, glossary_text, cast_text, cast_hint,
                       instructions_text="", qa_findings=""):
    cache_path = os.path.join(args.cache_dir, doc_name.replace("/", "__") + ".html")
    if args.cache_dir and os.path.exists(cache_path) and not args.no_cache and not qa_findings:
        with open(cache_path, "r", encoding="utf-8") as f:
            return f.read()

    prepared = _prepare_document(book, doc_name, args, glossary_text, cast_text, cast_hint,
                                 instructions_text, qa_findings)
    if prepared is None:
        return None
    soup, jobs, system, fallback_system = prepared
    for chunk, sources, tables in jobs:
        translations = translate_chunk(
            args.model, system, fallback_system, sources, args.temperature,
            args.max_tokens, args.timeout, args.retries,
            getattr(args, "provider", DEFAULT_PROVIDER),
            getattr(args, "openrouter_delay", 0.0),
            getattr(args, "deepseek_delay", 0.0),
        )
        apply_translations(chunk, sources, tables, translations)
    return finish_document(soup, args, system, fallback_system, cache_path)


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
                       max_tokens: int, timeout: int,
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
                     timeout, json_mode=True,
                     provider=provider, openrouter_delay=openrouter_delay,
                     deepseek_delay=deepseek_delay)
    if resp.startswith("```"):
        resp = re.sub(r"^```[a-zA-Z]*\n?", "", resp).rstrip("`\n ")
    return resp.strip()


QA_FIX_HEADER = (
    "\n\nLỖI QA CẦN SỬA (bản dịch lượt trước bị QA bắt các lỗi dưới đây; dịch lại "
    "cả chương và sửa dứt điểm từng lỗi, mọi thứ khác giữ nguyên):\n"
)
# Review aid, not a glossary: the QA report carries SENTENCES, so a human has to
# pick the real terms out of it (the file is written for that hand-off).
QA_TERMS_FILE = "qa_terms.txt"
_TERM_FINDING_TYPES = ("UNTRANSLATED", "GLOSSARY", "LEAK", "PRONOUN")


def qa_high_errors(report: str) -> list:
    """Return the HIGH-severity findings of a QA report.

    Empty on any parse problem: a broken/empty report must never trigger the
    re-translation round.
    """
    try:
        items = json.loads(report)
    except Exception:
        return []
    if not isinstance(items, list):
        return []
    return [it for it in items
            if isinstance(it, dict) and str(it.get("severity", "")).upper() == "HIGH"]


def format_qa_findings(findings: list) -> str:
    lines = []
    for f in findings:
        lines.append("- [{t}] {s} => {d} ({detail})".format(
            t=f.get("type") or "?", s=f.get("src") or "", d=f.get("dst") or "",
            detail=f.get("detail") or ""))
    return "\n".join(lines)


def write_qa_terms(cache_dir: str, doc: str, report: str) -> int:
    """Append term-level findings of one chapter to <cache>/qa_terms.txt so the
    glossary can be grown from what QA actually flagged (names, untranslated
    text, wrong terms). Deduplicated; the file is a review aid for a human, not
    a ready-to-use glossary. Returns the number of new lines written."""
    try:
        items = json.loads(report)
    except Exception:
        return 0
    if not isinstance(items, list):
        return 0
    rows = []
    for it in items:
        if not isinstance(it, dict):
            continue
        if str(it.get("type", "")).upper() not in _TERM_FINDING_TYPES:
            continue
        src = (it.get("src") or "").strip()
        dst = (it.get("dst") or "").strip()
        if not src:
            continue
        rows.append(f"{it.get('type')}\t{src}\t{dst}\t{it.get('detail') or ''}")
    if not rows:
        return 0
    path = os.path.join(cache_dir, QA_TERMS_FILE)
    seen = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            seen = {line.rstrip("\n") for line in f}
    new = [r for r in rows if r not in seen]
    if not new:
        return 0
    with open(path, "a", encoding="utf-8") as f:
        if not seen:
            f.write("# QA findings cần cân nhắc cho glossary (type\tsrc\tdst\tdetail)\n")
            f.write(f"# {doc}\n")
        for r in new:
            f.write(r + "\n")
    return len(new)


def main():
    p = argparse.ArgumentParser(description="Translate an EPUB novel with an LLM backend.")
    p.add_argument("input", nargs="?", help="input .epub file")
    p.add_argument("--text", help="translate a single string to stdout and exit")
    p.add_argument("--src", default=None, help="source language code (default: from EPUB metadata, or 'en')")
    p.add_argument("--dst", default="vi", help="target language code (default: vi)")
    p.add_argument("--model", default=None, help=f"model name (default: {DEFAULT_OPENROUTER_MODEL} for openrouter, {DEFAULT_DEEPSEEK_MODEL} for deepseek)")
    p.add_argument("--provider", default=DEFAULT_PROVIDER, choices=["openrouter", "deepseek"],
                   help="backend: openrouter (default, key from .env) or deepseek (official API)")
    p.add_argument("--openrouter-delay", type=float, default=1,
                   help="seconds to pace OpenRouter requests (default: 1.0; paid keys have no daily cap)")
    p.add_argument("--deepseek-delay", type=float, default=0.0,
                   help="seconds to pace DeepSeek requests (default: 0.0)")
    p.add_argument("--glossary", default=None, help="glossary file: lines 'term<TAB>translation', '#' comments (default: <volume>.glossary.txt or glossary.txt beside the input)")
    p.add_argument("--cast", default=None, help="cast file: one line per character, 'name<TAB>role + address terms used for/with them', '#' comments (default: <volume>.cast.txt or cast.txt beside the input)")
    p.add_argument("--instructions", default=None, help="instructions file: project-wide translation rules (tone, terminology, naming, P.O.V.) added to the system prompt, '#' comments (default: <volume>.instructions.txt or instructions.txt beside the input)")
    p.add_argument("--no-sidecar", action="store_true",
                   help="do not auto-load cast/glossary/instructions files found beside the input EPUB")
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
                   help="skip the per-chapter LLM QA review (default: after each translated chapter, the same model reviews the fresh cache file and writes <doc>.qa.json next to it)")
    p.add_argument("--no-qa-fix", action="store_false", dest="qa_fix", default=True,
                   help="do not re-translate a chapter that QA flagged with HIGH errors (default: one re-translation with the findings in the prompt, cache overwritten)")
    p.add_argument("--qa-model", default=None,
                   help="model used for the per-chapter QA review (default: same as --model; a cheaper model cuts the QA share of the bill)")
    p.add_argument("--hint-once-per-chunk", action="store_true", dest="hint_once_per_chunk",
                   help="send the cast/address-term hint once per chunk instead of before every dialogue block (cheaper; default keeps it next to each dialogue block)")
    p.add_argument("--cache-dir", default=None, help="cache directory (default: <input_stem>_cache)")
    p.add_argument("--no-cache", action="store_true", help="disable chapter cache/resume")
    p.add_argument("--retries", type=int, default=3, help="API retries per chunk")
    p.add_argument("--batch", action="store_true",
                   help="translate via OpenRouter's async Batch API (~50-70%% cheaper, 24h window; the model must have a ':batch' variant). QA still runs synchronously.")
    p.add_argument("--batch-poll", type=int, default=60,
                   help="seconds between batch status polls (default: 60)")
    p.add_argument("--batch-timeout", type=int, default=86400,
                   help="stop waiting for the batch after this many seconds (default: 86400 = the 24h window)")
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
    p.add_argument("--list-models", nargs="?", const="", default=None, metavar="PATTERN",
                   help="print OpenRouter models (newest first, no API key needed); optional substring filter, e.g. --list-models deepseek")
    p.add_argument("--list-sort", choices=["new", "cheap"], default="new",
                   help="--list-models ordering: newest release (default) or cheapest output first")
    p.add_argument("--no-relax-css", action="store_true",
                   help="keep the original publisher CSS untouched (default: append the Anoseka-style reading layout CSS)")
    p.add_argument("--apply-css", action="store_true",
                   help="append the reading layout CSS to an existing EPUB and write it out -- no translation. "
                        "Output defaults to overwriting the input; use --out to keep the input.")
    args = p.parse_args()

    if args.model is None:
        args.model = DEFAULT_DEEPSEEK_MODEL if args.provider == "deepseek" else DEFAULT_OPENROUTER_MODEL

    # The provider lock is a fixed config set once before any thread starts;
    # worker threads only read this dict, so no _KEY_LOCK is needed here.
    OPENROUTER_LOCK["provider"] = args.or_provider
    OPENROUTER_LOCK["enabled"] = not args.no_or_lock

    if args.self_test:
        sys.exit(run_self_test())

    if args.list_models is not None:
        list_models(args.list_models, args.list_sort)
        return

    if args.make_sample:
        out = f"sample_{args.make_sample}.epub"
        make_sample(out, args.make_sample)
        print(f"Sample EPUB written to {out}")
        return

    if args.text:
        sys.exit(translate_text(args.text, args.src or "en", args.dst, args.model,
                                 args.temperature, args.max_tokens, args.timeout,
                                 args.glossary, args.cast,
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
        n_vert, flipped = normalize_vertical_layout(book, args.dst)
        out = args.out or args.input
        write_epub(book, out, {})
        vert_note = f", normalized vertical layout ({n_vert} sheet(s))" if n_vert or flipped else ""
        print(f"Applied reading layout CSS to {n_css} stylesheet(s){vert_note}. Wrote {out}.")
        return

    src = args.src or book.get("lang") or "en"
    dst = args.dst or "vi"
    args.src, args.dst = src, dst

    # Pick up cast/glossary/instructions sitting next to the book, so a series
    # does not need three flags retyped on every run (explicit flags win).
    load_sidecars(args)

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

    instructions_text = ""
    if args.instructions:
        with open(args.instructions, encoding="utf-8") as f:
            instructions_text = "".join(
                line.rstrip() + "\n"
                for line in f
                if line.strip() and not line.lstrip().startswith("#")
            )

    print(f"Book: {args.input} ({len(book['spine'])} documents), {lang_name(src)} -> {lang_name(dst)}, model {args.model}")
    if args.provider == "deepseek" and is_deepseek_peak():
        print("[note] DeepSeek is in its PEAK price window right now (tokens cost 2x). "
              "Off-peak = every other hour incl. weekends: 01:00-04:00 and 06:00-10:00 UTC "
              "Mon-Fri are peak, i.e. 08:00-11:00 and 13:00-17:00 Vietnam time.")

    if args.batch and args.provider != "openrouter":
        p.error("--batch needs --provider openrouter (the DeepSeek API has no batch endpoint)")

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
        normalize_vertical_layout(book, args.dst)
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
        new_html, note, err = qa_and_fix_chapter(book, doc, new_html, args, glossary_text,
                                                 cast_text, cast_hint, instructions_text)
        if err:
            with print_lock:
                print(f"  [{i}/{total}] {doc}: QA failed ({err})", file=sys.stderr)
        elif note:
            with print_lock:
                print(f"  [{i}/{total}] {doc}: {note} ({(time.time()-tb):.1f}s)")
        with print_lock:
            print(f"  [{i}/{total}] {doc}: done ({(time.time()-tb):.1f}s)")
        return doc, new_html

    if args.batch:
        # One async batch for the whole book: no threads, no per-request delay.
        try:
            changed = translate_book_batch(book, args, glossary_text, cast_always,
                                           cast_phases, cast_povs, instructions_text)
        except (BackendRequest, ServerError, RuntimeError) as e:
            print(f"ERROR: batch translation failed: {e}", file=sys.stderr)
            sys.exit(1)
        ok_docs = len(changed)
    elif args.parallel > 1:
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
        n_vert, _flipped = normalize_vertical_layout(book, dst)
        if args.localize_meta:
            localize_meta(book, changed, dst)
        strip_kws = tuple(s.strip() for s in args.strip_publisher.split(",") if s.strip())
        stripped = strip_publisher(book, changed, strip_kws)
        write_epub(book, out, changed)
        extra = f", stripped {len(stripped)} publisher pages" if stripped else ""
        css_note = f", relaxed {n_css} stylesheet(s)" if not args.no_relax_css else ""
        vert_note = f", normalized {n_vert} vertical stylesheet(s)" if (n_vert or _flipped) else ""
        print(f"Wrote {out} ({len(changed)} translated documents){extra}{css_note}{vert_note}.")
        summary = usage_summary()
        if summary:
            print(summary)
    except Exception as e:
        print(f"ERROR writing output EPUB: {e}", file=sys.stderr)
        sys.exit(1)


def translate_text(text, src, dst, model, temperature, max_tokens, timeout, glossary, cast, provider=DEFAULT_PROVIDER, openrouter_delay=0.0, deepseek_delay=0.0, instructions=None):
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
                        timeout=timeout, provider=provider,
                        openrouter_delay=openrouter_delay, deepseek_delay=deepseek_delay))
        return 0
    except ServerError as e:
        sys.stderr.write(f"Remote API unreachable ({e})\n")
        return 2


def qa_and_fix_chapter(book, doc, new_html, args, glossary_text, cast_text, cast_hint,
                       instructions_text):
    """Per-chapter QA review, then the single fix round when QA reports HIGH.

    Best-effort by design: a QA failure never fails the chapter (the cache
    already holds a usable translation) and the fix round runs at most once per
    chapter (it never re-reviews, so it cannot loop).

    Returns (html, note, error): `note` is '' when QA was skipped/disabled and
    `error` is a message when the review itself failed.
    """
    if new_html is None or not args.qa_chapter or not args.cache_dir or args.no_cache:
        return new_html, "", None
    qa_path_json = os.path.join(args.cache_dir, doc.replace("/", "__") + ".qa.json")
    qa_path_md = os.path.join(args.cache_dir, doc.replace("/", "__") + ".qa.md")
    if os.path.exists(qa_path_json) or os.path.exists(qa_path_md):
        return new_html, "", None
    try:
        src_soup = BeautifulSoup(book["entries"][doc].decode("utf-8", errors="replace"),
                                 "html.parser")
        report = qa_review_document(
            src_soup.get_text("\n"), BeautifulSoup(new_html, "html.parser").get_text("\n"),
            glossary_text, cast_text, instructions_text,
            args.qa_model or args.model,
            args.temperature, args.max_tokens, args.timeout,
            args.provider, getattr(args, "openrouter_delay", 0.0),
            getattr(args, "deepseek_delay", 0.0))
        with open(qa_path_json, "w", encoding="utf-8") as f:
            f.write(report + "\n")
        note = "QA written"
        high = qa_high_errors(report) if args.qa_fix else []
        if high:
            fixed = translate_document(book, doc, args, glossary_text, cast_text, cast_hint,
                                       instructions_text, qa_findings=format_qa_findings(high))
            if fixed:
                new_html = fixed
                note += f", fixed {len(high)} HIGH"
        n_terms = write_qa_terms(args.cache_dir, doc, report)
        if n_terms:
            note += f", {n_terms} term(s)"
        return new_html, note, None
    except Exception as e:
        return new_html, "", str(e)


# ---------------------------------------------------------------------------
# OpenRouter async Batch API: the same chunk requests, submitted as one batch
# and fetched later. Batch endpoints bill roughly 50-70% below the sync price
# (the ':batch' model variants), which is where the real saving is for a novel;
# the trade-off is the 24h completion window and no per-request streaming.
# ---------------------------------------------------------------------------

OPENROUTER_BATCH_URL = "https://openrouter.ai/api/v1/batches"
BATCH_TERMINAL = ("completed", "failed", "expired", "cancelled")


def batch_model_name(model: str) -> str:
    """Async batch runs on the model's ':batch' endpoint variant."""
    return model if model.endswith(":batch") else model + ":batch"


def _batch_call(method: str, url: str, payload: dict | None = None, timeout: int = 120) -> dict:
    """One batch API call, with the same 429 backoff as the sync path."""
    last_err = None
    for attempt in range(3):
        req = urllib.request.Request(
            url, method=method,
            data=json.dumps(payload).encode() if payload is not None else None,
            headers=_openrouter_headers(_openrouter_key()))
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="replace")
            try:
                err_msg = json.loads(body).get("error", {}).get("message", "")
            except Exception:
                err_msg = ""
            last_err = BackendRequest(f"OpenRouter batch HTTP {e.code}: {err_msg or body[:300]}")
            if e.code == 429:
                time.sleep(5 * (attempt + 1))
                continue
            raise last_err from e
        except urllib.error.URLError as e:
            raise ServerError(str(e)) from e
    raise last_err if last_err is not None else BackendRequest("OpenRouter batch: all attempts failed")


def batch_model_hint(model: str, err) -> None:
    """A model without a ':batch' endpoint is rejected at submit time, so say
    that with concrete alternatives instead of leaving a raw 400/404."""
    print(f"  [warn] batch submit failed for {batch_model_name(model)}: {err}", file=sys.stderr)
    print("  [hint] the model needs a ':batch' variant; try "
          "--model deepseek/deepseek-v4.1-flash ($0.336/M output) or "
          "--model z-ai/glm-5.3-flash ($0.20/M output), or drop --batch.",
          file=sys.stderr)


def batch_submit(model: str, requests: list, provider: str | None = None, timeout: int = 300) -> dict:
    """Submit one batch. `requests` must be the LAST field: the API stream-parses
    the body and rejects a payload where `requests` comes first."""
    payload = {"endpoint": "/v1/chat/completions", "model": batch_model_name(model)}
    if provider:
        # The Batch API accepts only `only`/`allow_fallbacks` as provider prefs.
        payload["provider"] = {"only": [provider]}
    payload["requests"] = requests
    return _batch_call("POST", OPENROUTER_BATCH_URL, payload, timeout)


def batch_wait(batch_id: str, poll: int = 60, timeout: int = 86400) -> dict:
    """Poll a batch until it reaches a terminal status."""
    deadline = time.time() + timeout
    while True:
        obj = _batch_call("GET", OPENROUTER_BATCH_URL + "/" + batch_id, None, 120)
        counts = obj.get("request_counts") or {}
        print(f"  batch {batch_id}: {obj.get('status')} "
              f"({counts.get('completed', 0)}/{counts.get('total', 0)} done, "
              f"{counts.get('failed', 0)} failed)")
        if obj.get("status") in BATCH_TERMINAL:
            return obj
        if time.time() > deadline:
            raise BackendRequest(
                f"batch {batch_id} is still {obj.get('status')} after {timeout}s "
                f"(raise --batch-timeout or resume later with the same cache)")
        time.sleep(max(5, poll))


def translate_book_batch(book, args, glossary_text, cast_always, cast_phases, cast_povs,
                         instructions_text):
    """Translate every uncached chapter through OpenRouter's Batch API.

    Returns {doc_name: html_bytes} exactly like the sync path. Chunks whose item
    failed (or whose answer cannot be parsed) are retried synchronously, so a
    partly failed batch still produces a complete book. QA and the fix round
    stay synchronous because they need the finished translation.
    """
    changed = {}
    requests = []
    plan = []
    for i, doc in enumerate(book["spine"], 1):
        cache_path = os.path.join(args.cache_dir, doc.replace("/", "__") + ".html")
        if args.cache_dir and os.path.exists(cache_path) and not args.no_cache:
            with open(cache_path, "r", encoding="utf-8") as f:
                changed[doc] = f.read().encode("utf-8")
            continue
        cast_text, cast_hint = cast_for_chapter(cast_always, cast_phases, i, cast_povs)
        prepared = _prepare_document(book, doc, args, glossary_text, cast_text, cast_hint,
                                     instructions_text)
        if prepared is None:
            continue
        soup, jobs, system, fallback_system = prepared
        plan_index = len(plan)
        plan.append((doc, cache_path, soup, jobs, system, fallback_system, cast_text, cast_hint))
        for chunk_index, (_chunk, sources, _tables) in enumerate(jobs):
            user_text = json.dumps({"b": sources}, ensure_ascii=False)
            body = _openrouter_payload(args.model, system, user_text, args.temperature,
                                       args.max_tokens, json_mode=True)
            # model/provider are batch-level fields, not per-request ones.
            body.pop("model", None)
            body.pop("provider", None)
            requests.append({"custom_id": f"{plan_index}:{chunk_index}", "body": body})

    if not requests:
        print("Batch: nothing to translate (every chapter is cached).")
        return changed

    provider = OPENROUTER_LOCK["provider"] if OPENROUTER_LOCK["enabled"] else None
    print(f"Batch: {len(requests)} chunk request(s) for {len(plan)} chapter(s), "
          f"model {batch_model_name(args.model)}")
    try:
        batch = batch_submit(args.model, requests, provider)
    except BackendRequest as e:
        if not provider:
            batch_model_hint(args.model, e)
            raise
        # Not every host serves a :batch endpoint; the pin would 404.
        print(f"  [warn] submit with the provider lock failed ({e}); retrying unpinned",
              file=sys.stderr)
        try:
            batch = batch_submit(args.model, requests, None)
        except BackendRequest as e2:
            batch_model_hint(args.model, e2)
            raise
    print(f"  batch {batch.get('id')} accepted ({batch.get('status')}); "
          f"polling every {args.batch_poll}s, window 24h")
    obj = batch_wait(batch["id"], args.batch_poll, args.batch_timeout)
    _account_usage(obj.get("usage"), count=len(requests))
    results = {r.get("custom_id"): r for r in (obj.get("results") or [])}

    retried = 0
    for plan_index, (doc, cache_path, soup, jobs, system, fallback_system,
                     cast_text, cast_hint) in enumerate(plan):
        for chunk_index, (chunk, sources, tables) in enumerate(jobs):
            item = results.get(f"{plan_index}:{chunk_index}") or {}
            response = item.get("response") or {}
            content = None
            if response.get("status_code") == 200:
                choices = (response.get("body") or {}).get("choices") or [{}]
                content = (choices[0].get("message") or {}).get("content")
            translations = parse_chunk_answer(content, sources)
            if translations is None:
                retried += 1
                translations = translate_chunk(
                    args.model, system, fallback_system, sources, args.temperature,
                    args.max_tokens, args.timeout, args.retries, "openrouter",
                    getattr(args, "openrouter_delay", 0.0), 0.0)
            apply_translations(chunk, sources, tables, translations)
        html = finish_document(soup, args, system, fallback_system, cache_path)
        html, note, err = qa_and_fix_chapter(book, doc, html, args, glossary_text,
                                             cast_text, cast_hint, instructions_text)
        if err:
            print(f"  {doc}: QA failed ({err})", file=sys.stderr)
        elif note:
            print(f"  {doc}: {note}")
        changed[doc] = html.encode("utf-8")
    if retried:
        print(f"  {retried} chunk(s) had no usable batch result; retried on the sync API")
    return changed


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
                             timeout=args.timeout, json_mode=False,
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


def list_models(pattern: str = "", sort: str = "new", limit: int = 25) -> None:
    """Print OpenRouter models so the model choice is made from live prices.

    Public endpoint (no API key needed). sort="new" lists the newest releases
    first, sort="cheap" the cheapest output first — output tokens are what a
    translation actually pays for.
    """
    with urllib.request.urlopen(OPENROUTER_MODELS_URL, timeout=60) as resp:
        data = json.loads(resp.read().decode()).get("data") or []
    batch = {m["id"] for m in data if m["id"].endswith(":batch")}
    rows = []
    for m in data:
        model_id = m.get("id") or ""
        if pattern and pattern.lower() not in model_id.lower():
            continue
        pricing = m.get("pricing") or {}

        def per_million(key: str) -> float:
            try:
                return float(pricing.get(key) or 0) * 1_000_000
            except (TypeError, ValueError):
                return 0.0

        price_in, price_out = per_million("prompt"), per_million("completion")
        # Negative prices are OpenRouter's marker for dynamic-pricing routers
        # (openrouter/auto, ...), not real per-token rates.
        if price_in < 0 or price_out < 0:
            continue
        rows.append((m.get("created") or 0, model_id, price_in, price_out,
                     m.get("context_length") or 0,
                     model_id in batch or model_id + ":batch" in batch))
    rows.sort(key=(lambda r: r[3]) if sort == "cheap" else (lambda r: r[0]), reverse=sort != "cheap")
    if not rows:
        print(f"no model matches {pattern!r}")
        return
    print(f"{'model':46} {'in $/M':>8} {'out $/M':>8} {'ctx':>7}  batch")
    for _created, model_id, price_in, price_out, ctx, has_batch in rows[:limit]:
        print(f"{model_id:46} {price_in:8.3f} {price_out:8.3f} {ctx // 1000:6}K  "
              f"{'yes' if has_batch else '-'}")


SIDECAR_KINDS = ("cast", "glossary", "instructions")


def resolve_sidecar(kind: str, input_path: str, explicit: str | None) -> str | None:
    """Find the support file for `kind` without making the user repeat flags.

    Explicit flag wins, then `<volume>.<kind>.txt`, then `<kind>.txt` beside the
    input EPUB — so a series keeps its cast/glossary next to the books and every
    run picks them up. Returns None when nothing matches (all three are
    optional; a book without them still translates).
    """
    if explicit:
        return explicit
    if not input_path:
        return None
    folder = os.path.dirname(os.path.abspath(input_path))
    stem = os.path.splitext(os.path.basename(input_path))[0]
    for name in (f"{stem}.{kind}.txt", f"{kind}.txt"):
        path = os.path.join(folder, name)
        if os.path.isfile(path):
            return path
    return None


def load_sidecars(args) -> None:
    """Fill --cast/--glossary/--instructions from files next to the input EPUB."""
    if getattr(args, "no_sidecar", False):
        return
    for kind in SIDECAR_KINDS:
        found = resolve_sidecar(kind, getattr(args, "input", None), getattr(args, kind))
        if found and found != getattr(args, kind):
            setattr(args, kind, found)
            folder = os.path.dirname(os.path.abspath(args.input)) if args.input else ""
            print(f"[sidecar] {kind}: {os.path.relpath(found, folder) if folder else found}")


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
    <meta property="dcterms:modified">1980-01-01T00:00:00Z</meta>
  </metadata>
  <manifest>
    <item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>
    <item id="css" href="style.css" media-type="text/css"/>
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

    def nav_doc() -> str:
        items = "".join(
            f'<li><a href="chap{i}.xhtml">{title}</a></li>'
            for i, (title, _text) in enumerate(chapters, 1))
        return ("<?xml version='1.0' encoding='utf-8'?><html "
                "xmlns='http://www.w3.org/1999/xhtml' "
                "xmlns:epub='http://www.idpf.org/2007/ops'><head><title>Mục lục</title></head>"
                f'<body><nav epub:type="toc" id="toc"><ol>{items}</ol></nav></body></html>')

    manifest_entries, spine_entries = [], []
    with zipfile.ZipFile(out_path, "w") as z:
        z.writestr(zipfile.ZipInfo("mimetype", (1980, 1, 1, 0, 0, 0)), "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        z.writestr("META-INF/container.xml", container)
        # EPUB 3 requires exactly one manifest item with properties="nav"; it is
        # kept OUT of the spine so the sample also exercises _localize_nav().
        z.writestr("OEBPS/nav.xhtml", nav_doc())
        # A stylesheet in the sample means the CI EPUBCheck run also validates
        # the package the tool writes after appending the reading-layout CSS.
        z.writestr("OEBPS/style.css", "body { margin: 0; }\np { text-indent: 1em; }\n")
        for i, (title, text) in enumerate(chapters, 1):
            fname = f"OEBPS/chap{i}.xhtml"
            body = f"<h1>{title}</h1><p>{text}</p>"
            xhtml = (f"<?xml version='1.0' encoding='utf-8'?><html xmlns='http://www.w3.org/1999/xhtml'>"
                     f"<head><title>{title}</title>"
                     f"<link rel='stylesheet' type='text/css' href='style.css'/></head>"
                     f"<body>{body}</body></html>")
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

    pl = _openrouter_payload(DEFAULT_OPENROUTER_MODEL, "s", "u", 0.38, 200, False)
    check("openrouter payload: sample params + provider lock",
          pl["top_p"] == 0.88 and pl["frequency_penalty"] == 0.05
          and pl["presence_penalty"] == 0.0 and pl["reasoning"] == {"enabled": False}
          and pl["provider"] == {"order": [OPENROUTER_PROVIDER], "allow_fallbacks": False})

    d_pl = _deepseek_payload("deepseek-flash", "s", "u", 0.38, 200, True)
    check("deepseek payload: json mode + max tokens",
          d_pl["model"] == "deepseek-flash" and d_pl["response_format"] == {"type": "json_object"}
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