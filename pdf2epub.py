#!/usr/bin/env python3
"""Chuyển đổi PDF thành EPUB (hỗ trợ 1 file hoặc cả thư mục).

Cách dùng:
    python pdf2epub.py sach.pdf                    # tạo sach.epub
    python pdf2epub.py sach.pdf -o sach.epub       # chỉ định file đầu ra
    python pdf2epub.py thu_muc/ -o truyen.epub     # gộp tất cả PDF trong thư mục,
                                                   # mỗi file là một chương
    python pdf2epub.py thu_muc/ --each             # mỗi PDF thành 1 EPUB riêng,
                                                   # tên: "{series} {số} - {tên chương}"
    python pdf2epub.py thu_muc/ --each --series "Tên Bộ Truyện WN"
    python pdf2epub.py thu_muc/ -o truyen.epub --sort-date  # sắp theo ngày sửa

Tên tiếng Việt được lấy từ metadata trong PDF gốc (có dấu đầy đủ) và
chuẩn hóa NFC để tên file hiển thị đúng trên máy.

Phụ thuộc (cài 1 lần):
    python -m venv ~/.local/venvs/pdf2epub
    ~/.local/venvs/pdf2epub/bin/pip install pymupdf ebooklib
"""

import argparse
import collections
import html
import os
import re
import statistics
import sys
import tempfile
import unicodedata
import uuid

import pymupdf  # PyMuPDF
from ebooklib import epub


# ---------------------------------------------------------------------------
# Tiện ích
# ---------------------------------------------------------------------------

def natural_key(name: str) -> list:
    """Sắp xếp tự nhiên: 'Hồi Thứ 2' đứng trước 'Hồi Thứ 10'."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def list_pdfs(directory: str) -> list:
    return sorted(
        (os.path.join(directory, f) for f in os.listdir(directory) if f.lower().endswith(".pdf")),
        key=natural_key,
    )


_GENERIC_SERIES_LABELS = {
    "hồi", "chương", "phần", "kết", "tập", "quyển",
    "chapter", "chap", "part", "volume", "vol", "book",
}


def _valid_series_label(label: str) -> bool:
    return (len(label) >= 2 and not label.isdigit()
            and label.casefold() not in _GENERIC_SERIES_LABELS
            and bool(re.search(r"[^\W\d_]", label, re.UNICODE)))


def common_suffix(names: list) -> str:
    """Shared series label from file stems.

    Prefer a common suffix (e.g. "... - Series"), then fall back to the common
    prefix with its trailing chapter number removed (e.g. "Series 01",
    "Series 02" -> "Series"). Generic chapter words and numeric-only tails are
    ignored; a single name has no shared label.
    """
    if len(names) < 2:
        return ""
    rev = [n[::-1] for n in names]
    suffix = os.path.commonprefix(rev)[::-1].strip(" _-–")
    if suffix and _valid_series_label(suffix):
        return suffix
    prefix = os.path.commonprefix(names)
    prefix = re.sub(r"[\s_\-–]*\d+\s*$", "", prefix).strip(" _-–")
    return prefix if _valid_series_label(prefix) else ""


def _strip_series_label(text: str, label: str) -> str:
    """Strip label from text only at a non-alphanumeric boundary."""
    if not text or not _valid_series_label(label):
        return text
    if text.endswith(label):
        head = text[: -len(label)]
        if not head or not head[-1].isalnum():
            return head.strip(" _-–")
    if text.startswith(label):
        tail = text[len(label):]
        if not tail or not tail[0].isalnum():
            return tail.strip(" _-–")
    return text


# ---------------------------------------------------------------------------
# Trích xuất văn bản từ PDF
# ---------------------------------------------------------------------------

def _line_from_chars(chars: list) -> str:
    """Tái dựng một dòng văn bản từ danh sách ký tự (x0, x1, char).

    Nhiều PDF (nhất là bản web-to-pdf) không chứa glyph space giữa các từ,
    chỉ có khoảng cách thị giác. Hàm này chèn khoảng trắng dựa trên gap
    giữa các ký tự liền kề: gap > ngưỡng (tỷ lệ với độ rộng chữ) = ranh giới từ.
    """
    if not chars:
        return ""
    chars.sort(key=lambda c: c[0])
    widths = [c[1] - c[0] for c in chars if c[1] - c[0] > 0]
    med_w = statistics.median(widths) if widths else 8.0
    thresh = max(1.0, 0.12 * med_w)

    out: list = []
    prev_x1 = None
    last_space = False
    for x0, x1, c in chars:
        if c == " ":
            if not last_space:
                out.append(" ")
                last_space = True
            prev_x1 = x1
            continue
        if prev_x1 is not None and x0 - prev_x1 > thresh and not last_space:
            out.append(" ")
            last_space = True
        out.append(c)
        last_space = False
        prev_x1 = x1
    return "".join(out)


def extract_pages(pdf_path: str) -> list:
    """Trả về list văn bản từng trang, MỖI trang PDF đúng 1 phần tử (trang trống
    = ""), để số trang của bookmark trỏ đúng trang (xem split_by_toc).

    Dùng rawdict để đọc từng ký tự kèm tọa độ, tái dựng khoảng trắng
    theo khoảng cách glyph (xem _line_from_chars). Mỗi block = một đoạn
    văn, mỗi line = một dòng hiển thị.
    """
    pages = []
    with pymupdf.open(pdf_path) as doc:
        for page in doc:
            raw = page.get_text("rawdict")
            blocks_out = []
            for block in raw["blocks"]:
                lines_out = []
                for line in block.get("lines", []):
                    chars = []
                    for span in line["spans"]:
                        for ch in span["chars"]:
                            bbox = ch["bbox"]
                            chars.append((bbox[0], bbox[2], ch["c"]))
                    lines_out.append(_line_from_chars(chars))
                block_text = "\n".join(ln for ln in lines_out if ln.strip())
                if block_text:
                    blocks_out.append(block_text)
            pages.append("\n\n".join(blocks_out).strip())
    return pages


def strip_repeated_lines(pages: list) -> list:
    """Loại bỏ dòng lặp lại (đầu trang / chân trang) xuất hiện ở hầu hết các trang.

    Chỉ xét 2 dòng đầu và 2 dòng cuối mỗi trang: chương ngắn có ngưỡng 2 trang,
    nên câu thoại ngắn hay "* * *" giữa trang rất dễ trùng và bị xóa nhầm.
    """
    def edge_rows(lines: list) -> set:
        rows = [i for i, ln in enumerate(lines) if ln.strip()]
        return set(rows[:2] + rows[-2:])

    split = [text.splitlines() for text in pages]
    edges = [edge_rows(lines) for lines in split]
    counts = collections.Counter(
        ln for lines, rows in zip(split, edges) for ln in {lines[i] for i in rows})
    threshold = max(2, int(len(pages) * 0.3))
    repeated = {line for line, n in counts.items() if n >= threshold}
    if not repeated:
        return pages
    # Giữ nguyên số phần tử (trang chỉ có header thành "") để bookmark không lệch.
    return [
        "\n".join(ln for i, ln in enumerate(lines) if i not in rows or ln not in repeated)
        for lines, rows in zip(split, edges)
    ]


def split_by_toc(toc: list, pages: list) -> list:
    """(tên, các trang) theo bookmark cấp 1; [] nếu không có bookmark.

    Trang trước bookmark đầu tiên (lời tựa...) thành một phần riêng thay vì bị
    bỏ. Bookmark không phân giải được có page_no -1 → coi như trang đầu.
    """
    starts = [(name, max(0, page_no - 1)) for level, name, page_no in toc if level == 1]
    if not starts:
        return []
    starts.sort(key=lambda s: s[1])
    chapters = []
    if any(pages[:starts[0][1]]):
        chapters.append(("Mở đầu", pages[:starts[0][1]]))
    for i, (name, start) in enumerate(starts):
        end = starts[i + 1][1] if i + 1 < len(starts) else len(pages)
        chapters.append((name, pages[start:end]))
    return chapters


def pdf_metadata(pdf_path: str) -> dict:
    with pymupdf.open(pdf_path) as doc:
        meta = doc.metadata or {}
    return {
        "title": (meta.get("title") or "").strip() or os.path.splitext(os.path.basename(pdf_path))[0],
        "author": (meta.get("author") or "").strip(),
    }


def render_cover(pdf_path: str, out_png: str) -> bool:
    """Render trang đầu thành ảnh bìa. Trả về False nếu thất bại."""
    try:
        with pymupdf.open(pdf_path) as doc:
            if doc.page_count == 0:
                return False
            pix = doc[0].get_pixmap(dpi=150)
            pix.save(out_png)
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Đóng gói EPUB
# ---------------------------------------------------------------------------

# CSS này cũng được nhúng nguyên văn vào file styles.css trong EPUB
# (layout serif, tiêu đề giữa, đoạn không thụt lề theo style LN phổ biến)
STYLE_CSS = """\
/* ---- reading-layout: tối ưu cho máy đọc sách ---- */
@page {
    margin-top: 8pt;
    margin-bottom: 8pt;
    margin-left: 6pt;
    margin-right: 6pt;
}

body {
    font-family: serif;
    line-height: 1.5;
    margin-left: 5pt;
    margin-right: 5pt;
    text-align: justify;
}

p {
    margin: 1em 0;
    text-indent: 0;
    text-align: justify;
    widows: 2;
    orphans: 2;
}

h1, h2, h3, h4 {
    text-indent: 0;
    line-height: 1.3;
    margin-top: 1.2em;
    margin-bottom: 0.6em;
    text-align: center;
    font-weight: bold;
    page-break-after: avoid;
}

/* Tên bộ truyện (in nhỏ phía trên tiêu đề mỗi chương) */
.book-title {
    font-size: 0.9em;
    font-weight: normal;
    color: #666;
    margin: 0 0 0.3em;
    page-break-after: avoid;
}

/* Tiêu đề chương: canh giữa, cỡ lớn, đậm */
.chapter-title {
    font-size: 1.4em;
    margin: 0.2em 0 1.2em;
    page-break-after: avoid;
}

/* Trang tựa đề */
.title-page {
    text-align: center;
    margin-top: 30%;
}
.title-page h1 {
    font-size: 1.6em;
    margin-bottom: 0.5em;
}
.title-page p {
    font-size: 1em;
    color: #555;
    text-align: center;
}

/* Ảnh minh họa: co theo màn hình, không vỡ trang */
img {
    max-width: 100%;
    height: auto;
    page-break-inside: avoid;
}
"""


def html_body(text: str) -> str:
    paragraphs = []
    for block in re.split(r"\n\s*\n", text):
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if lines:
            paragraphs.append("<p>" + html.escape(" ".join(lines)) + "</p>")
    return "\n".join(paragraphs)


def build_epub(title: str, author: str, chapters, cover_png: str | None, out_path: str) -> None:
    """chapters: list of (tên chương, list văn bản trang)."""
    book = epub.EpubBook()
    book.set_identifier(str(uuid.uuid4()))
    book.set_title(title)
    book.set_language("vi")
    if author:
        book.add_author(author)

    # CSS dùng chung cho mọi trang
    css_item = epub.EpubItem(
        uid="style", file_name="styles.css", media_type="text/css", content=STYLE_CSS
    )
    book.add_item(css_item)

    epub_items = []
    toc = []

    if cover_png and os.path.exists(cover_png):
        with open(cover_png, "rb") as f:
            book.set_cover("cover.png", f.read())
        toc.append(epub.Link("cover.xhtml", "Bìa", "cover"))

    title_item = epub.EpubHtml(title="Tựa đề", file_name="titlepage.xhtml", lang="vi")
    author_html = f"<p>{html.escape(author)}</p>" if author else ""
    title_item.content = (
        f'<div class="title-page"><h1>{html.escape(title)}</h1>{author_html}</div>'
    )
    title_item.add_link(href="styles.css", rel="stylesheet", type="text/css")
    book.add_item(title_item)
    epub_items.append(title_item)
    toc.append(epub.Link("titlepage.xhtml", "Tựa đề", "titlepage"))

    for idx, (chap_title, pages) in enumerate(chapters, start=1):
        uid = f"chap_{idx:03d}"
        item = epub.EpubHtml(
            title=chap_title,
            file_name=f"{uid}.xhtml",
            lang="vi",
        )
        body = "\n".join(html_body(p) for p in pages)
        item.content = (
            f'<div class="title-top">'
            f'<h2 class="book-title">{html.escape(title)}</h2>'
            f'<h1 class="chapter-title">{html.escape(chap_title)}</h1>'
            f'</div>\n{body}'
        )
        item.add_link(href="styles.css", rel="stylesheet", type="text/css")
        book.add_item(item)
        epub_items.append(item)
        toc.append(epub.Link(f"{uid}.xhtml", chap_title, uid))

    book.toc = tuple(toc)
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())

    spine = ["nav"]
    if cover_png and os.path.exists(cover_png):
        spine.insert(0, "cover")
    spine += epub_items  # truyền object item để ebooklib ghi đúng id trong manifest
    book.spine = spine

    folder = os.path.dirname(os.path.abspath(out_path)) or "."
    os.makedirs(folder, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp-epub-", suffix=".epub", dir=folder)
    os.close(fd)
    try:
        epub.write_epub(tmp, book, {})
        os.replace(tmp, out_path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


# ---------------------------------------------------------------------------
# Logic chính
# ---------------------------------------------------------------------------

def _make_cover(pdf_path: str, out_path: str) -> str | None:
    """Render a temporary cover PNG next to out_path; caller removes it."""
    folder = os.path.dirname(os.path.abspath(out_path)) or "."
    try:
        os.makedirs(folder, exist_ok=True)
        fd, cover_png = tempfile.mkstemp(prefix=".pdf2epub-cover-", suffix=".png", dir=folder)
        os.close(fd)
    except OSError:
        return None
    if not render_cover(pdf_path, cover_png):
        try:
            os.unlink(cover_png)
        except OSError:
            pass
        return None
    return cover_png


def _remove_cover(path: str | None) -> None:
    if not path:
        return
    try:
        os.unlink(path)
    except OSError:
        pass


def convert_single(pdf_path: str, out_path: str, cover: bool, title: str | None = None) -> None:
    meta = pdf_metadata(pdf_path)
    pages = strip_repeated_lines(extract_pages(pdf_path))
    if not any(pages):
        sys.exit(f"LỖI: '{pdf_path}' không có văn bản trích xuất được (có thể là bản scan, cần OCR).")

    # Nếu PDF có bookmark, nhóm trang theo bookmark; nếu không, mỗi 20 trang một phần.
    with pymupdf.open(pdf_path) as doc:
        chapters = split_by_toc(doc.get_toc(), pages)
    if not chapters:
        chunk = 20
        chapters = [
            (f"Phần {i // chunk + 1}", pages[i : i + chunk])
            for i in range(0, len(pages), chunk)
        ]

    cover_png = _make_cover(pdf_path, out_path) if cover else None
    try:
        build_epub(title or meta["title"], meta["author"], chapters, cover_png, out_path)
    finally:
        _remove_cover(cover_png)
    print(f"Đã tạo: {out_path} ({len(chapters)} mục lục, {sum(1 for p in pages if p)} trang văn bản)")


def convert_batch(directory: str, out_path: str, sort_date: bool, cover: bool) -> None:
    pdfs = list_pdfs(directory)
    if not pdfs:
        sys.exit(f"LỖI: Không tìm thấy file PDF nào trong '{directory}'.")
    if sort_date:
        pdfs.sort(key=lambda p: os.path.getmtime(p))

    stems = [os.path.splitext(os.path.basename(p))[0] for p in pdfs]
    suffix = common_suffix(stems)
    first_meta = pdf_metadata(pdfs[0])
    title = suffix if len(suffix) >= 4 else first_meta["title"]

    chapters = []
    for pdf_path, stem in zip(pdfs, stems):
        pages = [p for p in strip_repeated_lines(extract_pages(pdf_path)) if p]
        if not pages:
            print(f"CẢNH BÁO: bỏ qua '{os.path.basename(pdf_path)}' (không có văn bản, cần OCR)")
            continue
        name = _strip_series_label(stem, suffix) or stem
        name = re.sub(r"_\s+", ": ", name)
        chapters.append((name, pages))
        print(f"  + {os.path.basename(pdf_path)} ({len(pages)} trang)")

    if not chapters:
        sys.exit("LỖI: Không có file nào trích xuất được văn bản.")

    cover_png = _make_cover(pdfs[0], out_path) if cover else None
    try:
        build_epub(title, first_meta["author"], chapters, cover_png, out_path)
    finally:
        _remove_cover(cover_png)
    print(f"Đã tạo: {out_path} ({len(chapters)} chương)")


def convert_each(directory: str, series: str, sort_date: bool, cover: bool) -> None:
    """Mỗi PDF thành 1 EPUB riêng, tên "{series} {label} - {tên chương}.epub".

    Số chương và tên chương lấy từ metadata PDF gốc (có dấu tiếng Việt
    đầy đủ), chuẩn hóa NFC: "Hồi Thứ 1 (Nhất): Tối Nhược..." →
    "<series> 1 - Tối Nhược...". File kết truyện → "<series> Kết N".
    Không có --series thì dùng phần đuôi chung của tên file.
    """
    pdfs = list_pdfs(directory)
    if not pdfs:
        sys.exit(f"LỖI: Không tìm thấy file PDF nào trong '{directory}'.")
    if sort_date:
        pdfs.sort(key=os.path.getmtime)

    stems_nfc = [
        unicodedata.normalize("NFC", os.path.splitext(os.path.basename(p))[0]) for p in pdfs
    ]
    raw_tail = common_suffix(stems_nfc).strip()
    series = series or raw_tail.strip(" _-–")

    for idx, pdf_path in enumerate(pdfs, start=1):
        meta = pdf_metadata(pdf_path)
        t = unicodedata.normalize("NFC", meta["title"] or "")
        t = _strip_series_label(t, raw_tail) or t

        m = re.match(r"^(Hồi Thứ|Phần Kết Thứ)\s*(\d+)\s*\([^)]*\)\s*:\s*(.*)$", t)
        if m:
            num = int(m.group(2))
            label = f"{num}" if m.group(1) == "Hồi Thứ" else f"Kết {num}"
            title_part = m.group(3).strip()
        else:
            label = f"{idx}"
            title_part = re.sub(r"_\s+", ": ", t) or f"Phần {idx}"

        book_title = f"{series} {label} - {title_part}".strip()
        base = re.sub(r'[\\/:*?"<>|]', "", book_title)
        base = re.sub(r"\s{2,}", " ", base).strip(" .")
        out = os.path.join(directory, base + ".epub")
        convert_single(pdf_path, out, cover, title=book_title)
        print(f"  → {base}.epub")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Chuyển đổi PDF thành EPUB (1 file hoặc gộp cả thư mục)."
    )
    parser.add_argument("input", help="File PDF hoặc thư mục chứa PDF")
    parser.add_argument("-o", "--out", help="File EPUB đầu ra (mặc định: cùng tên .epub)")
    parser.add_argument(
        "--sort-date",
        action="store_true",
        help="Chế độ thư mục: sắp xếp theo ngày sửa thay vì tên file",
    )
    parser.add_argument(
        "--each",
        action="store_true",
        help="Chế độ thư mục: mỗi PDF thành 1 EPUB riêng thay vì gộp chung",
    )
    parser.add_argument(
        "--series",
        default=None,
        help="Tiền tố tên file khi dùng --each (mặc định: phần đuôi chung của tên các file PDF)",
    )
    parser.add_argument(
        "--no-cover",
        action="store_true",
        help="Không lấy ảnh bìa từ trang đầu của PDF",
    )
    args = parser.parse_args()

    if not os.path.exists(args.input):
        sys.exit(f"LỖI: Không tìm thấy '{args.input}'.")

    if os.path.isdir(args.input):
        if args.each:
            convert_each(args.input, args.series, args.sort_date, not args.no_cover)
        else:
            if not args.out:
                sys.exit("LỖI: Khi chuyển cả thư mục, cần chỉ định -o <file.epub>.")
            convert_batch(args.input, args.out, args.sort_date, not args.no_cover)
    else:
        if not args.input.lower().endswith(".pdf"):
            sys.exit(f"LỖI: '{args.input}' không phải file PDF.")
        out = args.out or os.path.splitext(args.input)[0] + ".epub"
        convert_single(args.input, out, not args.no_cover)


if __name__ == "__main__":
    main()
