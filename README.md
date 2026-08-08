# novel-translator

Dịch tiểu thuyết EPUB (English/Japanese → Vietnamese) bằng AI. Một script Python
duy nhất, giữ nguyên định dạng EPUB (inline tags, chapters, spine) và cache từng
chương để dừng/dịch tiếp bất cứ lúc nào.

Không hardcode series nào — trỏ vào bất kỳ file `.epub` nào là chạy.

## Workflow mặc định (quan trọng)

Thứ tự thử backend **tự động**:

1. **OpenRouter** — main (model trả phí, chất lượng cao, mặc định
   `deepseek/deepseek-v4-flash` — rẻ + nhanh, 1M ctx)
2. **Groq** — miễn phí, chỉ làm fallback khi OpenRouter fail (quá quota, lỗi mạng...)
3. **Ollama** — cục bộ, **KHÔNG bao giờ tự fallback**; chỉ chạy khi bạn chủ động
   gõ `--provider ollama`

Nếu cả 2 cloud đều chết → script báo rõ và dừng, **không** lặng lẽ chuyển sang
model cục bộ. Cache giữ chương đã dịch xong.

## Yêu cầu

- Python 3.10+
- Provider cloud: chỉ cần key API trong `.env` (không cần GPU)
- Hoặc Ollama cục bộ (`http://localhost:11434`), cài riêng

## Cài đặt

```bash
cd novel-translator
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### Key API

```bash
cp .env.example .env
```

Sửa `.env`:

```dotenv
# OpenRouter (main) — https://openrouter.ai/settings/keys
OPENROUTER_API_KEY_1=sk-or-...

# Groq (fallback, cũng miễn phí) — https://console.groq.com/keys
GROQ_API_KEY_1=gsk_...
```

Mỗi provider ghi được nhiều key (`_2`, `_3`...) cách nhau; hết quota (429) thì
script tự xoay vòng sang key khác. Có bao nhiêu thì khai báo bấy nhiêu, thiếu
providers nào cũng chạy — chỉ là mất tầng dự phòng đó.

## Dùng

```bash
# Dịch cả quyển (EN → VI):
.venv/bin/python translate_epub.py "My Book/My Book Volume 1.epub"

# Dịch nhanh (chỉ mỗi chương thiếu — cache tự resume):
# FAQ: cache nằm cạnh file gốc: `My Book/My Book Volume 1_vi_cache/`
```

Kết quả: `<tên>_vi.epub` cạnh file gốc. Chạy lại chính lệnh đó để **chỉ dịch
những chương còn thiếu** từ cache — không lãng phí token.

### Ví dụ đầy đủ (dùng khi dịch bộ mới)

```bash
.venv/bin/python translate_epub.py "My Book/My Book Volume 1.epub" \
  --glossary "My Book/glossary.txt" \
  --cast "My Book/cast.txt" \
  --instructions "My Book/instructions.txt" \
  --parallel 4 --chunk-size 16000 --max-tokens 24000
```

- `--cast` / `--glossary` / `--instructions` là **tùy chọn**: chất lượng dịch
  tăng nhiều khi có (tên riêng, xưng hô), nhưng không bắt buộc.
- `--parallel 4` trên bản trả phí: dịch 4 chương đồng thời → khoảng 20–30 phút
  cho 1 volume thay vì 3–4 giờ. Mỗi chương có file cache riêng nên thread không
  đụng nhau. Free tier Groq: giữ `--parallel 1` + `--groq-delay`.
- `--chunk-size 16000`: v4-flash nhét được chunk to hơn mặc định (cũng vẫn an toàn).

### Chọn backend

```bash
.venv/bin/python translate_epub.py a.epub --provider openrouter   # mặc định; bắt đầu từ OpenRouter
.venv/bin/python translate_epub.py a.epub --provider groq         # chủ động dùng Groq trước
.venv/bin/python translate_epub.py a.epub --provider ollama      # chỉ local, không fallback
```

## Files nhãn hiệu (glossary / cast / instructions)

### glossary — tên riêng, thuật ngữ

Mỗi dòng `tên<TAB>bản dịch`, `#` là comment:

```text
# nếu bản dịch = tên gốc: giữ nguyên chính tả
Kazuma	Kazuma
Turbo Zone	Khu Vực Tăng Tốc
```

### Sinh glossary tự động (`--build-glossary`)

Lấy tên riêng/thuật ngữ từ ≤3 chương đầu, dịch qua model, ghi sẵn file dạng trên
(mặc định in ra màn hình, hoặc đường dẫn file). Không dịch EPUB:

```bash
# in ra màn hình để xem trước
.venv/bin/python translate_epub.py "My Book/My Book Volume 1.epub" --build-glossary

# ghi ra file rồi duyệt/sửa tay trước khi dùng với --glossary
.venv/bin/python translate_epub.py "My Book/My Book Volume 1.epub" \
  --build-glossary "My Book/glossary.txt"
```

Model có thể lệch ngôn ngữ hoặc sót term — đây chỉ là **bản nháp để bạn duyệt**,
không dùng thẳng vào bản dịch.

### cast — nhân vật + xưng hô (tiếng Việt phụ thuộc nặng cái này)

Mỗi dòng `tên<TAB>giới + tuổi + quan hệ + ai gọi ai là gì`:

```text
Kazuma	nam, 20, anh trai cua Aria. Aria goi "anh", anh goi Aria la "em".
Grandpa Joe	nam, 70, chu quan. Hai dua goi "chu", ong goi "chau".
```

Xưng hô thay đổi theo giai đoạn — dòng `@chRANGE` chỉ áp dụng cho khoảng chương
(`N`, `N-M`, `N+`, theo thứ tự spine từ 1):

```text
@ch1-3	Kazuma va Aria moi gap: may/tao.
@ch4+	Aria goi Kazuma la "anh".
```

Mechanic: chỉ dẫn xưng hô của chương được chèn sát từng đoạn hội thoại
`[HƯỚNG DẪN XƯNG HÔ: ...]` để model nhỏ không bỏ qua, rồi strip khỏi bản dịch.

### instructions — `--instructions`

Luật dịch riêng cho cả bộ (tone, cách gọi POV, qui ước thuật ngữ) — thêm vào
system prompt mọi chương. Ví dụ: `"Tone: lighthearted. Đừng dịch tên class/item."`

Mẫu sẵn: `examples/` (cast.txt, glossary.txt, instructions.txt, qa_review.txt).

## QA chất lượng dịch (quy trình khuyến nghị)

QA đọc ra từng chương và sửa ghim bằng tay (cache HTML). Sửa xong chạy lại để
rebuild EPUB — script dùng cache nên **không dịch lại gì**: chỉ cần rebuild.

```bash
.venv/bin/python translate_epub.py "My Book/Volume 1.epub"   # cache đủ → rebuild ~0 phút
```

Tool cho agent (không phải model dịch): `examples/qa_review.txt` — bước kiểm tra
cụ thể: tên riêng xuyên suốt, không test tiếng Anh còn sót, không lỗi hệ thống...

Khi đóng EPUB, script tự động (bật mặc định):
- **Dịch toàn bộ file**, không chỉ nội dung: nhãn mục lục `toc.ncx` (và `nav.xhtml`
  EPUB3) cùng tiêu đề `dc:title`/`docTitle` được chuyển sang ngôn ngữ đích (nhãn
  lấy từ TOC HTML đã dịch, tiêu đề chỉ đổi phần "Volume N" -> "Tập N");
- **Xóa trang NXB/credit + ảnh NXB**: (*tùy chọn, tắt mặc định*) chạy với
  `--strip-publisher` (dùng riêng = từ khóa mặc định `copyright,signup,sign-
  up,colophon,credit,logo,banner`; kèm `KW1,KW2` = từ khóa riêng). Khớp chuỗi con
  trên tên file — áp dụng cho **cả trang `.xhtml` lẫn ảnh** (logo/banner NXB
  thường mang tên NXB nên bị bắt): gỡ file khỏi entries + manifest (+ spine +
  ncx cho trang) trước khi đóng EPUB. Ảnh nội dung không chứa từ khóa luôn được
  giữ nguyên.

## Layout đọc thoáng (CSS tự động, mặc định BẬT)

Script nối thêm CSS layout đọc "thoáng" (kiểu Anoseka) vào **cuối mỗi
stylesheet** của bản xuất ra — đoạn văn cách nhau, không thụt đầu dòng,
line-height giãn, lề 2 bên mềm — dễ đọc trên máy đọc sách hơn CSS gốc của NXB
(kiểu "khít").

```css
body { line-height: 1.4; margin-left: 5pt; margin-right: 5pt; }
p    { margin: 1em 0; text-indent: 0; }
h1, h2, h3, h4 { text-indent: 0; line-height: 1.3; }
```

Quy tắc áp dụng:
- Nối **sau** toàn bộ CSS publisher → các rule cùng specificity trong CSS gốc
  (vd `p { text-indent: 20pt }`) bị CSS mới thắng thế (cascade).
- Rule dựa trên **class** của publisher (`.noindent`, `.section-marking`,
  `.centerp`...) vẫn hoạt động vì specificity cao hơn selector element.
- **Idempotent**: chạy đi chạy lại không nối đôi (check marker `reading-layout`).

Tắt CSS này với `--no-relax-css` nếu muốn giữ nguyên bản publisher:

```bash
.venv/bin/python translate_epub.py a.epub --no-relax-css
```

### Áp CSS cho file đã dịch sẵn (`--apply-css`)

Đổi layout của EPUB **đã dịch** mà không cần dịch lại (0 token):

```bash
# mặc định ghi đè lên input
.venv/bin/python translate_epub.py "My Book/My Book Volume 1.epub" --apply-css

# giữ input, ghi ra file khác
.venv/bin/python translate_epub.py "My Book/Volume 1.epub" --apply-css --out styled.epub
```

## Hệ thống `--text`

```bash
.venv/bin/python translate_epub.py --text "Hello world"            # dịch 1 dòng
.venv/bin/python translate_epub.py --text "..." --model ...
```

## Tất cả tùy chọn

| Cờ | Mặc định | Ý nghĩa |
|----|----------|---------|
| `--provider` | `openrouter` | backend: `ollama`/`groq`/`openrouter` (cloud chain openrouter→groq) |
| `--model` | theo provider | model: OR `deepseek/deepseek-v4-flash`, Groq `qwen/qwen3.6-27b`, ollama `gemma4:e4b` |
| `--src` | từ metadata | ngôn ngữ nguồn (`en`, `ja`, ...) |
| `--dst` | `vi` | ngôn ngữ đích |
| `--out` | `<stem>_<dst>.epub` | đường dẫn output riêng |
| `--cache-dir` | `<stem>_<dst>_cache` | thư mục cache chương |
| `--no-cache` | - | tắt cache |
| `--parallel` | 1 | dịch ≤ N chapter đồng thời |
| `--chunk-size` | 8000 | ký tự tối đa mỗi chunk gửi model (16000 an toàn trên v4-flash) |
| `--max-tokens` | 12000 | giới hạn token phản hồi |
| `--temperature` | 0.3 | độ sáng tạo |
| `--glossary` | - | file glossary `term<TAB>translation` |
| `--cast` | - | file cast/timeline xưng hô |
| `--instructions` | - | file luật dịch cả bộ |
| `--openrouter-delay` | 1.0 | giây giữa 2 request OpenRouter (key trả phí) |
| `--groq-delay` | 45.0 | giây giữa 2 request Groq (miễn phí, TPM thấp) |
| `--num-ctx` | 4096 | context window; ≤4096 trên VRAM nhỏ (ollama) |
| `--no-localize-meta` | - | giữ nhãn toc.ncx + tiêu đề gốc (không tự dịch metadata) |
| `--no-relax-css` | - | tắt CSS layout đọc (mặc định: bật, nối `READING_CSS` vào mỗi stylesheet) |
| `--apply-css` | *(tắt)* | nối CSS layout đọc vào EPUB đã dịch, không dịch lại; mặc định ghi đè input |
| `--strip-publisher` | *(tắt)* | xóa trang + ảnh NXB: dùng riêng → từ khóa mặc định `copyright, signup, sign-up, colophon, credit, logo, banner`; kèm `KW1,KW2` → từ khóa riêng |
| `--build-glossary` | *(tắt)* | trích term từ chương đầu → dịch → file glossary `term<TAB>translation` (stdout/file) |
| `--dry-run` | - | parse + rebuild không dịch |
| `--self-test` | - | chạy self-check nội bộ, không cần model/network |
| `--make-sample en` | - | tạo sample EPUB nhỏ để thử |

## Kiểm tra

```bash
.venv/bin/python translate_epub.py --self-test                          # 13 checks nội bộ
.venv/bin/python -m unittest discover -s tests                          # test ngoài
```

## Cách hoạt động

1. Giải nén EPUB, đọc `content.opf` (spine) → thứ tự chương.
2. Parse XHTML, tách block (`p`, `h1`, `div`...) — `div` không lồng block/tag khối
   cũng được dịch (webnovel export thường dùng div thay p). Gom chunk ≤ `--chunk-size`.
3. JSON round-trip: `{"blocks":[{id,text}]}` → `{"translations":[{id,text}]}` —
   `id` giữ model không merge/drop block. Lỗi → fallback dịch từng block prompt thường.
   Chunk chứa dòng hội thoại nhận thêm chỉ dẫn xưng hô (cast) trước mỗi đoạn "..." —
   không chỉ đoạn đầu.
4. Inline `<i>/<b>/<a>/<ruby>/<span>`... được bảo vệ sentinel `[[tag attr=".."]]...[[/tag]]`
   (giữ nesting + whitelist attr: `a`→href/id/title, `span`→class) → khôi phục HTML.
5. Ghi EPUB mới: thay nội dung chương dịch, cập nhật metadata + CSS layout,
   cache từng chương.

Chi tiết thêm cho contributors: [AGENTS.md](AGENTS.md).