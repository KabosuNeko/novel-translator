# novel-translator

Dịch tiểu thuyết EPUB (tiếng Anh / tiếng Nhật / tiếng Trung → tiếng Việt) bằng
LLM. Một script Python duy nhất, giữ nguyên cấu trúc EPUB (thẻ inline, chương,
spine) và cache từng chương để có thể dừng và tiếp tục bất cứ lúc nào.

Không hardcode theo series — trỏ vào bất kỳ file `.epub` nào là chạy được.

## Backend hỗ trợ

| Provider     | Loại      | Ghi chú                                   |
|--------------|-----------|-------------------------------------------|
| `openrouter` | API cloud | Mặc định (không fallback sang backend khác) |
| `deepseek`   | API cloud | API chính chủ DeepSeek (`api.deepseek.com`) |
| `ollama`     | Local     | Chỉ chạy khi chỉ định `--provider ollama` |

Script dừng và thông báo lỗi rõ ràng nếu provider đang chọn lỗi — không lặng
lẽ chuyển sang backend khác. Các chương đã dịch vẫn được giữ trong cache.

Ollama **không bao giờ tự fallback**: chỉ kích hoạt khi bạn chủ động chọn
`--provider ollama`.

## Yêu cầu

- Python 3.10+
- Dùng cloud: chỉ cần API key trong `.env`, không cần GPU
- Dùng local: Ollama chạy tại `http://localhost:11434`

## Cài đặt

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### Cấu hình API key

```bash
cp .env.example .env
```

Sửa `.env`:

```dotenv
# OpenRouter — https://openrouter.ai/settings/keys
OPENROUTER_API_KEY_1=sk-or-...

# DeepSeek official — https://platform.deepseek.com/api_keys
DEEPSEEK_API_KEY_1=sk-...
```

Khai báo được nhiều key (`_2`, `_3`, ...). Khi gặp lỗi 429 (hết quota), script
tự xoay vòng sang key kế tiếp.

## Sử dụng

Dịch toàn bộ EPUB (EN → VI):

```bash
.venv/bin/python translate_epub.py "My Book/My Book Volume 1.epub"
```

Kết quả: `<tên>_vi.epub` nằm cạnh file gốc. Cache nằm trong thư mục
`My Book/My Book Volume 1_vi_cache/`.

Chạy lại đúng lệnh trên sẽ **chỉ dịch các chương còn thiếu** — các chương đã có
trong cache được tái sử dụng, không tốn token.

### Ví dụ đầy đủ

```bash
.venv/bin/python translate_epub.py "My Book/My Book Volume 1.epub" \
  --glossary "My Book/glossary.txt" \
  --cast "My Book/cast.txt" \
  --instructions "My Book/instructions.txt" \
  --parallel 4 --chunk-size 16000 --max-tokens 24000
```

- `--glossary` / `--cast` / `--instructions` là **tùy chọn** nhưng cải thiện đáng
  kể chất lượng dịch (tên riêng, xưng hô). Xem [File hỗ trợ](#file-hỗ-trợ-glossary--cast--instructions).
- `--parallel 4`: dịch 4 chương đồng thời. Mỗi chương có file cache riêng nên
  các thread không xung đột.
- `--chunk-size 16000`: cap cứng; giới hạn thực tế là `--chunk-words 2500`
  (từ nguồn mỗi chunk — không gửi quá 2.500 từ một lúc).

### Chọn backend

```bash
.venv/bin/python translate_epub.py a.epub --provider openrouter  # mặc định
.venv/bin/python translate_epub.py a.epub --provider deepseek    # API chính chủ DeepSeek
.venv/bin/python translate_epub.py a.epub --provider ollama      # chỉ local
```

## File hỗ trợ (glossary / cast / instructions)

Mẫu sẵn trong `examples/`: `cast.txt`, `glossary.txt`, `instructions.txt`,
`qa_review.txt`.

### glossary — tên riêng, thuật ngữ

Mỗi dòng một cặp `tên<TAB>bản dịch`; dòng bắt đầu bằng `#` là comment:

```text
# Bản dịch trùng tên gốc: giữ nguyên chính tả
Kazuma	Kazuma
Turbo Zone	Khu Vực Tăng Tốc
```

### Tự động sinh glossary (`--build-glossary`)

Trích tên riêng / thuật ngữ từ tối đa 3 chương đầu, dịch qua model, rồi xuất ra
theo định dạng trên. Không dịch EPUB:

```bash
# In ra màn hình để xem trước
.venv/bin/python translate_epub.py "My Book/My Book Volume 1.epub" --build-glossary

# Ghi ra file để duyệt, sửa tay trước khi dùng với --glossary
.venv/bin/python translate_epub.py "My Book/My Book Volume 1.epub" \
  --build-glossary "My Book/glossary.txt"
```

Model có thể lệch ngôn ngữ hoặc sót thuật ngữ — kết quả chỉ là **bản nháp cần
duyệt thủ công**, không dùng trực tiếp cho bản dịch.

### cast — nhân vật và xưng hô

Xưng hô là yếu tố quan trọng với tiếng Việt. Mỗi dòng một nhân vật:
`tên<TAB>giới tính, tuổi, quan hệ, cách gọi giữa các nhân vật`:

```text
Kazuma	nam, 20 tuổi, anh trai của Aria. Aria gọi "anh", Kazuma gọi Aria là "em".
Grandpa Joe	nam, 70 tuổi, chủ quán. Hai đứa gọi "chú", ông gọi hai đứa là "cháu".
```

Xưng hô thay đổi theo giai đoạn — dòng `@chRANGE` chỉ áp dụng cho khoảng chương
nhất định (`N`, `N-M`, `N+`, tính theo thứ tự spine từ 1):

```text
@ch1-3	Kazuma và Aria mới gặp: xưng hô mày/tao.
@ch4+	Aria gọi Kazuma là "anh".
```

Cơ chế: chỉ dẫn xưng hô của chương được chèn sát từng đoạn hội thoại dưới dạng
`[HƯỚNG DẪN XƯNG HÔ: ...]` để model không bỏ qua, sau đó được loại bỏ khỏi bản
dịch.

### instructions — luật dịch riêng cho cả bộ

Nội dung file được nối vào system prompt của mọi chương, dùng cho các quy ước
toàn cục: giọng văn, cách xưng hô theo POV, quy ước thuật ngữ. Ví dụ:
`"Tone: lighthearted. Đừng dịch tên class/item."`

## Quy trình QA

Quy trình khuyến nghị: đọc từng chương trong cache (file `.html` theo chương) và
chỉnh sửa trực tiếp, sau đó chạy lại lệnh để rebuild EPUB. Script dùng cache nên
**không dịch lại gì** — chỉ rebuild:

```bash
.venv/bin/python translate_epub.py "My Book/Volume 1.epub"  # cache đủ → rebuild gần như tức thì
```

`examples/qa_review.txt` là checklist cho agent QA (không gửi cho model dịch):
tên riêng nhất quán xuyên suốt, không còn tiếng Anh sót lại, không lỗi hệ thống...

### QA tự động từng chương (mặc định bật)

Ngay sau khi dịch xong mỗi chapter, script gọi **chính model/provider đang
chạy** để QA review **cả chapter** vừa dịch (so với bản gốc, theo cast/
glossary/instructions nếu có) và ghi kết quả thành `<doc>.qa.md` cạnh file
cache — không đợi dịch xong cả quyển mới review:

```bash
.venv/bin/python translate_epub.py "My Book/My Book Volume 1.epub"   # QA từng chapter tự chạy
.venv/bin/python translate_epub.py "My Book/My Book Volume 1.epub" --no-qa-chapter   # tắt
```

- Lỗi QA không làm fail chapter — chỉ in cảnh báo; chapter đã dịch vẫn được giữ.
- Chapter chạy lại từ cache nhưng chưa có file `.qa.md` sẽ được QA bổ sung
  (resume an toàn, không tốn token dịch lại).
- QA tốn thêm 1 lượt gọi model mỗi chapter (temperature thấp, giới hạn 8000
  token output; chapter quá dài được cắt ở 50.000 ký tự mỗi bên).

Khi đóng EPUB, script mặc định thực hiện thêm:

- **Dịch toàn bộ file, không chỉ nội dung**: nhãn mục lục `toc.ncx` (và
  `nav.xhtml` với EPUB3) cùng tiêu đề `dc:title` / `docTitle` được chuyển sang
  ngôn ngữ đích. Nhãn lấy từ TOC HTML đã dịch; tiêu đề chỉ đổi phần
  "Volume N" → "Tập N".
- **Xóa trang và ảnh NXB** (`--strip-publisher`, mặc định tắt): khớp chuỗi con
  trên tên file với danh sách từ khóa. Dùng riêng → từ khóa mặc định
  `copyright, signup, sign-up, colophon, credit, logo, banner`; kèm `KW1,KW2` →
  dùng từ khóa của bạn. Các file khớp bị gỡ khỏi entries + manifest (+ spine +
  ncx với trang). Ảnh nội dung không chứa từ khóa luôn được giữ nguyên.

## CSS layout đọc thoáng (mặc định bật)

Script nối thêm CSS layout đọc thoáng vào **cuối mỗi stylesheet** của bản xuất
ra: đoạn văn cách nhau, không thụt đầu dòng, line-height giãn, lề hai bên mềm —
dễ đọc trên máy đọc sách hơn CSS gốc:

```css
body { line-height: 1.4; margin-left: 5pt; margin-right: 5pt; }
p    { margin: 1em 0; text-indent: 0; }
h1, h2, h3, h4 { text-indent: 0; line-height: 1.3; }
```

Cách áp dụng:

- Nối **sau** toàn bộ CSS publisher → rule cùng specificity trong CSS gốc (vd
  `p { text-indent: 20pt }`) bị rule mới thắng thế theo cascade.
- Rule theo **class** của publisher (`.noindent`, `.section-marking`,
  `.centerp`...) vẫn hoạt động bình thường vì specificity cao hơn selector
  element — bố cục đặc biệt không bị vỡ.
- **Idempotent**: chạy lại không nối đôi (kiểm tra marker đã ghi trong file).

Tắt tính năng này với `--no-relax-css` nếu muốn giữ nguyên CSS publisher:

```bash
.venv/bin/python translate_epub.py a.epub --no-relax-css
```

### Áp CSS cho EPUB đã dịch (`--apply-css`)

Thay đổi layout của EPUB **đã dịch** mà không cần dịch lại (0 token):

```bash
# Mặc định ghi đè lên input
.venv/bin/python translate_epub.py "My Book/My Book Volume 1.epub" --apply-css

# Giữ input, ghi ra file khác
.venv/bin/python translate_epub.py "My Book/Volume 1.epub" --apply-css --out styled.epub
```

## Chế độ `--text`

Dịch nhanh một đoạn văn bản, dùng để kiểm tra provider / model:

```bash
.venv/bin/python translate_epub.py --text "Hello world"
.venv/bin/python translate_epub.py --text "..." --model ...
```

## Toàn bộ tùy chọn

| Cờ | Mặc định | Ý nghĩa |
|----|----------|---------|
| `--provider` | `openrouter` | Backend: `openrouter` (mặc định), `deepseek` (official API), hoặc `ollama` (local) |
| `--model` | theo provider | Model: OR `deepseek/deepseek-v4-flash-0731`, DeepSeek `deepseek-v4-flash`, Ollama `gemma4:e4b` |
| `--src` | từ metadata | Ngôn ngữ nguồn (`en`, `ja`, ...) |
| `--dst` | `vi` | Ngôn ngữ đích |
| `--out` | `<stem>_<dst>.epub` | Đường dẫn output riêng |
| `--cache-dir` | `<stem>_<dst>_cache` | Thư mục cache chương |
| `--no-cache` | - | Tắt cache |
| `--parallel` | 1 | Số chương dịch đồng thời tối đa |
| `--chunk-size` | 16000 | Ký tự tối đa mỗi chunk (cap cứng; giới hạn thực tế là `--chunk-words`) |
| `--chunk-words` | 2500 | Từ nguồn tối đa mỗi chunk (mặc định 2500 = khoảng 1500–2500 từ; ký tự CJK tính là 1 từ; `0` để tắt) |
| `--max-tokens` | 12000 | Giới hạn token phản hồi |
| `--temperature` | 0.38 | Mức sáng tạo |
| `--timeout` | 600 | Thời gian chờ mỗi request (giây) |
| `--retries` | 3 | Số lần thử lại API mỗi chunk |
| `--glossary` | - | File glossary `term<TAB>translation` |
| `--cast` | - | File cast / timeline xưng hô |
| `--instructions` | - | File luật dịch chung cho cả bộ |
| `--openrouter-delay` | 1.0 | Giãn cách giữa các request OpenRouter (giây) |
| `--deepseek-delay` | 0.0 | Giãn cách giữa các request DeepSeek (giây) |
| `--or-provider` | `StreamLake` | Khoá cứng endpoint provider trên OpenRouter (chỉ gọi host này, không fallback host khác) |
| `--no-or-lock` | - | Tắt khoá endpoint: để OpenRouter tự route giữa các host (và khôi phục fallback cloud) |
| `--no-qa-chapter` | - | Tắt QA tự động từng chương (mặc định bật) |
| `--num-ctx` | 4096 | Context window; giữ ≤ 4096 khi VRAM nhỏ (Ollama) |
| `--no-localize-meta` | - | Giữ nhãn toc.ncx + tiêu đề gốc (không dịch metadata) |
| `--no-relax-css` | - | Tắt CSS layout đọc (mặc định bật) |
| `--apply-css` | tắt | Nối CSS layout đọc vào EPUB đã dịch, không dịch lại; mặc định ghi đè input |
| `--strip-publisher` | tắt | Xóa trang + ảnh NXB (xem mô tả ở phần QA) |
| `--build-glossary` | tắt | Trích thuật ngữ từ chương đầu → dịch → file glossary (stdout/file) |
| `--dry-run` | - | Parse + rebuild, không dịch |
| `--self-test` | - | Chạy self-check nội bộ, không cần model/network |
| `--make-sample en` | - | Tạo sample EPUB nhỏ để thử (`en` / `ja` / `zh`) |

## Kiểm tra

```bash
.venv/bin/python translate_epub.py --self-test   # 14 checks nội bộ
.venv/bin/python -m unittest discover -s tests   # test ngoài script
```

## Cách hoạt động

1. Giải nén EPUB, đọc `content.opf` (spine) để xác định thứ tự chương.
2. Parse XHTML, tách block (`p`, `h1`, `div`, ...) — `div` không chứa block/tag
   khối lồng nhau cũng được dịch (webnovel export thường dùng `div` thay `p`).
   Gom block thành chunk ≤ `--chunk-size`.
3. Gửi theo dạng JSON round-trip: `{"blocks":[{id,text}]}` →
   `{"translations":[{id,text}]}` — `id` giúp model không merge/drop block. Nếu
   lỗi → fallback dịch từng block bằng prompt thường. Chunk chứa hội thoại nhận
   chỉ dẫn xưng hô (cast) trước mỗi đoạn hội thoại, không chỉ đoạn đầu.
4. Inline `<i>/<b>/<a>/<ruby>/<span>`... được bảo vệ bằng sentinel
   `[[tag attr=".."]]...[[/tag]]` (giữ nesting, whitelist attribute: `a` →
   href/id/title, `span` → class), sau đó khôi phục về HTML.
5. Ghi EPUB mới: thay nội dung chương đã dịch, cập nhật metadata + CSS layout,
   cache từng chương.

Chi tiết cho contributors: [AGENTS.md](AGENTS.md).
