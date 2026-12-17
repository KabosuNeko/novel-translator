# novel-translator

Dịch tiểu thuyết EPUB (tiếng Anh / tiếng Nhật / tiếng Trung → tiếng Việt) bằng
LLM. Một script Python duy nhất, giữ nguyên cấu trúc EPUB (thẻ inline, chương,
spine) và cache từng chương để có thể dừng và tiếp tục bất cứ lúc nào.

Không hardcode theo series — trỏ vào bất kỳ file `.epub` nào là chạy được.

## Backend hỗ trợ

| Provider     | Loại      | Ghi chú                                   |
|--------------|-----------|-------------------------------------------|
| `openrouter` | API cloud | Mặc định; hỗ trợ cả chế độ batch bất đồng bộ (`--batch`) |
| `deepseek`   | API cloud | API chính chủ DeepSeek (`api.deepseek.com`) |
| `opencode`   | API cloud | OpenCode Console pay-as-you-go (`opencode.ai/inference`) |
| `opencode-go` | API cloud | OpenCode Go subscription (`opencode.ai/inference/go`) |

Script dừng và thông báo lỗi rõ ràng nếu provider đang chọn lỗi — không lặng
lẽ chuyển sang backend khác. Các chương đã dịch vẫn được giữ trong cache.

## Yêu cầu

- Python 3.10+
- API key trong `.env` (không cần GPU)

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

# OpenCode Console/Go — https://opencode.ai/console (Account > Personal API keys)
OPENCODE_API_KEY_1=oc_sk_...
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
.venv/bin/python translate_epub.py a.epub --provider openrouter   # mặc định
.venv/bin/python translate_epub.py a.epub --provider deepseek     # API chính chủ DeepSeek

# OpenCode Console: tạo personal/service API key (oc_sk_...) trong Console.
# Dùng đúng endpoint theo gói của bạn: opencode (pay-as-you-go) hoặc opencode-go (gói Go).
.venv/bin/python translate_epub.py a.epub --provider opencode-go \
  --model deepseek-v4.1-flash

# Kiểm tra nhanh 1 dòng trước khi dịch cả quyển
.venv/bin/python translate_epub.py --provider opencode-go --text "Hello world"
```

Lưu ý OpenCode Console:
- Model free-tier (`*-free`) **chỉ dùng được bên trong OpenCode**, gọi từ script
  bằng API key sẽ nhận HTTP 403; dùng model trả phí hoặc model trong gói Go
  (mặc định `deepseek-v4.1-flash`).
- `--provider opencode` dùng base `https://opencode.ai/inference`, còn
  `--provider opencode-go` dùng `https://opencode.ai/inference/go`; key là
  `OPENCODE_API_KEY_n` (`oc_sk_...`). Script gửi kèm `x-opencode-session` để
  OpenCode ổn định routing/prompt cache.
- Xem model Go hiện có: `curl https://opencode.ai/inference/go/v1/models`
  (không cần key); model truyền vào `--model` là ID không có tiền tố
  `opencode-go/`, ví dụ `deepseek-v4.1-flash`, `qwen3.7-plus`, `claude-haiku-5-5`.
- OpenCode Go không hỗ trợ `--batch` cho script này (batch API của OpenCode
  không áp dụng cho model Go/free).
- Với gói Go, `usage.cost` của API là 0 (không trừ tiền theo request); dòng
  `Usage:` in thêm `list $...` và `Go allowance $...` lấy từ response, và
  `manifest.json` ghi `usage.list_cost`/`usage.allowance`. Quota còn lại xem ở
  Console hoặc `GET https://opencode.ai/inference/go/v1/usage`.
- Script tự gửi `reasoning_effort: none` cho dòng `deepseek-v4.1-flash` (đã test
  live, giảm ~8x output token); các model OpenCode khác không gửi field này để
  tránh 400 do bộ effort khác nhau.

### Dịch rẻ bằng batch bất đồng bộ (`--batch`)

OpenRouter có biến thể model `:batch` rẻ hơn ~50–70% (cùng model, cùng prompt,
chỉ chậm hơn: cửa sổ hoàn tất 24h). Script gom **toàn bộ chunk của cả quyển**
thành một batch, chờ rồi map kết quả về từng chương:

```bash
# Model mặc định (deepseek/deepseek-v4.1-flash) đã có biến thể :batch
.venv/bin/python translate_epub.py "My Book/Volume 1.epub" --batch

# Rẻ hơn nữa (output $0.20/M): z-ai/glm-5.3-flash
.venv/bin/python translate_epub.py "My Book/Volume 1.epub" --batch --model z-ai/glm-5.3-flash
```

Script tự thêm hậu tố `:batch`; nếu model không có biến thể batch, nó báo lỗi kèm
gợi ý model thay thế thay vì lỗi 400 thô.

- Chunk nào lỗi hoặc trả lời không parse được sẽ **tự dịch lại bằng API sync**,
  nên kết quả cuối vẫn đầy đủ.
- QA và vòng sửa lỗi vẫn chạy sync (chúng cần bản dịch đã xong) — muốn tiết kiệm
  thêm thì `--no-qa-chapter` hoặc `--qa-model`.
- `--batch-poll` (giây giữa các lần kiểm tra, mặc định 60) và `--batch-timeout`
  (mặc định 86400 = 24h) để chỉnh thời gian chờ. Mất kết nối giữa chừng thì chạy
  lại lệnh: cache theo chương vẫn resume bình thường.

## File hỗ trợ (glossary / cast / instructions / anchors)

Mẫu sẵn trong `examples/`: `cast.txt`, `glossary.txt`, `instructions.txt`
(mẫu luật dịch **dùng được ngay**, sửa theo bộ của bạn), `instructions_prompt.txt`
(prompt để **agent tự soạn** instructions cho một bộ mới), `qa_review.txt`
(checklist cho agent QA).

**Tự nạp:** không cần truyền cờ nếu bạn đặt file cạnh EPUB đầu vào — script tự
tìm theo thứ tự (cờ tường minh luôn thắng):

1. `<tên-file>.cast.txt` / `<tên-file>.glossary.txt` / `<tên-file>.instructions.txt` / `<tên-file>.anchors.txt` (riêng tập đó)
2. `cast.txt` / `glossary.txt` / `instructions.txt` / `anchors.txt` (dùng chung cả bộ)

Ví dụ: `My Book/Volume 1.epub` + `My Book/cast.txt` + `My Book/Volume 1.glossary.txt`
→ chạy `python translate_epub.py "My Book/Volume 1.epub"` là đủ; script in ra
`[sidecar] cast: cast.txt` để bạn biết nó đã dùng gì. Tắt bằng `--no-sidecar`.
Thiếu file nào cũng không sao — cả bốn đều tùy chọn.

### glossary — tên riêng, thuật ngữ

Mỗi dòng `tên[|alias...]<TAB>bản dịch[<TAB>policy]`; dòng bắt đầu bằng `#` là
comment. Policy tùy chọn: `hard_locked` (mặc định, dùng đúng bản dịch và lint
kiểm tra), `preferred` (ưu tiên, thiếu chỉ cảnh báo LOW), `forbidden` (cột bản
dịch là các cách viết CẤM, phân tách bằng `|`), `context_dependent` (không lint
cứng, theo ngữ cảnh):

```text
# Bản dịch trùng tên gốc: giữ nguyên chính tả
Kazuma	Kazuma
Turbo Zone|Turbo	Khu Vực Tăng Tốc	preferred
Villain	Kẻ xấu|Tên xấu	forbidden
```

Glossary chỉ được gửi cho chunk có chứa term/alias tương ứng (nằm trong `ctx`
của message user, không nằm trong system prompt) để giữ system prompt ổn định
cho prefix cache. `--audit-glossary` kiểm tra glossary với nguồn/cache: term
không dùng, trùng/xung đột, thiếu bản dịch, cách viết bị cấm.

### anchors — câu/cụm từ khóa nguyên văn

Mỗi dòng `nguồn<TAB>bản dịch[<TAB>strict|preferred]` (mặc định `strict`).
Chỉ anchor có mặt trong chunk mới được chèn vào `ctx`; lint kiểm tra
`confirmed`/`partial`/`drifted`/`missing` theo bản dịch hiện tại:

```text
Promise me	Hứa với tôi	strict
See you soon	Hẹn gặp lại	preferred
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
dịch. System prompt cũng có luật xưng hô chung: tách tự xưng và cách gọi người
nghe, giữ hai chiều riêng, lời kể/suy nghĩ/ngôi ba không tạo quy tắc trực tiếp,
người nghe nhóm khác một cá nhân, không rõ thì ưu tiên cách nói trung tính.

### instructions — luật dịch riêng cho cả bộ

Nội dung file được nối vào system prompt của mọi chương, dùng cho các quy ước
toàn cục: giọng văn, cách xưng hô theo POV, quy ước thuật ngữ. Ví dụ:
`"Tone: lighthearted. Đừng dịch tên class/item."` — hoặc copy
`examples/instructions.txt` rồi sửa theo bộ của bạn.

⚠️ `examples/instructions_prompt.txt` là **prompt để agent soạn** file
instructions, **không phải** file instructions: đừng truyền nó vào
`--instructions` và đừng đặt nó cạnh EPUB (script tự nạp `instructions.txt` cạnh
truyện) — nếu không cả đoạn meta-prompt sẽ bị nhồi vào prompt của mỗi chunk.

### Bộ nhớ chương (`--memory`, `--update-memory`)

Tùy chọn, **mặc định tắt**. Sau khi đã dịch và có cache chương, dựng bộ nhớ từ
chính bản gốc + bản dịch đã cache (1 call/chương — dùng `--qa-model` nếu có,
không dịch lại EPUB):

```bash
# Dịch trước để có cache, rồi dựng bộ nhớ
.venv/bin/python translate_epub.py "My Book/Volume 1.epub"
.venv/bin/python translate_epub.py "My Book/Volume 1.epub" --update-memory

# Quyển sau (hoặc chạy lại) dùng bộ nhớ đã có
.venv/bin/python translate_epub.py "My Book/Volume 2.epub" \
  --memory "My Book/Volume 1_vi_cache/memory.json"
```

- `--update-memory [OUT]`: ghi memory JSON; mặc định `<cache>/memory.json`, hoặc
  dùng `OUT` / `--memory` nếu có. `--update-memory` không dịch lại và không sửa EPUB.
- Mỗi chương có `summary` và tối đa 10 `notes` (`short`/`long`/`address`/`term`/`style`).
  `quote` phải chép nguyên văn từ SOURCE; quote không khớp trong chương bị loại.
  Note `address` phải có dạng `speaker → listener` (code validate đúng dạng này);
  phần tự xưng / cách gọi / cảnh do prompt yêu cầu model ghi rõ, hướng ngược lại
  là note riêng. Note máy sinh có `origin: machine_generated`.
- Chạy lại là idempotent: chương có hash nguồn + bản dịch không đổi được bỏ qua;
  record có `"edited": true` không bị ghi đè; note người thêm (`"origin": "human"`)
  được giữ lại khi cập nhật. Lỗi trích xuất giữ nguyên record cũ.
- `--memory PATH` (file JSON, hoặc thư mục cache chứa `memory.json`) mới bật
  inject vào `ctx` của message user, và **chỉ chương trước chương đang dịch**:
  tối đa 5 summary chương gần nhất + tối đa 18 note, có valid_from/valid_to và
  scope cho note theo cảnh/hồi tưởng; note người (`human`) thắng note máy cùng
  chủ đề; cast/glossary viết tay và nguồn hiện tại vẫn thắng memory. Note máy
  được đánh dấu lower confidence. Memory được nén theo ngân sách ký tự
  (`MEMORY_TEXT_CHARS`) và nằm ngoài system prompt để giữ prefix cache.
  Nội dung memory được tính vào fingerprint cache; dùng `--memory` với `--batch`/
  `--parallel` vẫn chỉ thấy memory có sẵn trước khi chạy (không tự cập nhật giữa
  chừng, tránh rò rỉ chương tương lai).
- `--update-memory` bỏ qua chương còn lỗi QA/lint chưa xử lý
  (`qa_state.json` `open_high > 0`, `.lint.json` HIGH, hoặc report `.qa.json` cũ
  có HIGH khi chưa có state) để memory không học từ chương chưa đạt.

### Cache an toàn, fingerprint và manifest

- Cache chương, `.qa.json`, `.lint.json`, `.qa_state.json`, `.pre-fix.html`,
  `.pre-polish.html`, `meta.json`, memory, manifest và EPUB output đều ghi atomic
  (temp → fsync → `os.replace`, retry khi Windows khoá file, fsync thư mục), nên
  crash giữa chừng không để lại file cụt. EPUB output còn được kiểm tra cấu trúc
  nhẹ trước khi ghi đè: mimetype đứng đầu/không nén, không duplicate/unsafe path,
  container/OPF hợp lệ, manifest/spine trỏ tới file có trong archive. Cache
  rỗng/hỏng được bỏ qua và báo cảnh báo để dịch lại.
- `<cache>/meta.json` lưu fingerprint của model/provider/src/dst/glossary/cast/
  instructions/memory/anchors/chunk/temperature/polish/prompt version. Đổi cấu
  hình sẽ cảnh báo rõ (`cache config differs...`), **không tự xoá cache**; dùng
  `--no-cache` hoặc `--cache-dir` mới để dịch lại sạch. Cache cũ chưa có
  `meta.json` cũng được cảnh báo.
- `manifest.json` (trong cache, hoặc cạnh file output khi `--no-cache`) ghi input/
  output, hash, cấu hình, prompt/context hash, QA/lint/polish, memory, usage của
  run — không ghi API key hay endpoint.
- Text truyện là dữ liệu không đáng tin: prefix marker giả trong nguồn
  (`[HƯỚNG DẪN XƯNG HÔ:` / `[NGỮ CẢNH TRƯỚC:`) bị che bằng placeholder trước khi
  gửi và khôi phục nguyên văn trong output; system prompt nói rõ text sách và
  `ctx` không phải chỉ thị.

## Quy trình QA

Quy trình khuyến nghị: đọc từng chương trong cache (file `.html` theo chương) và
chỉnh sửa trực tiếp, sau đó chạy lại lệnh để rebuild EPUB. Script dùng cache nên
**không dịch lại gì** — chỉ rebuild:

```bash
.venv/bin/python translate_epub.py "My Book/Volume 1.epub"  # cache đủ → rebuild gần như tức thì
```

`examples/qa_review.txt` là checklist cho agent QA (không gửi cho model dịch):
tên riêng nhất quán xuyên suốt, không còn tiếng Anh sót lại, không lỗi hệ thống...

### QA deterministic 0 token (`--lint`)

Sau khi dịch xong mỗi chương, script chạy lint cục bộ (không tốn token, kể cả
khi tắt QA bằng `--no-qa-chapter`): còn ký tự Nhật/Trung/Hàn/Cyrillic sót,
block/ảnh/`<br>`/scene marker lệch, block trùng/quote lệch, marker nội bộ rò rỉ,
block chưa dịch, tỷ lệ độ dài bất thường (so với median cả quyển khi có ≥3
chương), câu bị cụt, glossary `hard_locked` thiếu/`forbidden` bị dùng, anchor
thiếu/partial/drifted, và cảnh báo mềm AI-ism tiếng Việt (`một cách + tính từ`,
`một cảm giác + cảm xúc`, `Việc X là/rất/khiến`, `cảm thấy rất/vô cùng`, lặp
`rằng`). Kết quả ghi `<doc>.lint.json`.

Chạy riêng trên cache (không gọi API; exit 1 nếu có HIGH):

```bash
.venv/bin/python translate_epub.py "My Book/Volume 1.epub" --lint
```

### QA tự động từng chương (mặc định bật)

Ngay sau khi dịch xong mỗi chapter, script chạy lint rồi gọi **chính
model/provider đang chạy** để QA review **cả chapter** vừa dịch (so với bản gốc,
theo cast/glossary/instructions nếu có) và ghi kết quả thành `<doc>.qa.json`
cạnh file cache — không đợi dịch xong cả quyển mới review:

```bash
.venv/bin/python translate_epub.py "My Book/My Book Volume 1.epub"   # QA từng chapter tự chạy
.venv/bin/python translate_epub.py "My Book/My Book Volume 1.epub" --no-qa-chapter   # tắt QA (lint vẫn chạy)
```

- Lỗi QA không làm fail chapter — chỉ in cảnh báo; chapter đã dịch vẫn được giữ.
- Finding `HIGH` phải trích được `src` trong SOURCE và/hoặc `dst` trong DST (khớp
  sau chuẩn hoá khoảng trắng/hoa thường; câu dài bỏ qua dấu câu). Finding không
  kiểm chứng được bị bỏ qua, ghi `skipped N unverified HIGH`, không tốn lượt dịch lại.
- Chapter chạy lại từ cache nhưng chưa có file `.qa.json` sẽ được QA bổ sung
  (resume an toàn, không tốn token dịch lại).
- QA tốn thêm 1 lượt gọi model mỗi chapter (temperature thấp, giới hạn 8000
  token output; chapter quá dài được cắt ở 50.000 ký tự mỗi bên — dòng
  `QA written (50K cap hit)` cho biết chapter đó chỉ được review nửa đầu.
- QA mặc định chạy cùng model với bản dịch (self-review). Nếu cần bắt lỗi tốt
  hơn, dùng `--qa-model` trỏ sang một model mạnh/khác thay vì chỉ model rẻ.

### Vòng sửa lỗi tự động (mặc định bật)

Lỗi `HIGH` (lint hoặc QA có quote kiểm chứng được) thì script sửa **theo block
bị bắt** trước: chỉ các block liên quan được gửi lại cùng findings (`LỖI QA CẦN
SỬA`), candidate được kiểm tra placeholder/token/script/độ dài/dấu câu rồi mới
ghi đè cache. Finding không map được vào block nào, finding toàn chương
(`LENGTH`/`SCENE_MARKER`/`STRUCTURE`/`IMAGE_MISSING`), hoặc tập block bị bắt
vượt giới hạn chunk sẽ fallback dịch lại cả chương đúng 1 lượt, cũng qua guard
cấu trúc. Không QA lại sau khi sửa nên không thể lặp vô hạn.

```bash
.venv/bin/python translate_epub.py "My Book/Volume 1.epub"                # mặc định: có sửa lỗi
.venv/bin/python translate_epub.py "My Book/Volume 1.epub" --no-qa-fix     # chỉ báo cáo, không tự sửa
.venv/bin/python translate_epub.py "My Book/Volume 1.epub" --polish        # thêm 1 lượt polish văn phong có guard
```

- Chỉ lỗi `HIGH` có trích dẫn kiểm chứng được mới kích hoạt (lỗi `LOW` chỉ ghi
  lại; report hỏng/rỗng hoặc finding bịa quote thì bỏ qua, không dịch lại).
- Candidate sửa bị reject nếu mất placeholder/ảnh, lệch token, lọt ký tự nguồn,
  đổi cấu trúc/scene, mất dấu kết câu hoặc độ dài bất thường; bản cũ được giữ,
  note ghi `fix rejected`, `<doc>.qa_state.json` đánh dấu `open_high > 0` để
  `--update-memory` không học từ chương đó.
- `--polish` là lượt tùy chọn (mặc định tắt): sửa văn phong tiếng Việt theo
  block, chỉ nhận nếu giữ số block, token/placeholder, ảnh, quote hội thoại,
  scene marker, độ dài 0.6–1.6 và không làm tăng lint HIGH; bản gốc giữ ở
  `<doc>.pre-polish.html`.
- Lỗi khi sửa KHÔNG làm fail chapter — bản dịch trước vẫn được giữ.
- Chi phí: +1 lượt dịch cho **mỗi chương có lỗi HIGH**, không phải cả quyển.
- `<doc>.qa.json` giữ nguyên findings của lượt QA đầu (bản ghi đã sửa gì).
- Bản trước khi sửa được giữ ở `<doc>.pre-fix.html` — bản sửa không được QA lại, nên
  nếu nó tệ hơn thì copy file này đè lên `<doc>.html` rồi chạy lại (rebuild 0 token).

Ngoài ra `qa_terms.txt` (cạnh cache) gom các finding thuộc loại
`UNTRANSLATED`/`GLOSSARY`/`LEAK`/`PRONOUN` để bạn duyệt tay và đưa term vào
`glossary.txt`. Report QA là theo **câu**, không phải theo term, nên file này là
bản nháp để người chọn — không dùng trực tiếp làm glossary.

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

### EPUB dọc Nhật → Việt (tự chuẩn hoá)

EPUB nguồn tiếng Nhật thường đặt `writing-mode: vertical-rl` và
`<spine page-progression-direction="rtl">`. Bản dịch tiếng Việt là ngang/ltr, nên
script tự phát hiện và chuẩn hoá khi đóng EPUB:

- Nối override vào cuối mỗi stylesheet: `writing-mode: horizontal-tb !important`
  (+ `-epub-writing-mode`, `text-combine-upright: none`). Cần `!important` vì rule
  dọc của publisher thường nằm trên class — specificity cao hơn selector element.
- Đổi `page-progression-direction` sang `ltr` (nếu đang là `rtl`).
- Idempotent qua marker; EPUB ngang (vd EN → VI) và ngôn ngữ đích RTL **không bị
  đụng gì**. Chạy độc lập với `--no-relax-css`.
- Trần: EPUB dọc **không có stylesheet nào** (chỉ `style=""` inline) thì không có
  chỗ nối override — khi đó chỉ `page-progression-direction` được sửa.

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
| `--provider` | `openrouter` | Backend: `openrouter` (mặc định), `deepseek` (official API), `opencode` (Console pay-as-you-go), `opencode-go` (Console Go subscription) |
| `--model` | theo provider | Model: OR `deepseek/deepseek-v4.1-flash`, DeepSeek `deepseek-flash` (= V4.1-Flash), OpenCode `deepseek-v4.1-flash` — xem `--list-models` hoặc `curl https://opencode.ai/inference/go/v1/models` |
| `--list-models` | - | In danh sách model OpenRouter kèm giá + có biến thể `:batch` hay không (không cần API key) |
| `--list-sort` | `new` | `--list-models` sắp theo model mới nhất (mặc định) hoặc `cheap` = output rẻ nhất trước |
| `--src` | từ metadata | Ngôn ngữ nguồn (`en`, `ja`, ...) |
| `--dst` | `vi` | Ngôn ngữ đích |
| `--out` | `<stem>_<dst>.epub` | Đường dẫn output riêng |
| `--cache-dir` | `<stem>_<dst>_cache` | Thư mục cache chương |
| `--no-cache` | - | Tắt cache |
| `--parallel` | 1 | Số chương dịch đồng thời tối đa |
| `--chunk-size` | 16000 | Ký tự tối đa mỗi chunk (cap cứng; giới hạn thực tế là `--chunk-words`) |
| `--chunk-words` | 2500 / 2000 | Từ nguồn tối đa mỗi chunk (mặc định 2500; `--provider deepseek` dùng 2000 vì output cap 8192 token; ký tự CJK tính là 1 từ; `0` để tắt) |
| `--max-tokens` | 12000 | Giới hạn token phản hồi |
| `--temperature` | 0.38 | Mức sáng tạo |
| `--timeout` | 600 | Thời gian chờ mỗi request (giây) |
| `--retries` | 3 | Số lần thử lại API mỗi chunk |
| `--glossary` | tự nạp | File glossary `term[|alias]<TAB>translation[<TAB>hard_locked|preferred|forbidden|context_dependent]` (mặc định: `<tên-file>.glossary.txt` hoặc `glossary.txt` cạnh EPUB) |
| `--cast` | tự nạp | File cast / timeline xưng hô (mặc định: `<tên-file>.cast.txt` hoặc `cast.txt` cạnh EPUB) |
| `--instructions` | tự nạp | File luật dịch chung cho cả bộ (mặc định: `<tên-file>.instructions.txt` hoặc `instructions.txt` cạnh EPUB) |
| `--anchors` | tự nạp | File verbatim anchors `nguồn<TAB>bản dịch[<TAB>strict|preferred]` (mặc định: `<tên-file>.anchors.txt` hoặc `anchors.txt` cạnh EPUB) |
| `--no-sidecar` | - | Không tự nạp cast/glossary/instructions/anchors cạnh EPUB |
| `--memory PATH` | tắt | Bật bộ nhớ chương (file JSON hoặc thư mục cache có `memory.json`): chỉ inject summary/note chương trước vào `ctx` |
| `--update-memory [OUT]` | tắt | Trích/xuất memory JSON từ cache đã dịch (bỏ qua chương còn QA/lint HIGH); mặc định `<cache>/memory.json` |
| `--openrouter-delay` | 1.0 | Giãn cách giữa các request OpenRouter (giây) |
| `--deepseek-delay` | 0.0 | Giãn cách giữa các request DeepSeek (giây) |
| `--opencode-delay` | 0.0 | Giãn cách giữa các request OpenCode Console (giây) |
| `--or-provider` | `StreamLake` | Khoá cứng endpoint provider trên OpenRouter (chỉ gọi host này, không fallback host khác) |
| `--no-or-lock` | - | Tắt khoá endpoint: để OpenRouter tự route giữa các host (và khôi phục fallback cloud) |
| `--no-qa-chapter` | - | Tắt QA tự động từng chương (mặc định bật) |
| `--no-qa-fix` | - | Không sửa chương có lỗi QA/lint mức HIGH (mặc định bật sửa 1 lượt) |
| `--qa-model` | = `--model` | Model riêng cho QA (dùng model rẻ để cắt phần chi phí QA) |
| `--lint` | tắt | Lint deterministic 0 token trên cache (ghi `.lint.json`, exit 1 nếu có HIGH); không gọi API |
| `--audit-glossary` | tắt | Kiểm tra glossary với nguồn/cache (unused/conflict/missing/forbidden); không gọi API |
| `--polish` | tắt | Lượt polish văn phong có guard sau mỗi chương (mặc định tắt) |
| `--hint-once-per-chunk` | - | Chỉ chèn chỉ dẫn xưng hô 1 lần/chunk thay vì trước mỗi đoạn hội thoại (rẻ hơn) |
| `--batch` | tắt | Dịch qua Batch API bất đồng bộ của OpenRouter (rẻ hơn ~50–70%, cửa sổ 24h); chỉ dùng với `--provider openrouter` |
| `--batch-poll` | 60 | Giây giữa các lần kiểm tra trạng thái batch |
| `--batch-timeout` | 86400 | Bỏ chờ batch sau bao nhiêu giây (mặc định = cửa sổ 24h) |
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
.venv/bin/python translate_epub.py --self-test   # 15 checks nội bộ
.venv/bin/python -m unittest discover -s tests   # test ngoài script
```

CI còn một job `epubcheck`: build sample + output rồi validate cả hai bằng
EPUBCheck (EPUB 3.3) — bắt lỗi cấu trúc EPUB trước khi phát hành. Ở máy, muốn tự
kiểm: tải `epubcheck` (cần Java) rồi `java -jar epubcheck.jar <file>.epub`.

## Cách hoạt động

1. Giải nén EPUB, đọc `content.opf` (spine) để xác định thứ tự chương.
2. Parse XHTML, tách block (`p`, `h1`–`h6`, `li`, `blockquote`, `td`, `th`,
   `caption`, `dt`, `dd`, `figcaption`, `summary`, `pre`, `div` lá) — block chỉ
   là hộp bao block khác (`<blockquote><p>`, `<li><p>`) KHÔNG được gửi riêng,
   chỉ block bên trong được gửi, nên mỗi đoạn text đi đúng 1 lần. Text nằm
   trực tiếp trong `body`/`div` hỗn hợp được bọc thành `<p>` trước khi gửi. Gom
   block thành chunk ≤ `--chunk-words` từ nguồn (mặc định 2500) và ≤ `--chunk-size`;
   chunk cũng cắt tại `<hr>`/dòng `* * *` để cảnh/POV mới không dùng chung request.
3. Gửi JSON gọn `{"b": ["text1", ...], "ctx": "..."}` → `{"t": ["bản dịch 1", ...]}`
   — mảng song song nên model không merge/drop block; `ctx` là translator notes
   động (memory, glossary lọc theo chunk, anchor, quy tắc cast/POV chương, đuôi
   bản dịch trước + nguồn sắp tới) nên **system prompt ổn định** cho prefix cache
   (glossary + memory không còn nhét vào system prompt). Nếu lỗi JSON → fallback
   dịch từng block bằng prompt thường.
   - `<img>`, `<br>`, `<svg>`... được gửi dưới dạng placeholder mờ `[[#N tag]]`;
     script gắn lại **nguyên node gốc** sau khi dịch, nên model không thể xoá hay
     sửa đường dẫn ảnh. `alt`/`title` của ảnh do một lượt riêng lo.
   - Chunk chứa hội thoại nhận chỉ dẫn xưng hô (cast) trước MỖI đoạn hội thoại
     (`--hint-once-per-chunk` nếu muốn 1 lần/chunk cho rẻ).
   - Chunk thứ 2 trở đi nhận thêm `[NGỮ CẢNH TRƯỚC: ...]` — đuôi 200 ký tự nguồn
     của chunk trước; `ctx` còn có đuôi bản dịch trước (sync) và nguồn sắp tới để
     đại từ/xưng hô không đứt ở mối nối. Mọi marker này bị loại bỏ khỏi bản dịch.
     Prefix marker giả nằm trong chính text truyện được che bằng placeholder và
     khôi phục nguyên văn sau dịch.
4. Inline `<i>/<b>/<a>/<ruby>/<span>`... được bảo vệ bằng sentinel
   `[[tag attr=".."]]...[[/tag]]` (giữ nesting, whitelist attribute: `a` →
   href/id/title, `span` → class), sau đó khôi phục về HTML.
5. Ghi EPUB mới: thay nội dung chương đã dịch, cập nhật metadata + CSS layout,
   cache từng chương.

Với `--batch`, bước 3 gom chunk của **cả quyển** thành một batch bất đồng bộ
(submit → poll → lấy kết quả theo `custom_id`), rồi mới chạy bước 4–5 và QA.
Khi dùng `--memory`, chỉ memory đã có từ trước được nạp vào prompt; cập nhật memory
là bước riêng `--update-memory` sau khi dịch xong.

## Tiết kiệm tiền

Chi phí dịch bị **token output** chi phối (giá output đắt hơn input ~5–70 lần), nên thứ tự ưu tiên là: chọn model/khung giờ rẻ, rồi mới tới giảm số request.

Script in ra **chi phí thật** của mỗi lần chạy ở dòng cuối (`Usage: ... , $0.0123` — OpenRouter báo tiền thật; DeepSeek chỉ báo token để bạn tự nhân giá; OpenCode Go báo `list $...` và `Go allowance $...` vì tiền mặt theo request là $0, tiêu hao tính vào quota gói).

| Cách | Tiết kiệm | Ghi chú |
|---|---|---|
| `--batch` | **-50…72%** | Dịch qua Batch API bất đồng bộ (biến thể `:batch`), cửa sổ 24h. Đây là khoản tiết kiệm lớn nhất và **đã có sẵn trong script**. |
| `--provider deepseek` chạy **off-peak** | **-50%** | DeepSeek tính giờ cao điểm gấp đôi: peak = 01:00–04:00 và 06:00–10:00 UTC, Thứ 2–6 (giờ VN: **08:00–11:00 và 13:00–17:00**). Ngoài khung đó + cả cuối tuần = nửa giá. Script tự cảnh báo khi bạn chạy vào giờ peak. |
| `--no-qa-chapter` | **-40…50%** | QA gửi lại cả chương (src + dst) mỗi chương. Dùng khi dịch loạt lớn rồi QA sau. |
| `--qa-model <model rẻ>` | ~-30% | Giữ QA nhưng chạy bằng model rẻ (QA chỉ cần đọc-hiểu, không cần văn hay). |
| `--no-qa-fix` | -0…-100% | Bỏ lượt dịch lại chương có lỗi HIGH (chương nào QA kêu nhiều thì tiết kiệm nhiều). |
| Model output rẻ hơn | **-50…75%** | Xem bảng dưới — model mặc định cũ (`-0731`) có giá output cao nhất nhóm; `claude-haiku-5.5` / `gpt-6-luna` rẻ hơn ~2.4×. |

Giá tham khảo (USD / 1M token, OpenRouter, 08/10/2026 — kiểm tra lại bằng `--list-models`):

| Model | input | output | `:batch` (in/out) |
|---|---|---|---|
| `deepseek/deepseek-v4.1-flash` ← **mặc định** | $0.30 | $1.20 | $0.112 / $0.336 |
| `anthropic/claude-haiku-5.5` | $0.10 | $0.50 | $0.05 / $0.25 |
| `openai/gpt-6-luna` | $0.10 | $0.50 | $0.05 / $0.25 |
| `z-ai/glm-5.3-flash` | $0.15 | $0.50 | $0.06 / $0.20 |
| `xiaomi/mimo-v2.6-flash` | $0.14 | $0.28 | – |
| `deepseek/deepseek-v4-flash-0731` (bản cũ, đã thay) | $0.018 | $1.28 | – |

DeepSeek official (model `deepseek-flash` = V4.1-Flash): input cache-miss $0.15 off-peak / $0.30 peak, **cache hit $0.003 / $0.006**, output $0.60 / $1.20.

### Chọn model: đo trên chính truyện của bạn

Không có bảng xếp hạng "dịch hay nhất" đáng tin cho EN/JA→VI, nên đừng tin quảng cáo —
**A/B trên 1 chương** bằng chính QA của script:

```bash
# Cùng 1 chương, 2 model, 2 cache riêng (không tốn token dịch lại)
.venv/bin/python translate_epub.py "Book.epub" --model deepseek/deepseek-v4.1-flash \
  --cache-dir /tmp/cA --out /tmp/a.epub
.venv/bin/python translate_epub.py "Book.epub" --model anthropic/claude-haiku-5.5 \
  --cache-dir /tmp/cB --out /tmp/b.epub
# So: số lỗi HIGH trong /tmp/cA/*.qa.json vs /tmp/cB/*.qa.json, và dòng "Usage:" cuối mỗi lần chạy
```

Mỗi run ghi `manifest.json` cạnh cache (hoặc cạnh output khi `--no-cache`) với model,
cấu hình, hash input và usage để so sánh A/B có bằng chứng; khi thử memory, giữ
riêng một chương confirmation không dùng để tinh chỉnh và kiểm tra không lọt chương
tương lai (test canary trong bộ test).

Thang gợi ý: **chất lượng cao nhất** = `anthropic/claude-sonnet-5.5` hoặc `openai/gpt-6.1-sol`
($2/$10 — đắt ~8×); **p/p tốt nhất** = `anthropic/claude-haiku-5.5` / `openai/gpt-6-luna`
($0.10/$0.50, có `:batch`); **rẻ nhất** = `xiaomi/mimo-v2.6-flash` hoặc `z-ai/glm-5.3-flash:batch`.

Ước lượng một quyển ~80k từ tiếng Anh (khoảng 105k token vào + 180k token ra): OpenRouter mặc định ≈ **$0.23**, OpenRouter `--batch` ≈ **$0.07**, DeepSeek official off-peak ≈ **$0.12**; thêm QA ≈ +$0.04–0.06. Script in ra số thật của mỗi lần chạy ở dòng `Usage:` cuối.

## Công cụ phụ: `pdf2epub.py` (PDF → EPUB)

Chuyển PDF (bản dịch webnovel, thường là "Hồi Thứ N") thành EPUB trước khi đưa
vào `translate_epub.py`. Cần 2 dep riêng, KHÔNG nằm trong `requirements.txt`:

```bash
pip install pymupdf ebooklib

python pdf2epub.py sach.pdf                     # 1 file -> sach.epub
python pdf2epub.py thu_muc/ -o truyen.epub      # gộp cả thư mục, mỗi file 1 chương
python pdf2epub.py thu_muc/ --each              # mỗi PDF thành 1 EPUB riêng
```

Dùng `--help` để xem đủ cờ (`--each`, `--series`, `--sort-date`, `--no-cover`).
Script này chỉ trích text + đóng gói, không gọi model, không dịch.

Chi tiết cho contributors: [AGENTS.md](AGENTS.md).
