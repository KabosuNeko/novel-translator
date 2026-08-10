# AGENTS.md — hướng dẫn cho AI agents / contributors

Repo: `novel-translator` — script Python dịch tiểu thuyết EPUB (EN/JA/ZH) sang
tiếng Việt bằng nhiều LLM backends (OpenRouter, Groq, Ollama cục bộ),
giữ nguyên cấu trúc EPUB và cache từng chương. Generic: không hardcode series.

## 1. Kiểm soát và cấu trúc

- Mã Python duy nhất: `translate_epub.py` (giữ nguyên 1 file, đừng tách module).
  Format: PEP8, ~120 cột đã sang trang tự động.
- Dep bắt buộc duy nhất: `beautifulsoup4` (xem `requirements.txt`). Mọi HTTP dùng
  thư viện chuẩn `urllib` — KHÔNG thêm requests/httpx/API-client.
- `.env` chứa secret (không commit; xem `.env.example`). `.venv/`, `__pycache__/`,
  `*_cache/`, `*.epub` đều trong `.gitignore` (ngoại lệ `sample_*.epub` — sample
  được track).
- Cache dịch: `<input_stem>_<dst>_cache/<doc_name>.html`, mỗi chương 1 file — đây
  vừa là resume, vừa là nơi QA sửa tay rồi rebuild.
- Test ngoài script: `tests/test_translate_epub.py` (không nằm trong script để
  clean-up không làm yếu test). Mẫu input ở `examples/`, mỗi bộ có thể có
  `cast.txt`, `glossary.txt`, `instructions.txt`.

## 2. Backends / provider

Script có nhiều provider cùng giao diện `translate(...)`. Các provider cloud được
thử theo thứ tự failover `openrouter -> groq` (xem `CLOUD_ORDER` +
`_cloud_chain()`). `provider` chọn provider thử TRƯỚC; các cloud còn lại chỉ là
fallback. **Ollama KHÔNG bao giờ tự fallback** — chỉ chạy khi `--provider ollama`.

| provider     | API            | Dùng khi                          | Vị trí trong chain |
|--------------|----------------|-----------------------------------|--------------------|
| `openrouter` | OpenAI-compat  | `OPENROUTER_API_KEY_n` trong `.env` | ưu tiên (mặc định) |
| `groq`       | OpenAI-compat  | `GROQ_API_KEY_n` trong `.env`     | fallback (miễn phí)|
| `ollama`     | localhost:11434| chỉ khi user yêu cầu `--provider ollama` | chỉ riêng, không fallback |

Mỗi cloud nhận nhiều key (`_1`, `_2`...) qua `_collect_<name>_keys`; gặp 429 thì
`_rotate_<name>_key()` xoay vòng. Khóa xoay được bọc `_KEY_LOCK` (thread-safe —
`--parallel` > 1 có nhiều thread cùng gọi translate).

Thêm provider MỚI phải: (1) hằng số URL + model default + cập nhật `CLOUD_ORDER`
đầu file, (2) hàm `_collect_<name>_keys` + `_<name>_key()/_rotate_<name>_key()`,
(3) hàm `_translate_<name>()`, (4) nhánh trong `translate()` + delay trong
`_cloud_chain`, (5) thread delay qua `translate_chunk`/`translate_document`/
`translate_text`, (6) thêm `--<name>-delay` + `choices` + model default trong
`main()`.

### Model mặc định

- `DEFAULT_OPENROUTER_MODEL = "deepseek/deepseek-v4-flash"`,
  Groq `qwen/qwen3.6-27b`, Ollama `gemma4:e4b` — các hằng số ở đầu file.
- Model nào bật thinking theo mặc định thì payload phải gửi
  `"reasoning": {"enabled": False}` để tắt (đã có sẵn trong
  `_translate_openrouter`). Lý do: model "Thinking" có thể trả content rỗng.
- Nếu đổi model: chọn từ list live `GET https://openrouter.ai/api/v1/models`,
  ưu tiên model ctx đủ lớn (>= 120K) và chất lượng dịch tốt.

## 3. Toàn vẹn xử lý text (QUAN TRỌNG) — đừng phá

- `protect_inline()`/`restore_sentinels()`: inline `<i>/<b>...` được đổi thành
  sentinel `[[i]]...[[/i]]` trước khi gửi model, rồi khôi phục về thẻ HTML sau khi
  thêm. Đừng sửa cách này — toàn bộ định dạng inline phụ thuộc nó.
- `build_chunks()`: gom block thành chunk dưới `--chunk-size`.
- JSON round-trip: gửi `{"blocks":[{id,text}]}` nhận `{"translations":[{id,text}]}` —
  `id` giữ block không bị model merge/drop. Nếu lỗi -> fallback dịch từng block
  với prompt thường (không JSON).
- `cast` timeline: chỉ dẫn xưng hô `[HƯỚNG DẪN XƯNG HÔ: ...]` được chèn sát block
  hội thoại để model nhỏ không bỏ qua; rồi strip khỏi bản dịch.
- `instructions`: chuỗi được nối vào system prompt (`PROJECT INSTRUCTIONS`).

## 4. Cache / resume / QA

- Chạy lại chỉ dịch chương thiếu. Test nhanh cache: xoá file cache 1 chương, chạy
  lại, xác nhận chỉ chương đó được dịch lại.
- QA: sửa bằng tay vào cache (file `.html` theo doc), rồi rebuild bằng cách chạy
  lại lệnh — cache đủ nên ~0 phút, không tốn token. Không xoá cache khi QA.
- `--no-cache` hoặc xoá `<tên>_<dst>_cache/` để dịch lại từ đầu.
- `qa_review.txt` trong `examples/` là checklist cho **agent QA**, không gửi cho
  model dịch.
- Backup thô: nếu cần lưu trước khi QA, copy thư mục `*_cache/` ra chỗ khác —
  script không có lệnh backup đặc biệt.
- **Cảnh báo cache toc**: cache `toc.xhtml`/`nav.xhtml` được viết từ bản địa hóa
  metadata. Từ phiên bản giữ `<a href>` trong mục lục, cache toc PHẢI chứa cả
  anchor (href) lẫn nhãn đã dịch — nếu cache thiếu `<a href>` (file cũ từ code
  trước), rebuild sẽ ra TOC không bấm được trên máy đọc. Khi sửa, patch cache toc
  bằng cách khôi phục href từ EPUB nguồn (map theo vị trí), rồi rebuild.

## 5. Song song (`--parallel N`)

- Mặc định 1. Trên provider trả phí có thể nâng (vd 4); free tier Groq giữ 1 vì
  TPM thấp.
- An toàn vì mỗi chapter có file cache riêng (`<doc>.html`); không thread nào ghi
  đè file của thread khác.
- Toàn bộ state cloud (key idx, delay) dùng chung qua `_KEY_LOCK` — đừng bỏ lock
  khi thêm state mới.

## 6. Layout đọc thoáng (CSS) — `apply_reading_css()`

- Mặc định MỖI EPUB xuất ra được nối thêm `READING_CSS` (đoạn văn cách nhau,
  không thụt đầu dòng, line-height 1.4, lề 2 bên mềm) vào CUỐI mỗi stylesheet
  (`.css`). Đây là layout mặc định của bản xuất ra — không đổi mà không hỏi.
- Lý do nối SAU (không thay thế): rule cùng specificity đứng sau thắng trong
  cascade, còn rule theo class của publisher (`.noindent`, `.section-marking`,
  `.centerp`...) vẫn thắng selector element nên bố cục đặc biệt không vỡ.
- Idempotent: `READING_CSS_MARKER` đánh dấu file đã relax — chạy lại không nối
  đôi. `--apply-css` dùng hàm này cho EPUB đã dịch (không dịch lại, mặc định ghi
  đè input; `--out` để giữ input). Tắt tự động bằng `--no-relax-css`.
- Khi thay đổi `READING_CSS`, nên tự test qua `--self-test` (check `relax css
  applied once`) và thử `--apply-css` lên 1 EPUB thật để xác nhận cascade.

## 7. Cách dùng (kiểm tra)

```bash
.venv/bin/python translate_epub.py --self-test        # 13 checks, không cần model/network
.venv/bin/python -m unittest discover -s tests        # test ngoài script
.venv/bin/python translate_epub.py --make-sample en
.venv/bin/python translate_epub.py sample_en.epub --dry-run --out test.epub
```

CI trên GitHub Actions (`.github/workflows/ci.yml`) chạy đúng các lệnh trên —
self-test + unit test + smoke trên Python 3.10/3.12, không cần secret.

Kiểm tra thật với 1 provider: set key trong `.env`, chạy `--text "Hello world"`
một dòng, xác nhận ra tiếng Việt.

## 8. Lưu ý khi chọn model / vận hành

- Model bật thinking mặc định (nhất là bản "Thinking" trên VRAM nhỏ) dễ trả
  content rỗng — luôn kiểm tra bằng `--text` một dòng trước khi chạy cả quyển.
- VRAM nhỏ: giữ `--num-ctx <= 4096`; script tự set `num_batch` cho Ollama.
- Cloud free tier bị giới hạn RPM/TPM/RPD: dùng `--<name>-delay` để pace + nhiều
  key round-robin. Tránh chạy nhiều provider song song cùng một key nếu không cần.
- `--chunk-size 16000`/`--max-tokens 24000` chỉ nên dùng với model có output cap
  lớn. Giá trị mặc định 8000/12000 an toàn cho mọi model.

## 9. Quy ước viết code

- Mọi phần comment nêu rõ "vì sao" (không nêu "làm gì" — code đã tự giải thích).
- Lỗi mạng: ném `ServerError`/`BackendRequest`/`ModelNotFound` để `translate()`
  bắt và fallback/hoặc báo text đẹp. Đừng `except Exception: pass`.
- Sửa xong chạy `--self-test` + `py_compile` + `unittest discover -s tests`.
