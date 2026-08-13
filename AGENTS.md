# AGENTS.md — hướng dẫn cho AI agents / contributors

Repo: `novel-translator` — script Python dịch tiểu thuyết EPUB (EN/JA/ZH) sang
tiếng Việt bằng LLM (OpenRouter cloud hoặc Ollama cục bộ),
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

Script có 3 backend qua giao diện `translate(...)`: OpenRouter (cloud, mặc
định), DeepSeek official API (cloud, `--provider deepseek`) và Ollama (local).
KHÔNG có failover giữa các backend — nếu lỗi, script báo rõ và dừng.
**Ollama KHÔNG bao giờ tự fallback** — chỉ chạy khi `--provider ollama`.

| provider     | API            | Dùng khi                          | Ghi chú |
|--------------|----------------|-----------------------------------|---------|
| `openrouter` | OpenAI-compat  | `OPENROUTER_API_KEY_n` trong `.env` | mặc định |
| `deepseek`   | OpenAI-compat  | `DEEPSEEK_API_KEY_n` trong `.env` | API chính chủ (api.deepseek.com) |
| `ollama`     | localhost:11434| chỉ khi user yêu cầu `--provider ollama` | không bao giờ tự fallback |

OpenRouter nhận nhiều key (`_1`, `_2`...) qua `_collect_env_keys`; gặp 429 thì
`_rotate_openrouter_key()` xoay vòng. Khóa xoay được bọc `_KEY_LOCK`
(thread-safe — `--parallel` > 1 có nhiều thread cùng gọi translate).

Thêm provider MỚI phải: (1) hằng số URL + model default, (2) hàm key
collection + rotation, (3) hàm `_translate_<name>()`, (4) nhánh trong
`translate()`, (5) thread delay qua `translate_chunk`/`translate_document`/
`translate_text`, (6) thêm `--<name>-delay` + `choices` + model default trong
`main()`.

### Model mặc định

- `DEFAULT_OPENROUTER_MODEL = "deepseek/deepseek-v4-flash-0731"`,
  `DEFAULT_DEEPSEEK_MODEL = "deepseek-v4-flash"` (official API luôn serve bản
  mới nhất = 0731; không dùng tên cũ `deepseek-chat`),
  Ollama `gemma4:e4b` — các hằng số ở đầu file.
- OpenRouter bị **khoá cứng endpoint** mặc định (`OPENROUTER_LOCK`):
  chỉ gọi host `StreamLake`, `allow_fallbacks: false` — không bao giờ có
  provider swap giữa chừng làm đổi context/quality. `--or-provider` đổi host,
  `--no-or-lock` tắt. Lưu ý: host DeepSeek official
  là host duy nhất đảm bảo chạy đúng build 0731 (các host khác có thể chạy bản
  preview cũ).
- Model nào bật thinking theo mặc định thì payload phải gửi
  `"reasoning": {"enabled": False}` (OpenRouter) hoặc
  `"thinking": {"type": "disabled"}` (DeepSeek official) để tắt — đã có sẵn
  trong `_openrouter_payload`/`_deepseek_payload`. Lý do: model "Thinking" có
  thể trả content rỗng.
- Nếu đổi model: chọn từ list live `GET https://openrouter.ai/api/v1/models`,
  ưu tiên model ctx đủ lớn (>= 120K) và chất lượng dịch tốt.

## 3. Toàn vẹn xử lý text (QUAN TRỌNG) — đừng phá

- `protect_inline()`/`restore_sentinels()`: inline `<i>/<b>...` được đổi thành
  sentinel `[[i]]...[[/i]]` trước khi gửi model, rồi khôi phục về thẻ HTML sau khi
  thêm. Đừng sửa cách này — toàn bộ định dạng inline phụ thuộc nó.
- `build_chunks()`: gom block thành chunk dưới `--chunk-size` (chars, cap cứng)
  VÀ `--chunk-words` (từ nguồn, mặc định 2500 — CJK char tính 1 từ). Cả 2 giới
  hạn cùng tác dụng; từ-giới-hạn quan trọng với nguồn JA/ZH (8000 chars ở đó
  là ~8000 từ).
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
- **QA tự động từng chương** (`--no-qa-chapter` để tắt, mặc định bật): sau khi
  `translate_document` xong 1 chapter, script gọi `qa_review_document()` — chính
  backend/model đang chạy, temperature thấp (0.1), output ≤ 8000 token — rồi ghi
  `<doc>.qa.md` cạnh cache. Chapter quá dài được cắt ở 50K ký tự mỗi bên (cap
  trong `qa_review_document`). QA fail KHÔNG fail chapter (best-effort, try
  riêng). Chapter từ cache chưa có file `.qa.md` sẽ được QA bổ sung khi chạy lại.
- Backup thô: nếu cần lưu trước khi QA, copy thư mục `*_cache/` ra chỗ khác —
  script không có lệnh backup đặc biệt.
- **Cảnh báo cache toc**: cache `toc.xhtml`/`nav.xhtml` được viết từ bản địa hóa
  metadata. Từ phiên bản giữ `<a href>` trong mục lục, cache toc PHẢI chứa cả
  anchor (href) lẫn nhãn đã dịch — nếu cache thiếu `<a href>` (file cũ từ code
  trước), rebuild sẽ ra TOC không bấm được trên máy đọc. Khi sửa, patch cache toc
  bằng cách khôi phục href từ EPUB nguồn (map theo vị trí), rồi rebuild.

## 5. Song song (`--parallel N`)

- Mặc định 1. Trên OpenRouter trả phí có thể nâng (vd 4).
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
.venv/bin/python translate_epub.py --self-test        # 14 checks, không cần model/network
.venv/bin/python -m unittest discover -s tests        # test ngoài script
.venv/bin/python translate_epub.py --make-sample en
.venv/bin/python translate_epub.py sample_en.epub --dry-run --out test.epub
```

CI trên GitHub Actions (`.github/workflows/ci.yml`) chạy đúng các lệnh trên —
self-test + unit test + smoke trên Python 3.10/3.14, không cần secret.

Kiểm tra thật với 1 provider: set key trong `.env`, chạy `--text "Hello world"`
một dòng, xác nhận ra tiếng Việt.

## 8. Lưu ý khi chọn model / vận hành

- Model bật thinking mặc định (nhất là bản "Thinking" trên VRAM nhỏ) dễ trả
  content rỗng — luôn kiểm tra bằng `--text` một dòng trước khi chạy cả quyển.
- VRAM nhỏ: giữ `--num-ctx <= 4096`; script tự set `num_batch` cho Ollama.
- Cloud free tier bị giới hạn RPM/TPM/RPD: dùng `--<name>-delay` để pace + nhiều
  key round-robin. Tránh chạy nhiều provider song song cùng một key nếu không cần.
- `--chunk-words 2500` (mặc định) giới hạn từ nguồn mỗi chunk; nâng lên
  `--max-tokens` tương ứng nếu model có output cap lớn. Giá trị mặc định
  16000 chars / 2500 từ / 12000 tokens an toàn cho mọi model.

## 9. Quy ước viết code

- Mọi phần comment nêu rõ "vì sao" (không nêu "làm gì" — code đã tự giải thích).
- Lỗi mạng: ném `ServerError`/`BackendRequest`/`ModelNotFound` để `translate()`
  bắt và fallback/hoặc báo text đẹp. Đừng `except Exception: pass`.
- Sửa xong chạy `--self-test` + `py_compile` + `unittest discover -s tests`.
