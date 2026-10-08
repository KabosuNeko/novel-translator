# AGENTS.md — novel-translator

Dịch EPUB tiểu thuyết (EN/JA/ZH → VI) bằng LLM. Code chính: `translate_epub.py`
(1 file, dep duy nhất `beautifulsoup4`, mọi HTTP bằng `urllib`).
`pdf2epub.py` là tool phụ (PDF → EPUB, dep riêng `pymupdf` + `ebooklib`, không
nằm trong `requirements.txt`). Không hardcode series.

## Ladder — dừng ở nấc đầu tiên đứng được

1. Có cần build không? (YAGNI)
2. Repo đã có chưa? → dùng lại, đừng viết lại
3. Stdlib làm được? (`json`, `zipfile`, `urllib`, `xml.etree`, `re`, `threading`)
4. Tính năng nền tảng làm được? (EPUB/ZIP/XML sẵn có)
5. Dep đã cài làm được? (`beautifulsoup4`)
6. Một dòng được không? → một dòng
7. Chỉ khi đó: viết tối thiểu chạy được

Ladder chạy SAU khi hiểu vấn đề: đọc code mà thay đổi chạm tới, lần đúng luồng,
rồi mới chọn nấc. Xoá > thêm. Nhàm > khéo. Diff ngắn nhất thắng — nhưng phải
đúng chỗ. Lazy không có nghĩa là cẩu thả: không cắt validation ở trust boundary,
error handling chống mất dữ liệu, security, hay bất cứ thứ gì được yêu cầu rõ.

- Không abstraction không được yêu cầu. `translate_epub.py` giữ 1 file — đừng tách module.
- Không thêm dep: không `requests`/`httpx`/API-client.
- Bug fix = root cause: grep mọi caller của hàm được sửa, sửa 1 lần ở hàm chung.
- Cắt góc có chủ ý (heuristic, cap, lock, O(n²)) → comment `ponytail: <trần> → <đường nâng>`.
- Logic không tầm thường để lại MỘT check chạy được (`--self-test` hoặc `tests/`).
- Comment nêu "vì sao", không nêu "làm gì".

## Provider

|provider|API|Key trong `.env`|
|---|---|---|
|`openrouter` (mặc định)|OpenAI-compat|`OPENROUTER_API_KEY_n`|
|`deepseek`|api.deepseek.com|`DEEPSEEK_API_KEY_n`|

- KHÔNG failover giữa backend (không còn backend local; Ollama đã bị bỏ).
- Model default: OR `deepseek/deepseek-v4.1-flash` (build V4.1 mới nhất, nhận đủ
  sampling param script gửi, có `:batch`), DeepSeek official `deepseek-flash`
  (= cùng V4.1-Flash; tên cũ `deepseek-v4-flash`/`deepseek-chat` là alias cho
  build đã retire — đừng dùng).
- Đổi default model thì đo trước: `--list-models` (giá live, không cần key) +
  A/B một chương bằng `.qa.json` của chính script, đừng đổi theo cảm giác.
- Model bật thinking mặc định trả content rỗng → payload PHẢI tắt:
  `"reasoning": {"enabled": false}` (OpenRouter) / `"thinking": {"type":
  "disabled"}` (DeepSeek). Đã có sẵn trong `_*_payload`.
- OR khoá cứng endpoint (`StreamLake`, `allow_fallbacks: false`) để provider swap
  giữa chừng không đổi context/quality: `--or-provider`, `--no-or-lock`.
- Nhiều key: `_collect_env_keys` (`_1`, `_2`, ...), 429 → xoay key. Mọi state
  chung (idx key) bọc `_KEY_LOCK` — `--parallel` > 1 có nhiều thread cùng gọi.
- Thêm provider mới: (1) URL + model default, (2) collect + rotate key, (3)
  `_translate_<name>()`, (4) nhánh trong `translate()`, (5) delay xuyên
  `translate_chunk`/`translate_document`/`translate_text`, (6) `--<name>-delay` +
  `choices` + model default trong `main()`.
- Đổi model: lấy từ `GET https://openrouter.ai/api/v1/models`, ưu tiên ctx ≥ 120K
  và chất lượng dịch tốt.

## Đừng phá (toàn vẹn text)

- `protect_inline()`/`restore_sentinels()`: inline `<i>/<b>...` → sentinel
  `[[i]]...[[/i]]` trước khi gửi, khôi phục sau. Toàn bộ format inline phụ thuộc
  nó; đừng đổi cách này.
- `ATOMIC_TAGS` (`br`, `img`, `svg`, `audio`, ...) đi qua placeholder mờ
  `[[#N tag]]`, rồi `rewrite_block()` gắn lại NGUYÊN node gốc — model không thể
  xoá hay sửa `src`, và attribute nó không thấy vẫn còn. Đừng đưa chúng vào
  `INLINE_TAGS`: đi đường token cặp thì rewrite block xoá mất (`<br>` dính 2
  dòng, ảnh/svg biến mất) và `sanitize_inner` lọc sạch attribute.
- `BLOCK_TAGS` phải phủ `th`, `caption`, `summary` — không thì text trong bảng
  thống kê / details không bao giờ được gửi đi dịch.
- `iter_blocks()`: mỗi đoạn text gửi ĐÚNG 1 lần. Hộp bao không có text riêng
  (`<blockquote><p>`, `<li><p>`, `<td><p>`) không được yield — yield block bên
  trong, nếu không text bị gửi 2 lần và tag bên trong bị phá khi rewrite.
- `build_chunks()`: hai giới hạn cùng tác dụng — `--chunk-size` (chars, cap cứng,
  16000) VÀ `--chunk-words` (từ nguồn, 2500, CJK char = 1 từ; quan trọng với
  JA/ZH). Block quá lớn bị cắt tại ranh giới câu, không giữa câu.
- JSON round-trip gọn: gửi `{"b":["text",...]}`, nhận `{"t":[...]}` (vẫn đọc
  `translations`/`blocks` và list dict cho tương thích). Mảng song song giữ block
  không bị merge/drop; parse lỗi → fallback dịch từng block bằng prompt thường.
- `cast`: chỉ dẫn `[HƯỚNG DẪN XƯNG HÔ: ...]` chèn sát block hội thoại (model nhỏ
  không bỏ qua), strip khỏi bản dịch. `@chRANGE` (N, N-M, N+) và `@pov chRANGE:`
  theo chương, tính theo thứ tự spine từ 1. `--hint-once-per-chunk` chỉ chèn 1
  lần/chunk (rẻ hơn, mất tính "sát từng đoạn hội thoại").
- Mối nối chunk: chunk thứ 2 trở đi nhận thêm `[NGỮ CẢNH TRƯỚC: <đuôi 200 ký tự
  nguồn của chunk trước>]` để đại từ/xưng hô không đứt. Cả hai marker (hint +
  context) bị `_STRIP_INPUT_MARKERS` xoá khỏi bản dịch — thêm marker mới thì
  thêm vào regex đó và vào system prompt.
- `instructions`: nối vào system prompt (`PROJECT INSTRUCTIONS`).
- File hỗ trợ được **tự nạp** cạnh EPUB: `<tên-file>.<kind>.txt` rồi `<kind>.txt`
  (`resolve_sidecar`/`load_sidecars`, cờ tường minh thắng, `--no-sidecar` tắt).
  Đừng thêm đường dẫn mặc định kiểu khác — một thứ tự tìm là đủ.
- `--chunk-words` là giới hạn thật; 16000 chars / 2500 từ / 12000 token output
  an toàn cho mọi model.

## Cache / resume / QA

- Cache `<input_stem>_<dst>_cache/<doc>.html`, mỗi chương 1 file: vừa resume vừa
  chỗ QA sửa tay rồi rebuild (rebuild ~0 phút, 0 token). KHÔNG xoá cache khi QA.
- Chạy lại chỉ dịch chương thiếu. `--no-cache` để dịch lại từ đầu.
- QA tự động mỗi chương (mặc định bật, `--no-qa-chapter`): chính model/provider
  đang chạy, temperature 0.1, output ≤ 8000 token, chapter cap 50K ký tự mỗi bên,
  ghi `<doc>.qa.json` (đọc cả `.qa.md` cũ nếu có). Best-effort: QA fail KHÔNG fail
  chapter. Chapter từ cache chưa có `.qa.json` sẽ được QA bổ sung khi chạy lại.
- Vòng QA khép kín: lỗi `HIGH` → dịch lại chương ĐÚNG 1 lượt với findings nhúng
  vào system prompt (`QA_FIX_HEADER`), cache bị ghi đè. Không QA lại sau khi sửa
  nên không thể lặp. `--no-qa-fix` để tắt. `qa_high_errors()` trả [] khi report
  hỏng — report rác KHÔNG được phép kích hoạt dịch lại.
- `write_qa_terms()` ghi `<cache>/qa_terms.txt` (type\tsrc\tdst\tdetail, dedupe)
  để người duyệt tay đưa vào glossary — report QA là theo CÂU, không phải term.
- `examples/qa_review.txt` là checklist cho agent QA, KHÔNG gửi cho model dịch.
- Cảnh báo cache toc: cache `toc.xhtml`/`nav.xhtml` PHẢI chứa cả `<a href>` lẫn
  nhãn đã dịch. Cache cũ thiếu href → rebuild ra TOC không bấm được; khi đó khôi
  phục href từ EPUB nguồn theo vị trí rồi rebuild.
- Localize metadata (`--no-localize-meta` để tắt): nhãn `toc.ncx`/`nav.xhtml` lấy
  từ trang TOC đã dịch (khớp số chương), `dc:title`/`docTitle` chỉ đổi "Volume N"/
  "第N巻" → "Tập N" — tên series không bao giờ bị viết lại.
- `--strip-publisher` (mặc định TẮT) xoá trang + ảnh NXB theo từ khóa basename;
  phải gỡ cả manifest/spine/ncx VÀ link trong nav document (`<li>` dẫn tới file
  đã xoá = link chết, EPUBCheck RSC-012). Dò nav qua `_is_nav_doc()` (nhận cả
  nháy đơn lẫn nháy đôi).
- `--build-glossary` sinh glossary nháp (2 call/chương mẫu, tối đa 3 chương đầu) —
  kết quả cần duyệt tay, không dùng thẳng.

## CSS layout đọc

`apply_reading_css()` nối `READING_CSS` vào CUỐI mỗi stylesheet (rule cùng
specificity đứng sau thắng cascade; rule theo class của publisher vẫn thắng
selector element nên bố cục đặc biệt không vỡ). Idempotent qua
`READING_CSS_MARKER`. `--no-relax-css` tắt; `--apply-css` áp cho EPUB đã dịch
(mặc định ghi đè input, `--out` để giữ input). Đổi `READING_CSS` thì test lại qua
`--self-test` + `--apply-css` trên 1 EPUB thật.

`normalize_vertical_layout()` chạy độc lập với `--no-relax-css`: nguồn JA dọc
(`writing-mode: vertical-rl` hoặc spine `rtl`) bị chuẩn hoá thành ngang/ltr
(`!important` để thắng class publisher, idempotent qua `VERTICAL_CSS_MARKER`).
EPUB ngang và ngôn ngữ đích RTL không bị đụng. Trần: EPUB dọc không có stylesheet
nào → chỉ sửa được `page-progression-direction`.

## Vận hành

- Cloud free tier giới hạn RPM/TPM/RPD: `--<name>-delay` để pace + nhiều key
  round-robin. Đừng chạy nhiều provider song song cùng một key.
- Kiểm tra 1 dòng trước khi chạy cả quyển: `--text "Hello world"`.
- DeepSeek official có context caching tự động (prefix, tính theo cache hit):
  system prompt (glossary + cast + instructions) là prefix ổn định giữa các chunk
  trong cùng chương nên phần đó rẻ; cast hint + context marker nằm trong message
  user nên KHÔNG được cache.
- Chi phí mỗi quyển: QA tự động +1 call/chương (gần gấp đôi input), và mỗi chương
  có lỗi HIGH +1 lượt dịch lại. Chạy lại loạt dài mà không cần QA thì
  `--no-qa-chapter`; chỉ tắt sửa lỗi thì `--no-qa-fix`; QA rẻ thì `--qa-model`.
- `--batch` (OpenRouter Batch API, rẻ ~50-70%): `_prepare_document()` dựng request,
  `batch_submit()` gửi MỘT batch cho cả quyển, `batch_wait()` poll tới trạng thái
  cuối rồi map `custom_id` (`"<plan>:<chunk>"`) về từng chương; chunk không có
  kết quả dùng được thì dịch lại bằng API sync (không bao giờ để mất chương).
  Body phải giữ thứ tự `endpoint, model, [provider], requests` — API stream-parse
  và trả 400 nếu `requests` đứng trước. `provider.only` có thể 404 (host không
  phục vụ `:batch`) → tự submit lại không pin. QA/vòng sửa lỗi vẫn chạy sync.
  Model phải có biến thể `:batch` (`deepseek-v4-flash-0731` KHÔNG có;
  `deepseek/deepseek-v4.1-flash` và `z-ai/glm-5.3-flash` thì có) —
  `batch_model_hint()` in gợi ý khi thiếu.
- Đường sync và đường batch phải dùng chung `_prepare_document()`,
  `apply_translations()`, `finish_document()`, `qa_and_fix_chapter()` — sửa một
  đường thì đường kia tự đúng, đừng fork logic.
- **Output token là phần đắt nhất** (giá output gấp 5-70 lần input) → khi đổi
  model phải so giá OUTPUT. DeepSeek official tính peak gấp đôi off-peak (peak =
  01:00-04:00 + 06:00-10:00 UTC, T2-T6) → `is_deepseek_peak()` cảnh báo lúc chạy.
  `USAGE` + `usage_summary()` đếm token/tiền thật của cả run (OpenRouter trả
  `usage.cost`); đừng bỏ accounting này khi sửa backend.

## Gate (chạy trước khi xong)

```bash
.venv/bin/python translate_epub.py --self-test        # 15 checks, không cần model/network
.venv/bin/python -m py_compile translate_epub.py
.venv/bin/python -m unittest discover -s tests
.venv/bin/python translate_epub.py --make-sample en && \
  .venv/bin/python translate_epub.py sample_en.epub --dry-run --out /tmp/test.epub
```

CI chạy thêm job `epubcheck`: build sample + output rồi validate cả hai bằng
EPUBCheck (EPUB 3.3), **và** dịch sample bằng backend giả (`te.translate` monkeypatch
trong chính step đó) để validate luôn gói ĐÃ DỊCH — đường rewrite placeholder/tag
mới là chỗ dễ vỡ, dry-run không chạm tới. `make_sample()` PHẢI giữ EPUB3 hợp lệ:
đúng 1 item `properties="nav"`, `meta dcterms:modified` đúng 1 lần. Sửa
`make_sample()` thì chạy lại epubcheck trước khi commit.

Test nằm ngoài script (`tests/test_translate_epub.py`) để cleanup không làm yếu
test. Language pairs phải giữ generic: mọi thứ chỉ thuộc một series đi vào
`examples/*.txt` hoặc cờ CLI, không vào code.
