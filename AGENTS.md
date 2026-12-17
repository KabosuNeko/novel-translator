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
|`opencode`|`opencode.ai/inference/openai/v1/chat/completions` (pay-as-you-go)|`OPENCODE_API_KEY_n` (`oc_sk_...`)|
|`opencode-go`|`opencode.ai/inference/go/openai/v1/chat/completions` (gói Go)|`OPENCODE_API_KEY_n`|

- KHÔNG failover giữa backend (không còn backend local; Ollama đã bị bỏ).
- Model default: OR `deepseek/deepseek-v4.1-flash` (build V4.1 mới nhất, nhận đủ
  sampling param script gửi, có `:batch`), DeepSeek official `deepseek-flash`
  (= cùng V4.1-Flash; tên cũ `deepseek-v4-flash`/`deepseek-chat` là alias cho
  build đã retire — đừng dùng), OpenCode `deepseek-v4.1-flash` (model ID không
  có tiền tố `opencode-go/`; danh sách công khai ở
  `https://opencode.ai/inference/go/v1/models`).
- OpenCode Console: key tạo ở Console (Account > Personal API keys, permission
  Models only là đủ). Model `*-free` **chỉ chạy trong OpenCode**, script gọi sẽ
  bị 403 — dùng model trả phí/Go. Payload OpenCode là OpenAI-compat tối giản
  (`_opencode_payload`, không gửi `provider`/`reasoning`/SAMPLE_PARAMS của OR;
  chỉ gửi thêm `reasoning_effort: none` cho dòng `deepseek-v4.1-flash` đã test,
  model khác bỏ field để tránh 400 vì bộ effort khác nhau); header có
  `x-opencode-session` ổn định cho routing/prompt cache. Go không có batch API
  cho script (`--batch` chỉ OR).
  `--opencode-delay` (mặc định 0) pace request. Usage Go: `cost` = 0, còn
  `list_cost`/`allowance` được cộng vào `USAGE` và ghi vào manifest.
- Đổi default model thì đo trước: `--list-models` (giá live, không cần key) +
  A/B một chương bằng `.qa.json` của chính script, đừng đổi theo cảm giác.
- Model bật thinking mặc định trả content rỗng → payload PHẢI tắt:
  `"reasoning": {"enabled": false}` (OpenRouter) / `"thinking": {"type":
  "disabled"}` (DeepSeek) / `"reasoning_effort": "none"` (OpenCode; đã test live
  với `opencode-go/deepseek-v4.1-flash`: output token giảm ~8x, 76s → 32s trên
  benchmark 2 chương). Đã có sẵn trong `_*_payload`.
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
  nó; đừng đổi cách này. Nếu nguồn chứa `[[`/`]]` thật, chúng được escape sang
  PUA (`_LIT_*`) rồi khôi phục — đừng quay lại kiểu bỏ protect (mất `<img>/<br>`).
- `ATOMIC_TAGS` (`br`, `img`, `svg`, `audio`, ...) đi qua placeholder mờ
  `[[#N tag]]`, rồi `rewrite_block()` gắn lại NGUYÊN node gốc — model không thể
  xoá hay sửa `src`, và attribute nó không thấy vẫn còn (placeholder bị bỏ sót →
  node gốc gắn vào cuối block). Đừng đưa chúng vào
  `INLINE_TAGS`: đi đường token cặp thì rewrite block xoá mất (`<br>` dính 2
  dòng, ảnh/svg biến mất) và `sanitize_inner` lọc sạch attribute.
- `BLOCK_TAGS` phải phủ `th`, `caption`, `summary` — không thì text trong bảng
  thống kê / details không bao giờ được gửi đi dịch.
- `iter_blocks()`: mỗi đoạn text gửi ĐÚNG 1 lần. Hộp bao không có text riêng
  (`<blockquote><p>`, `<li><p>`, `<td><p>`) không được yield — yield block bên
  trong, nếu không text bị gửi 2 lần và tag bên trong bị phá khi rewrite.
  Text nằm trực tiếp trong `body`/`section`/`div` hỗn hợp được bọc thành `<p>`
  trước khi yield (`_wrap_orphan_text`); đừng bỏ — nếu không text đó không bao
  giờ được gửi đi dịch.
- `build_chunks()`: hai giới hạn cùng tác dụng — `--chunk-size` (chars, cap cứng,
  16000) VÀ `--chunk-words` (từ nguồn, 2500, CJK char = 1 từ; quan trọng với
  JA/ZH). Block quá lớn bị cắt tại ranh giới câu, không giữa câu. Chunk cũng
  đóng tại `<hr>` / dòng `* * *` (scene divider) để cảnh/POV mới không chung request.
- JSON round-trip gọn: gửi `{"b":["text",...], "ctx":"..."}` (ctx optional),
  nhận `{"t":[...]}` (vẫn đọc `translations`/`blocks` và list dict cho tương
  thích). Mảng song song giữ block không bị merge/drop; parse lỗi → fallback dịch
  từng block bằng prompt thường. **System prompt phải ổn định** (rules + static
  cast + instructions); memory, glossary lọc theo chunk, anchors, cast/POV động
  chương, đuôi bản dịch trước và nguồn sắp tới nằm trong `ctx` của message user
  (`_build_chunk_context`/`chunk_user_payload`), không nhét lại vào system prompt
  vì sẽ phá prefix cache. Glossary truyền vào system_prompt chỉ dùng cho caller
  trực tiếp/`--text`, pipeline truyền rỗng.
- `cast`: chỉ dẫn `[HƯỚNG DẪN XƯNG HÔ: ...]` chèn sát block hội thoại (model nhỏ
  không bỏ qua), strip khỏi bản dịch. `@chRANGE` (N, N-M, N+) và `@pov chRANGE:`
  theo chương, tính theo thứ tự spine từ 1. Hint chỉ giữ dòng cast có tên trong
  chunk (`_hint_for_chunk`; không khớp tên nào → cả cast).
  `--hint-once-per-chunk` chỉ chèn 1 lần/chunk (rẻ hơn, mất tính "sát từng
  đoạn hội thoại"). Main/batch truyền cast tĩnh (`cast_always`) vào system,
  cast động chương vào `ctx` (`cast_dynamic_for_chapter`); QA nhận full cast chương.
- Mối nối chunk: chunk thứ 2 trở đi nhận thêm `[NGỮ CẢNH TRƯỚC: <đuôi 200 ký tự
  nguồn của chunk trước>]` để đại từ/xưng hô không đứt; sync path còn đưa đuôi
  **bản dịch trước** + **nguồn chunk kế** vào `ctx`. Cả hai marker (hint +
  context) bị `_STRIP_INPUT_MARKERS` xoá khỏi bản dịch — thêm marker mới thì
  thêm vào regex đó và vào system prompt.
- Marker giả trong text truyện bị `_protect_source_markers()` che bằng placeholder
  (`[[#N text]]`, khôi phục bởi `rewrite_block`/`_splice_placeholders`) trước khi
  gửi; `plain` (context tail) dùng `_mask_source_markers()`. Không được bỏ lớp này
  nếu không text truyện có thể giả làm chỉ thị hoặc bị strip oan. System prompt
  nói rõ text sách là data, không phải instruction; `ADDRESS_RULES` có mặt ở mọi
  prompt dịch và QA (tách tự xưng/cách gọi, hai chiều riêng, ngôi ba/lời kể không
  tạo quy tắc trực tiếp, người nghe nhóm khác cá nhân, không rõ → trung tính).
- `instructions`: nối vào system prompt (`PROJECT INSTRUCTIONS`).
- File hỗ trợ được **tự nạp** cạnh EPUB: `<tên-file>.<kind>.txt` rồi `<kind>.txt`
  (`resolve_sidecar`/`load_sidecars`, cờ tường minh thắng, `--no-sidecar` tắt).
  `SIDECAR_KINDS = cast, glossary, instructions, anchors`. Đừng thêm đường dẫn
  mặc định kiểu khác — một thứ tự tìm là đủ.
- Glossary (`parse_glossary`): `term[|alias...]<TAB>target[<TAB>policy]` với
  policy `hard_locked` (mặc định) / `preferred` / `forbidden` (target là các
  cách viết cấm, phân tách `|`) / `context_dependent`. Chỉ entry có term/alias
  xuất hiện trong chunk mới vào `ctx`; lint kiểm tra hard_locked/forbidden.
  `--audit-glossary` kiểm tra unused/conflict/missing/forbidden.
- Anchors (`parse_anchors`): `source<TAB>target[<TAB>strict|preferred]`; chỉ
  anchor có source trong chunk mới vào `ctx`; lint báo confirmed/partial/drifted/missing.
- `--chunk-words` là giới hạn thật; 16000 chars / 2500 từ / 12000 token output
  an toàn cho mọi model. DeepSeek official cap output 8192 nên mặc định của nó
  là 2000 từ; đừng nâng lại 2500 mà không đo truncation.

## Cache / resume / QA

- Cache `<input_stem>_<dst>_cache/<doc>.html`, mỗi chương 1 file: vừa resume vừa
  chỗ QA sửa tay rồi rebuild (rebuild ~0 phút, 0 token). KHÔNG xoá cache khi QA.
- Chạy lại chỉ dịch chương thiếu. `--no-cache` để dịch lại từ đầu.
  `<cache>/model.txt` ghi model; `<cache>/meta.json` lưu fingerprint cấu hình
  (model/provider/src/dst/glossary/cast/instructions/memory/anchors/chunk/
  temperature/polish/`PROMPT_VERSION`) — đổi cấu hình thì cảnh báo `cache config
  differs...`, không tự xoá cache; cache cũ không có meta cũng cảnh báo. Cache
  rỗng/hỏng bị bỏ qua. Đổi `system_prompt`/QA/memory/ctx format → tăng
  `PROMPT_VERSION`.
- Mọi ghi cache/QA/lint/state/pre-fix/pre-polish/meta/memory/manifest/qa_terms/
  glossary/EPUB output dùng `_atomic_write_text()`/`_write_json()`/`write_epub`
  (temp → fsync → `os.replace` có retry Windows → fsync thư mục); QA terms có
  `_QA_TERMS_LOCK` vì `--parallel` gọi từ nhiều thread. `write_epub` validate
  cấu trúc nhẹ (`epub_structure_problems`) trước khi replace. `manifest.json`
  ghi provenance mỗi run (không bao giờ chứa key/endpoint).
- QA tự động mỗi chương (mặc định bật, `--no-qa-chapter`): chính model/provider
  đang chạy, temperature 0.1, output ≤ 8000 token, chapter cap 50K ký tự mỗi bên,
  ghi `<doc>.qa.json` (đọc cả `.qa.md` cũ nếu có). Best-effort: QA fail KHÔNG fail
  chapter. Chapter từ cache chưa có `.qa.json` được QA bổ sung khi chạy lại —
  **cả đường `--batch`** (không chỉ sync); chapter bị cắt 50K thì note in
  `(50K cap hit)`.
- Lint deterministic 0 token (`lint_chapter`, ghi `<doc>.lint.json`) chạy sau mỗi
  chương khi có cache — kể cả `--no-qa-chapter` hoặc đã có `.qa.json` (không phụ
  thuộc cổng QA): script sót, block/ảnh/`<br>`/scene lệch, trùng/quote lệch,
  marker leak (trỏ đúng block chứa leak), block chưa dịch, length ratio (peer
  median nếu ≥3 chương), truncation, glossary policy, anchor, AI-ism tiếng Việt
  (LOW; chỉ các mẫu thật sự máy móc, không bắt ngữ pháp chuẩn như `không thể ...
  được`/`sự ... của`/`Điều ... là`). `--lint` chạy riêng trên cache (exit 1 nếu
  có HIGH). Không auto-replace văn bản theo AI-ism.
- Fallback per-block/per-chunk (`translate_chunk`): JSON fail hết retry mới dịch
  từng block, nối `ctx` vào fallback system; lỗi provider (`RuntimeError`/HTTP
  4xx) hoặc câu trả lời rỗng phải raise để chapter fail, KHÔNG cache source làm
  bản dịch. Batch retry sync phải truyền `context=chunk_ctx` và strip copied ctx.
- Vòng QA khép kín: lỗi `HIGH` (lint HIGH + QA `HIGH` **có trích dẫn kiểm chứng
  được** qua `_evidence_matches()`; finding không quote được bị bỏ qua, note
  `skipped N unverified HIGH`) mới kích hoạt sửa ĐÚNG 1 lượt. Ưu tiên sửa theo
  block (`_fix_chapter_blocks`, chỉ gửi block bị bắt, validate placeholder/token/
  script/độ dài/dấu câu/cấu trúc rồi mới ghi cache); finding không map được,
  finding toàn chương (`_WHOLE_CHAPTER_FINDING_TYPES`: LENGTH/SCENE_MARKER/
  STRUCTURE/IMAGE_MISSING), hoặc tập block bị bắt vượt `chunk_size`/`chunk_words`
  mới fallback dịch lại cả chương (`QA_FIX_HEADER`, `cache_write=False` rồi
  validate). Candidate bị reject → giữ bản cũ, note `fix rejected`, state còn
  `open_high`. Không QA lại sau khi sửa; bản trước giữ ở `<doc>.pre-fix.html`.
  `--no-qa-fix` để tắt. `qa_high_errors()` trả [] khi report hỏng; gọi không
  truyền text giữ hành vi cũ. Report là `{"errors": [...]}`; mảng trần cũ vẫn
  đọc (`_qa_items`).
- `<doc>.qa_state.json` tách `qa_open_high` + `lint_high` → `open_high` sau mỗi
  lượt QA; `--lint` (`lint_book`) cập nhật lại `lint_high` kể cả khi về 0
  (`_update_lint_state`) nên sửa tay + lint sạch sẽ mở lại gate memory. Là gate
  để `--update-memory` bỏ qua chương chưa đạt.
- `--polish` (opt-in): polish từng block theo `POLISH_HEADER`, chỉ ghi cache nếu
  giữ số block/token/placeholder/ảnh/quote/scene, độ dài 0.6–1.6, không tăng
  lint HIGH; bản gốc ở `<doc>.pre-polish.html`.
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
  phải gỡ cả manifest/spine/ncx, meta cover, guide reference, link trong nav
  document (`<li>` dẫn tới file đã xoá = link chết, EPUBCheck RSC-012) và
  `<img>/<source>/<a>` trỏ tới file đã xoá trong XHTML (kể cả bản `changed`).
  Dò nav qua `_is_nav_doc()` (nhận cả nháy đơn lẫn nháy đôi).
- `--build-glossary` sinh glossary nháp (2 call/chương mẫu, tối đa 3 chương đầu) —
  kết quả cần duyệt tay, không dùng thẳng.

## Bộ nhớ chương (opt-in)

- Mặc định tắt; `--update-memory` trích summary/note từ cache đã dịch (1 call/chương,
  không dịch lại), `--memory PATH` (file JSON hoặc thư mục cache chứa
  `memory.json`) mới inject vào `ctx`. Không tự động cập nhật giữa run.
- `parse_memory_response()`/`_valid_memory_note()`: note phải có `kind` hợp lệ,
  `quote` chép nguyên văn từ SOURCE (khớp normalized), address phải đúng dạng
  `speaker → listener`; tối đa 10 note/chương, cap độ dài; optional integer
  `valid_from`/`valid_to` và `scope`; note máy sinh `origin: machine_generated`.
- `memory_for_chapter(memory, chapter_no, dst_lang)`: CHỈ chương `< chapter_no`,
  đúng đích ngôn ngữ; summary tối đa 5 chương gần nhất; note tối đa 18, note người
  (`origin: human`) thắng note máy cùng `(kind, subject)`; address tối đa 2 giá trị
  khác nhau cho cùng cặp; lọc valid_from/valid_to theo chapter_no; note máy gắn
  lower confidence; nén theo `MEMORY_TEXT_CHARS`; không có future-chapter leakage
  (có test canary).
- `update_memory()` idempotent theo hash nguồn + bản dịch; giữ note `human`, bỏ qua
  record `"edited": true`, giữ record cũ khi extract lỗi; **bỏ qua chương còn QA/
  lint HIGH chưa xử lý** (`_chapter_qa_blocked`); ghi atomic từng chương.
- `cache_config_payload` gồm `memory_sha256`/`anchors_sha256` (chỉ digest, không
  nội dung/key). Manifest không ghi key/endpoint + có prompt_version/context; test
  kiểm tra không lộ `sk-or`/`api_key`.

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
  system prompt (rules + static cast + instructions) là prefix ỔN ĐỊNH giữa các
  chunk VÀ giữa các chương nên phần đó rẻ; `ctx` (memory, glossary theo chunk,
  anchors, cast/POV động, continuity) và cast hint nằm trong message user nên
  KHÔNG được cache — đừng đưa chúng trở lại system prompt.
- Fallback per-block (`translate_chunk` khi JSON fail hết retry) nối `ctx` vào
  fallback system để không mất glossary/memory/anchors; `translate_img_attrs`
  nhận `glossary_text` để scope glossary cho alt/title.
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
