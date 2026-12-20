# Provider và vận hành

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
