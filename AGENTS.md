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

## Đọc trước khi sửa

Chỉ mở file khi việc đang làm chạm tới phần đó.

|Sắp sửa|Đọc trước|
|---|---|
|Provider, model default, payload, key, `--batch`, accounting|[docs/providers.md](docs/providers.md)|
|Cache, resume, QA, lint, vòng sửa lỗi, polish, TOC/metadata, `--strip-publisher`|[docs/cache-qa.md](docs/cache-qa.md)|
|`--memory`, `--update-memory`|[docs/memory.md](docs/memory.md)|
|`READING_CSS`, layout dọc, `--apply-css`|[docs/reading-css.md](docs/reading-css.md)|

Luôn đúng, kể cả khi không mở file nào ở trên:

- KHÔNG failover giữa backend.
- KHÔNG xoá cache khi QA; mọi ghi file đi qua `_atomic_write_text()`/`_write_json()`/`write_epub`.
- Đổi `system_prompt`/QA/memory/ctx format → tăng `PROMPT_VERSION`.
- Đường sync và `--batch` dùng chung hàm, đừng fork logic.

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

Đổi model default, `system_prompt`, `ADDRESS_RULES` hoặc sampling param thì đo bằng
model thật, trước và sau (tốn token, cần key, không chạy trong CI):

```bash
.venv/bin/python tests/eval_model.py --provider opencode-go --runs 3
```
