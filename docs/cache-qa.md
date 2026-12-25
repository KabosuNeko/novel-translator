# Cache, resume, QA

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
  `--no-qa-fix` để tắt. `qa_high_errors()` trả [] khi report hỏng (JSON hỏng không
  được ghi thành `.qa.json`, lần chạy sau review lại); gọi không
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
  từ trang TOC đã dịch (khớp số chương); không khớp thì "Chapter N: X"/"第N章 X" →
  "Chương N: X", X giữ tiếng gốc. `dc:title`/`docTitle` chỉ đổi "Volume N"/
  "第N巻" → "Tập N" — tên series không bao giờ bị viết lại.
- `--strip-publisher` (mặc định TẮT) xoá trang + ảnh NXB theo từ khóa basename;
  phải gỡ cả manifest/spine/ncx, meta cover, guide reference, link trong nav
  document (`<li>` dẫn tới file đã xoá = link chết, EPUBCheck RSC-012) và
  `<img>/<source>/<a>` trỏ tới file đã xoá trong XHTML (kể cả bản `changed`).
  Dò nav qua `_is_nav_doc()` (nhận cả nháy đơn lẫn nháy đôi).
- `--build-glossary` sinh glossary nháp (2 call/chương mẫu, tối đa 3 chương đầu) —
  kết quả cần duyệt tay, không dùng thẳng.
