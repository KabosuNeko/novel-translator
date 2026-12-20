# Bộ nhớ chương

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
