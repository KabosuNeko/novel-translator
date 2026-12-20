# CSS layout đọc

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
