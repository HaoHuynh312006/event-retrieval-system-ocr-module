# event-retrieval-system-ocr-module

Bản tách riêng của module OCR (post-correction, dictionary, bigram rerank,
diacritic restoration, watermark filtering...) từ repo chung
`event-retrieval-system` — tạo ngày 2026-08-02 vì code OCR chưa từng được
commit vào repo chung (chỉ `src/ocr_extraction/__init__.py` và
`extract_ocr.py` được track ở đó). Mục đích: có lịch sử git RIÊNG cho module
OCR để so sánh/rollback version mà không đụng vào repo chung của nhóm.

## Cấu trúc

```
src/ocr_extraction/     -- pipeline chính thức (dictionary, post-correction,
                            bigram rerank, diacritic restoration, watermark)
dev/ocr_eval/           -- script thăm dò/đo đạc (KHÔNG phải pipeline chính
                            thức) + results_log.csv (bảng so sánh số liệu
                            qua các version)
tests/                  -- test suite pytest cho OCR
configs/                -- ocr.yaml, ocr_extraction.yaml
scripts/ocr/            -- entrypoint extract/index/search
docs/                   -- TIEN_DO_OCR.md (nhật ký tiến độ chi tiết),
                            BAO_CAO_LEAD_2026-07-30.md, HUONG_DAN_OCR_POST_CORRECTION.md
requirements.txt        -- copy nguyên từ backend/requirements.txt (project
                            gốc, KHÔNG lọc riêng dependency của OCR -- có thể
                            dư dependency của module khác)
```

## Lưu ý quan trọng — phụ thuộc vào repo gốc

Một số script trong `dev/ocr_eval/` (vd `eval_post_correction.py`,
`tune_diacritic_threshold.py`) đọc ground truth tại
`../../data/processed/keyframes_test_diverse_tuned/ground_truth_log.csv`
(tính từ vị trí file, đi lên 3 cấp) — đường dẫn này chỉ đúng nếu thư mục
này được đặt NGAY BÊN CẠNH `backend/` trong repo `event-retrieval-system`
gốc (đúng vị trí lúc tạo). Nếu clone thư mục này ra một chỗ độc lập hoàn
toàn (không còn `event-retrieval-system/data/` ở trên), các script đó sẽ
không tìm thấy ground truth — cần copy thêm `data/processed/keyframes_test_diverse_tuned/`
từ repo gốc nếu muốn chạy lại eval.

`src/ocr_extraction/` tự nó (dùng cho pipeline production thật, không phải
riêng eval) không phụ thuộc vị trí ngoài — chỉ cần đúng cấu trúc thư mục nội
bộ (`vi_wordlist.txt`, `vi_word_freq_full.tsv`, `vi_bigram_freq.tsv`,
`vi-DauCu.dic/aff`, `vi-DauMoi.dic/aff` đều nằm sẵn trong
`src/ocr_extraction/pipeline/`).

## Lịch sử version

Xem `dev/ocr_eval/results_log.csv` để so sánh số liệu (recall/precision/FP)
giữa các version, và dùng `git log` của repo này để xem lịch sử code từ
2026-08-02 trở đi (code trước ngày đó không có lịch sử git, chỉ có ghi chép
văn xuôi trong `docs/TIEN_DO_OCR.md`).
