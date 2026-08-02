# OCR dev/eval scripts (KHÔNG phải pipeline chính thức)

Thư mục này gom các script **thăm dò / đo đạc / thử nghiệm** liên quan
module OCR, trước đây nằm rời rạc ngay tại `backend/` root gây rối. Đây là
code loại **Develop / Exploration** (xem tài liệu nội bộ "Kỹ thuật coding và
tổ chức code" — mục 6 "Develop code và implement code", mục 4.3 "Task loại C:
Exploration"): dùng để kiểm định giả thuyết, đo precision/recall/latency,
KHÔNG được import bởi `main.py` hay bất kỳ file nào trong `src/`.

Pipeline OCR chính thức (implement code) vẫn ở nguyên chỗ cũ, không đổi:
- `backend/src/ocr_extraction/` — logic post-correction, dictionary, bigram rerank
- `backend/scripts/ocr/` — entrypoint extract/index/search
- `backend/configs/ocr*.yaml` — config
- `backend/tests/test_ocr_*.py`, `backend/tests/test_post_ocr_correction.py` — test suite chính thức (pytest, không đụng tới)

## Danh sách file và mục đích

| File | Mục đích |
|---|---|
| `eval_post_correction.py` | Script chấm điểm chính thức (recall/FP) cho `post_ocr_correction`, đọc `ground_truth_log.csv`. Được nhắc tới trong `BAO_CAO_LEAD_2026-07-30.md`. |
| `eval_bigram_autocorrect_precision.py` | Đo precision candidate do bigram_rerank đề xuất. |
| `build_confusion_matrix.py` | Rút confusion matrix (cặp ký tự OCR hay nhầm) từ ground truth. |
| `classify_error_types.py` | Phân loại các dòng `real_word_error*` thành nhóm lỗi. |
| `build_frequency_table.py` | Build bảng tần suất từ tiếng Việt từ corpus binhvq (chạy trên máy có mạng thật, không chạy được trong sandbox). |
| `profile_post_correction.py` | Profile hiệu năng `correct_text()` trên dữ liệu OCR thật (1 video). |
| `test_diacritic_restoration.py` | Test candidate generation khôi phục dấu (nhóm lỗi "sai dấu"). |
| `test_diacritic_bigram_rerank.py` | Test rerank bằng bigram trong phạm vi hẹp (candidate cùng skeleton). |
| `test_diacritic_fp_check.py` | Đo false-positive của hướng khôi phục dấu + bigram rerank. |
| `test_diacritic_strict_threshold.py` | Lặp lại đo precision/FP với đúng ngưỡng production (`MIN_CANDIDATE_COUNT`, `MIN_RATIO`). |
| `test_diacritic_true_recall.py` | Đo recall thật (đúng vị trí token) của `diacritic_autocorrect`. |
| `test_phobert_context.py` | Thử nghiệm PhoBERT làm tín hiệu ngữ cảnh thay/bổ sung bigram_rerank. |
| `test_motion_blur.py` | Mô phỏng motion-blur, đo confidence VietOCR rớt bao nhiêu — **phải chạy trên máy Windows thật** (cần GPU/PaddleOCR/VietOCR, sandbox không có). |
| `tune_diacritic_threshold.py` | Grid-search `MIN_CANDIDATE_COUNT`/`MIN_RATIO` cho `diacritic_restoration.py` trên 42 cặp nhóm 1 + 55 dòng correct — dùng để đo trade-off recall/FP trước khi đổi ngưỡng production. |
| `results_log.csv` | **Không phải script** — bảng log kết quả (recall/precision/FP...) của mọi thí nghiệm đã chạy, xem mục riêng bên dưới. |

Chi tiết đầy đủ hơn (số liệu, quyết định, lịch sử — dạng văn xuôi, đầy đủ ngữ
cảnh/lý do) xem `backend/TIEN_DO_OCR.md` và `backend/BAO_CAO_LEAD_2026-07-30.md`.
`results_log.csv` bên dưới là bản TÓM TẮT DẠNG BẢNG của cùng dữ liệu đó, để
so sánh nhanh giữa các version — không thay thế TIEN_DO_OCR.md, chỉ bổ sung.

## `results_log.csv` — so sánh version nhanh

Mỗi dòng là 1 phép đo (`metric_name`/`metric_value`) của 1 thí nghiệm
(`experiment_id`) tại 1 thời điểm — 1 thí nghiệm có thể có nhiều dòng (vd
vừa đo `recall` vừa đo `fp_rows_pct`). Cột `adopted_in_production` đánh dấu
config nào đang thực sự chạy trong `src/ocr_extraction/` tại thời điểm ghi
log (CHỈ đúng tại thời điểm đó — khi đổi production, phải thêm dòng MỚI
cho config mới, KHÔNG sửa lại dòng cũ, để giữ lịch sử).

Mở nhanh bằng lệnh (hoặc mở trong Excel/Google Sheets):
```
python3 -c "import csv; [print(r) for r in csv.DictReader(open('dev/ocr_eval/results_log.csv', encoding='utf-8'))]"
```

**Khi có thí nghiệm mới, thêm 1 dòng MỚI vào cuối file** (không sửa dòng
cũ) theo đúng 10 cột đã có. Nếu 1 thí nghiệm đo nhiều chỉ số, thêm nhiều
dòng cùng `experiment_id`, khác `metric_name`. Ví dụ khi đổi ngưỡng
`diacritic_restoration` lần nữa:
```
2026-08-05,diacritic_threshold_vX,diacritic_restoration.py,"MIN_CANDIDATE_COUNT=... MIN_RATIO=...",42 cap nhom 1,recall_true,XX.X,42,yes,"ly do doi"
```

## Cách chạy

Tất cả script đều tự tính path tuyệt đối từ `Path(__file__)` (không phụ
thuộc thư mục đang đứng), **trừ `test_motion_blur.py`** — script này đọc
`configs/ocr_extraction.yaml` theo đường dẫn tương đối, nên bắt buộc chạy
với cwd = `backend/`:

```
cd backend
python dev/ocr_eval/eval_post_correction.py
python dev/ocr_eval/test_motion_blur.py   # riêng file này cần cwd=backend/
```

## Data liên quan (không di chuyển, quá nặng để chép)

- `event-retrieval-system/data/processed/keyframes_test_diverse_tuned/ground_truth_log.csv` — ground truth OCR dùng bởi hầu hết script eval ở đây.
- `backend/binhvq_news_corpus.csv` (8.2GB) — corpus gốc, hiện KHÔNG được script nào ở đây đọc trực tiếp (`build_frequency_table.py` stream từ HuggingFace, không đọc file local này). Giữ lại chỉ để tham khảo/tải lại nếu cần — xem `TIEN_DO_OCR.md`.
- `backend/src/ocr_extraction/pipeline/vi_bigram_freq.tsv` — bảng bigram dùng bởi cả pipeline chính thức lẫn `profile_post_correction.py` (bản trùng ở `backend/` root đã bị xoá 2026-07-31, đây là bản duy nhất còn lại).
