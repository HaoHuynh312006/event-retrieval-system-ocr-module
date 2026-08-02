# Báo cáo module OCR — phản hồi các điểm lead nêu (2026-07-30)

Trả lời theo đúng thứ tự các ý lead đã phản hồi khi test module.

## 1. "Có code chấm điểm không?"

Trước hôm nay: **không có**. Các con số recall/false-positive từng báo cáo (vd 68.9% recall của
bigram re-rank) được tính thủ công một lần, không ai chạy lại kiểm chứng được.

Đã viết `eval_post_correction.py` (đọc `ground_truth_log.csv`, chạy lại đúng pipeline production).
Chạy được ngay, không phụ thuộc GPU/model OCR. Kết quả trên 304 dòng ground truth hiện có:

| Nhóm | Chỉ số | Kết quả |
|---|---|---|
| `real_word_error*` (90 dòng — từ đúng nhưng sai ngữ cảnh) | Bigram gắn cờ nghi vấn đúng | 67/90 = **74.4%** |
| `real_word_error*` (90 dòng) | Tự động sửa được (dict_suggest) | 0/90 = **0%** |
| `correct` (78 dòng — câu vốn đúng) | Bị gắn cờ nghi vấn oan | 25/78 = 32.1%* |
| `correct` (78 dòng) | Bị sửa sai (over-correction) | 0/78 = **0%** (sau khi sửa mục 3) |

\* con số này có 1 dòng ground truth khả nghi bị gán nhãn sai (`L27_V005/152` "bài biển" — bigram
gắn cờ "bài"→"bãi" có vẻ ĐÚNG, không phải false positive), cần rà lại nhãn CSV trước khi tin tuyệt đối
con số 32.1%.

## 2-4. Bug tiếng Việt do nhận dạng cũ (PaddleOCR recognizer)

Xác nhận đúng như lead nói: file JSON cũ gửi lead dùng `recognizer: "paddleocr"` (rec model gốc,
không hỗ trợ tiếng Việt), không phải lỗi post-correction. Config hiện tại đã là
`recognizer: "vietocr"` — đúng bản lead tự test lại và thấy ổn.

## 5-6. "Post_ocr chỉ giải quyết được phần nhỏ, lúc đúng lúc sai"

Có 2 nguyên nhân cụ thể, đã xử lý:

**(a) Giới hạn thiết kế (không phải bug)** — số liệu ở mục 1 cho thấy rõ: cơ chế hiện tại (bigram
re-rank) **CHỈ gắn nhãn nghi vấn để người review**, không tự sửa text. Với lớp lỗi `real_word_error`
(từ đúng nhưng sai ngữ cảnh, vd OCR đọc "mất" thay vì "mắt"), tỷ lệ tự sửa hiện tại đúng là 0% — đây
là quyết định thiết kế cũ (ưu tiên không sửa sai hơn là sửa liều), không phải lỗi phát sinh.

**(b) Bug thật, đã tìm ra và sửa** — post-correction có lúc SỬA SAI cả câu đang đúng. Ví dụ cụ thể tái
lập được: "TOUR" (đúng, từ mượn phổ biến trong tin du lịch) bị sửa thành "tout" (vô nghĩa). Nguyên
nhân: wordlist tiếng Việt không có từ mượn tiếng Anh, nên bất kỳ từ nào không khớp từ điển đều bị coi
là lỗi chính tả cần sửa. Test thêm thấy đây là lỗi hệ thống, ảnh hưởng nhiều từ mượn thông dụng khác
(show→shop, live→lie, hot→hoạt, check→chức, note→nghe, gold→golf, style→etylen, fan→an, clip→elip,
trend→treng). **Đã sửa**: thêm whitelist từ mượn tiếng Anh (`ENGLISH_LOANWORD_WHITELIST` trong
`regex_rules.py`), xác nhận lại bằng test thật — các từ trên giờ giữ nguyên, không còn bị sửa sai.
Whitelist hiện là tập khởi điểm, sẽ mở rộng khi có data thật.

## Phát hiện thêm (ngoài phạm vi câu hỏi lead, nhưng quan trọng)

**Rủi ro hiệu năng**: khi tìm nguyên nhân trên, phát hiện 1 token dài kiểu số điện thoại dính liền có
thể làm việc sửa chính tả mất **23 giây riêng nó** (bug thuật toán, không liên quan Hunspell đã biết
trước đây). Đã sửa, giảm xuống 0.03 giây. Không ảnh hưởng kết quả, chỉ ảnh hưởng tốc độ chạy full
dataset.

**Rủi ro với video hành trình (rung máy)**: test giả lập motion-blur trên 18 keyframe (3.939 phép so
sánh box) cho kết quả:

| Mức blur | Confidence trung bình | % box bị `confidence_reject` xóa oan |
|---|---|---|
| nhẹ | 0.573 → 0.370 | 38.7% |
| vừa | 0.573 → 0.274 | 55.8% |
| nặng | 0.573 → 0.238 | 55.3% |

Ngay cả rung nhẹ cũng làm mất oan gần 2/5 số box text đọc được bình thường; rung vừa/nặng mất hơn một
nửa. Đây là tham số nội bộ module OCR (không đổi schema output), nên nhóm OCR đã tự quyết định luôn
thay vì chờ duyệt: **giữ nguyên ngưỡng 0.25** (chưa có data video hành trình thật để tune đúng, đổi mù
rủi ro mở lại cửa cho rác Nhóm 1 mà ngưỡng này đang chặn), và **thêm cảnh báo tự động** — pipeline giờ
tự log warning khi 1 video có ≥30% box bị loại (dấu hiệu rung/mờ nặng), thay vì im lặng như trước. Sẽ
tune lại ngưỡng dựa trên dữ liệu cảnh báo thực tế khi có video hành trình thật. Báo để lead nắm, không
cần duyệt trước.

## Việc thật sự cần lead xác nhận

- **`save_confidences: true`** đã thật sự được duyệt chưa (đã hỏi từ 07-19, chưa thấy phản hồi rõ) —
  mục này ĐỔI SCHEMA output JSON (`[boxes, texts]` → `[boxes, texts, confidences]`), ảnh hưởng
  code dùng chung với module khác (`indexing_pipeline.py`/`schemas.py`), nên đây là điểm thật sự cần
  lead xác nhận, không phải quyết định nội bộ module OCR.

## Việc nội bộ OCR sẽ tự làm tiếp (không cần lead)

- Rà lại nhãn "correct" nghi sai trong `ground_truth_log.csv`.
- Mở rộng `ENGLISH_LOANWORD_WHITELIST` khi gặp từ mượn mới trong data thật.
