# Hướng dẫn sử dụng module OCR Post-Correction

**Ngày viết:** 2026-07-22 — **cập nhật lần cuối: 2026-07-25**
**Phạm vi:** CHỈ phần post-correction (Bước 3 hậu xử lý). Muốn xem tiến độ/trạng thái toàn bộ
module OCR (extraction, repetition_guard, confidence_reject, GPU, ES indexing...) thì xem
`TIEN_DO_OCR.md` — file đó đã gộp lại toàn bộ các `HANDOFF*.md` cũ, không cần đọc file cũ nữa.
**Đọc kèm:** `ocr_post_correction_plan.md` (thiết kế gốc) + `ocr_post_correction_plan_addendum.md` (chỉnh sửa sau khi đối chiếu paper + data thật)

> **Nếu bạn đang đọc file này từ 1 bản zip gửi để review** (không phải trực tiếp trong repo máy
> tác giả): xem `README_HANDOFF.md` ở thư mục gốc của zip trước — file đó giải thích cấu trúc thư
> mục, việc gì đã xong/còn thiếu cần quyết định, và cách map lại vào repo thật.

## 1. Module này làm gì

Sau khi `extract_ocr.py` chạy PaddleOCR (detect) + VietOCR (recognize) ra text thô, có 3 bước hậu xử lý chạy tuần tự trong `_postprocess()`:

1. **repetition_guard** (Nhóm 2) — lọc chuỗi bị "kẹt lặp" kiểu "thu thu thu...".
2. **confidence_reject** (Nhóm 1 cực thấp) — lọc box có confidence quá thấp (chữ nát/bản đồ).
3. **post_correction** (Nhóm 3) — sửa chính tả:
   - **Bước 0.5 — whitelist tên riêng (MỚI 2026-07-25):** token khớp `PLACENAME_MAP`/
     `BRAND_WHITELIST` (địa danh tỉnh/thành cũ-mới sau sáp nhập, thương hiệu quốc tế) được giữ
     NGUYÊN VĂN 100%, bỏ qua toàn bộ các luồng bên dưới (kể cả bigram re-rank). Xem
     `regex_rules.find_proper_noun_spans()`.
   - **Luồng 1 (dictionary):** tra từ điển, sửa lỗi chính tả đơn (vd "hoc" → "học").
   - **Luồng 2 (domain_vocab):** nhận diện tên riêng/tên chương trình lặp lại nhiều video (không có trong từ điển chuẩn nhưng vẫn đúng).
   - **Luồng 3 (regex):** số, ngày giờ, tiền tệ, acronym (VTV, UBND...).
   - **Bigram re-rank (2026-07-24, đánh giá lại 07-25):** overlay chạy SAU 4 bước resolver — gắn nhãn nghi vấn cho các từ đã "đúng chính tả" (qua Luồng 1) nhưng có thể sai NGỮ CẢNH (real-word error, xem mục 5b). Xem `bigram_rerank.py`.

## 2. Cấu trúc file

```
src/ocr_extraction/pipeline/
    extract_ocr.py              # pipeline chính, đã nối post_correction + bigram re-rank vào
    repetition_guard.py         # Nhóm 2
    regex_rules.py               # Luồng 3
    domain_vocab.py               # Luồng 2 (có CLI build ở cuối file)
    post_ocr_correction.py        # Resolver gộp cả 3 luồng + overlay bigram re-rank
    viet_dictionary.py            # Luồng 1 (3 lựa chọn: Lexicon/Hunspell/Combined)
    bigram_rerank.py              # MỚI 2026-07-24 — overlay bigram re-rank (chỉ cảnh báo)
    regex_rules.py                 # Luồng 3 + PLACENAME_MAP/BRAND_WHITELIST + find_proper_noun_spans()
                                   #   (MỚI 2026-07-25 — whitelist tên riêng, xem mục 1 Bước 0.5)

    # Data bắt buộc nằm CÙNG thư mục này (code tự tìm bằng đường dẫn tương đối):
    vi_wordlist.txt               # Viet74K + hunspell-vi đã gộp (74,165 từ). XÁC NHẬN 2026-07-24:
                                   # hunspell-vi (vi-DauCu/vi-DauMoi) là wordlist PHẲNG, không có
                                   # SFX/PFX affix rule nào (tiếng Việt không biến hình từ) — file
                                   # này đã là bản gộp ĐẦY ĐỦ, không có phần "ẩn" nào cần expand
                                   # thêm. Không cần sinh lại/merge lại nữa.
    vi_word_freq_full.tsv         # tần suất UNIGRAM 1.5 triệu từ, từ binhvq/news-corpus (MIT)
    vi_bigram_freq.tsv            # MỚI 2026-07-24 — tần suất BIGRAM (1,646,306 cặp), từ 3.2 triệu
                                   # câu đầu của binhvq/news-corpus (~16.5% của 19.36 triệu câu đầy
                                   # đủ — xem mục 5b để biết lý do không dùng full corpus).
    vi-DauCu.dic / vi-DauCu.aff   # hunspell-vi kiểu đặt dấu 1, GPL-2.0 (lead đã duyệt)
    vi-DauMoi.dic / vi-DauMoi.aff # hunspell-vi kiểu đặt dấu 2, GPL-2.0 (lead đã duyệt)
                                   # KHÔNG dùng ở runtime (dictionary: "merged", xem mục 5) — chỉ
                                   # cần nếu đổi sang "hunspell"/"combined". LƯU Ý (07-24): các file
                                   # này CÓ THỂ KHÔNG CÓ SẴN trên máy bạn (đã xác nhận thiếu trong
                                   # 1 lần kiểm tra) — nếu đổi dictionary_kind sang "hunspell"/
                                   # "combined" mà thiếu file, pipeline sẽ raise FileNotFoundError
                                   # NGAY lúc khởi tạo (đúng thiết kế fail-fast).

configs/
    ocr_extraction.yaml          # có thêm mục postprocess.post_correction_config + postprocess.domain_vocab
                                   # post_correction_config.bigram_table_path (TÙY CHỌN, mặc định
                                   # tự tìm vi_bigram_freq.tsv cùng thư mục pipeline/)
```

## 3. Cài đặt

```
pip install spylls        # CHỈ cần nếu dùng dictionary: "hunspell" hoặc "combined" (không khuyến nghị, xem mục 5)
pip install pyyaml        # thường đã có sẵn, cần cho phần đọc config
```

## 4. Chạy từ đầu tới cuối (2 giai đoạn — QUAN TRỌNG, không gộp làm 1)

Tất cả lệnh chạy từ thư mục `backend/` (không phải thư mục gốc repo):

```
cd C:\Users\ASUS\event-retrieval-system\backend
```

### Giai đoạn 1 — build domain_vocab

Trong `configs/ocr_extraction.yaml`, để `postprocess.post_correction: false`.

```
python -m scripts.ocr.extract.run
python -m src.ocr_extraction.pipeline.domain_vocab --config configs/ocr_extraction.yaml
```

**Vì sao phải tách riêng, không bật `post_correction: true` ngay từ đầu:** lúc này `domain_vocab.json` chưa tồn tại, và quan trọng hơn — nếu bật sớm, luồng 1 (dictionary) có thể "sửa nhầm" chính các tên riêng/tên chương trình mà domain_vocab đang cố nhận diện, làm hỏng mục đích của luồng 2 (vốn phải học từ text OCR gốc, chưa bị luồng 1 động vào).

**CẬP NHẬT (2026-07-24 tối):** `domain_vocab.json` đã được rebuild đúng path
(`data/processed/domain_vocab.json`, 1.186 từ, từ 30 video thật) — Luồng 2 đang hoạt động thật.
Nếu sau này pipeline chạy trên dataset khác/lớn hơn, cần build lại bằng lệnh mục "Giai đoạn 1" bên
trên. Nếu file không có đúng path, pipeline vẫn chạy được (fallback về set rỗng, có log warning)
nhưng Luồng 2 coi như tắt.

### Giai đoạn 2 — chạy thật với đủ 3 luồng + bigram re-rank

Đổi `postprocess.post_correction: true` trong yaml (đã có `domain_vocab_path` trỏ đúng file build ở Giai đoạn 1), rồi chạy lại:

```
python -m scripts.ocr.extract.run
```

Bigram re-rank tự động bật nếu tìm thấy `vi_bigram_freq.tsv` cùng thư mục — không cần cấu hình gì
thêm. Nếu không tìm thấy file, tính năng tự tắt (có log warning), hành vi giống hệt trước khi có
tính năng này.

Lưu ý `skip_existing` trong config: nếu để `false` (như mặc định hiện tại), Giai đoạn 2 sẽ tính toán lại từ đầu, JSON của Giai đoạn 1 sẽ bị ghi đè bằng bản đã sửa chính tả (đúng ý muốn). Nếu để `true`, Giai đoạn 2 sẽ bỏ qua video đã có JSON — tức là bỏ qua luôn post_correction cho các video đó, không nên bật `true` khi chuyển giai đoạn.

## 5. Cấu hình `post_correction_config.dictionary`

| Giá trị | Ý nghĩa | Cần cài thêm gì |
|---|---|---|
| `"lexicon"` / `"merged"` (khuyến nghị, dùng cho lần chạy thật) | Đọc `vi_wordlist.txt` — bản gộp Viet74K + hunspell-vi (74,165 từ), đã xác nhận đầy đủ (xem mục 2). 2 tên value tương đương nhau, `"merged"` rõ nghĩa hơn. | Không cần gì thêm |
| `"hunspell"` | Chỉ dùng hunspell-vi thật qua spylls — **CHẬM, không khuyến nghị** cho full dataset | `pip install spylls` + 4 file `.dic`/`.aff` (có thể chưa có sẵn, xem mục 2) |
| `"combined"` | Gộp runtime cả 2 qua spylls — **CHẬM NHẤT, đã xác nhận treo hàng chục phút/video, KHÔNG dùng cho lần chạy thật** | `pip install spylls` + 4 file `.dic`/`.aff` |

## 5b. Bigram re-rank (MỚI 2026-07-24)

**Vấn đề giải quyết:** Luồng 1 (dictionary) chỉ biết "từ này có tồn tại không" (unigram) — với
**real-word error** (OCR đọc sai nhưng ra 1 từ tiếng Việt KHÁC vẫn hợp lệ, vd "Bình"→"thể",
"Mắt"→"Mát") thì cả từ đúng lẫn từ sai đều "tồn tại", Luồng 1 không có cách nào phát hiện.

**Cơ chế:** dùng bảng tần suất cặp-từ (`vi_bigram_freq.tsv`, xem mục 2) để kiểm tra 1 từ đã pass
Luồng 1 có "hợp" với từ trước/sau nó không. Nếu có 1 từ gần nó (1 edit-distance) hợp ngữ cảnh hơn
HẲN (vượt ngưỡng tuyệt đối lẫn tỉ lệ), gắn nhãn nghi vấn. Token đã khớp whitelist tên riêng (Bước
0.5 ở mục 1) hoặc không có `source == "dict_exact"` sẽ KHÔNG đi qua bước này.

**QUAN TRỌNG:** tính năng này **CHỈ CẢNH BÁO, KHÔNG TỰ SỬA** — `corrected`/text output không đổi
gì cả, chỉ có `CorrectionResult.action="uncertain"`, `source="bigram_flagged"`,
`suggested=<candidate>` được set thêm, dành cho việc log/review sau này (vd audit thủ công, hoặc
làm dữ liệu train cho bước tự động sửa sau khi có đủ ground truth).

**Kết quả đánh giá (CẬP NHẬT 2026-07-25, trên `ground_truth_log.csv` 304 dòng — số cũ 55%/1.7% đo
trên mẫu nhỏ 192 dòng ngày 07-24 đã lỗi thời, xem `TIEN_DO_OCR.md` để biết chi tiết):**
- **Recall: 62/90 (68.9%)** real-word-error được flag đúng vị trí — tăng so với số cũ.
- **FP thật: ~9-10/78 (~12-13%)** — cao hơn nhiều so với ước tính cũ (1.7%). Nguyên nhân: từ vựng
  địa phương/phương ngữ (vd "vàm") và tên riêng/danh từ chuyên biệt hiếm gặp trong corpus tin tức
  tổng quát dùng build bảng bigram, nên bằng chứng ngữ cảnh của chúng gần 0 và dễ bị nghi oan.
- **Đã thử giảm FP bằng cách loại token khớp `domain_vocab` khỏi phạm vi bigram re-rank — THẤT BẠI,
  ĐÃ REVERT** (recall rớt 68.9%→32.2%, vì `domain_vocab.json` bị nhiễm chính các lỗi OCR hệ thống
  lặp lại — vd "mất" sai lặp 7 lần từ logo "ĐÔI MẮT MEKONG" trong khi "mắt" đúng có 0 lần). Xem
  comment cảnh báo chi tiết trong `post_ocr_correction.py`, KHÔNG thử lại hướng này mà không đọc.
- **Kết luận: CHƯA NÊN nới ngưỡng sang tự động sửa** — FP thật ~12-13% là rủi ro cao hơn ước tính
  ban đầu. Hướng thử tiếp theo (chưa làm): bổ sung corpus địa phương (báo/tài liệu miền Tây) vào
  bảng bigram, hoặc phát hiện cặp từ gần giống nhau trong domain_vocab có tần suất lệch bất thường
  (nghi biến thể lỗi OCR, tương tự cách `watermark_vocab.py` tìm biến thể HTV/HTM/HUV).

**Muốn lấy danh sách các nghi vấn để review thủ công:** gọi `correct_text()` (không phải qua
`extract_ocr.py._postprocess()` vốn chỉ lấy `corrected`, bỏ qua `results`), lọc
`results` theo `r.source == "bigram_flagged"`.

## 5c. Whitelist tên riêng — `PLACENAME_MAP` / `BRAND_WHITELIST` (MỚI 2026-07-25)

**Vấn đề giải quyết:** địa danh (vd "Bình Dương") hay thương hiệu quốc tế (vd "Ajinomoto") có thể
bị Luồng 1/2/bigram sửa nhầm vì trông giống 1 từ/cụm khác phổ biến hơn trong tiếng Việt.

**Cơ chế (`regex_rules.find_proper_noun_spans()`):** quét câu, tìm cụm token (ưu tiên cụm dài nhất
trước) khớp CHÍNH XÁC (không phân biệt hoa/thường) với 1 entry trong `PLACENAME_MAP` (26 mapping
tên tỉnh/thành cũ→mới sau sáp nhập — dùng CẢ 2 chiều làm whitelist, KHÔNG tự đổi cũ→mới trong text)
hoặc `BRAND_WHITELIST` (77 thương hiệu). Token khớp được gán `source="proper_noun_whitelist"`, giữ
nguyên 100%, bỏ qua toàn bộ resolver + bigram re-rank cho vị trí đó.

**Quyết định phạm vi (an toàn, đã thống nhất):** CHỈ dùng 2 danh sách này để LOẠI token khỏi các
luồng sửa lỗi khác — KHÔNG dùng để tự động đổi tên tỉnh/thành cũ thành mới trong text (việc đổi ý
nghĩa gốc của video không thuộc phạm vi post-correction).

## 6. Giới hạn đã biết (đọc trước khi thắc mắc "sao sửa sai")

- **Real-syllable/real-word error chỉ được CẢNH BÁO, không tự sửa** (xem mục 5b) — FP thật đo được
  ~12-13% (cập nhật 07-25, mẫu 304 dòng) nên CHƯA nên tự động sửa; nếu muốn bật, cần giảm FP trước
  (xem hướng đề xuất ở mục 5b) rồi mới tính chuyện nới ngưỡng `MIN_CANDIDATE_COUNT`/`MIN_RATIO`.
- **`domain_vocab` với `floor` thấp có thể lẫn lỗi OCR hệ thống** (lỗi lặp lại giống hệt nhau qua
  vài video do cùng nguồn/font) — đã CÓ BẰNG CHỨNG CỤ THỂ xác nhận rủi ro này (07-25: "mất"/"ghiên"/
  "khoe" là các lỗi OCR lặp lại nằm sẵn trong domain_vocab, xem mục 5b) — floor=3 KHÔNG đủ để lọc
  hết, chưa có giải pháp triệt để.
- **Bảng bigram chỉ dựa trên ~16.5% corpus tin tức** (3.2/19.36 triệu câu) — từ địa phương/phương
  ngữ (vd "vàm") và tên riêng/danh từ chuyên biệt hiếm gặp trong domain tin tức có bằng chứng ngữ
  cảnh yếu giả tạo, đây là nguyên nhân chính của FP thật ~12-13% nói trên (không phải hiếm gặp như
  ước tính ban đầu 07-24).
- **Whitelist tên riêng (mục 5c) chỉ bảo vệ token khớp CHÍNH XÁC** `PLACENAME_MAP`/`BRAND_WHITELIST`
  — tên riêng/địa danh KHÁC không nằm trong 2 danh sách này vẫn có thể bị sửa nhầm như trước.
- **Chưa test trên pipeline Paddle/VietOCR full dataset production thật** — data hiện tại toàn bộ
  là data năm ngoái (dùng để test cơ chế hệ thống nói chung), data 2026 thật chưa có.

## 7. Việc còn treo (chưa làm, không phải bug)

Xem mục "Việc còn treo" cuối `TIEN_DO_OCR.md` — danh sách đầy đủ và cập nhật hơn danh sách ở đây.
Tóm tắt phần liên quan trực tiếp tới post-correction:
- Giảm FP thật của bigram re-rank (~12-13%) trước khi tính chuyện nới ngưỡng tự động sửa — hướng
  loại-domain_vocab đã thử và thất bại (xem mục 5b), còn lại: bổ sung corpus địa phương vào bảng
  bigram, hoặc lọc domain_vocab kiểu watermark_vocab.
- Test full dataset production thật (data 2026) khi có.
- Xác nhận với leader `save_confidences: true` đã được duyệt chính thức chưa.
- (Đã xong, không cần làm lại): rebuild domain_vocab.json đúng path; whitelist PLACENAME_MAP/
  BRAND_WHITELIST đã wiring xong (mục 5c).
