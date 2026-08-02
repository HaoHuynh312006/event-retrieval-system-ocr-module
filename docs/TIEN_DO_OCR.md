# Nhật ký tiến độ — Module OCR (event-retrieval-system)

**Phạm vi:** TOÀN BỘ module OCR (extraction + hậu xử lý + indexing), không chỉ post-correction.
Ghi theo thời gian, KHÔNG ghi đè — mỗi entry mới thêm vào cuối. Đây là file thay thế cho các
file `HANDOFF*.md` / `REPORT_FOR_LEAD.md` / `report_ocr_postprocess_pipeline.md` cũ (đã gộp nội
dung vào đây, không cần đọc lại các file đó nữa).

Hướng dẫn sử dụng riêng phần post-correction: xem `HUONG_DAN_OCR_POST_CORRECTION.md`.

> **Nếu bạn đang đọc file này từ 1 bản zip gửi để review** (không phải trực tiếp trong repo máy
> tác giả): xem `README_HANDOFF.md` ở thư mục gốc của zip trước — file đó tóm tắt nhanh việc đã
> xong/còn thiếu và cần quyết định gì, trước khi đọc chi tiết ở đây. Mục "Việc còn treo" cuối file
> này (tính đến 2026-07-30) là bản đầy đủ và cập nhật nhất.

## VIỆC CẦN LÀM TIẾP THEO (cập nhật 2026-07-30 — đọc mục này TRƯỚC KHI làm gì cả)

1. **Không cần chủ động gửi báo cáo cho lead lúc này** — lead đang bận (user xác nhận 07-30). Báo cáo
   tuần dự kiến gửi thứ 7 (`BAO_CAO_LEAD_2026-07-30.md` đã có sẵn nhưng CHƯA cập nhật phần diacritic-
   autocorrect mới nhất — cần bổ sung trước khi gửi, KHÔNG gửi bản cũ).
2. **Chờ batch 2 dữ liệu** (thông báo chính thức AIC 07-30: data hiện tại chỉ là batch 1 của AIC 2025)
   — khi có, việc ĐẦU TIÊN là chạy lại `eval_post_correction.py` + `test_motion_blur.py` +
   `test_diacritic_true_recall.py` trên data mới, KHÔNG coi ngưỡng/số liệu hiện tại (07-30) là chốt.
3. **Nhóm 2 (sai ký tự thật, khác skeleton dấu)**: đang GÁC LẠI có chủ đích — mẫu 35 cặp quá mỏng để
   xây confusion-matrix/weighted edit-distance đáng tin. Chỉ nên làm tiếp khi có thêm ground truth
   thật (batch 2 là cơ hội tốt để lấy thêm).
4. **Nhóm 3 (đồng âm, không có lỗi chính tả)**: KHÔNG đầu tư thêm trừ khi có bằng chứng tần suất đủ
   cao trong data thật — đây là bài toán word-sense-disambiguation, khác hẳn spelling correction.
5. Việc nhỏ hơn, không gấp: xem danh sách đầy đủ ở mục "Việc còn treo" cuối file (mở rộng loanword
   whitelist, PLACENAME_MAP/BRAND_WHITELIST, bbox-guard Nhóm 1, SymSpell optimization, ES live test
   chờ Docker...).

**Trạng thái code hiện tại (không cần làm lại)**: `diacritic_restoration.py` đã viết + tích hợp xong
vào `post_ocr_correction.py`/`extract_ocr.py`, test suite pass, đã đo recall thật (21.4%)/precision
(90%)/FP (1.8%) qua pipeline production thật — xem entry "chốt thật, sửa số liệu" gần cuối file.

---

## 2026-07-13 — Bối cảnh & quyết định nền tảng

- Model recognition: **PP-OCRv6 (detect) + VietOCR `vgg_seq2seq` (recognize)**, thay PaddleOCR v4
  end-to-end vì yếu dấu thanh tiếng Việt.
- Xác nhận dùng **Elasticsearch** (không phải BM25 standalone) — leader đã tự áp query 6-tier vào
  `client.py` dùng chung ASR+OCR.
- Multi-field mapping (`texts`/`texts.folded`/`texts.ngram`) đã code trong `repository.py` (module
  OCR riêng, không đụng `client.py` chung) — **chưa chạy thật trên ES**.
- Phát hiện 3 nhóm lỗi OCR qua sanity-check 403 frame `L28_V001`:
  - Nhóm 1: chữ nát hoàn toàn (bản đồ/chữ nhỏ dày đặc) — không sửa được bằng text post-processing.
  - Nhóm 2: lặp vô nghĩa ("thu thu thu...").
  - Nhóm 3: câu văn thật, sai rải rác 1-2 ký tự/dấu — đối tượng cho post-correction.
- `domain_vocab.py` bản đầu (11 entry tay) bị đánh giá overfit, cần làm lại.

## 2026-07-17 (sáng) — Plan post-correction

- Viết xong `ocr_post_correction_plan.md`: kiến trúc 3 luồng (dictionary/domain-vocab/regex),
  resolver priority, nguồn dictionary Việt (Viet74K, hunspell-vi, underthesea, binhvq/news-corpus)
  + Anh (SCOWL, SymSpell, Wikidata, GLEIF) — **chưa code dòng nào**.
- Câu hỏi mở lúc đó: token tiếng Anh chèn trong câu Việt xử lý theo luồng nào trước — sau này giải
  quyết bằng cách vẫn ưu tiên luồng Việt trước, không cần bước riêng.

## 2026-07-17 (chiều) — Detection-tuning knobs + confidence score

- `engine.py` nhận thêm 5 tham số detect-tuning (`text_det_thresh`, `text_det_box_thresh`,
  `text_det_unclip_ratio`, `text_det_limit_side_len`, `text_det_limit_type`) — lúc này chỉ mới có
  cơ chế set, chưa test giá trị nào khác default.
- Phát hiện quan trọng: `beamsearch=True` trước đó **chưa từng thực sự chạy** (thư viện luôn
  greedy-decode qua `predict_batch()`) — kết luận cũ "beamsearch không fix được Nhóm 2" không đáng
  tin. Đã sửa `vietocr_engine.py` tách 2 nhánh (`beamsearch=False` dùng batch + có confidence thật;
  `beamsearch=True` chậm hơn, không có confidence).
- `extract_ocr.py`: `_recognize()` trả thêm confidence, `_postprocess()` lọc đồng bộ 3 mảng
  boxes/texts/confidences. Thêm cờ `save_confidences` (schema change JSON 2→3 phần tử).
- Xoá `post_ocr_correction.py`/`domain_vocab.py` bản cũ (overfit) để làm lại từ đầu theo plan mới.

## 2026-07-18 — `repetition_guard` + `confidence_reject`

- **`repetition_guard.py`**: review kỹ, vá 2/3 lỗ hổng: (1) lệch encode NFC/NFD, (2) false positive
  với lặp tự nhiên/số liệu thật (thêm `exempt_numeric` + ngưỡng kết hợp số-lần-lặp/confidence).
  Lỗ hổng 3 (dấu câu lệch giữa các lần lặp, vd `"thu, thu. thu!"`) — chưa vá lúc này.
- **`confidence_reject` (Bước 2)**: code xong trong `extract_ocr.py._postprocess()`, ngưỡng tạm
  `0.25`. Test trên 400 frame `L28_V001`: 1379→1251 box, ngưỡng áp đúng. Kiểm tra 1 case số dài
  nghi mã thật (`'030000001201'`) bằng ảnh gốc — xác nhận là lỗi detect, không phải mã thật.
- Batch test 15 video (L26-L30, V001-V003): ngưỡng 0.25 áp đúng & nhất quán trên cả 5 dataset.
  L30 confidence thấp hơn rõ rệt (0.62-0.66) — nghi mã số thí sinh thật, sau đó xác nhận qua ảnh
  gốc (2 mẫu độc lập) đều là **lỗi detect**, không phải mã thật.
- Review "vùng mơ hồ" (confidence 0.3-0.85) trên 4397 box/4 dataset: pattern giữ nguyên (hỗn hợp
  tên thật hiếm + rác mơ hồ). Phát hiện thêm: watermark/logo kênh lặp xuyên video (`HTV`,
  `tuoitretv`...) — đọc đúng nhưng gần như không có giá trị retrieval, **chưa xử lý gì** (để dành
  cho tầng scoring/retrieval, không phải tầng extraction).
- 3 hướng thử nhưng KHÔNG dùng cho tín hiệu reject: box-count-per-frame (overfit theo dataset),
  domain-vocab document-frequency (không phân biệt được hiếm-vì-thật vs hiếm-vì-rác), gibberish
  n-gram score (chồng lấn hoàn toàn trên data thật).

## 2026-07-19 — Hoàn thiện repetition_guard, GPU fix, detection-tuning test, báo cáo lead

- **`repetition_guard.py` lỗ hổng 3** (dấu câu lệch) — vá xong, thêm `compare_tokens` đã strip dấu
  câu riêng cho việc so khớp gram. File này coi như **hoàn thiện**, không còn lỗ hổng đã biết.
- **GPU fix quan trọng**: `paddlepaddle-gpu` bản cu126 lỗi đóng gói trên Windows (`OSError WinError
  127`, thiếu `cudnn_cnn64_9.dll`) — đổi sang bản build **cu118** fix triệt để. Kết quả: 400 frame
  từ 3h28' (CPU) → **1'57" (GPU)**, nhanh ~100 lần.
- **Detection-tuning test thật** (`unclip_ratio: 1.2`, `limit_side_len: 1280`, `limit_type: "min"`,
  đã sửa 1 sai sót trong plan gốc đề xuất nhầm `limit_type: "max"`): giúp rõ ở mật độ chữ vừa
  (biển hiệu — box-count 23→14, gộp đúng cụm có nghĩa), **không giúp** ở bản đồ dày đặc nhất
  (box-count 100→139, vụn hơn). Quyết định: giữ làm default (không hại), không coi là giải pháp
  cho Nhóm 1.
- Viết `REPORT_FOR_LEAD.md` gửi lead — báo hoàn thành GPU fix, detection-tuning, confidence_reject
  (Bước 2), repetition_guard (Bước 1) hoàn thiện; đang chờ phản hồi lead về schema change
  `save_confidences`; đề xuất bắt đầu Nhóm 3 (post-correction) tiếp theo.
- Việc còn treo lúc này: Nhóm 3 chưa code dòng nào, ES chưa reindex multi-field, `factory.py`
  thiếu `build_ocr_search_pipeline()`, chưa có số liệu pass-rate định lượng cho toàn pipeline,
  thứ tự crop detect→recognize (có sort tọa độ không) chưa xác nhận, key `keyframe_id` của L28_a
  không zero-pad (khác spec) chưa quyết định sửa hay giữ.

## 2026-07-22 — Post-correction (Nhóm 3) hoàn thành + tích hợp

- Hoàn thành code 3 luồng + resolver: `regex_rules.py` (Luồng 3), `domain_vocab.py` (Luồng 2),
  `viet_dictionary.py` (Luồng 1), `post_ocr_correction.py` (resolver), đã nối vào `extract_ocr.py`.
  Test bằng mock instance — pass.
- Lead đã duyệt license Viet74K + hunspell-vi (GPL-2.0) dùng bình thường cho cuộc thi.
- Đã build frequency table thật từ binhvq/news-corpus (19,365,593 câu, 1,548,715 từ) →
  `vi_word_freq_full.tsv`.
- Config `ocr_extraction.yaml` đã chốt bản cuối (`ocr_extraction_final.yaml`): đường dẫn tuyệt
  đối, `post_correction: false` cho Giai đoạn 1, đầy đủ mục `domain_vocab` + `post_correction_config`
  (bao gồm `save_confidences: true` — coi như schema change đã được chấp nhận, xem lưu ý dưới).
- Đã tạo file hướng dẫn `HUONG_DAN_OCR_POST_CORRECTION.md`.
- Bắt đầu chạy Giai đoạn 1 (`python -m scripts.ocr.extract.run`, `post_correction: false`) trên
  data tuned L26-L30 V001-V003 (30 video) — đang chạy.
- **Gộp lại toàn bộ các file `HANDOFF*.md`/`REPORT_FOR_LEAD.md`/`report_ocr_postprocess_pipeline.md`
  cũ (07-13 → 07-19) vào file này** — các file đó từ nay có thể coi là lưu trữ, không cần dùng nữa.
- Giai đoạn 1 (30 video, `post_correction: false`) chạy xong: **6023 keyframe, ~49 phút**. Build
  `domain_vocab.json` thành công: **944 từ** (`min_doc_freq=3`).

## 2026-07-22 (tối) — Debug hiệu năng post-correction, gộp dictionary offline

- **Sự cố:** chạy Giai đoạn 2 full 30 video (`post_correction: true`, `dictionary: "combined"`) —
  treo hơn 45 phút không xong nổi video đầu (so với 44.7s ở Giai đoạn 1 cho cùng video). Chẩn đoán:
  (1) `correct_token()`/`correct_text()` trong `post_ocr_correction.py` không có cache — token rác
  lặp lại (watermark, logo kênh...) bị tính `suggest()` lại từ đầu mỗi lần gặp; (2)
  `HunspellDictionary` (qua `spylls`) vốn chậm do phân tích hình thái học runtime.
- **Vá cache:** thêm tham số `cache` tùy chọn cho `correct_token()`/`correct_text()`
  (`post_ocr_correction.py`, đã lưu bản vá trong outputs) — mặc định `None` (không đổi hành vi cũ).
  **CHƯA wiring vào `extract_ocr.py`** lúc entry này được ghi — đã wiring xong ngày 07-23 (xem dưới).
- **Test chẩn đoán 1 video** (copy `L26_V001` sang `keyframes_single_test`, chạy với
  `post_correction: true`, `dictionary: "lexicon"` — bỏ hẳn Hunspell): **326.36s (5'26")** cho 74
  frame, so với baseline 44.73s (không post-correction) → post-correction cộng thêm ~3.8s/frame dù
  ĐÃ bỏ Hunspell. **Xác nhận Hunspell/`spylls` là thủ phạm chính** (từ "45+ phút không xong" xuống
  "5 phút rưỡi xong"), nhưng ngay cả Lexicon thuần cũng không rẻ — ngoại suy full 30 video (6023
  frame) ước tính **~6.4 giờ chỉ riêng post-correction + ~49 phút extraction ≈ 7+ giờ tổng**.
- **Gộp dictionary offline (thay thế `"combined"`):** parse trực tiếp `Viet74K.txt` (73,901 dòng) +
  `vi-DauCu.dic` + `vi-DauMoi.dic` (mỗi file 6,642 từ, bỏ dòng đầu là số đếm) — xác nhận cả 2 file
  `.dic` **không có flag affix nào** (chỉ là wordlist phẳng, không phải quy tắc biến hình phức tạp)
  nên gộp không mất thông tin gì. Kết quả: **74,165 từ duy nhất** sau dedupe+NFC (~1,618 từ mới ròng
  từ hunspell-vi sau khi khử trùng với Viet74K — số liệu đã kiểm chứng lại kỹ hơn ngày 07-24, xem
  dưới; con số 1,005 ghi ở bản nháp đầu tiên là ước lượng chưa chính xác).
  File `vi_wordlist_merged.txt` đã lưu trong outputs.
  **Quyết định:** dùng `dictionary: "lexicon"` (đọc `vi_wordlist.txt` đã được ghi đè bằng bản gộp)
  thay cho `"combined"`/`"hunspell"` — vẫn đủ độ phủ 2 nguồn, không cần gọi `spylls` runtime nữa.
  **Lưu ý đặt tên gây nhầm lẫn (đã sửa 07-23, xem dưới):** value `"lexicon"` trong config lúc này
  không còn nghĩa "chỉ Viet74K" như tên gợi ý — nó đọc file đã gộp.
- **Sanity-check** `L26_V001.json` (kết quả test 1 video, có post-correction) — không thấy sửa sai
  nghiêm trọng (tên riêng/số liệu không bị đổi sai). Có 2 token rác `"ubnd"`/`"hđnd"` (chữ thường)
  trùng ngẫu nhiên với acronym trong whitelist nhưng KHÔNG bị acronym-match kích hoạt (match yêu
  cầu viết HOA đúng), chỉ là rác OCR gốc giữ nguyên — không phải bug, chỉ ghi chú đề phòng.
- **Danh sách acronym mở rộng do đồng đội tổng hợp** (nhóm NN/pháp luật/doanh nghiệp/giáo dục/CNTT/
  internet/tài chính/y tế/tổ chức QT/đơn vị đo/thời gian/common tiếng Anh) — đánh giá: **không nên
  đổ nguyên vào** `ACRONYM_WHITELIST`. Rủi ro: nhiều mục 1-2-3 chữ (`GĐ`, `HS`, `SV`, `TS`, `GS`,
  `DN`, `CP`) dễ trùng khớp rác OCR ngắn viết hoa (đã từng thấy `'ST'`, `'A'`, `'RUS'`... là rác
  thật). Nhóm pháp luật/kế toán chuyên sâu khó xuất hiện trên video thi thật (tin tức/tài liệu/thi
  đua/ẩm thực/du lịch, không phải văn bản pháp lý). Đơn vị đo không thêm vào đây vì đã có
  `match_measurement()` riêng. Đề xuất tập con đã lọc: `BHXH`, `BHYT`, `NHNN`, `THCS`, `THPT`, `ĐH`,
  `GDP`, `CPI`, `EUR`, `GBP`, `JPY`, `COVID`, `COVID-19`, `HIV`, `AIDS`, `UN`, `WTO`, `EU`, `NATO`,
  `OECD`, `OPEC`, `GPS`, `PIN`, `OTP`, `QR`, `USB`, `AI`, `CEO` (giữ nguyên `GS`/`PGS`/`TS` là cân
  nhắc, rủi ro ngắn). **Đã áp dụng ngày 07-23**, và `HIV`/`AIDS` sau đó bị loại lại — xem 07-23/07-24.
- **Sự cố môi trường (quan trọng, để dành cho chat sau khỏi mất công dò lại):** việc tải file lên
  qua nút đính kèm trong Cowork, khi trùng TÊN FILE đã từng thấy trong phiên (`ocr_extraction.yaml`,
  `extract_ocr.py`, `post_ocr_correction.py`...), **liên tục trả về bản CACHE CŨ** (nội dung từ
  07-18/07-19) bất kể nội dung thật trên máy người dùng là gì — xảy ra lặp lại ít nhất 4 lần trong
  buổi làm việc 2026-07-22. Cách né chắc chắn: **dán trực tiếp nội dung file vào khung chat** (đã
  xác nhận hoạt động đúng), hoặc đổi tên file trước khi tải lên. KHÔNG dùng nút đính kèm cho file
  đã từng đính kèm trước đó trong cùng phiên.

## 2026-07-23 — Fix bug gốc rễ resolver, wiring cache, chạy full 30 video, ground truth 192 dòng

- **Bug gốc rễ được sửa (không phải vá whitelist riêng lẻ):** `match_acronym()` trong
  `regex_rules.py` so sánh KHÔNG phân biệt hoa/thường rồi trả về dạng chuẩn hóa VIẾT HOA của
  whitelist — thiết kế có chủ đích (để OCR đọc "vtv" thường vẫn nhận ra VTV), nhưng nếu 1 entry
  whitelist TRÙNG với 1 từ tiếng Việt/từ mượn THẬT (`"AI"` trùng đại từ "ai", `"PIN"` trùng
  "pin"/cục pin), nó ép từ đúng thành sai (vd "ai cũng" → "AI cũng"). **Sửa tận gốc bằng cách đảo
  thứ tự resolver** trong `post_ocr_correction.py::correct_token()`: Luồng 1 EXACT match (từ điển
  chuẩn) giờ chạy TRƯỚC regex/acronym (Bước 2), thay vì sau như bản gốc — nếu token đã là từ thật
  (`dictionary.exists()`), coi như xong, không đưa qua acronym nữa. Giải quyết tận gốc cho CẢ
  acronym hiện tại LẪN acronym thêm sau này, không cần gỡ từng entry riêng lẻ mỗi lần phát hiện
  trùng (quyết định theo yêu cầu chủ động của người dùng: "nếu cứ gặp vấn đề là bỏ ra khỏi
  whitelist thì thật sự đã giải quyết được gốc rễ của vấn đề không"). **Lưu ý quan trọng:**
  `domain_vocab` (Bước 3) KHÔNG được đảo lên trước acronym — domain_vocab học từ text OCR thô,
  chứa sẵn dạng chữ thường của watermark (vd `"htv"` đã có trong `domain_vocab.json` thật), đảo
  lên sẽ vô hiệu hóa việc chuẩn hóa `"htv"`→`"HTV"`.
- **Wiring cache hoàn tất:** thêm `self.correction_cache: dict = {}` trong `ExtractOCRPipeline.__init__`,
  truyền `cache=self.correction_cache` vào lời gọi `correct_text()` trong `_postprocess()`.
- **Thêm alias `"merged"`** cho `dictionary_kind` (trỏ về cùng `LexiconDictionary`, không đổi hành
  vi) — giải quyết việc đặt tên gây nhầm lẫn đã ghi chú từ 07-22.
- **Thêm tập con acronym đã lọc** (BHXH, BHYT, NHNN, THCS, THPT, ĐH, GDP, CPI, GBP, JPY, COVID,
  COVID-19, UN, WTO, EU, NATO, OECD, OPEC, GPS, PIN, OTP, QR, USB, AI, CEO — và lúc này còn có cả
  HIV/AIDS, xem phát hiện bên dưới) vào `regex_rules.ACRONYM_WHITELIST`.
- **Chạy full 30 video Giai đoạn 2 thật** (L26-L30, V001-V006, `dictionary: "merged"`,
  `post_correction: true`) — hoàn thành, xác nhận schema/số lượng keyframe khớp Giai đoạn 1, phân
  bố confidence hợp lý.
- **Phát hiện quan trọng qua aggregate token count trên 30 video thật:** `"HTV"` xuất hiện 4848
  lần (đọc đúng watermark đài), nhưng `"HIV"` xuất hiện tới 355 lần — cùng họ biến thể lỗi đọc
  (`HTM`/`HIM`/`HUV`/`HUM`). Kiểm tra thủ công + qua ảnh gốc xác nhận **gần như chắc chắn đây là lỗi
  OCR đọc nhầm watermark "HTV"**, không phải nội dung y tế thật (domain data: nấu ăn/du lịch/thời
  sự địa phương/game show/từ thiện, không có nội dung y tế). Quyết định: **loại `HIV`/`AIDS` khỏi
  `ACRONYM_WHITELIST`** ("tạm bỏ ra vì không có domain y tế thực sự" — theo yêu cầu người dùng).
  Vì tác động thực tế nhỏ (~10/23,582 box bị ảnh hưởng bởi bug acronym nói chung, phần lớn không
  rõ ràng đủ để cần sửa riêng), quyết định **không cần chạy lại** 30 video.
- **Xây dựng ground truth 192 dòng** (`ground_truth_log.csv`, lưu tại
  `data/processed/keyframes_test_diverse_tuned/ground_truth_log.csv`) — phương pháp: lấy mẫu dải
  đều (stratified) qua cả 5 dataset (L26-L30), 3 dải confidence (mid/high/short-text), dùng khả
  năng đọc ảnh trực tiếp của Claude làm proxy cho việc gán nhãn đúng/sai thủ công (so với ảnh gốc
  thật, không phải đoán từ text OCR đã nát — tránh circular reasoning). Số 200 ban đầu do Claude tự
  đề xuất theo yêu cầu người dùng ("bạn đề xuất con số giúp tôi"), phân bổ 50 mid-conf + 30
  high-conf + 10 short-text × 5 dataset, thực tế dừng ở 192 (một số case bị đánh dấu `inconclusive`
  vì không tìm được frame nguồn khớp rõ ràng để đối chiếu, không ép vào 1 nhãn sai). Kết quả phân
  loại theo category: 57 `correct`, 51 `inconclusive`, 29 `real_word_error` + 5
  `real_word_error_HIGH_CONF` + 1 `real_word_error_tentative` (tổng ~38 dòng real-word-error), 20
  `hard_blur_group1`, 8 `htv_family`, còn lại rải rác các nhóm nhỏ khác.
  **Đây chính là dữ liệu nền cho bigram re-rank ngày 07-24** (xem dưới) — nhóm `real_word_error*`
  là các case mà cả từ sai (do OCR đọc nhầm) LẪN từ đúng đều là từ tiếng Việt hợp lệ (vd
  "Bình"→"thể", "Mắt"→"Mát", "Nghệ"→"Nguy"), dictionary đơn-từ (Luồng 1) không phát hiện được vì cả
  2 đều "hợp lệ" khi xét riêng lẻ, không xét ngữ cảnh.

## 2026-07-24 — Bigram re-rank (build + tích hợp + đánh giá), sửa ES search wiring, test suite mới

- **Phát hiện regression:** `HIV`/`AIDS` bị loại khỏi whitelist ngày 07-23 nhưng **vẫn còn tồn tại**
  trong bản `regex_rules.py` kiểm tra lại đầu ngày 07-24 — không rõ nguyên nhân chính xác (khả
  năng cao: sửa đổi 07-23 chỉ tồn tại trong 1 bản nháp/scratch, không bao giờ được áp đúng vào file
  thật trong `backend`, do các sự cố ghi đè/mất trạng thái giữa các phiên đã ghi ở entry 07-22). Đã
  **sửa lại lần 2**, kèm comment giải thích rõ lý do + ngày phát hiện để tránh regression lần 3.
- **Rà soát lại toàn bộ 4 module dictionary** theo yêu cầu người dùng ("check qua lại các dictionary"):
  - `HunspellDictionary` cần 4 file `vi-DauCu.dic/.aff` + `vi-DauMoi.dic/.aff` — **không tồn tại**
    trong `backend/src/ocr_extraction/pipeline/` ở thời điểm kiểm tra (dù `HUONG_DAN...md` bản cũ
    07-22 nói "giữ lại cũng không sao" — thực tế đã không còn ở đó). Không phải bug sống vì config
    hiện dùng `dictionary: "merged"` (chỉ `LexiconDictionary`, không khởi tạo `HunspellDictionary`)
    — nhưng nếu ai đổi sang `"hunspell"`/`"combined"` sẽ crash ngay lúc khởi tạo (đúng thiết kế
    fail-fast, chỉ là dễ bất ngờ).
  - `domain_vocab_path` trong config trỏ `data/processed/domain_vocab.json` — file này **không có
    ở đúng path đó** tại thời điểm kiểm tra (chỉ có 1 bản cũ trong uploads từ lần kiểm tra trước).
    Pipeline vẫn chạy được (fallback graceful, có log warning), nhưng Luồng 2 hiện đang **tắt thực
    tế** cho tới khi ai đó build lại/copy đúng chỗ. **Chưa xử lý** (người dùng chưa quyết định ưu
    tiên việc này, để dành).
- **Điều tra kỹ vụ "hunspell-vi merge quá ít từ"** (người dùng nghi ngờ tải sai bản trong phiên
  trước): tải trực tiếp `vi-DauCu.dic`/`vi-DauCu.aff` từ `github.com/1ec5/hunspell-vi` để đối
  chiếu — xác nhận **cả 2 file `.aff` KHÔNG hề có rule `SFX`/`PFX` nào** (chỉ có `SET`/`TRY`/`MAP`/
  `REP`, dùng cho gợi ý sửa lỗi gõ d/đ, ch/tr... KHÔNG sinh thêm từ), và **0 entry trong `.dic` có
  affix-flag**. Kết luận: hunspell-vi ở đây là **wordlist phẳng thuần túy** (tiếng Việt không biến
  hình từ nên không cần SFX/PFX như tiếng Anh) — 6,642 từ trong file CHÍNH LÀ toàn bộ những gì có,
  không có "phần ẩn" nào cần expand thêm qua affix rules. Vụ `CombinedDictionary` treo hàng chục
  phút/video (ghi nhận 07-22) là vấn đề hiệu năng RIÊNG của thư viện `spylls`, không liên quan gì
  đến việc affix-expansion bị bỏ sót như giả thuyết ban đầu. **Merge cũ (~1,618 từ mới ròng từ
  hunspell-vi sau dedupe với Viet74K) đã đúng và đủ, không cần làm lại/sinh file mới** — quyết định
  cuối: giữ nguyên `vi_wordlist.txt` (74,165 từ), không sửa gì thêm.
- **Build bảng tần suất bigram** (`vi_bigram_freq.tsv`, phục vụ bigram re-rank, mục 3.7 của plan):
  - Corpus: `vietgpt/binhvq_news_vi` trên Hugging Face (mirror của `binhvq/news-corpus` gốc trên
    GitHub mà người dùng không truy cập được trực tiếp) — xác nhận khớp đúng 19,365,593 dòng với
    bản gốc. Người dùng tự tải về máy (`backend/binhvq_news_corpus.csv`, 8.2GB) vì sandbox chặn
    truy cập huggingface.co qua các thư viện pip thông thường (đã thử `httpx`/`huggingface_hub`,
    bị chặn bởi allowlist mạng của sandbox).
  - **Ràng buộc môi trường quan trọng phát hiện lúc này:** sandbox KHÔNG giữ tiến trình chạy nền
    (`nohup ... &`) qua các lần gọi lệnh riêng biệt (mỗi lệnh bash là 1 phiên độc lập, tiến trình
    con bị dọn dẹp khi lệnh kết thúc dù đã disown) — khác giả định ban đầu. Kết hợp với giới hạn
    cứng 45 giây/lệnh, không thể xử lý 1 lần toàn bộ 19.36 triệu dòng/8.2GB trong 1 lệnh.
  - **Giải pháp:** xử lý theo chunk, lưu trạng thái (byte offset đọc file + `Counter` đã pickle) ra
    đĩa sau mỗi lệnh, resume ở lệnh tiếp theo (~250K dòng/lệnh, ~38s/lệnh). Dùng kỹ thuật đếm xấp xỉ
    (lossy counting): sau mỗi chunk, loại các cặp bigram chỉ xuất hiện đúng 1 lần trong tổng tích
    lũy — tránh bộ nhớ phình theo "đuôi dài" (cặp cực hiếm), chỉ đánh đổi độ chính xác tuyệt đối ở
    các cặp hiếm, không ảnh hưởng việc xếp hạng tương đối (mục đích chính).
  - **Quyết định phạm vi:** dùng 3.2 triệu câu đầu (~16.5% của 19.36 triệu) thay vì full corpus —
    xử lý full cần ~76 lệnh tuần tự liên tiếp, không thực tế trong 1 phiên làm việc; 3.2 triệu câu
    tin tức đã là mẫu rất lớn, đủ ổn định cho việc xếp hạng bigram phổ biến (top bigram ra đúng kỳ
    vọng: "việt nam" 374,517 lần, "cho biết" 251,371 lần, "tổ chức" 226,799 lần...).
  - Kết quả: **1,646,306 cặp bigram duy nhất** (đếm ≥2), lưu tại
    `src/ocr_extraction/pipeline/vi_bigram_freq.tsv` (24MB).
- **Tích hợp bigram re-rank vào resolver** (module mới `bigram_rerank.py`):
  - Cơ chế: với MỖI token đã pass Bước 1 (`dict_exact` — tức đã là 1 từ tiếng Việt hợp lệ), sinh
    candidate cách nó 1 edit-distance (dùng chung `dictionary.exists()`, không phụ thuộc class cụ
    thể nào), so "bằng chứng ngữ cảnh" (tổng bigram-count với từ trước + từ sau) giữa token gốc và
    từng candidate — nếu 1 candidate có bằng chứng vượt trội (≥30 lần tuyệt đối VÀ ≥80 lần tỉ lệ so
    với token gốc), nghi ngờ real-word error.
  - **Quyết định phạm vi tích hợp lần đầu (theo yêu cầu người dùng, ưu tiên an toàn):** CHỈ gắn
    nhãn nghi vấn (`action="uncertain"`, `source="bigram_flagged"`, `suggested=<candidate>`),
    **KHÔNG tự động ghi đè `corrected`** — rủi ro sửa sai token đang đúng cao hơn lợi ích khi
    ngưỡng chưa được kiểm chứng đầy đủ (mới có ~38 ví dụ real-word-error trong ground truth).
  - Bước này chạy như 1 overlay SAU resolver chính (không dùng chung `correction_cache` vì phụ
    thuộc ngữ cảnh trái/phải — khác token đơn thuần túy), có cache riêng cho phần sinh candidate
    (không phụ thuộc ngữ cảnh, cache được) để không tính lại cho token lặp (watermark).
  - Wiring vào `extract_ocr.py`: nạp `vi_bigram_freq.tsv` 1 lần lúc khởi tạo (tùy chọn, thiếu file
    thì tự tắt tính năng, không crash).
- **Đánh giá trên ground_truth_log.csv (192 dòng, xem 07-23):**
  - 38 dòng `real_word_error*`: **21/38 (55%) được flag đúng vị trí lỗi** (vd "thể"→gợi ý "thị" cho
    case đáng lẽ là "Bình", "MẤT"→"mắt" cho show "Đôi Mắt", "HÓT"→"hớt" biển hiệu "hớt tóc"...).
    Các case bỏ sót phần lớn do câu quá ngắn (không đủ ngữ cảnh 2 bên) hoặc lỗi cách nhau >1
    edit-distance.
  - 59 dòng `correct`: chỉ 3 dòng bị flag, soi kỹ note gốc thì 2/3 thực ra là **bắt đúng** (ground
    truth tự ghi "thiếu dấu nhẹ" cho 2 case đó) — **false positive thật chỉ 1/59 (~1.7%)** ("chữ"→
    "cho" trong "gieo con chữ", cụm văn chương hiếm trong corpus tin tức).
  - Kết luận: ngưỡng bảo thủ hiện tại hoạt động tốt cho chế độ "chỉ cảnh báo", CHƯA đủ dữ liệu để
    tự tin bật auto-correct (cỡ mẫu 38 dòng còn nhỏ).
- **Sửa bug ở tầng retrieval (không thuộc post-correction, nhưng phát hiện khi rà soát việc "để
  sau"):** `SearchPipeline.search()` (`retriever/ocr_search/pipeline/search.py`) vẫn gọi
  `OCRRepository.search()` cũ (1-tier, chỉ trên field `texts` gốc) dù mapping multi-field
  (`texts`/`texts.folded`/`texts.ngram`) và `search_multi_field()` (6-tier, đúng sub-field từng
  tier) đã code sẵn trong `repository.py` từ lâu (xem entry 07-13) — nghĩa là mapping mới TỪNG BAO
  GIỜ được dùng thật trong query, đây là lý do chính "test multi-field mapping" bị treo lâu, không
  phải (chỉ) vì thiếu hạ tầng ES. Đã sửa `SearchPipeline.search()` gọi đúng `search_multi_field()`.
  `build_ocr_search_pipeline()` (từng ghi "còn thiếu" ở entry 07-19) thực ra **đã có sẵn** trong
  `retriever/ocr_search/factory.py` — ghi chú cũ không còn đúng.
  **Vẫn CHƯA test end-to-end thật với ES sống** — sandbox này không có Docker, không dựng được ES
  (xem `docker-compose.yaml` ở backend root, cần máy có Docker để chạy `docker compose up -d elastic`).
- **Phát hiện + sửa gap trong `requirements.txt`:** thiếu cả `elasticsearch` (client Python, dùng
  trực tiếp trong `client.py` mà chưa từng khai báo — cài môi trường mới từ file này sẽ crash ngay
  khi import module retrieval) và `pytest`. Đã thêm `elasticsearch==8.18.0` (khớp version server
  trong `docker-compose.yaml`) và `pytest==9.1.1`.
- **Viết lại bộ test** (`backend/tests/`, xem `tests/README.md`) — thư mục `tests/` cũ (nhắc tới ở
  entry 07-19: `tests/test_ocr_search.json` + `tests/run_ocr_tests.py`) đã bị xóa ở đâu đó giữa
  chừng (người dùng xác nhận "chắc do tôi xóa rồi"), làm lại từ đầu, tách 2 loại:
  - Test KHÔNG cần ES (32 test, TẤT CẢ ĐANG PASS): `OCRDocument` schema, cấu trúc
    `mapping()`/`settings()` (bắt lỗi filter tham chiếu sai TRƯỚC khi đụng ES thật), logic parse
    JSON 2/3 phần tử của `IndexPipeline` (dùng repository giả, không cần network), toàn bộ resolver
    4 bước + cache (`post_ocr_correction.py`), bigram re-rank (`bigram_rerank.py`).
  - Test CẦN ES thật (`test_ocr_search_live_es.py`, 6 test): kiểm chứng mapping multi-field tạo
    index thật không lỗi + `search_multi_field()` trả đúng thứ tự ưu tiên (phrase > bỏ dấu AND >
    bỏ dấu 85% > ngram fuzzy cho query bị cắt cụt). **Tự SKIP (không FAIL)** nếu không kết nối được
    `localhost:9200` — sẵn sàng chạy khi có máy có Docker.

## 2026-07-24 (chiều/tối) — domain_vocab rebuild, xác nhận sort-order, bbox-guard (không code), watermark filter

- **Rebuild `domain_vocab.json` vào đúng path config:** bản cũ trong uploads hóa ra đã bị hỏng (đọc
  ra toàn byte rỗng — nghi do sự cố đồng bộ mount, không rõ nguyên nhân chính xác). Build lại TRỰC
  TIẾP từ 30 file JSON OCR thật (`data/processed/ocr_test_diverse_tuned`, tìm ra thư mục này VẪN
  CÒN đầy đủ dữ liệu, đáng tin hơn snapshot cũ) → **1.186 từ** (so với 944 bản cũ, chênh lệch nhỏ,
  hợp lý — không có gì bất thường). Đã copy vào đúng `data/processed/domain_vocab.json`. Luồng 2
  giờ hoạt động thật khi chạy pipeline.
- **Xác nhận thứ tự box detect→recognize:** tìm ra PaddleOCR có sẵn hàm `sorted_boxes()`
  (`tools/infer/predict_system.py`, sort theo (y,x) + gộp-hàng ngưỡng lệch y <10px). Kiểm chứng
  bằng đúng thuật toán này trên 2.466 frame thật (30 video, ≥3 box/frame): **89.5% khớp chính xác**,
  10.5% còn lại chỉ lệch 1 cặp vị trí liền kề (trường hợp biên y gần bằng nhau, không phải xáo
  trộn thật). **Kết luận: thứ tự đã đúng từ nguồn, KHÔNG liên quan tới lỗi lặp Nhóm 2** — gạch bỏ
  nghi vấn này, không cần code sort riêng trong `extract_ocr.py`.
- **Test giả thuyết bbox-size guard (Nhóm 1) bằng ground truth thật — KHÔNG code vì data không ủng
  hộ:** so chiều cao box giữa nhóm `hard_blur_group1`/`hard_illegible_group1` (26 box khớp được,
  median **39px**) và nhóm `correct` (76 box, median **28px**) — nhóm lỗi lại có box TO HƠN, không
  nhỏ hơn. Đọc lại note gốc mới hiểu: phần lớn mẫu Nhóm 1 thu thập được thực ra là **logo/nhãn hàng
  font trang trí, chữ nghiêng, chữ khắc, lóa sáng** ("Đi là ghiền", "AJINOMOTO", "VIỆT NAM" logo
  show...), KHÔNG phải "bản đồ/chữ nhỏ dày đặc" như giả định ban đầu — chỉ 1/21 case là do vật lý
  nhỏ thật (badge nhỏ tí). Confidence có tín hiệu (median 0.638 vs 0.837) nhưng chồng lấn nhiều,
  nâng ngưỡng đủ cao để bắt nhóm này sẽ loại oan nhiều text đúng. **Chưa build guard nào** — cần
  mẫu ground truth đúng loại (ảnh bản đồ/chữ dày đặc thật) trước khi thiết kế ngưỡng có ý nghĩa.
- **Xây dựng + tích hợp lọc watermark/logo ở TẦNG RETRIEVAL** (module mới `watermark_vocab.py`,
  dùng lại `compute_document_frequency()` của `domain_vocab.py` nhưng tiêu chí NGƯỢC — ngưỡng CAO
  (mặc định ≥30% số video) thay vì thấp, tìm token GẦN NHƯ Ở KHẮP NƠI thay vì hiếm-nhưng-lặp-lại):
  - Chạy trên 30 video thật, lọc bỏ token có trong từ điển chuẩn (tránh stopword tiếng Việt như
    "và"/"của"/"có" chiếm hết top ranking chỉ vì phổ biến trong MỌI văn bản, không phải watermark)
    → còn 21 candidate, sau đó **lọc tay thêm** (giống cách làm với acronym whitelist trước đây)
    loại 6 token nguy cơ false-positive cao: `mekong` (địa danh thật, sông Mekong/ĐBSCL — video du
    lịch/thời sự miền Tây nhắc lại nhiều, KHÔNG phải watermark), `thuy` (nghi tên riêng), `quayphim`
    (cụm "quay phim" — nội dung credit thật), `mat`/`19`/`hit` (quá chung chung, thiếu bằng chứng
    rõ ràng). Kết quả cuối: **15 token** — đúng 2 họ đã xác nhận (biến thể lỗi đọc "HTV":
    htv/htm/huv/hov/hty; biến thể/mảnh vụn banner "...ONLINE": online/onlines/onlin/unline/onl/
    onli/on/line/ng/th).
  - **Quyết định thiết kế quan trọng:** CHỈ loại watermark token khỏi tầng ngram/fuzzy (Case E)
    trong `search_multi_field()`, KHÔNG đụng các tầng khác (phrase/AND/85%) — giữ khả năng người
    dùng CHỦ Ý tìm kênh (query "HTV" vẫn tìm được), KHÔNG xóa gì khỏi index/text gốc (chỉ lọc
    chuỗi QUERY dùng cho 1 tầng cụ thể, giữ nguyên toàn vẹn dữ liệu OCR thô). Hàm lọc tách riêng
    thành `strip_watermark_tokens()` (thuần, không phụ thuộc ES) để test được không cần cluster.
  - Wiring: `SearchPipeline` nhận `watermark_tokens` tùy chọn, `factory.py` tự nạp từ
    `watermark_vocab_path` trong config (không có thì bỏ qua, hành vi cũ). Tạo luôn
    `data/processed/watermark_vocab.json` (kết quả build thật) và `configs/ocr.yaml` (**file này
    TRƯỚC ĐÂY CHƯA TỪNG TỒN TẠI** — gap phát hiện khi wiring, đã tạo bản dev/local khớp
    `docker-compose.yaml`, cần đổi host/port khi bàn giao leader).
  - Thêm 10 test offline (`test_watermark_vocab.py`, `TestStripWatermarkTokens`) + 1 test ES-gated
    (`test_watermark_tokens_deprioritized_in_ngram_tier`) — tổng bộ test giờ **42 pass + 7 skip**.
- **Lấy thêm ground truth (1 đợt nhỏ, chưa đầy đủ):** lấy mẫu 40 candidate mới (confidence 0.5-0.85,
  ≥2 từ, chưa từng lấy mẫu, rải đều qua các video) từ 30 video JSON thật, đọc trực tiếp ảnh gốc đối
  chiếu (giống phương pháp cũ). Xác nhận + thêm **8 dòng mới** vào `ground_truth_log.csv` (giờ
  **205 dòng tổng**, real_word_error-family ~42): đáng chú ý có "TUẦN LÂM" (thật là "TUẤN LÂM",
  biển hiệu quầy thuốc — Tuấn(tên riêng)→Tuần(tuần lễ)), "cần năm" (nghi là "cân nặng", chữ trên
  badge nhỏ khó đọc chắc chắn — đánh dấu `_tentative`), "Sông Đổ..." (thật là "Sông Đốc..." — 1
  phần là real-word-error thật (Đốc→Đổ), 1 phần là lỗi đọc số riêng ("23"→"và"), đánh dấu
  `_tentative` vì lẫn 2 loại lỗi). Cũng phát hiện thêm 1 case liên quan Nhóm 1 thật ("Hòa Binh" trên
  nền bản đồ dày đặc nhãn, category `minor_diacritic` — có thể dùng làm mẫu khi quay lại hướng
  bbox-size guard). **CHƯA lấy đủ** — người dùng dừng ở đây để chuyển sang đoạn chat khác, xem mục
  "Việc còn treo" để tiếp tục.

## 2026-07-24 (đêm) — Lấy thêm ground truth real-word-error (đợt 2, qua Cowork)

- Lấy mẫu 45 candidate mới (confidence 0.5-0.85, ≥2 từ có nghĩa, loại trùng watermark-only, rải qua
  30 video, chưa từng lấy mẫu trước đó) — đọc trực tiếp ảnh gốc đối chiếu 16/45 candidate (dừng giữa
  chừng do giới hạn thời gian phiên, còn ~29 candidate chưa xem trong `/tmp/candidates2.tsv` của
  phiên này, không lưu lại — cần tạo lại danh sách nếu muốn tiếp tục đúng batch này).
- Thêm **16 dòng mới** vào `ground_truth_log.csv` (nay **216 dòng tổng**, `real_word_error`-family
  **49 dòng** — tăng từ 42 lên 49): 7 dòng `real_word_error` mới đáng chú ý — "ĐÌNH núi Sam"→thật là
  "ĐỈNH núi Sam" (đình/đỉnh), "THƯỢNG LỌ"→thật là "THƯỢNG LỘ" (lọ/lộ), "Trà matxa"→thật là "Trà
  Matcha" (matxa=massage, khác nghĩa hoàn toàn), "Chiên gian"→thật là "Chiên giòn" (gian/giòn), "Bà
  Giáo Khoe"→thật là "...Khỏe" (khoe/khỏe), và đáng chú ý nhất: badge Herbalife lặp lại nhiều video
  (L30_V001, L30_V005) có tới 2 lỗi tu-that trong cùng 1 dòng nhỏ ("thương hiệu"→"thương niệu",
  "cân nặng"→"cần nang"/"cân nóng") — cho thấy 1 vùng text nhỏ lặp lại có thể sinh nhiều real-word
  error khác nhau qua các lần OCR, không phải lỗi ngẫu nhiên 1 lần.
- Phát hiện thêm 1 mẫu tiềm năng cho Nhóm 1 (ngoài `L28_V004` frame 233 đã có): `L28_V004` frame 183
  — tranh trang trí chữ thư pháp cách điệu, khó đọc ngay cả bằng mắt người, dán nhãn
  `hard_illegible_group1`. Cũng gắn nhãn `noise_group1` cho `L27_V005` frame 75 (cảnh nhiều biển hiệu
  nhỏ chồng nhau) như 1 mẫu dự phòng nếu hướng Nhóm 1 mở rộng sang cảnh biển hiệu dày đặc thay vì chỉ
  bản đồ.
- **Chưa đạt mốc mục tiêu ~90-100 dòng real_word_error-family** (đề xuất trong phiên: cần ±8-10% CI
  cho recall thay vì ±15% hiện tại) — mới đi được 49/90-100, cần tiếp tục lấy thêm ít nhất 1-2 đợt
  nữa (~40-50 candidate/đợt) trước khi nới ngưỡng bigram re-rank.

## 2026-07-24 (đêm, tiếp) — Lấy ground truth real-word-error (đợt 3, liên tục qua nhiều batch nhỏ)

- Tiếp tục lấy mẫu candidate (confidence 0.45-0.88, ưu tiên câu dài ≥4 từ có dấu, loại trùng
  watermark/family đã biết) qua nhiều đợt nhỏ trong cùng phiên — tổng cộng đọc đối chiếu thêm khoảng
  50 candidate mới (ngoài 16 candidate của đợt 2 ở entry trước).
- **Kết quả cuối phiên: `ground_truth_log.csv` đạt 264 dòng tổng, real_word_error-family đạt 67
  dòng** (tăng từ 42 lúc đầu phiên → 67, tức +25 dòng thực trong phiên này, gồm cả đợt 2 lẫn đợt 3).
  Vẫn **chưa đạt mốc 90-100** đã đề xuất — cần thêm ít nhất 1 đợt nữa (~50-70 candidate, ưu tiên câu
  dài có dấu) để đóng khoảng cách còn lại (~23-33 dòng).
- Nhiều case real_word_error mới đáng chú ý phát hiện trong đợt này: "ĐỈNH núi Sam"→"ĐÌNH", "cầu Ông
  Chưởng"→"câu Ông Chương" (2 lỗi/1 bảng), "sông Mekong"→"Sống", "Bộ trưởng"→"Bộ trường", "huyện Trần
  Văn Thời"→"tuần", "tặng người nghèo"→"tăng", "làng nổi/Châu Đốc"→"lạng/Chậu", "Kính Chào Quý
  Khách"→"kinh Chảo", "đã đạt/Thái Bình"→"đã dạt/Thái Đình", "Chuyên: Dạy nghề"→"chuyển", "Lẩu gà"→
  "Lầu gà", "đường máng trượt dài khoảng"→"mang/dai/khoang" (3 lỗi/1 câu), "bãi biển/quán/biển"→"bài/
  quân/biên" (3 lỗi/1 câu), "LÊ PHÁT HỚT TÓC NAM"→"NỐT" (tiệm hớt tóc xuất hiện lặp lại nhiều video).
- Tìm thêm 2 mẫu bản đồ/dày-đặc-nhãn thật cho hướng Nhóm 1: `L28_V001` frame 51 (bản đồ Cambodia/
  Phnom Penh/Hồ Chí Minh City...) và `L28_V005` frame 27 (overlay bản đồ trong suốt với nhãn địa danh
  Phật giáo Hòa Hảo/An Giang) — cộng với 2 mẫu chữ khắc đá/thư pháp cách điệu khó đọc
  (`L28_V004` frame 183, `L28_V006` frame 115) và 1 mẫu tựa sách font thảo (`L28_V001` frame 98).
  Tổng số mẫu tiềm năng cho Nhóm 1 giờ đã khá hơn — có thể cân nhắc thử lại hướng bbox-size guard
  hoặc font-family guard ở phiên sau.

## 2026-07-24 (đêm, tiếp — chốt phiên) — Lấy ground truth real-word-error (đợt 4)

- Người dùng yêu cầu tiếp tục tới khi đạt mốc 90-100. Tiếp tục lấy thêm ~35 candidate mới (2 đợt nhỏ
  liên tiếp, cùng phương pháp confidence 0.5-0.9 + câu dài ≥4 từ có dấu + loại trùng family đã biết).
- **Kết quả cuối cùng khi dừng phiên: `ground_truth_log.csv` đạt 279 dòng tổng, real_word_error-family
  đạt 74 dòng** (từ 42 lúc đầu phiên hôm nay → 74, tức +32 dòng thực trong toàn bộ phiên 2026-07-24
  đêm). **Vẫn chưa chạm mốc 90-100** — còn thiếu khoảng 16-26 dòng. Dừng phiên tại đây vì lợi suất
  giảm dần (candidate mới còn lại chủ yếu là watermark lặp/garble nặng khó đối chiếu, hoặc trùng
  family đã lấy đủ mẫu), không phải vì hết candidate — vẫn còn nhiều candidate confidence 0.5-0.9
  chưa xem trong `ocr_test_diverse_tuned`, có thể tiếp tục đợt 5 ở phiên sau bằng script sample tương
  tự (xem code sample candidate trong lịch sử chat, lọc theo confidence band + đã loại trùng qua
  `existing` set đọc từ chính `ground_truth_log.csv`).
- Case real_word_error mới đáng chú ý thêm trong đợt này: "Trả giá"→"Tra gia" (2 lỗi/1 câu), "năm/
  vần công/tiền"→"nam/vấn/tiến" (3 lỗi trong 1 đoạn trích sách), "Sở Văn Hóa"→"Văn hoàn", "Nẻo đời
  phiêu bạt"→"phiếu ban" (bìa sách font thảo), "Giải Ba"→"giá Ba" (cúp thi), "Võ Hiếu Thuận"→"Vô Hiếu"
  (tên riêng biến thành thuật ngữ pháp lý "vô hiệu").
- Đề xuất cho phiên sau: nếu muốn đóng nốt khoảng cách tới mốc 90-100, làm thêm 1 đợt ~50-70
  candidate nữa (ước lượng dựa trên tỉ lệ trúng ~25-35%/candidate của đợt này). Sau khi đạt mốc, quay
  lại việc "nới ngưỡng bigram re-rank sang tự động sửa" đã treo từ đầu phiên.

## 2026-07-24 (đêm, chốt thật) — ĐẠT MỐC 90 dòng real_word_error-family

- Người dùng xác nhận tiếp tục làm tới khi đạt mốc. Làm thêm 2 đợt nhỏ nữa (~40 candidate, cùng
  phương pháp confidence 0.5-0.92 + câu dài ≥4 từ có dấu + loại trùng family đã biết).
- **KẾT QUẢ CUỐI CÙNG: `ground_truth_log.csv` đạt 304 dòng tổng, real_word_error-family đạt ĐÚNG 90
  dòng** (từ 42 lúc bắt đầu phiên hôm nay 2026-07-24 → 90, tức +48 dòng trong toàn bộ phiên). **Đã
  đạt mốc mục tiêu đề ra** (CI ước tính cho recall giờ hẹp hơn nhiều so với ±15% ban đầu).
- Case real_word_error mới đáng chú ý ở 2 đợt cuối: "Giải Đồng"→"Giải Đóng" (lặp nhiều lần trong 1
  bảng thành tích), "Sầu Riêng"→"Sầu Tiếng" (bao bì bánh tráng), "Ẩm Thực"→"Ấm Thực", "Miếu Tiền
  Sư"→"Miều Tiên Sư" + "Ấp"→"Áp" (2 lỗi/1 biển), "Karaoke Thế Quỳnh"→"...Thế quyền", "Ông Võ Quốc
  Thống"→"...Vô...", "Bến Đò"→"Bến Đô", "NAM MÔ A DI ĐÀ PHẬT"→"...ĐÀ PHÁT", "SỨC KHỎE MÓN ĂN...HIỆU
  QUẢ"→"...MÔN ÁN...hiệu QUAN" (3 lỗi/1 banner), "Mẹo: Đậy nắp...lòng trắng"→"Đây nắp...lòng trong"
  (2 lỗi/1 mẹo nấu ăn), "Đùi Ếch Chiên Mè"→"Đùi cách Chiên Mề" (2 lỗi/1 tiêu đề công thức).
- Tìm thêm 3 mẫu bản đồ dày đặc nhãn thật cho Nhóm 1: `L28_V006` frame 45 (Google Earth, nhãn địa
  danh Long Bình/Khánh Bình), `L28_V005` frame 54 (Google Earth nét hơn, Sông Vàm Nao + nhãn Phật
  giáo Hòa Hảo), và đặc biệt `L28_V001` frame 22 — **bản đồ giấy vẽ tay cũ, chữ viết tay chồng chít
  cực dày đặc** (An Phú/Tân Châu/Hồng Ngự/Châu Đốc) — đánh giá đây mới là mẫu KHỚP NHẤT với mô tả gốc
  "bản đồ chữ dày đặc" từ đầu dự án (khác các mẫu Google Earth trước chỉ có nhãn thưa). Tổng cộng có
  5 mẫu bản đồ + vài mẫu chữ khắc đá/thư pháp cách điệu — đủ đa dạng để thử lại hướng Nhóm 1 ở phiên
  sau nếu muốn.
- **Việc tiếp theo (không còn bị chặn bởi thiếu ground truth):** đánh giá lại recall/precision của
  bigram re-rank trên bộ ground truth mới (304 dòng, 90 real_word_error), so sánh với số cũ (07-24
  sáng: 55% recall / 1.7% FP trên 38 case) — nếu recall/precision vẫn ổn định ở cỡ mẫu lớn hơn, có
  thể cân nhắc nới `MIN_CANDIDATE_COUNT`/`MIN_RATIO` trong `bigram_rerank.py` sang chế độ tự động sửa
  (`action="uncertain"` → `action="auto_corrected"` cho case đủ tin cậy), thay vì chỉ cảnh báo như
  hiện tại.

## 2026-07-25 — Đánh giá lại bigram re-rank trên 304 dòng + sửa bug ghi ground truth + acronym mới

- **Phát hiện + sửa 1 bug quan trọng trong chính ground_truth_log.csv:** ~184/304 dòng (phần lớn do
  phiên hôm qua) có cột `ocr_text` bị ghi KHÔNG DẤU (kiểu ghi chú ASCII, vd `"DINH NUI SAM"` thay vì
  `"ĐÌNH NÚI SAM"` thật) — lỗi thao tác khi soạn CSV, KHÔNG phải lỗi OCR thật. Vì bigram re-rank phụ
  thuộc hoàn toàn vào dấu tiếng Việt, việc này làm sai lệch nghiêm trọng đánh giá tự động (kiểm tra
  ban đầu ra FP rate ảo 17.9%, sai gấp 10 lần so với số that). **Đã sửa xong:** viết script đọc lại
  đúng text OCR gốc (có dấu, kể cả rác) từ file JSON `ocr_test_diverse_tuned` theo cặp (video, frame),
  ghi đè cột `ocr_text` cho toàn bộ dòng bị lỗi — dữ liệu nhãn category/note KHÔNG đổi (vẫn đúng, chỉ
  cột ocr_text được khôi phục). **Bài học cho lần sau:** khi thêm dòng vào `ground_truth_log.csv`,
  PHẢI copy-paste NGUYÊN VĂN text OCR có dấu (kể cả khi rác), KHÔNG được diễn giải lại bằng ASCII
  không dấu cho gọn — cột này là dữ liệu MÁY ĐỌC, không phải ghi chú cho người.
- **Đánh giá lại trên 304 dòng (168 dòng real_word_error*/correct sau khi sửa, loại 8 dòng quá dài
  180+ token gây nổ tổ hợp — không đại diện cho trường hợp bình thường):**
  - **Recall: 62/90 (68.9%)** real_word_error*-family được flag đúng — tăng đáng kể so với 55% (21/38)
    đo hôm 07-24, cho thấy con số cũ ổn định/thậm chí khả quan hơn ở cỡ mẫu lớn hơn.
  - **FP rate đo thô: 22/78 (28.2%)** — tăng RẤT NHIỀU so với 1.7% (1/59) hôm 07-24. Sau khi soi kỹ
    22 case bị flag: phần lớn (~12/22) thực ra là **tool bắt ĐÚNG lỗi OCR thật** mà nhãn `correct` của
    ground truth chỉ đánh giá Ở MỨC CÂU/Ý NGHĨA tổng thể (vd "Banh"→gợi ý "bánh" là ĐÚNG vì OCR thật
    sự thiếu dấu), không phải tool sai — đây là hạn chế trong PHƯƠNG PHÁP GÁN NHÃN `correct` (nhãn
    câu-mức-độ, không phải nhãn từng-token), không phải lỗi thuật toán. Sau khi loại các case này,
    **FP THẬT (token vốn đúng bị nghi oan): khoảng 9-10/78 (~12-13%)** — vẫn cao hơn nhiều so với
    1.7% cũ, KHÔNG phải sai số đo, mà là tín hiệu thật.
  - **Nguyên nhân gốc của FP thật (đã xác nhận qua vd cụ thể):** từ vựng ĐỊA PHƯƠNG/PHƯƠNG NGỮ Nam Bộ
    ("vàm" — từ chỉ ngã ba sông, xuất hiện 2 lần bị nghi oan) và TÊN RIÊNG/DANH TỪ CHUYÊN BIỆT ("Vồ"
    trong tên cá "Cá Vồ Cờ", "Lê" trong tên người, "Đi"/"Cờ" trong tên chương trình/logo) — các từ
    này ĐÚNG NGỮ PHÁP nhưng HIẾM trong corpus tin tức tổng quát dùng để build bảng bigram, nên bằng
    chứng ngữ cảnh của chúng gần 0, dễ bị 1 candidate phổ biến hơn "thắng" oan.
  - **Kết luận: CHƯA NÊN nới ngưỡng sang tự động sửa.** Recall tăng là tin tốt, nhưng FP thật (~12-13%)
    là rủi ro thực sự cao hơn nhiều so với ước tính ban đầu — tự động sửa lúc này sẽ làm hỏng khoảng
    1/8 từ đúng thuộc nhóm địa phương/tên riêng. Đề xuất hướng giảm FP trước khi tính lại chuyện nới
    ngưỡng: loại token đã match `domain_vocab`/tên riêng đã biết ra khỏi phạm vi bigram re-rank
    (tương tự cách domain_vocab đã được ưu tiên hơn acronym trong resolver chính), hoặc bổ sung
    corpus địa phương (báo/tài liệu miền Tây) vào bảng tần suất bigram thay vì chỉ dùng tin tức tổng
    quát toàn quốc.
- **Ghi chú kỹ thuật (hạ tầng đánh giá):** sandbox KHÔNG giữ tiến trình nền qua các lệnh bash riêng
  biệt (giống phát hiện 07-24), và mỗi lệnh bash bị giới hạn cứng 45 giây — đánh giá 168 dòng với
  `dictionary.suggest()`/near-words edit-distance tốn ~1-2s/token chưa cache phải chia làm ~10 lệnh
  liên tiếp, lưu trạng thái (cache + kết quả) ra pickle giữa các lệnh để resume. Cũng phát hiện 1 dòng
  ground truth cũ (`L28_V006` frame 72, category `inconclusive`) có 180 token do OCR đọc cả 1 khung
  cảnh flycam/bản đồ dày đặc thành 1 chuỗi lẫn lộn — gây nổ tổ hợp candidate (edit-distance-2 trên
  alphabet 334 ký tự cho token dài) khi chạy qua `dictionary.suggest()`, phải giới hạn độ dài
  token/dòng khi đánh giá hàng loạt (không ảnh hưởng pipeline thật vì dòng này vốn đã `inconclusive`,
  không dùng để tính recall/FP).
- **Nhận acronym whitelist bổ sung từ đồng đội** (file `Acronym whitelist.docx` gửi qua Cowork, đúng
  việc "chờ người ngoài nhóm" đã ghi ở mục Việc còn treo) — đã lọc theo TIÊU CHÍ CŨ (07-22: ưu tiên mã
  dài/phân biệt rõ, loại mã 1-2-3 chữ dễ trùng syllable/rác OCR) và **thêm 55 acronym mới** vào
  `ACRONYM_WHITELIST` trong `regex_rules.py` (nhóm cơ quan nhà nước dài, doanh nghiệp/kế toán phân
  biệt rõ, CNTT/Internet/tài chính/y tế/tổ chức quốc tế/tiếng Anh phổ biến — xem comment chi tiết
  trong code về từng mục ĐƯỢC/KHÔNG ĐƯỢC thêm và lý do). **Chủ động loại** nhóm pháp luật chuyên sâu,
  giáo dục ngắn (GS/PGS/TS/CĐ/GV/HS/SV — giữ nguyên quyết định 07-22), thời gian (AD/BC/AM/PM...),
  đơn vị đo (đã có `match_measurement()` riêng) — theo đúng tinh thần bảo thủ đã thiết lập.
  File gốc còn có 2 mục CHƯA wiring vào pipeline (khác cơ chế với acronym, cần match cụm từ nhiều
  token + giữ nguyên hoa-thường, không phải chuẩn hóa như acronym): danh sách **địa danh tỉnh/thành
  cũ→mới sau sáp nhập** (lưu tại `PLACENAME_MAP`, 26 mapping) và **từ điển thương hiệu quốc tế** (lưu
  tại `BRAND_WHITELIST`, 77 tên) — cả 2 đã lưu làm dữ liệu tham khảo trong `regex_rules.py`, CHƯA có
  cơ chế áp dụng thật (cần thiết kế riêng, không phải việc nhỏ) — để dành việc này cho phiên sau nếu
  ưu tiên.

## 2026-07-25 (tiếp) — Wiring proper-noun whitelist, thử giảm FP bigram (thất bại, đã revert), thử lại Nhóm 1

- **Wiring `PLACENAME_MAP`/`BRAND_WHITELIST` xong** theo hướng an toàn đã thống nhất với người dùng
  (chỉ dùng để LOẠI token khỏi các luồng sửa lỗi khác, KHÔNG tự đổi tên cũ→mới). Code mới:
  `regex_rules.find_proper_noun_spans()` (quét cụm token khớp phrase dài nhất trước, không phân biệt
  hoa/thường, giữ nguyên token gốc) + wiring vào `correct_text()` (Bước 0.5, chạy trước cả resolver
  chính) — token khớp được gán `source="proper_noun_whitelist"`, tự động không bị dictionary/
  domain_vocab/regex/bigram re-rank động vào (vì bigram overlay chỉ áp dụng cho `source=="dict_exact"`).
  Đã test thủ công: "Bình Dương", "Ajinomoto" được bảo vệ đúng, "vàm"/"Vồ" (không có trong 2 whitelist
  này) vẫn được xử lý bình thường như trước — không có regression.
- **Thử giảm FP bigram bằng cách loại token đã khớp `domain_vocab` khỏi phạm vi bigram re-rank —
  ĐÃ THỬ VÀ THẤT BẠI, ĐÃ REVERT.** Đánh giá lại trên 304 dòng: recall rớt thảm từ 68.9% xuống 32.2%
  (FP giảm từ 28.2%→10.3%, nhưng đánh đổi quá tệ). **Nguyên nhân tìm ra:** `domain_vocab.json` (build
  từ tần suất OCR thô, threshold ≥3 video, KHÔNG phân biệt đúng/sai) đã bị "nhiễm" chính các lỗi OCR
  hệ thống LẶP LẠI qua nhiều video — vd `"mất"` (sai, xem đúng phải là "mắt") có tần suất 7 trong
  domain_vocab vì là lỗi đọc ổn định của logo show "ĐÔI MẮT MEKONG", trong khi `"mắt"` (đúng) KHÔNG hề
  có trong domain_vocab (0 lần, vì hiếm khi được đọc đúng). Tương tự `"ghiên"` (sai, 6 lần) vs
  `"ghiền"` (đúng, 0 lần), `"khoe"` (sai, 8 lần) vs `"khỏe"` (đúng, 0 lần). Loại domain_vocab khỏi
  bigram vô tình BẢO VỆ chính các lỗi hệ thống lặp lại này khỏi bị bigram re-rank bắt — đây lại chính
  là nhóm case bigram re-rank đang làm TỐT NHẤT (đóng góp phần lớn recall 68.9%). **Đã revert hoàn
  toàn**, giữ nguyên hành vi bigram re-rank như trước (chỉ thêm lớp bảo vệ proper-noun-whitelist ở
  trên, không đụng gì khác) — xem comment chi tiết trong `post_ocr_correction.py` để không ai thử lại
  ý tưởng này mà không đọc cảnh báo trước. **Đây là bằng chứng cụ thể xác nhận rủi ro đã ghi nhận từ
  07-22** ("domain_vocab với floor thấp có thể lẫn lỗi OCR hệ thống").
  **Kết luận: chưa tìm được cách giảm FP an toàn — vẫn giữ nguyên khuyến nghị KHÔNG nới ngưỡng tự động
  sửa**, cần hướng khác (vd corpus địa phương cho bảng bigram, hoặc lọc domain_vocab bằng cách phát
  hiện "cặp gần giống nhau trong domain_vocab mà 1 bên tần suất thấp hơn nhiều" — nghi ngờ là biến thể
  lỗi OCR của bên kia, tương tự cách `watermark_vocab.py` đã tìm biến thể HTV/HTM/HUV).
- **Thử lại Nhóm 1 (bản đồ chữ dày đặc) với 5 mẫu bản đồ thật đã tìm được** (`L28_V004` frame 233,
  `L28_V001` frame 51 và 22, `L28_V005` frame 27 và 54) — so sánh box height/box count/confidence của
  186 box trong 5 frame này với 1237 box của 78 frame category `correct`:
  - **Box height: KHÔNG phân biệt được** (median 26px vs 25px, gần như giống hệt nhau) — xác nhận lại
    kết luận 07-24, KHÔNG phải do mẫu cũ sai loại (lần này đã dùng đúng ảnh bản đồ thật) mà là do
    chính 5 mẫu bản đồ CŨNG không đồng nhất: `L28_V001` frame 51/22 (bản đồ label thưa, chữ khá to,
    median 41-43px) khác hẳn `L28_V005` frame 27/54 (bản đồ label dày đặc thật, chữ rất nhỏ, median
    14-16px) — 2 loại "bản đồ" có đặc điểm box-size trái ngược nhau, trung bình cộng lại triệt tiêu
    tín hiệu.
  - **Box count: KHÔNG phân biệt được** — frame `correct` cũng có frame lên tới 139 box (menu/công
    thức nấu ăn liệt kê dài), chồng lấn hoàn toàn với range 16-69 box của 5 frame bản đồ.
  - **Confidence: CÓ tín hiệu nhưng không đồng nhất** — 3/5 frame bản đồ (label dày đặc thật) có
    median confidence thấp rõ rệt (0.556-0.595) so với baseline `correct` (0.808), nhưng 2/5 frame
    (label thưa, rõ nét — vd Google Earth zoom gần) lại có confidence CAO bình thường (0.784-0.846) dù
    vẫn là "bản đồ". Tức là tín hiệu thấp không đến từ việc "đây là bản đồ" mà đến từ độ zoom/độ nét
    của khung hình cụ thể — không phải đặc điểm cố định của thể loại Nhóm 1.
  - **Kết luận (lần 2, dùng đúng mẫu bản đồ thật, không phải logo/font trang trí như 07-24):** KHÔNG
    có tín hiệu OCR-output nào (box-size/box-count/confidence) tách được Nhóm 1 một cách đáng tin cậy
    — vấn đề nằm ở NỘI DUNG ẢNH (mật độ chữ thật trong khung hình), không phải thứ đo được từ số liệu
    OCR đầu ra. Muốn tiến xa hơn cần 1 tín hiệu KHÁC HẲN (vd phân tích ảnh gốc trực tiếp — mật độ
    cạnh/texture, không chỉ dựa vào box OCR) — đây là thay đổi phạm vi lớn hơn nhiều so với 1 guard
    nhỏ trong hậu xử lý, nên bàn với leader trước khi đầu tư tiếp, KHÔNG nên tự làm thêm ở tầng
    post-correction nữa.

---

## 2026-07-30 — Đã gửi module cho lead/tech lead test, chưa có phản hồi. Tranh thủ chờ: profiling
post-correction (xong, tìm ra thủ phạm mới) + test motion-blur (viết script, KHÔNG chạy được ở đây)

**Bối cảnh**: đã gửi module cho lead/tech lead test, chưa có phản hồi. Làm 2 việc không cần chờ
dataset chính thức, tận dụng lúc rảnh: (1) profile hiệu năng post-correction chế độ lexicon-only
(không Hunspell) để tìm điểm nghẽn CÒN LẠI ngoài Hunspell (xem entry 07-22 tối), (2) test giả lập
motion-blur để có số liệu cụ thể trước khi báo lead về rủi ro "video hành trình rung máy" thay vì chỉ
suy đoán.

**QUAN TRỌNG — giới hạn môi trường phiên này**: phiên Cowork chạy trong sandbox Linux KHÔNG có
GPU/PaddleOCR/VietOCR/torch cài sẵn (đã kiểm tra: không có `nvidia-smi`, không có package nào trong
số đó). `.venv` thật của project là Windows-native (chứa `.exe`), không gọi được từ sandbox Linux dù
có GPU hay không. Vì vậy CHỈ chạy được phần thuần Python không phụ thuộc model thị giác (post-
correction, lexicon dictionary) — phần cần PaddleOCR/VietOCR (motion-blur test) phải chạy trên máy
thật, đã viết sẵn script `test_motion_blur.py` cho việc đó (xem dưới).

**1) Profile post-correction (lexicon-only) — ĐÃ CHẠY XONG, tìm ra thủ phạm mới:**
- Setup: `LexiconDictionary` (9.805 từ đơn từ `vi_wordlist.txt` bundle trong repo) + `domain_vocab`
  thật (1.186 từ) + `vi_bigram_freq.tsv` thật (1.646.306 cặp), dùng `cProfile` trên text OCR THẬT lấy
  từ `data/ocr/L28_a/L28_V001.json` (403 keyframe, 1.228 text box).
- Do sandbox không đủ thời gian chạy hết 1.228 box qua `cProfile` (đã thử, timeout), chỉ profile được
  150 box đầu — nhưng ĐỦ để thấy rõ pattern: **150 box mất 36 giây (240ms/box)**, và profiler cho thấy
  gần như 100% thời gian đó nằm trong `LexiconDictionary.suggest()` (dòng `viet_dictionary.py:213`) và
  hàm `_edits1()` nó gọi đệ quy — CHỨ KHÔNG PHẢI `domain_vocab` lookup (dict/set lookup, cực rẻ) như
  nghi ngờ ban đầu ở entry 07-22 tối.
- **Nguyên nhân cụ thể**: bảng chữ cái tự sinh từ wordlist tiếng Việt có dấu dài **108 ký tự**
  (`_alphabet_from_wordlist()`) so với ~26 ký tự tiếng Anh mà thuật toán Norvig gốc (`_edits1`) được
  thiết kế cho. Với 1 token 4 ký tự, `_edits1()` một mình đã sinh ra **969 candidate**. Khi
  `suggest()` phải leo lên edit-distance-2 (không tìm thấy candidate hợp lệ ở edit-distance-1 — hay
  gặp với text OCR nhiều lỗi), code hiện tại gọi `_edits1()` **LẶP LẠI cho TỪNG candidate edit-
  distance-1** (`for e1 in self._edits1(normalized): edit2 |= self._edits1(e1)` —
  `post_ocr_correction.py`/`viet_dictionary.py:227-233`) → với ~900-1000 candidate edit1, đây là phép
  nhân tổ hợp: đo thực tế thấy chỉ 55 lần gọi `suggest()` nhưng kéo theo **49.369 lần gọi `_edits1()`**
  (trung bình ~900 lần gọi con/1 lần `suggest()` cần escalate lên edit2).
- **Ý nghĩa**: bài học 07-22 tối ("bỏ Hunspell/spylls là đủ, còn lại nhanh") KHÔNG hoàn toàn đúng nếu
  dataset có nhiều token OCR rác/không khớp edit-distance-1 (buộc leo edit-distance-2) — riêng
  `LexiconDictionary` thuần cũng có thể chậm đáng kể trên dataset lớn hơn, KHÔNG phải chỉ do Hunspell.
  Điều này quan trọng cho lo ngại "video hành trình dài hơn/nhiều hơn" đã nêu — cần theo dõi khi có
  dataset chính thức, không giả định lexicon-only luôn đủ nhanh.
- **Hướng sửa khả thi (CHƯA LÀM, ghi lại để cân nhắc)**: kỹ thuật kiểu SymSpell — tiền tính sẵn tập
  "xóa 1-2 ký tự" (deletes, rẻ hơn NHIỀU so với sinh đủ deletes+replaces+inserts vì không nhân với
  kích thước bảng chữ cái) của TỪNG từ trong wordlist lúc load, dựng index ngược 1 lần; lúc `suggest()`
  chỉ cần sinh deletes của TOKEN QUERY (rẻ, ~len+1 candidate) rồi tra index thay vì sinh toàn bộ
  candidate rồi lọc known. Đánh đổi: tốn RAM hơn (index deletes toàn bộ 9.805 từ) và code phức tạp hơn
  — chưa triển khai, chỉ ghi hướng lại vì đây là finding MỚI (khác nghi ngờ domain_vocab lookup ban
  đầu).
- Script profiling lưu tại `profile_post_correction.py` (thư mục outputs của phiên Cowork này, chưa
  copy vào repo — có thể yêu cầu Cowork tạo lại nếu cần chạy lại/mở rộng full 1.228 box trên máy thật
  không bị giới hạn 45s).

**2) Test giả lập motion-blur — CHỈ VIẾT ĐƯỢC SCRIPT, CHƯA CHẠY ĐƯỢC (do giới hạn sandbox nêu trên):**
- Đã viết `test_motion_blur.py` (thư mục outputs của phiên Cowork này) — thiết kế: chọn 18 keyframe từ
  `data/processed/ocr_test_diverse_tuned` (đã có sẵn confidence gốc nhờ `save_confidences: true`), áp
  Gaussian blur + downscale-upscale mô phỏng rung máy/mất chi tiết do nén ở 3 mức (nhẹ/vừa/nặng), chạy
  LẠI VietOCR recognize trên crop từ ảnh blur nhưng DÙNG LẠI box đã detect từ ảnh gốc (cố ý — cô lập
  biến số "confidence rớt do blur" khỏi "detection có còn tìm thấy box không", tránh trộn 2 nguyên
  nhân). So sánh confidence mới vs gốc, đếm % box rớt từ >= 0.25 xuống dưới 0.25 (sẽ bị
  `confidence_reject` xóa oan).
- **CẦN CHẠY TRÊN MÁY THẬT** (Windows, trong `.venv` của project, có GPU): `cd backend` rồi
  `python ../test_motion_blur.py`. Chưa tự chạy được ở đây vì lý do môi trường đã nêu ở đầu entry này
  — đây là việc còn treo, xem mục "Việc còn treo" cập nhật bên dưới.

---

## 2026-07-30 (tiếp) — Lead phản hồi test module + phát hiện bug mới (loanword bị "sửa" sai)

**Lead đã test module** (KHÔNG liên quan 2 việc profiling/motion-blur ở entry trên — lead test độc
lập, chưa test phần vừa làm ở entry trên). Phản hồi của lead (6 ý, giữ nguyên ý gốc):
1. Hỏi có code chấm điểm không.
2. File JSON gửi lead là từ bản CŨ, chạy `recognizer: "paddleocr"` (rec model gốc của PaddleOCR,
   không hỗ trợ tiếng Việt tốt) nên lỗi tiếng Việt nhiều (vd "HITZHING", "OU S THROUGHA" trong
   screenshot lead gửi — đây chính xác là kiểu lỗi nhận dạng ký tự của rec model không phải tiếng
   Việt, KHÔNG phải lỗi post-correction).
3-4. Lead tự test lại bằng VietOCR thuần (`recognizer: "vietocr"`, đúng config hiện tại của
   `configs/ocr_extraction.yaml`) thì thấy ổn hơn nhiều.
5-6. Nhưng post-correction hiện tại "chỉ giải quyết được phần nhỏ", không cải thiện nhiều, và có lúc
   SỬA SAI (đúng thành sai) chứ không chỉ đúng thành đúng.

**Trả lời ý 1 (có code chấm điểm không) — ĐÃ KIỂM TRA, câu trả lời là CHƯA CÓ script chấm điểm tái sử
dụng được**: có `data/processed/keyframes_test_diverse_tuned/ground_truth_log.csv` (310 dòng, cột
`video,frame,ocr_text,confidence,category,true_text_or_note`) và các con số recall/false-positive đã
báo cáo trong TIEN_DO_OCR.md (vd 68.9% recall / ~12-13% FP của bigram re-rank, entry 07-25) — NHƯNG
những con số này được tính RA MỘT LẦN (thủ công/ad-hoc trong phiên làm việc lúc đó), KHÔNG có 1 script
`.py` checked-in trong repo mà ai đó (kể cả lead) có thể chạy lại để tự kiểm chứng/tái tạo con số. Đây
là lỗ hổng thật — `evaluation/eval_backend.py`/`eval_fastapi.py` hiện có chỉ đánh giá retrieval
(semantic/temporal query), KHÔNG liên quan OCR post-correction. **Cần làm**: viết 1 script eval chuẩn
đọc `ground_truth_log.csv`, chạy `correct_text()` qua toàn bộ, tính recall/precision/FP có thể tái lập
được — ưu tiên cao vì lead đang hỏi đúng chỗ thiếu này.

**Điều tra ý 5-6 (post-correction "sửa sai") — ĐÃ TÌM RA 1 NGUYÊN NHÂN CỤ THỂ, TÁI LẬP ĐƯỢC**: từ
screenshot user gửi (so sánh `data/ocr/L21/L21_V027.json` vs `data/processed/ocr_test_diverse_tuned/
L21/L21_V027.json`), phát hiện "TOUR" (đúng, từ mượn tiếng Anh rất phổ biến trong tin tức du lịch VN
— "TOUR NỘI ĐỊA") bị post-correction SỬA THÀNH "tout" (vô nghĩa). Đã dựng lại bug bằng
`LexiconDictionary` thật trong sandbox (thuần Python, không cần OCR model):
```
dictionary.exists("TOUR") -> False   (wordlist tieng Viet khong co tu muon "tour")
dictionary.suggest("TOUR") -> ["tout"]   ("tout" co trong wordlist, tan suat thap (54), tinh co
                                          nam trong edit-distance-1 cua "tour")
```
**Đây là 1 LỚP LỖI HỆ THỐNG, không phải case đơn lẻ** — test thêm 1 loạt từ mượn tiếng Anh rất thường
gặp trong caption truyền hình/giải trí VN, hầu hết đều bị "sửa" sai tương tự vì wordlist (Viet74K/
underthesea) không chứa từ mượn:
| token gốc (đúng) | suggest() trả về (SAI) |
|---|---|
| tour | tout |
| show | shop |
| live | lie |
| hot | hoạt |
| check | chức |
| note | nghe |
| gold | golf |
| style | etylen |
| fan | an |
| clip | elip |
| trend | treng |

(`video`, `online`, `trailer` may mắn KHÔNG bị sửa sai — `video` có sẵn trong wordlist, `online`/
`trailer` không có candidate edit-distance nào nên bị bỏ qua/giữ nguyên "uncertain", không phải vì cơ
chế bảo vệ nào có chủ đích).

**Nguyên nhân gốc**: resolver Bước 4 (catch-all, `post_ocr_correction.py:259-264`) coi BẤT KỲ token
không match tự điển tiếng Việt nào cũng là "lỗi chính tả cần sửa", không phân biệt được "lỗi OCR thật"
với "từ mượn tiếng Anh hợp lệ nhưng ngoài phạm vi tự điển tiếng Việt". Đây chính là cơ chế đứng sau
lời than phiền "lúc đúng hơn lúc sai" của lead — không phải lỗi ngẫu nhiên, mà là 1 lỗ hổng thiết kế
có thể liệt kê/dự đoán được.

**Hướng sửa khả thi (CHƯA làm, cần bàn hướng trước khi code)**:
- Thêm 1 danh sách whitelist từ mượn tiếng Anh thường gặp trong media/giải trí (tương tự cơ chế
  `PLACENAME_MAP`/`BRAND_WHITELIST` đã có trong `regex_rules.py`, xem "Việc còn treo" mục thiết kế cơ
  chế áp dụng 2 whitelist đó — có thể gộp chung 1 lần thiết kế).
- HOẶC: thêm 1 guard đơn giản hơn trong `viet_dictionary.py`/resolver — token thuần chữ cái không dấu,
  xuất hiện trong 1 danh sách "English-looking" (hoặc đơn giản là: không sửa token nếu candidate
  suggest() có tần suất quá thấp/token gốc "trông hợp lệ" hơn candidate) — cần thử nghiệm, chưa có số
  liệu để chọn ngưỡng.
- Cả 2 hướng đều cần ground truth/danh sách từ mượn thực tế từ dataset thật để không đoán mò.

---

## 2026-07-30 (tiếp, chốt phiên) — Viết xong script chấm điểm + sửa 2 bug (loanword + hiệu năng), test suite pass

**1) Đã viết `eval_post_correction.py`** (đọc `ground_truth_log.csv`, chạy pipeline that (dictionary=
merged, domain_vocab that, bigram_table that), tra loi cau hoi #1 cua lead). Ho tro `--limit-real/
--offset-real/--limit-correct/--offset-correct` de chay theo batch nho — CAN THIET trong sandbox
Cowork (gioi han ~45s/lenh), KHONG can thiet tren may that (chay 1 lenh full la du, khong co han che
thoi gian nay). Ket qua do duoc (chi cong nhung dong khong bi comment, 304/310 dong sau khi bo dong
chia section):

  - **real_word_error* (90 dong)**: `bigram_flagged` (nghi van, chi log KHONG tu sua) = **67/90 =
    74.4%** (tuong duong so cu 68.9% cua 07-25, chenh lech nho do khac cach dem/state hien tai). **QUAN
    TRONG — tra loi truc tiep phan hoi #5 cua lead**: `dict_suggest` (Luong 1, THAT SU tu dong sua
    text) = **0/90 = 0%**. Nghia la co che HIEN TAI (post_ocr_correction) KHONG BAO GIO tu dong sua
    duoc loai loi real_word_error (dung thiet ke: token sai VAN la 1 tu that nen dictionary khong thay
    gi sai) — CHI gan nhan nghi van cho nguoi review, KHONG cai thien text output. Day CHINH LA con so
    cu the cho "chi giai quyet duoc phan nho" ma lead noi.
  - **correct (78 dong, cau von dung)**: `bigram_flagged` OAN (FP) = **25/78 = 32.1%** (cao hon so cu
    12-13% cua 07-25 — batch cuoi offset 60-78 roi nhieu vao caption toan chu hoa + tu dia phuong mien
    Tay (vd "vàm", da biet la diem yeu tu 07-25) nen keo trung binh len, KHONG han la regression that;
    CAN luu y 1 vi du bat thuong khi doc ket qua: dong `L27_V005/152` ("Tại bài biển...") bi flag "bài"
    -> "bãi" — day CO THE la bigram_rerank dung (thuc te la loi that, "bai bien" -> "bãi biển"), khong
    phai FP that, ma la ground_truth_log.csv gan nham category "correct" cho dong nay — CAN kiem tra
    lai nhan CSV, KHONG lay 32.1% lam con so tuyet doi tin cay 100%.
  - **over-correction (dict_suggest sua NHAM tu von dung, kieu bug loanword)**: **0/78 = 0%** SAU KHI
    sua (xem muc 2 duoi) — xac nhan fix hoat dong tren mau ground truth hien co (mau nay KHONG chua
    loanword tieng Anh tinh co, nen khong phai bang chung day du, nhung it nhat khong regress).

**2) Đã sửa 2 bug (khong chi ghi nhan suong):**
  - **Bug loanword** (`tour`->`tout`... da phat hien o entry truoc): them `ENGLISH_LOANWORD_WHITELIST`
    + ham `match_loanword()` vao `regex_rules.py`, wiring vao `classify()` (chay o Buoc 2 cua resolver,
    truoc khi roi xuong Buoc 4 catch-all/dict_suggest). Da xac nhan lai bang `LexiconDictionary` that:
    ca 11 tu da phat hien sai (tour, show, live, hot, check, note, gold, style, fan, clip, trend) gio
    deu qua `source="regex"`/category="loanword", giu nguyen 100%, KHONG con bi sua thanh tu vo nghia.
    Danh sach hien la TAP KHOI DIEM (nhu ACRONYM_WHITELIST luc dau) — can mo rong khi gap tu muon moi
    trong data that.
  - **Bug hieu nang nghiem trong** (phat hien TINH CO khi chay eval script tren du lieu that): 1 token
    dai/toan so-dau cau (dong `L29_V001/307`, chuoi so dien thoai dinh lien "01:0948.993.404-
    0972.620.565") lam `LexiconDictionary.suggest()` mat **23 GIAY rieng no** do buoc leo edit-
    distance-2 bung no to hop (~(2×len+1)×108 candidate edit1, nhan len o edit2). Da them 2 lop guard
    trong `viet_dictionary.py`: (a) tra ve `[]` ngay neu token >20 ky tu hoac ty le chu-cai <50% (token
    ro rang la rac/so, khong phai tu tieng Viet); (b) CHI escalate len edit-distance-2 khi token ≤12 ky
    tu (tu don tieng Viet dai nhat trong wordlist that su chi 17 ky tu, 99% duoi 11 — xem so lieu do
    trong entry nay) — cac token dai hon van duoc thu edit-distance-1 (re, tuyen tinh) nhung khong con
    escalate len edit-distance-2 (dat, bac hai). Sau fix, token gay 23s giam xuong **0.034s**. Day la
    phat hien MOI, khac han thu pham profiling da tim truoc do (dau phien 07-30, LexiconDictionary
    noi chung do alphabet 108 ky tu) — LOP NAY cu the la ve token DAI/RAC, khong phai ve alphabet don
    thuan.
  - **Test suite van pass sau 2 fix**: `pytest tests/test_post_ocr_correction.py` (13 test) +
    `tests/test_bigram_rerank.py` (6 test) — chay lai duoc trong sandbox nay (da `pip install pytest`),
    KHONG regression nao.

**File moi/da sua**: `eval_post_correction.py` (moi, backend/), `regex_rules.py` (them
`ENGLISH_LOANWORD_WHITELIST` + `match_loanword()`), `viet_dictionary.py` (them 2 guard trong
`LexiconDictionary.suggest()`).

**Con lai (chua lam, ghi vao "Viec con treo")**: mo rong `ENGLISH_LOANWORD_WHITELIST` khi co du lieu
that; kiem tra lai nhan "correct" cua vai dong CSV nghi co the sai (vd L27_V005/152); bao lai lead voi
so lieu cu the o tren.

---

## 2026-07-30 (tiếp, chốt phiên thật) — Kết quả `test_motion_blur.py` chạy trên máy thật (user tự chạy)

**Đã chạy xong trên máy thật** (Windows, GPU, VietOCR thật) — 18 keyframe, 3.939 phép so sánh box
(box detect từ ảnh gốc, recognize lại trên ảnh blur, xem thiết kế script ở entry đầu phiên 07-30).
KẾT QUẢ NGHIÊM TRỌNG — xác nhận rõ ràng lo ngại ban đầu về "video hành trình rung máy" là **rủi ro
THẬT, không phải suy đoán**:

| Mức blur | avg confidence (gốc -> sau blur) | % box rớt từ ≥0.25 xuống DƯỚI 0.25 (bị `confidence_reject` xóa oan) |
|---|---|---|
| nhẹ  | 0.573 -> 0.370 (giảm 0.204) | **508/1.313 = 38.7%** |
| vừa  | 0.573 -> 0.274 (giảm 0.299) | **732/1.313 = 55.8%** |
| nặng | 0.573 -> 0.238 (giảm 0.335) | **726/1.313 = 55.3%** |

**Ý nghĩa**: ngay cả mức blur NHẸ (mô phỏng rung máy nhẹ) cũng đã làm **~39% box text hợp lệ bị xóa
oan** bởi `confidence_reject_threshold` hiện tại (0.25) — không phải vài phần trăm nhỏ, mà là gần 2
trong 5 box đọc được bình thường sẽ biến mất nếu data hành trình thật có rung máy tương tự. Mức
vừa/nặng mất hơn MỘT NỬA số box. Đây là bằng chứng số liệu cụ thể cho thấy pipeline hiện tại (tuned/
test trên keyframe tĩnh, ít rung) **CHƯA sẵn sàng cho video hành trình di chuyển** nếu không điều
chỉnh gì.

**Lưu ý 1 điểm bất thường (đáng nghi, cần theo dõi khi có thêm data)**: % box rớt ở mức "nặng" (55.3%)
THẤP HƠN nhẹ hơn 1 chút so với mức "vừa" (55.8%) dù avg confidence mức nặng thấp hơn hẳn (0.238 vs
0.274) — nghịch lý này gợi ý VietOCR có thể phản ứng KHÔNG đơn điệu (non-monotonic) với blur cực nặng
(có thể model "đoán liều" 1 câu trả lời ngắn/đơn giản với confidence cao giả tạo khi ảnh quá mờ, thay
vì confidence thấp đều đặn) — CHƯA điều tra sâu, chỉ ghi nhận lại, không nên bỏ qua khi phân tích thêm.

**Hướng xử lý cần bàn với team/lead (CHƯA tự quyết định, đây là quyết định sản phẩm, không phải chi
tiết code)**:
  1. Có cần ngưỡng `confidence_reject_threshold` THÍCH ỨNG (adaptive) theo mức độ rung/blur ước lượng
     của video, thay vì 1 số cố định 0.25 cho mọi loại video?
  2. Có cần bước tiền xử lý ảnh (deblur/sharpen) trước khi đưa vào VietOCR cho video hành trình?
  3. Hay chấp nhận mất mát này (vì OCR bị rung/mờ thật sự khó đọc kể cả với mắt người) và chỉ cần BÁO
     TRƯỚC cho lead/team biết mức độ mất mát dự kiến, không sửa gì thêm ở tầng post-processing?
  4. Chưa test detection (PaddleOCR) có còn TÌM THẤY box khi ảnh blur hay không (script hiện tại cố ý
     dùng lại box đã detect từ ảnh gốc để cô lập biến số — nếu muốn biết detection có "mù" luôn không
     tìm thấy box nữa, cần 1 test riêng chạy full detect+recognize trên ảnh blur, CHƯA làm).

---

## 2026-07-30 (rà nhãn CSV) — Rà lại toàn bộ 25 dòng "correct" bị bigram flag: FP 32.1% BỊ THỔI PHỒNG

**Làm gì**: đọc chi tiết (câu gốc + token bị flag + candidate) của TOÀN BỘ 25/78 dòng category=`correct`
bị `bigram_flagged` trong lần chấm điểm trước (xem entry 07-30 chốt phiên), phân loại thủ công từng
dòng: có phải false-positive THẬT (bigram sai, câu vốn đúng hoàn toàn) hay là **nhãn CSV bị gán sai**
(câu thực ra CÓ lỗi, annotator bỏ sót/chấm nhanh, không phải "correct" thật).

**KẾT QUẢ — phân loại cả 25 dòng**:
  - **~20/25 dòng: nhãn CSV có vẻ SAI, không phải false-positive thật.** Đa số rơi vào 2 kiểu:
    1. Câu **THỰC SỰ CÓ lỗi chính tả/thiếu dấu** mà annotator bỏ sót — vd `L26_V002/45` + `L26_V002/36`
       "Banh Rán" (thiếu dấu, đúng phải là "Bánh Rán"), `L27_V003/17` "Cảnh sác" (đúng "Cảnh sắc"),
       `L30_V003/1` "quàn lý"/"sức khoe" (đúng "quản lý"/"sức khỏe"), `L27_V005/152` "bài biển" (đúng
       "bãi biển"), `L28_V003/219` "đặc SAN" (đúng "đặc sản"), `L28_V006/16` "Đên" (đúng "Đến")... —
       BIGRAM ĐÃ BẮT ĐÚNG lỗi thật, KHÔNG phải flag oan.
    2. Câu **rác/garbled hoàn toàn** (không phải "đúng" theo nghĩa nào) — vd `L28_V006/31` (dòng cực
       dài toàn từ vô nghĩa: "CYTHANNICAL TRANCHAU... GINNMY..."), `L30_V003/42` (chụp màn hình hộp
       thư Gmail, lẫn icon/nút bấm bị OCR thành chữ cái đơn lẻ, KHÔNG phải câu tiếng Việt tự nhiên),
       `L29_V006/125`, `L26_V005/55`, `L26_V006/25` (đều lẫn watermark rác "AJINOMOTO"/tiếng Anh vô
       nghĩa) — gán "correct" cho các dòng này là KHÔNG hợp lý ngay từ đầu.
    3. Dòng credit phim (`L29_V003/262`, `L29_V002/331`: "Kịch bản... Đạo diễn... Quay phim...") vừa
       chứa TÊN RIÊNG hiếm gặp (đã biết là nguyên nhân FP từ 07-25) VỪA chứa từ rác thật
       ("Horlnam"/"Consectionalize"...) — cũng không nên gán "correct" đơn giản.
  - **~4-5/25 dòng: có vẻ là false-positive THẬT** (câu đúng hoàn toàn, bigram flag sai) — vd
    `L30_V002/6` "gieo con chữ" (thành ngữ hợp lệ), `L28_V005/90` "Cá Vồ" (tên loài cá thật, hiếm gặp
    trong corpus tin tức), `L26_V002/85` "Đuôi Heo"/"Heo" (tên món ăn thật trong menu) — đều là DANH
    TỪ/THÀNH NGỮ CHUYÊN BIỆT hiếm gặp trong corpus tin tức tổng quát, ĐÚNG NHƯ nguyên nhân FP đã ghi
    nhận từ 07-25 (không phải phát hiện mới).

**KẾT LUẬN QUAN TRỌNG**: con số **FP 32.1%** đo được ở entry trước **KHÔNG ĐÁNG TIN CẬY** — phần lớn
(~80%) không phải bigram re-rank sai, mà là ground truth gán nhãn "correct" quá dễ dãi cho những câu
thực ra có lỗi hoặc là rác hoàn toàn. **Tỷ lệ false-positive THẬT (trên câu ĐÚNG HOÀN TOÀN thật sự) ước
lượng lại chỉ khoảng ~5/78 ≈ 6%** — thấp hơn NHIỀU so với con số 12-13% (07-25) và 32.1% (07-30) đã
báo cáo trước đây, và nguyên nhân chính vẫn là danh từ riêng/tên món ăn/thành ngữ hiếm gặp (đã biết),
KHÔNG có nguyên nhân mới nào phát sinh.

**Ý nghĩa cho quyết định "có nên nới ngưỡng bigram sang tự động sửa không" (câu hỏi treo từ 07-25)**:
tin tốt hơn tưởng — bigram re-rank có vẻ CHÍNH XÁC HƠN nhiều so với số liệu cũ cho thấy. Nhưng **CHƯA
nên vội nới ngưỡng** vì lý do khác: cần dọn lại `ground_truth_log.csv` trước (re-label chính xác các
dòng đã liệt kê ở trên) để có số liệu THẬT đáng tin, rồi mới đo lại recall/FP chuẩn xác trước khi quyết
định.

**Việc cần làm tiếp (khuyến nghị, KHÔNG cần hỏi lead — đây là việc nội bộ OCR)**:
1. Sửa lại category của ~20 dòng đã liệt kê ở trên trong `ground_truth_log.csv` (đổi "correct" thành
   category đúng hơn: `real_word_error`/`minor_diacritic`/`noise_group1`/`proper_noun_garble` tùy
   trường hợp) — sau đó chạy lại `eval_post_correction.py` để có số liệu FP THẬT đáng tin.
2. KHÔNG cần thử lại hướng "loại domain_vocab khỏi bigram" (đã thử 07-25, thất bại, đã ghi rõ KHÔNG
   thử lại).
3. Hướng còn lại để giảm FP thật (~6%, đã thấp) do danh từ riêng/tên món ăn hiếm: bổ sung các từ này
   vào `domain_vocab`/whitelist khi gặp lại trong data thật, không cần sửa thuật toán bigram.

---

## 2026-07-30 (dọn nhãn CSV) — ĐÃ SỬA 23 dòng trong `ground_truth_log.csv`, đo lại FP: 3.6%

**Đã làm**: sửa trực tiếp category cho đúng 23 dòng đã xác định sai ở entry rà nhãn phía trên (dùng
script Python đọc/ghi CSV đúng cách qua `csv` module, giữ nguyên định dạng 309 dòng còn lại, mỗi dòng
sửa có ghi thêm lý do vào cột `true_text_or_note` dạng `<note gốc> | 07-30 relabel: <lý do>` để audit
lại được sau này). Phân bố category mới: `correct` 78→**55** (-23), `noise_group1` 17→25 (+8),
`minor_diacritic` 5→16 (+11), `inconclusive` 62→64 (+2), `proper_noun_garble` 1→3 (+2). Đã xác nhận
file không hỏng (309 dòng logic vẫn khớp 309 dòng vật lý, không lệch cột).

**Đo lại `eval_post_correction.py` trên CSV đã dọn (55 dòng `correct`, real_word_error* giữ nguyên
90 dòng vì không đổi)**:
  - `bigram_flagged` OAN trên `correct`: **2/55 = 3.6%** — ĐÚNG như ước lượng ~6% ở entry rà nhãn (thậm
    chí tốt hơn 1 chút). Đây là con số **ĐÁNG TIN CẬY** để dùng làm baseline từ giờ (thay hẳn 32.1% và
    12-13% cũ — 2 con số đó đã lỗi thời, không dùng lại).
  - `real_word_error*` recall: giữ nguyên 67/90 = 74.4% (nhóm này không bị sửa nhãn).
  - **Tóm gọn bigram re-rank hiện tại**: recall 74.4% / FP thật 3.6% — số liệu tốt hơn NHIỀU so với mọi
    lần báo cáo trước (07-25: 68.9%/12-13%; 07-30 sáng: chưa dọn 32.1%). Nhưng nhắc lại (xem thảo luận
    với user 07-30): con số tốt KHÔNG có nghĩa "đã giải quyết xong vấn đề" — bigram vẫn CHỈ gắn cờ,
    KHÔNG tự sửa (0% auto-fix đã đo), và vẫn bỏ sót ~26% lỗi thật (100%-74.4%).

**File đã sửa**: `data/processed/keyframes_test_diverse_tuned/ground_truth_log.csv` (23 dòng category,
xem danh sách dòng cụ thể ở entry rà nhãn phía trên).

---

## 2026-07-30 (quay lại bigram/PhoBERT) — Đo PRECISION candidate của bigram: CHỈ 6.7% — KHÔNG nên bật
auto-correct

**Bối cảnh**: user hỏi lại "bigram có thật sự giải quyết được vấn đề không" (đúng, số liệu recall/FP
tốt KHÔNG đồng nghĩa candidate nó đề xuất khi flag là ĐÚNG) — quyết định đo thêm PRECISION (khác hẳn
recall/FP đã đo) trước khi bàn tiếp chuyện có nên nới `MIN_CANDIDATE_COUNT`/`MIN_RATIO` sang tự động
sửa hay không.

**Làm gì**: viết `eval_bigram_autocorrect_precision.py` — trích "gold text" từ cột note của
`ground_truth_log.csv` (pattern `that la '...'`/`that co the la '...'`, khớp được 64/90 dòng
real_word_error*), kiểm tra candidate mà bigram đề xuất (`CorrectionResult.suggested`) có xuất hiện
trong gold text hay không (so theo TỪ, không theo vị trí chính xác — proxy, không hoàn hảo, xem
docstring file để biết hạn chế).

**KẾT QUẢ — RÕ RÀNG, QUAN TRỌNG**: trong 45 dòng (có gold text VÀ được bigram flag), chỉ **3/45 = 6.7%**
candidate đề xuất trùng với từ đúng trong gold. Vd: "ĐÔI" (đúng, "ĐÔI MẮT") bị gợi ý sửa thành "tôi";
"chinh" (đúng là "chính") bị gợi ý thành "chị"; "KHO" (đúng, "VỊT KHO") bị gợi ý thành "cho" — bigram
XÁC ĐỊNH ĐÚNG VỊ TRÍ nghi ngờ (đó là lý do recall 74.4% cao) nhưng **KHÔNG đoán đúng NÊN SỬA THÀNH GÌ**
(vì candidate chỉ đến từ edit-distance-1 + tần suất ngữ cảnh — không đủ "hiểu" để chọn đúng từ gốc,
chỉ chọn ra 1 từ hợp lệ NGẪU NHIÊN có vẻ hợp ngữ cảnh).

**KẾT LUẬN (dứt khoát cho câu hỏi treo từ 07-25 "có nên nới ngưỡng sang tự động sửa")**: **KHÔNG** —
với cơ chế sinh candidate hiện tại (edit-distance-1 + tần suất), dù recall/FP tốt, auto-correct sẽ
THAY THẾ SAI hơn 9/10 lần khi kích hoạt — rủi ro tệ hơn nhiều so với lợi ích. Vai trò đúng của bigram
vẫn là **CHỈ gắn cờ cho người review**, không nên (và không thể, với chất lượng candidate này) tự động
sửa. Đây không phải "chưa đủ dữ liệu để quyết" nữa — đã CÓ đủ bằng chứng để quyết định KHÔNG bật.

**Ý nghĩa cho hướng PhoBERT**: recall/FP kém hơn bigram ở bài test thô trước (xem entry PhoBERT) là 1
chuyện, nhưng CHẤT LƯỢNG CANDIDATE (khi flag) là chỉ số KHÁC, quan trọng hơn cho quyết định auto-
correct — PhoBERT dự đoán bằng model ngôn ngữ thật (xác suất theo ngữ cảnh) về lý thuyết có thể cho
candidate CHÍNH XÁC HƠN NHIỀU so với edit-distance-1 thuần túy, dù recall/FP phát hiện có thể kém hơn.
**Việc tiếp theo**: làm bản PhoBERT có word-segmentation (dùng `underthesea`, đã có sẵn trong project),
đo LẠI CẢ recall/FP LẪN precision-candidate (cùng phương pháp gold-text ở trên) để so sánh công bằng
với bigram trên ĐÚNG chỉ số quan trọng nhất cho quyết định auto-correct.

---

## 2026-07-30 (tiếp) — Viết lại `test_phobert_context.py` (bản 2): thêm word-segmentation + đo precision

Theo yêu cầu "làm cả hai rồi so sánh xem cái nào ổn hơn" — viết lại toàn bộ script test PhoBERT,
2 thay đổi chính so với bản đầu:

1. **Word-segmentation bằng `underthesea`**: bản đầu feed thẳng text tách âm tiết (giống bigram
   đang dùng) vào PhoBERT — SAI định dạng, vì PhoBERT gốc được train trên text đã qua VnCoreNLP
   segmentation (từ ghép nối bằng `_`, vd `hoc_sinh`). Nghi đây là 1 lý do chính khiến bản đầu cho
   kết quả rất tệ (recall 70% < bigram, FP 52.6% >> bigram). Bản 2 gọi
   `underthesea.word_tokenize(text, format="text")` trước khi đưa vào PhoBERT, và desegment (`_` →
   khoảng trắng) khi so sánh candidate với dictionary/gold text.
2. **Đo PRECISION candidate** (không chỉ recall/FP như bản đầu) — dùng ĐÚNG phương pháp đã dùng cho
   bigram (`eval_bigram_autocorrect_precision.py`): trích gold text từ cột note (pattern `that la
   '...'`/`that co the la '...'`), kiểm tra candidate PhoBERT đề xuất có nằm trong gold hay không.
   Đây là chỉ số quan trọng nhất để so sánh công bằng — bigram đã đo precision chỉ 6.7%, PhoBERT dù
   recall/FP kém hơn nhưng nếu precision cao hơn nhiều thì vẫn đáng cân nhắc cho auto-correct.

Cũng xử lý thêm 1 vấn đề kỹ thuật: candidate PhoBERT có thể là từ ghép (chứa `_`) trong khi
`LexiconDictionary.exists()` gốc chỉ check từ đơn — thêm `_compound_exists()` (xấp xỉ: coi từ ghép
hợp lệ nếu MỌI âm tiết con đều là từ thật, không kiểm tra được cụm có nghĩa liên kết hay không, chấp
nhận được cho bản prototype).

**Trạng thái**: CHƯA CHẠY THỬ lần nào (giống bản đầu, sandbox không tải được torch). Cần
`pip install underthesea` (transformers đã cần từ trước) trước khi chạy trên máy thật. Đã gửi file
cho user chạy local, chờ kết quả recall/FP/precision để so sánh trực tiếp với bigram (74.4% / 3.6% /
6.7%).

**Việc tiếp theo sau khi có kết quả**: nếu PhoBERT precision > 6.7% đáng kể → cân nhắc dùng PhoBERT
(hoặc kết hợp: bigram phát hiện vị trí lỗi tốt hơn/nhanh hơn, PhoBERT chỉ dùng để RE-RANK candidate
khi bigram đã flag, tránh phải mask toàn câu tốn thời gian). Nếu precision cũng thấp tương tự bigram
→ kết luận vấn đề nằm ở chỗ khác (có thể do candidate generation phải nhìn xa hơn 1 câu — thiếu
context ảnh/topic — quay lại hướng multimodal đã bàn ở entry trước, hoặc chấp nhận post-correction
chỉ dừng ở mức "flag để người xem tự quyết" chứ chưa auto-correct được).

---

## 2026-07-30 (tiếp, chốt) — Kết quả `test_phobert_context.py` bản 2 (có segmentation) trên máy thật:
## PhoBERT THUA bigram trên CẢ 3 chỉ số — CHỐT KHÔNG DÙNG PhoBERT-base fill-mask cho candidate

User tự chạy trên máy thật (CPU, không GPU) sau khi cài `underthesea` + `transformers`. Kết quả:

| Chỉ số | PhoBERT-base (có segmentation) | bigram (đã đo trước) |
|---|---|---|
| recall (real_word_error*) | 38/90 = 42.2% | 74.4% |
| FP (correct) | 14/55 = 25.5% | 3.6% |
| precision candidate | 0/26 = **0.0%** | 6.7% |
| tốc độ | 2.31s/dòng (CPU) | rất nhanh (<0.1s) |

**Khác biệt với bản test đầu** (recall 70%/FP 52.6%, KHÔNG có segmentation): bản này ĐÃ sửa đúng
định dạng đầu vào (word-segmentation bằng `underthesea` trước khi feed PhoBERT) — recall còn TỆ HƠN
bản đầu (42.2% < 70%). Nghĩa là thiếu segmentation KHÔNG PHẢI là nguyên nhân chính khiến bản đầu kém
— PhoBERT-base fill-mask top-5 đơn giản là không phù hợp với bài toán này, dù đầu vào đúng định dạng.

**KẾT LUẬN CHỐT (đủ căn cứ, không phải 1 lần test thô nữa — lần này đã sửa đúng input format, đo cả
3 chỉ số, so sánh công bằng cùng phương pháp với bigram)**: PhoBERT-base qua pipeline "fill-mask" top-k
KHÔNG phù hợp làm nguồn candidate correction cho bài toán OCR tiếng Việt này — thua bigram ở cả phát
hiện lỗi (recall) lẫn độ tin cậy khi phát hiện (FP) lẫn chất lượng candidate (precision, quan trọng
nhất — 0% nghĩa là trong 26 câu PhoBERT flag đúng có gold để so, KHÔNG câu nào candidate trùng gold).

**Lý do khả dĩ (để hiểu, không phải bào chữa)**: PhoBERT dự đoán "từ nào hợp ngữ pháp/ngữ nghĩa nhất
tại vị trí bị che" — đây là bài toán KHÁC với "từ nào GẦN VỀ MẶT CHỮ (ký tự) với token OCR bị lỗi".
2 tiêu chí không trùng nhau: PhoBERT có thể gợi ý 1 từ hoàn toàn hợp lý về nghĩa nhưng khác hẳn token
OCR gốc về mặt chữ cái → bị `_edit_distance_le2()` lọc phần lớn (giải thích recall thấp), và khi lọt
qua được thì hoặc không phải lỗi thật (giải thích FP cao) hoặc đoán sai (giải thích precision 0%).

**Quyết định (nội bộ OCR, không cần hỏi lead — đây là lựa chọn thuật toán bên trong module)**: DỪNG
hướng PhoBERT-base fill-mask cho candidate generation. KHÔNG thử PhoBERT-large hay các biến thể
fill-mask khác nữa trừ khi có lý do kỹ thuật mới khác hẳn (vd fine-tune riêng trên lỗi OCR thật thay
vì dùng model pretrain nguyên bản — nhưng đây là việc lớn, cần dữ liệu nhiều hơn 90 dòng hiện có).

---

## 2026-07-30 (chốt) — Đọc lại TOÀN BỘ 90 note real_word_error*: phát hiện "context" là 3 bài toán
## KHÁC NHAU bị gộp làm 1 — lý do cả bigram lẫn PhoBERT đều thất bại

Câu hỏi đặt ra: "còn cách nào cải thiện context không". Thử rút confusion-matrix từ 20 cặp từ trích
được bằng regex cũ (`build_confusion_matrix.py`) — mẫu quá nhỏ, không đáng tin (đã nói rõ). Thử phân
loại kiểu lỗi trên 64 dòng trích gold bằng cách align full-sentence (`classify_error_types.py`) —
55/64 (85.9%) không đối chiếu được vì gold trong note là 1 cụm/tóm tắt, không phải bản sửa full-câu
1-1. Ca hai lần thử đều bế tắc vì PHƯƠNG PHÁP TRÍCH XUẤT (regex bắt cụm `that la '...'` rồi align cả
câu) sai — không phải vì thiếu dữ liệu.

**Phát hiện then chốt**: đọc thủ công lại TOÀN BỘ 90 note (không chỉ 64 dòng regex bắt được) thì thấy
hầu hết note đã ghi RÕ cặp từ theo mẫu `tu_A(nghia)->tu_B(nghia)` / `tu_A(nghia)<-tu_B(nghia)` (quy
ước: từ ở đầu mũi tên = từ OCR quan sát được (sai), từ ở đuôi mũi tên = từ đúng/gold) — thông tin
CHÍNH XÁC đã có sẵn, chỉ bị format khác chỗ tôi tìm trước đó.

Đọc và phân loại thủ công theo BẢN CHẤT lỗi (không phải tần suất ký tự) thì thấy **"context" thực ra
là 3 bài toán khác nhau bị gộp chung**:

1. **Lỗi dấu/ký tự phụ tiếng Việt** (dấu thanh, ă/â/ê/ơ/ư) — nhóm ĐÔNG NHẤT: mất→mắt, hào→hảo,
   sống→sông, trường→trưởng, chảo→chào, tăng→tặng, lầu→lẩu, tuần→tuấn, phát→phật... Khung phụ âm
   giữ nguyên, chỉ đổi/mất dấu. → Đây là bài toán "khôi phục dấu tiếng Việt", đã có phương pháp/tool
   riêng (không phải bigram/PhoBERT chung chung).

2. **Lỗi ký tự thật** (khác hẳn dấu, đổi/thêm/bớt chữ cái): loan→loại, do→ơi, cập→tạp, phong→phần,
   chi→chép, dưng→đường... → Đây mới đúng nghĩa "OCR đọc nhầm hình dạng chữ", phù hợp với hướng
   weighted edit-distance/confusion-matrix ĐÃ ĐỀ XUẤT — nhưng KHÔNG PHẢI toàn bộ vấn đề, chỉ 1 phần.

3. **Đồng âm (homograph) — KHÔNG có lỗi chính tả nào cả**: OCR đọc ĐÚNG 100% về mặt chữ, nhưng từ đó
   có nhiều nghĩa và bị hiểu sai nghĩa theo ngữ cảnh (vd "tra giá" tra=tra cứu/trả, giá=giá tiền/gia
   đình — chữ giống hệt cả 2 phía; "mang/dài/khoảng" trong 1 câu khác — cũng giống hệt). QUAN TRỌNG:
   với nhóm này KHÔNG CÓ KÝ TỰ NÀO ĐỂ SỬA — bigram (precision 6.7%), PhoBERT (precision 0%), hay bất
   kỳ phương pháp sửa CHÍNH TẢ nào (kể cả confusion-matrix hoàn hảo) đều VÔ DỤNG với nhóm này, vì input
   đã đúng chính tả 100%. Đây là bài toán phân giải nghĩa từ đồng âm (word-sense disambiguation) —
   HOÀN TOÀN KHÁC bài toán sửa lỗi chính tả, cần tín hiệu ngữ nghĩa/ngữ cảnh THẬT (không phải
   edit-distance) để giải, và CHƯA CHẮC đáng đầu tư nếu tần suất thực tế thấp.

4. Một số dòng quá nhiễu (biển quảng cáo/banner bị garble nặng, nhiều lỗi chồng chéo) không tách
   bạch được nguyên nhân đơn lẻ — khả năng cao vấn đề nằm ở tầng OCR gốc (detection/recognition, chữ
   quá nhỏ/font cách điệu), KHÔNG phải post-correction có thể cứu được.

---

## 2026-07-30 (tiếp) — Test candidate-khôi-phục-dấu (nhóm 1): PRECISION 48.8% top-1, 78.0% top-3 —
## VƯỢT XA bigram (6.7%) và PhoBERT (0%)

Đọc thủ công 90 note (không chỉ 64 dòng regex bắt được) để lấy chính xác cặp (ocr_word, gold_word)
theo quy ước annotator đã dùng (`tu_A(nghia)->tu_B(nghia)`: đầu mũi tên = OCR sai, đuôi mũi tên =
gold đúng) — thu được 76 cặp tin cậy (bỏ qua ~14 dòng quá nhiễu/đồng âm/không chắc chắn). Trong đó
41/76 cặp thuộc đúng NHÓM 1 (base/khung phụ âm giữ nguyên sau khi bỏ dấu, chỉ khác dấu thanh/ký tự
phụ — hàm `strip_diacritics()` xác nhận).

Viết `test_diacritic_restoration.py`: xây `base_index` (đảo ngược wordlist 9805 từ theo skeleton
không dấu → list các biến thể có dấu tồn tại thật trong từ điển), với mỗi token OCR chỉ tìm candidate
CÙNG SKELETON (khác hẳn cách bigram/PhoBERT tìm trên toàn bộ từ vựng), rank theo tần suất binhvq/news-
corpus.

**KẾT QUẢ (chạy được trong sandbox, không cần torch/GPU)**:
- Có candidate hợp lệ: 41/41 (100%) — mọi từ gold đều nằm trong wordlist dưới dạng biến thể cùng
  skeleton.
- **Precision top-1: 20/41 = 48.8%** (so với bigram 6.7%, PhoBERT 0%).
- **Precision top-3: 32/41 = 78.0%**.

**Diễn giải (quan trọng, tránh hiểu lầm)**: 78% top-3 nghĩa là bước SINH candidate đã rất tốt (thu
hẹp đúng không gian tìm kiếm nhờ biết bản chất lỗi là dấu, không phải ký tự ngẫu nhiên). 48.8% top-1
vì bước XẾP HẠNG hiện chỉ dùng tần suất từ chung (không nhìn ngữ cảnh câu) — vd "Phát" bị xếp hạng
1 là "phạt" (từ phổ biến hơn) thay vì đúng "phật" (đúng ngữ cảnh "giáo Hòa Hảo" nhưng hiếm hơn). Bigram
trước đây thất bại vì tìm trên TOÀN BỘ từ vựng (hàng nghìn candidate nhiễu); nếu chỉ dùng bigram để
XẾP HẠNG trong đúng 2-3 candidate đã thu hẹp này (thay vì áp lên cả từ điển), khả năng cao sẽ cải
thiện đáng kể so với 48.8% hiện tại — đây là việc thử tiếp theo.

**Giới hạn cần ghi rõ**: mẫu 41 cặp đọc thủ công (không phải script tự động, có rủi ro sai sót ở vài
dòng garble nặng đã cố tình loại khỏi list) — đủ để thấy KHÁC BIỆT RÕ RỆT so với bigram/PhoBERT (48.8%
vs 6.7%/0%, chênh lệch quá lớn để nghi ngờ do may rủi thống kê), nhưng CHƯA đủ để chốt số liệu production
chính xác đến 1%.

**Quyết định (nội bộ OCR)**: đây là hướng ĐÁNG ĐẦU TƯ TIẾP — khác hẳn bigram/PhoBERT ở chỗ thu hẹp
đúng không gian tìm kiếm theo bản chất lỗi thay vì tìm chung chung. Việc tiếp theo: (1) thử kết hợp
bigram CHỈ để rerank trong tập candidate đã thu hẹp (không phải toàn từ vựng), đo lại precision top-1;
(2) nếu cải thiện rõ, cân nhắc wiring vào pipeline chính thức dạng "auto-correct CÓ ĐIỀU KIỆN" (chỉ áp
dụng cho token đã xác định là cùng-skeleton, KHÔNG áp dụng chung cho mọi loại real_word_error).

---

## 2026-07-30 (tiếp) — Rerank candidate khôi-phục-dấu bằng bigram (thu hẹp): precision top-1 50.0% → 64.3%

Viết `test_diacritic_bigram_rerank.py`: lấy 42 cặp nhóm 1 (sai dấu) kèm CÂU GỐC đầy đủ (để có
prev_token/next_token thật), rerank candidate (đã thu hẹp bởi `base_index`, chỉ 2-3 lựa chọn cùng
skeleton) bằng `bigram_rerank._context_evidence()` thay vì chỉ xếp theo tần suất từ chung.

**Kết quả**: precision top-1 tăng từ 50.0% (21/42, chỉ tần suất) lên **64.3% (27/42, có bigram
rerank)**. Bigram sửa đúng 8 trường hợp tần suất chọn sai (vd "Phát" → tần suất chọn "phạt" (phổ biến
hơn, SAI) nhưng bigram thấy ngữ cảnh "giáo Hòa Hảo" nên chọn đúng "phật"; "ĐÌNH" → tần suất chọn
"định" (SAI) nhưng bigram thấy "núi" bên cạnh nên chọn đúng "đỉnh"), đổi lại làm sai 2 trường hợp đã
đúng trước đó (net vẫn +6 cặp đúng thêm, +14.3 điểm %).

**Lý do thành công lần này (khác hẳn lần bigram thất bại trước, precision 6.7%)**: bigram_rerank
không đổi thuật toán gì cả — vẫn là `_context_evidence()` y nguyên. Khác biệt DUY NHẤT là PHẠM VI
candidate được đưa vào so sánh: lần trước bigram tự sinh candidate qua `_near_words()` (edit-distance-1
trên TOÀN BỘ từ vựng, hàng nghìn candidate nhiễu mỗi từ), lần này candidate đã được `base_index` thu
hẹp trước xuống đúng 2-3 lựa chọn hợp lý (cùng skeleton). Kết luận: bigram tự nó không yếu — nó chỉ
cần được cho 1 "sân chơi" đủ hẹp và đáng tin để phát huy thế mạnh hiểu-ngữ-cảnh.

**Tổng kết lộ trình đã thử (precision top-1, đo trên cùng 1 tập ground truth)**:
| Hướng | Precision top-1 |
|---|---|
| bigram trên toàn từ vựng (07-25/07-30, cách cũ) | 6.7% |
| PhoBERT-base fill-mask (có segmentation) | 0.0% |
| khôi phục dấu + rank tần suất chung | ~49-50% |
| **khôi phục dấu + rerank bigram (thu hẹp)** | **64.3%** |

**Quyết định (nội bộ OCR)**: đây là kết quả tốt nhất tìm được, đủ khác biệt để cân nhắc auto-correct
CÓ ĐIỀU KIỆN cho nhóm 1 (chỉ khi: (a) token đã là từ thật trong từ điển, (b) có candidate cùng
skeleton khác dấu, (c) bigram evidence đủ mạnh cho candidate đó) — vẫn KHÔNG bật auto-correct chung
cho toàn bộ real_word_error (nhóm 2/3 vẫn chưa có giải pháp đủ tin cậy). Việc tiếp theo (chưa làm,
để dành phiên sau): (1) mở rộng mẫu test (hiện 42 cặp, đọc thủ công — cần thêm dữ liệu thật trước khi
quyết định production, xem trao đổi 07-30 về "có cần lấy thêm mẫu không"); (2) viết module
`diacritic_restoration.py` chính thức (hiện chỉ có 2 script test rời `test_diacritic_restoration.py` +
`test_diacritic_bigram_rerank.py`, chưa tích hợp vào `post_ocr_correction.py`); (3) quyết định ngưỡng
bigram-evidence tối thiểu trước khi tự động sửa (hiện script test chỉ đo precision, chưa đặt ngưỡng
production).

---

## 2026-07-30 (chốt) — Đo FALSE-POSITIVE trên nhóm "correct" — BẮT BUỘC trước khi tích hợp auto-correct
## Với ngưỡng LỎNG (evidence>0): FP quá cao (55-93%). Với ngưỡng CHUẨN (giống bigram_rerank sản xuất):
## FP chỉ 1.8%, precision-khi-trigger 90.0%

Trước khi gộp thành module chính thức, phát hiện 1 lỗ hổng: precision 64.3% (entry trước) CHỈ đo trên
các dòng ĐÃ BIẾT là lỗi (nhóm 1) — chưa đo tỷ lệ tự sửa NHẦM trên nhóm "correct" (55 dòng đã đúng
sẵn). Đây là bước bắt buộc, giống hệt cách đã đo recall+FP cho bigram và PhoBERT trước đó — suýt bỏ
qua bước này vì kết quả precision (64.3%) trông hấp dẫn, nhưng đây chính là rủi ro lớn nhất (Vietnamese
có rất nhiều "họ từ" cùng khung khác dấu, `base_index` gần như luôn tìm được candidate cho MỌI từ).

**Lần đo đầu (`test_diacritic_fp_check.py`, ngưỡng LỎNG "có bigram evidence > 0")**: FP CỰC CAO —
55.1% token, 67.3% dòng "correct" bị đề xuất sửa nhầm (vd "đùi"→"dùi", "hồ"→"hỗ", "chợ"→"chỗ" dù đã
đúng). Nguyên nhân: điều kiện "evidence > 0" quá lỏng so với ngưỡng THẬT đang dùng trong
`bigram_rerank.py` sản xuất (`MIN_CANDIDATE_COUNT=30` + `MIN_RATIO=80.0`, candidate phải mạnh hơn
token gốc ít nhất 80 lần) — không công bằng khi so sánh.

**Lần đo lại (`test_diacritic_strict_threshold.py`, áp ĐÚNG ngưỡng production)**:
- Precision nhóm 1 (42 cặp): chỉ 10/42 (23.8%) vượt ngưỡng đủ để trigger (đây là RECALL của cơ chế
  ngưỡng chặt, bỏ sót 76%) — nhưng trong số ĐÃ trigger, đúng gold **9/10 = 90.0%**.
- FP nhóm correct (55 dòng, 234 token là từ thật): chỉ **1/234 token (0.4%), 1/55 dòng (1.8%)** bị
  sửa nhầm — 1 ca duy nhất ("Vồ"→"vỏ" trong tên riêng "Cá Vồ", lỗi tên riêng hiếm đã biết từ lúc rà
  nhãn CSV, không phải lỗi hệ thống).

**Kết luận**: kết hợp (a) thu hẹp không gian candidate (base_index, cùng skeleton) + (b) ngưỡng chặt
đã được calibrate sẵn (MIN_CANDIDATE_COUNT/MIN_RATIO của bigram_rerank) cho ra kết quả auto-correct
AN TOÀN: độ phủ thấp (24%, bảo thủ) nhưng độ tin cậy rất cao (90% đúng khi đã sửa, 1.8% FP) — đúng
triết lý "thà bỏ sót còn hơn sửa sai" xuyên suốt module này. Đây là bộ số ĐỦ CĂN CỨ để viết thành
module chính thức và bật auto-correct thật (không chỉ flag) — nhưng CHỈ cho đúng phạm vi đã kiểm
chứng (token dict_exact + candidate cùng skeleton + vượt ngưỡng bigram nghiêm) — KHÔNG mở rộng sang
nhóm 2 (sai ký tự thật) hay nhóm 3 (đồng âm), 2 nhóm đó vẫn chưa có giải pháp đủ tin cậy.

**Việc tiếp theo**: viết module `diacritic_restoration.py` chính thức (gộp `build_base_index()` +
`strict_suggest()` từ 2 script test), tích hợp vào `post_ocr_correction.py`/`correct_text()` dạng
1 buoc MOI sau buoc bigram_flagged hien tai — khi trigger, THẬT SỰ ghi đè `corrected` (khác
bigram_flagged chỉ gắn nhãn), nhưng vẫn giữ `source="diacritic_autocorrect"` riêng để log/audit tách
biệt, dễ rollback nếu phát hiện vấn đề khi chạy trên data thật quy mô lớn hơn.

---

## 2026-07-30 (chốt thật) — Đã viết xong `diacritic_restoration.py` + tích hợp vào pipeline chính thức

Trước khi viết, ôn lại lý thuyết toàn bộ pipeline OCR (detection → recognition → 3 bước hậu xử lý:
repetition_guard → confidence_reject → post_ocr_correction 3 luồng + resolver + bigram overlay) theo
yêu cầu — không có thay đổi gì ở bước này, chỉ để đảm bảo hiểu đúng chỗ cần nối module mới vào.

**File mới**: `src/ocr_extraction/pipeline/diacritic_restoration.py` — `strip_diacritics()`,
`build_base_index()` (dao ngược wordlist, độc lập với loại `SpellDictionary` đang cấu hình — nhận
trực tiếp 1 set/list từ, KHÔNG phụ thuộc `dictionary._single_token_words` để tránh lỗi im lặng khi
`dictionary_kind="combined"`/`"hunspell"`, xem "Lỗi phát hiện lúc code" dưới), `suggest_diacritic_autocorrect()`
(TÁI SỬ DỤNG nguyên `MIN_CANDIDATE_COUNT`/`MIN_RATIO` của `bigram_rerank.py`, không tự bịa ngưỡng mới).

**Tích hợp**:
- `post_ocr_correction.py`: `correct_text()` nhận thêm tham số `diacritic_base_index` (mặc định
  `None` — tương thích ngược hoàn toàn, 19 test cũ vẫn pass không sửa gì). Chạy 1 bước MỚI TRƯỚC vòng
  lặp `bigram_flagged`: với token đã "pass" `dict_exact`, thử `suggest_diacritic_autocorrect()` — nếu
  có candidate vượt ngưỡng, GHI ĐÈ `corrected` thật sự (`action="correct"`, `source="diacritic_autocorrect"`)
  — khác hẳn `bigram_flagged` (chỉ gắn nhãn). Token đã được sửa ở bước này tự động bị vòng
  `bigram_flagged` bỏ qua (điều kiện `source != "dict_exact"` đã lọc sẵn, không cần code thêm).
- `extract_ocr.py`: xây `self.diacritic_base_index` 1 lần lúc khởi tạo (giống `bigram_table`), dùng
  `viet_dictionary.load_wordlist()` (không phải `self.dictionary`), truyền vào mọi lời gọi `correct_text()`.
- `eval_post_correction.py`: thêm đo `diacritic_autocorrect` riêng (số dòng real_word_error* được sửa,
  số dòng "correct" bị sửa nhầm) — chạy qua ĐÚNG pipeline production (cache, domain_vocab, bigram...).

**Lỗi phát hiện lúc code (đã sửa trước khi chạy thật)**: bản đầu viết `build_base_index(self.dictionary)`
kèm `hasattr(dictionary, "_single_token_words")` — với `dictionary_kind="combined"` (GIÁ TRỊ MẶC ĐỊNH
trong config) là `CombinedDictionary`, KHÔNG có attribute này → `hasattr` trả `False` → tính năng bị
TẮT ÂM THẦM không báo lỗi gì cho cấu hình mặc định. Phát hiện khi review lại trước khi chạy test, sửa
bằng cách tách `build_base_index()` nhận trực tiếp wordlist (qua `load_wordlist()`), độc lập với
`SpellDictionary` nào đang dùng.

**Kết quả chạy qua pipeline production thật (`eval_post_correction.py`, không phải script test rời)**:
- FP trên 55 dòng "correct": **1/55 = 1.8%** — khớp chính xác con số đo riêng trước đó (cùng đúng 1 ca
  "Vồ"→"vỏ", tên riêng "Cá Vồ" — xác nhận module hoạt động nhất quán khi chạy qua code thật.
- Số dòng real_word_error* (90 dòng, chạy theo 5 đợt nhỏ do giới hạn thời gian sandbox) có ít nhất 1
  token được `diacritic_autocorrect` sửa: 47/90 = 52.2% — CAO HƠN nhiều so với 23.8% đo trên 42 cặp
  thủ công trước đó. LÝ DO (ghi rõ, tránh hiểu lầm là recall "thật"): con số 52.2% đo "có ÍT NHẤT 1
  token trong CẢ CÂU bị sửa", KHÔNG đảm bảo là ĐÚNG token đã biết là lỗi — nhiều dòng real_word_error
  là câu dài/garbled nhiều lỗi chồng chéo (biển quảng cáo), nên có thể trigger đúng chỗ KHÁC trong câu.
  Con số ĐÁNG TIN CẬY NHẤT vẫn là FP 1.8% trên nhóm "correct" (câu chắc chắn không lỗi, bất kỳ trigger
  nào ở đó đều rõ ràng là sai) — chưa nên diễn giải 52.2% là "recall thật" của module.

**Trạng thái**: module ĐÃ tích hợp, ĐÃ bật mặc định khi `post_correction: true` (không cần thêm cờ yaml
riêng — dùng chung điều kiện với bigram: cần có `bigram_table` load được). Test suite cũ (19 test)
vẫn pass. Việc còn treo: (2) theo dõi khi chạy full dataset thật xem FP có tăng bất thường không (mẫu
55 dòng vẫn là mẫu nhỏ).

---

## 2026-07-30 (chốt thật, sửa số liệu) — Đo lại RECALL THẬT: 21.4% (9/42), KHÔNG PHẢI 52.2% như báo cáo trước

Con số 52.2% ở entry trên SAI CÁCH ĐO — chỉ kiểm tra "câu có ít nhất 1 token bị `diacritic_autocorrect`
sửa", không kiểm tra ĐÚNG VỊ TRÍ token đã biết là lỗi có được sửa ĐÚNG gold hay không. Với các dòng
real_word_error dài/nhiều lỗi chồng chéo (biển quảng cáo garble), dễ bị "ăn theo" chỗ khác trong câu,
làm con số trông cao giả tạo.

Viết `test_diacritic_true_recall.py`: chạy `correct_text()` THẬT (qua production code, không phải
script cô lập) trên 42 cặp nhóm 1 kèm câu gốc, kiểm tra CHÍNH XÁC vị trí token đã biết lỗi có được
`diacritic_autocorrect` sửa thành ĐÚNG gold hay không.

**Kết quả (khớp rất sát với ước lượng ban đầu 23.8%, xác nhận số đó KHÔNG phải may rủi)**:
- Recall thật (đúng vị trí, đúng gold): **9/42 = 21.4%**
- Sửa NHẦM (đúng vị trí bị sửa, nhưng SAI từ đích — vd "nang"→"nâng" thay vì đúng "nặng"): 1/42 = 2.4%
  — đây là loại lỗi khác false-positive thường (không phải sửa nhầm câu ĐÚNG, mà là sửa SAI 1 câu ĐÃ
  sai, thay 1 lỗi bằng 1 lỗi khác) — cần ghi nhận riêng, không gộp chung với FP trên nhóm "correct".
- Bỏ sót (không đụng tới, an toàn — giống bigram_flagged khi chưa đủ bằng chứng): 32/42 = 76.2%.

**KẾT LUẬN CHỐT (con số chính xác để dùng khi báo cáo/quyết định, THAY THẾ 52.2% ở entry trên)**:
diacritic_autocorrect có recall thật ~21-24% (bảo thủ, đúng thiết kế), precision-khi-sửa ~90%
(9 đúng/10 trigger trong phép đo trước, tương đương 9 đúng/10 trigger ở đây), FP trên câu đã đúng chỉ
1.8%. Đây là module AN TOÀN (thà bỏ sót còn hơn sửa sai) — con số 52.2% trước đó KHÔNG được dùng để
báo cáo cho lead hay đưa vào quyết định gì, chỉ entry NÀY (21.4%) mới là số đáng tin.

**KẾT LUẬN GỐC RỄ (đây là câu trả lời thật cho câu hỏi "cải thiện context" đặt ra từ đầu phiên)**:
lý do CẢ bigram LẪN PhoBERT đều có precision thấp không (chỉ) vì thuật toán yếu, mà vì **cả 2 đều cố
dùng 1 phương pháp DUY NHẤT (đoán theo tần suất/ngữ nghĩa lân cận) cho 1 tập lỗi có BẢN CHẤT không
đồng nhất** — 1 phần là lỗi dấu (cần phương pháp khác), 1 phần là lỗi ký tự thật (cần edit-distance có
trọng số), 1 phần hoàn toàn không sửa được bằng spelling correction (đồng âm). Không có 1 "context
model" nào giải quyết được cả 3 cùng lúc bằng 1 kỹ thuật.

**Việc tiếp theo (ưu tiên theo tỷ trọng thực tế, không dàn trải)**: thử candidate generation theo
hướng khôi phục dấu tiếng Việt (nhóm 1, đông nhất) trước — có phương pháp chuyên biệt sẵn, chi phí
thấp, không cần train. Nhóm 2 (lỗi ký tự thật) dùng weighted edit-distance nếu có thời gian, nhưng
mẫu sạch còn quá ít để tự tin xây dựng ngay — cần thêm dữ liệu trước khi đầu tư. Nhóm 3 (đồng âm) —
KHÔNG đầu tư thêm trừ khi có bằng chứng tần suất đủ cao trong data thật, vì đây là bài toán khác hẳn
và khó hơn nhiều. Nhóm 4 — báo cho lead/team OCR gốc xem xét, không phải việc của post-correction.

**Tình trạng post-correction hiện tại (nhìn thẳng, không né tránh)**: cả 2 hướng đã thử (bigram,
PhoBERT) đều có precision candidate rất thấp (6.7% và 0%). Bigram vẫn là lựa chọn tốt hơn để FLAG
(recall/FP tốt) nhưng KHÔNG đủ tin cậy để AUTO-CORRECT. Kết luận thực tế: post-correction module hiện
tại nên dừng ở mức "phát hiện + gắn cờ để người xem tự quyết", CHƯA nên tự động sửa từ nào — đúng như
nghi vấn ban đầu của lead ("post_ocr chỉ giải quyết được phần nhỏ, lúc đúng lúc sai"). Hướng cải thiện
tiếp theo (nếu muốn nâng precision) sẽ cần multimodal context (ảnh/topic, đã bàn ở entry trước) hoặc
tập trung nhiều hơn vào giảm lỗi ở tầng OCR gốc (detection/recognition) thay vì cố sửa ở tầng text.

---

## 2026-07-31 — Dọn dẹp file rời trong `backend/` + tối ưu `LexiconDictionary.suggest()` (SymSpell)

**Dọn dẹp cấu trúc thư mục**: 13 file dev/eval/test rời (`build_confusion_matrix.py`,
`build_frequency_table.py`, `classify_error_types.py`, `eval_bigram_autocorrect_precision.py`,
`eval_post_correction.py`, `profile_post_correction.py`, `test_diacritic_*.py` x5, `test_motion_blur.py`,
`test_phobert_context.py`) trước đây nằm thẳng ở `backend/` root — chuyển vào `backend/dev/ocr_eval/`
(kèm README giải thích từng file), sửa lại `sys.path.insert`/`CSV_PATH` để tính path tuyệt đối từ
`Path(__file__)` thay vì phụ thuộc cwd. Xoá `backend/vi_bigram_freq.tsv` (bản trùng 100% với
`src/ocr_extraction/pipeline/vi_bigram_freq.tsv`, đã xác nhận qua `diff`). `binhvq_news_corpus.csv`
(8.2GB) và 2 file `.md` tiến độ (`TIEN_DO_OCR.md`, `HUONG_DAN_OCR_POST_CORRECTION.md`) giữ nguyên ở
root theo yêu cầu người dùng. Verify: parse syntax cả 13 file OK, chạy thật `classify_error_types.py`
qua path mới — ra đúng số liệu đã báo cáo (85.9% không đối chiếu tin cậy được, 6.2% sai dấu...).

**Tối ưu SymSpell cho `LexiconDictionary.suggest()`** (việc đã ghi nhận từ profiling 07-30, xem entry
ngay trên mục "Việc còn treo" cũ): thay `_edits1()` kiểu Norvig (sinh candidate qua alphabet 108 ký tự
— nguyên nhân bùng nổ tổ hợp ở edit-distance-2) bằng delete-index tiền tính kiểu SymSpell (Garbe,
"1000x Faster Spelling Correction", 2012) trong `viet_dictionary.py`:
- `_generate_deletes(word, max_dist)`: sinh mọi biến thể XOA tối đa `max_dist` ký tự — chi phí O(len²),
  KHÔNG phụ thuộc kích thước bảng chữ cái.
- `LexiconDictionary.__init__`: tiền tính `self._delete_index` (dict: biến-thể-xoá → tập từ gốc) 1 lần
  lúc load (~2s cho 9.805 từ).
- `suggest()`: sinh deletes của CHÍNH token query (rẻ), tra ngược index để lấy candidate set, verify
  bằng Levenshtein thật (chỉ trên candidate set đã thu hẹp, rẻ) để phân loại edit1/edit2 — giữ nguyên
  logic ưu tiên edit1 trước, rank theo tần suất. Bỏ giới hạn cũ "chỉ leo edit-distance-2 khi token ≤12
  ký tự" (lý do gốc — bùng nổ tổ hợp O(edits1²) — không còn tồn tại với SymSpell); 2 guard token-rác
  (>20 ký tự, <50% ký tự chữ cái) vẫn giữ nguyên. `_edits1_legacy()` giữ lại (không xoá) để tham khảo/
  đối chiếu, không còn được `suggest()` gọi nữa.

**Verify kỹ trước khi tin**: chạy `suggest()` bản CŨ (trước sửa) trên 60 token OCR thật lấy ngẫu nhiên
từ `ground_truth_log.csv` (token KHÔNG có sẵn trong wordlist, ép phải sinh edit-distance) lưu kết quả
baseline — bản cũ chạy 60 token này KHÔNG XONG NỔI trong giới hạn 45s/lệnh bash, phải chia 3 lệnh nối
tiếp (giống cách né timeout đã dùng ở entry 07-30). Sau khi sửa: 60/60 token cho **kết quả giống hệt
100%** bản cũ, chạy trong 0.025s (so với không dưới 45s×3 của bản cũ) — nhanh hơn ước tính >1500 lần.
Test suite hiện có (`test_post_ocr_correction.py` 13 test + `test_bigram_rerank.py` 6 test +
`test_watermark_vocab.py` 6 test = 25 test) đều pass, không regression. Token số điện thoại dính liền
từng đo 23 giây riêng nó (07-30, `L29_V001/307`) giờ chạy 0.01ms (vẫn bị guard token-rác chặn từ đầu
như thiết kế cũ, không đổi hành vi). Chạy lại `profile_post_correction.py` full 1 video thật
(`L28_V001`, 403 keyframe, 1.228 text box — TRƯỚC ĐÂY chỉ chạy nổi 150 box/36s trong sandbox, giờ chạy
HẾT 1.228 box trong 1.1s tổng, ~0.9ms/box) — bottleneck hiệu năng giờ chuyển sang
`bigram_rerank._near_words()` (việc khác, chưa đụng tới).

**Việc còn lại (nếu muốn tối ưu tiếp)**: `bigram_rerank._near_words()` giờ là điểm nóng hiệu năng lớn
nhất (0.457s cumtime/188 lần gọi trong profile trên) — CHƯA áp dụng SymSpell cho hàm này (nó độc lập
với `LexiconDictionary`, tự sinh near-words riêng, xem docstring `bigram_rerank.py`).

---

## Việc còn treo (tổng hợp tính đến 2026-07-30 — bản chốt phiên, dùng để tiếp tục ở chat khác)

**QUAN TRỌNG NHẤT — đọc trước khi tin bất kỳ ngưỡng/số liệu nào ở dưới là "cuối cùng"**: theo thông
báo chính thức của ban tổ chức AIC (screenshot user gửi 07-30), toàn bộ dữ liệu OCR đang dùng để đo
đạc/tune (ground_truth_log.csv, 90 dòng real_word_error*, mẫu keyframes_test_diverse_tuned...) chỉ là
**"batch 1" của AIC 2025** — dữ liệu ĐẦY ĐỦ của vòng sơ tuyển AIC 2026 sẽ có thêm **"batch 2"**, dự
kiến sắp được thông báo cho các đội. Ý nghĩa: MỌI ngưỡng/quyết định dựa trên mẫu nhỏ hiện tại (ngưỡng
`diacritic_autocorrect` đo trên 42 cặp, `confidence_reject_threshold=0.25` chưa tune trên video hành
trình thật, nhóm 2 "sai ký tự thật" chỉ 35 cặp chưa đủ đầu tư...) đều là TẠM THỜI. **Khi batch 2 về,
việc ĐẦU TIÊN cần làm là chạy lại toàn bộ `eval_post_correction.py` + `test_motion_blur.py` +
`test_diacritic_true_recall.py` trên dữ liệu mới** trước khi coi bất kỳ số liệu nào ở các entry dưới
đây là chốt cuối cùng cho production. KHÔNG tự tin tuyệt đối vào các con số 07-30 khi có batch 2.

**Mới từ 07-30 (hướng context/multimodal — ĐÃ TEST 1 LẦN, KẾT QUẢ CHƯA ĐỦ CĂN CỨ ĐỂ KẾT LUẬN, xem
phân tích dưới trước khi đọc số liệu để không hiểu nhầm):**
- [x] ~~Test `test_phobert_context.py`~~ — ĐÃ CHẠY (user tự chạy trên máy that, CPU, sau khi sửa lỗi
      tương thích transformers/torch — ép `use_safetensors=True` để né lỗi CVE-2025-32434 chặn load
      `.bin` với torch cũ, KHÔNG nâng cấp torch vì rủi ro phá setup cu118 đang tune riêng cho PaddleOCR).
      **Số liệu đo được** (90 dòng real_word_error*, 78 dòng correct — CSV CHƯA dọn nhãn, xem entry rà
      nhãn ở trên): recall 70.0% (63/90, bigram 74.4%) — **thấp hơn** bigram; FP 52.6% (41/78) — **cao
      hơn RẤT NHIỀU** so với bigram (~6% sau khi tính đúng, hoặc 32.1% nếu tính trên CSV chưa dọn).
      Tốc độ: 1.56s/dòng (real) và 0.91s/dòng (correct) trên CPU — full ~78.000 dòng ước ~26 tiếng CPU.
      **QUAN TRỌNG — KHÔNG được đọc số liệu này là "PhoBERT thua bigram, đóng hướng này lại"**: bản
      test có 1 lỗ hổng đã biết trước và ghi rõ trong docstring TỪ LÚC VIẾT — thiếu bước word-
      segmentation (VnCoreNLP/underthesea) mà PhoBERT BẮT BUỘC cần (model train trên text đã tách từ
      ghép bằng dấu "_", vd "học_sinh") — feed thẳng text tách âm tiết (như bigram đang làm) là sai
      định dạng đầu vào với PhoBERT, nhiều khả năng CHÍNH LÀ nguyên nhân FP cao bất thường (model liên
      tục "lạ" với cách viết không đúng phân phối nó được train). Đây là 1 phép thử CÔNG BẰNG CHỈ VỚI
      CHÍNH NÓ (baseline "chưa làm gì thêm"), KHÔNG PHẢI phép thử công bằng cho tiềm năng thật của
      hướng transformer/masked-LM nói chung. Kết luận đúng: **"1 lần thử thô, chưa đủ để kết luận
      hướng này tốt hay tệ hơn bigram"** — nếu sau này có thời gian/lý do quay lại, việc ĐẦU TIÊN cần
      làm là thêm bước segmentation rồi đo lại, KHÔNG phải bỏ hẳn hướng này dựa trên kết quả hiện tại.
      Ưu tiên hiện tại: THẤP hơn dọn nhãn CSV (tốn công/thời gian hơn nhiều — cần thêm dependency
      segmentation, tốc độ chậm hơn bigram hàng nghìn lần — trong khi bigram sau khi dọn nhãn CSV đã
      cho số liệu chấp nhận được, ~74% recall/~6% FP thật).
- [ ] **Nhìn nhận thật về "bigram đã giải quyết được vấn đề chưa"**: CHƯA — bigram chỉ là công cụ GẮN
      CỜ để review (0% tự động sửa, đã đo từ entry chấm điểm), vẫn bỏ sót ~26% lỗi real_word_error
      (recall 74.4%). Nói "bigram ổn hơn tưởng" (sau khi dọn nhãn CSV) chỉ đúng theo nghĩa "số liệu đo
      được sạch hơn dự kiến", KHÔNG có nghĩa "vấn đề sửa lỗi real_word_error tự động đã xong" — vẫn là
      bài toán mở, post-correction hiện tại (3 luồng + bigram) CHỈ giải quyết được 1 phần (đúng như
      lead nhận xét ở phản hồi đầu 07-30).
- [ ] **Hướng dùng ảnh (CLIP/SigLIP embedding có sẵn) làm context chủ đề** — ý tưởng: phân loại
      chủ đề video/cảnh (ẩm thực, du lịch, tin tức...) từ embedding đã có sẵn cho semantic search, dùng
      để tăng trọng số từ vựng theo chủ đề — ĐỘC LẬP với chính OCR text nên không mắc lỗi domain_vocab
      hiện tại (học lại chính sai lầm của mình). QUAN TRỌNG: không dùng top-1 cứng — dùng top-k kèm
      điểm số làm trọng số MỀM, chỉ áp dụng khi khoảng cách top-1/top-2 đủ lớn (margin rõ ràng), vì
      zero-shot CLIP KHÔNG tự calibrate tốt (đã tra cứu, có nguồn). CHƯA code gì, mới là ý tưởng.

**Mới từ 07-30 (tiếp) — phản hồi lead + bug loanword: ĐÃ XONG 2/3, còn 1 việc:**
- [x] ~~Viết script chấm điểm (eval) chuẩn cho post-correction~~ — XONG, `eval_post_correction.py`
      (xem entry 07-30 chốt phiên để biết số liệu: recall real_word_error 74.4%, dict_suggest tự sửa
      0%, FP trên "correct" 32.1% — cần kiểm tra lại nhãn CSV trước khi tin tuyệt đối con số FP).
- [x] ~~Sửa lớp lỗi "over-correction từ mượn tiếng Anh"~~ — XONG, `ENGLISH_LOANWORD_WHITELIST` +
      `match_loanword()` trong `regex_rules.py`. Nhân tiện phát hiện + sửa luôn 1 bug hiệu năng nghiêm
      trọng khác (token dài/rác gây 23s/token) — xem entry 07-30 chốt phiên.
- [ ] **Báo lại lead**: số liệu chấm điểm tái lập được + đã sửa xong bug loanword + bug hiệu năng token
      dài — để phản hồi #1/#5/#6 của lead có bằng chứng cụ thể. Cân nhắc thêm: nói rõ với lead con số
      "dict_suggest tự sửa real_word_error = 0%" là GIỚI HẠN THIẾT KẾ đã biết (không phải bug), để lead
      hiểu đúng phạm vi post_ocr hiện tại trước khi kỳ vọng nó tự sửa được lớp lỗi này.
- [ ] **Mở rộng `ENGLISH_LOANWORD_WHITELIST`** khi có data thật (danh sách hiện chỉ là tập khởi điểm,
      giống cách làm với `ACRONYM_WHITELIST` lúc đầu).
- [x] ~~Kiểm tra lại nhãn "correct" của các dòng `ground_truth_log.csv` bị bigram flag~~ — ĐÃ RÀ XONG,
      xem entry 07-30 (rà nhãn CSV) ngay dưới đây. KẾT LUẬN QUAN TRỌNG: con số FP 32.1% BỊ THỔI PHỒNG
      đáng kể do nhãn CSV sai, không phải do bigram re-rank tệ.

**Từ 07-30 (đầu phiên, chờ lead phản hồi module, làm trên máy thật):**
- [x] ~~Chạy `test_motion_blur.py` trên máy thật~~ — XONG (user tự chạy). KẾT QUẢ NGHIÊM TRỌNG: xem
      entry 07-30 chốt phiên thật, 38.7-55.8% box bị xóa oan tùy mức blur.
- [x] ~~Quyết định hướng xử lý motion-blur~~ — **TỰ QUYẾT (07-30, không hỏi lead)**: đây là tham số nội
      bộ module OCR (`confidence_reject_threshold`), KHÔNG đổi schema output, KHÔNG ảnh hưởng module
      khác — thuộc phạm vi 2 người tự làm OCR quyết định được, không cần chờ lead (lead quản cả hệ
      thống, không cần bận tâm chi tiết tuning nội bộ này). Quyết định: **GIỮ NGUYÊN ngưỡng 0.25**
      (chưa có data video hành trình thật để tune đúng, đổi mù có thể mở lại cửa cho rác Nhóm 1 mà
      ngưỡng này đang chặn), nhưng **THÊM canh báo tự động** — đã code xong trong `extract_ocr.py`:
      đếm tỷ lệ box bị `confidence_reject` loại/video, log WARNING nếu ≥30% (dấu hiệu video rung/mờ
      nặng, cần review thủ công) thay vì im lặng như trước. Khi có data hành trình thật, sẽ tự tune lại
      ngưỡng dựa trên tỷ lệ cảnh báo thực tế thay vì đoán mò bây giờ. **Chỉ báo lead 1 câu để biết**,
      không cần hỏi ý kiến trước khi làm.
- [x] ~~Cân nhắc tối ưu `LexiconDictionary.suggest()` (hướng SymSpell)~~ — ĐÃ LÀM 07-31, xem entry
      07-31 "Tối ưu SymSpell" ngay dưới đây. Kết quả: candidate set khớp 100% bản cũ trên mẫu đối
      chiếu, tốc độ nhanh hơn ~1500x/token, full 1 video (1.228 box) từ không chạy nổi trong sandbox
      (>36s/150 box, timeout) xuống còn 1.1s TỔNG.

**Ưu tiên gần nhất (có thể làm ngay, không bị chặn bởi ai/gì khác):**
- [x] ~~Rà lại xem FP thật của bigram re-rank có thực sự cao (12-13%, rồi 32.1%) không~~ — ĐÃ RÀ XONG
      07-30 (xem entry "rà nhãn CSV"). KẾT QUẢ: KHÔNG cao như tưởng — ~80% các trường hợp "FP" thực ra
      là ground truth gán nhãn "correct" sai (câu có lỗi thật hoặc là rác, annotator bỏ sót). FP THẬT
      ước lượng lại ~6%, không phải 12-13% hay 32.1%. Nguyên nhân của phần FP thật còn lại (~6%) vẫn
      đúng như 07-25 đã ghi: từ vựng địa phương/tên riêng/tên món ăn hiếm gặp trong corpus tin tức.
      **Việc tiếp theo KHÔNG PHẢI "sửa thuật toán bigram"** (thuật toán ổn hơn tưởng) mà là: (1) dọn
      lại nhãn CSV sai (~20 dòng đã liệt kê cụ thể), (2) SAU ĐÓ mới cân nhắc nới `MIN_CANDIDATE_COUNT`/
      `MIN_RATIO` sang tự động sửa (giờ có cơ sở lạc quan hơn để cân nhắc, nhưng vẫn cần đo lại trên
      ground truth ĐÃ DỌN SẠCH trước khi quyết định, không dùng số liệu cũ/bẩn để quyết định).
      **KHÔNG thử lại** hướng "loại domain_vocab khỏi bigram" (đã thử 07-25, thất bại rõ ràng, xem
      entry 07-25).
- [x] ~~Dọn lại 23 dòng nhãn sai trong `ground_truth_log.csv`~~ — ĐÃ XONG 07-30 (xem entry "dọn nhãn
      CSV"). Đo lại: FP thật của bigram trên `correct` = **3.6% (2/55)** — số liệu SẠCH, dùng làm
      baseline chính thức từ giờ.
- [x] ~~Cân nhắc nới `MIN_CANDIDATE_COUNT`/`MIN_RATIO` sang tự động sửa~~ — ĐÃ CÓ CÂU TRẢ LỜI DỨT
      KHOÁT: **KHÔNG** (xem entry "quay lại bigram/PhoBERT" ngay trên). Đo PRECISION candidate (khác
      recall/FP) cho thấy chỉ 6.7% candidate bigram đề xuất là ĐÚNG — auto-correct sẽ thay sai >9/10
      lần. Đây KHÔNG phải "chưa đủ dữ liệu", đã đủ bằng chứng để quyết định không bật.
- [ ] **Việc còn lại thật sự**:
      1. Nhắc lại: bigram (dù recall/FP tốt) **vẫn CHỈ gắn cờ, không tự sửa được** — 26% lỗi
         real_word_error vẫn chưa được xử lý gì, và phần được flag cũng không tự sửa đúng được (xem
         precision 6.7%). Post-correction hiện tại vẫn "chỉ giải quyết được phần nhỏ" đúng
         như lead nói — số liệu tốt hơn không đồng nghĩa vấn đề đã xong.
- [ ] **Nếu vẫn muốn tiếp tục lấy thêm ground truth** (real_word_error-family hiện đã đạt mốc 90 dòng
      đề ra 07-24, nhưng nhiều hơn vẫn luôn tốt cho độ tin cậy) — cách làm: lấy mẫu OCR text
      confidence 0.5-0.9 (≥4 từ, có dấu) CHƯA có trong `ground_truth_log.csv`, đối chiếu ảnh gốc
      (`data/processed/keyframes_test_diverse_tuned/<dataset>_a/<video>/<frame>.jpg`), ghi category
      + note. **QUAN TRỌNG (bài học 07-25):** cột `ocr_text` PHẢI là nguyên văn text OCR CÓ DẤU (kể
      cả khi rác), KHÔNG được diễn giải lại bằng ASCII không dấu — xem bug đã sửa ở entry 07-25.
- [ ] **Thiết kế cơ chế áp dụng `PLACENAME_MAP`/`BRAND_WHITELIST`** (đã thêm vào `regex_rules.py`
      07-25, xem entry 07-25) — 2 danh sách này CHƯA wiring vào pipeline vì khác cơ chế với acronym
      (cần match cụm từ nhiều token, giữ nguyên hoa-thường, không chuẩn hóa như acronym). Cần nghĩ
      xem tích hợp vào luồng nào (Luồng 1 mở rộng? Luồng 2 domain_vocab? 1 luồng mới?).
- [ ] **Nhóm 1 (bản đồ chữ dày đặc thật)** — đã có nhiều mẫu tốt hơn qua các phiên 07-24 (5 mẫu bản
      đồ: `L28_V004` frame 233, `L28_V001` frame 51 và 22 (bản đồ giấy vẽ tay — mẫu khớp nhất với mô
      tả gốc), `L28_V005` frame 27 và 54; cộng thêm vài mẫu chữ khắc đá/thư pháp cách điệu) — đủ đa
      dạng để thử lại hướng bbox-size guard hoặc font-family guard nếu muốn quay lại hướng này.

**Cần hạ tầng/người khác, không tự làm tiếp được ở đây:**
- [ ] Test end-to-end thật với Elasticsearch sống (mapping multi-field, `search_multi_field()`,
      watermark filter) — code + test đã xong (`tests/test_ocr_search_live_es.py`, 7 test), chỉ
      còn thiếu máy có Docker: `cd backend && docker compose up -d elastic` rồi
      `pytest tests/test_ocr_search_live_es.py -v`.
- [ ] **Xác nhận với leader**: `save_confidences: true` đã thật sự được duyệt chưa (báo lead 07-19,
      chưa thấy phản hồi rõ ràng ghi nhận lại).
- [ ] Test thật với Paddle/VietOCR trên FULL dataset production (data hiện tại toàn bộ là data năm
      ngoái, dùng để test mechanics — data 2026 thật chưa có, chưa tới tay).

**Việc nhỏ, không gấp:**
- [ ] Danh sách acronym sẽ cần bổ sung khi gặp acronym mới trong data 2026 thật (đã nhận + áp dụng 1
      đợt bổ sung lớn từ đồng đội ngày 07-25, xem entry 07-25 — vẫn có thể còn thiếu tuỳ data mới).
- [ ] Sửa path yaml cho bản production/thật khi bàn giao cho leader (`data/keyframes`, `data/ocr`,
      không có `processed/`) — máy người dùng không chạy chính nên chỉ cần đổi lúc bàn giao module.
- [ ] Key JSON `keyframe_id` của `L28_a` không zero-pad (khác spec README) — chưa quyết có cần tự
      pad trong `extract_ocr.py` hay giữ nguyên.
- [ ] Dọn path lồng thừa `data/keyframes/.../L28_a/L28_a/...` (do giải nén zip 2 lớp) — không gấp.

**Đã xong, KHÔNG cần làm lại** (liệt kê để tránh hỏi lại/làm lại — đọc kỹ mục này trước khi bắt đầu
chat mới, tránh lặp lại việc đã xong):
repetition_guard (cả 3 lỗ hổng), confidence_reject (đã test 15+30 video), detection-tuning (đã
test, giữ làm default), GPU cu118 fix, 3 nhóm lỗi OCR đã phân loại rõ, post-correction 3 luồng đã
code và tích hợp, license Viet74K/hunspell-vi đã được lead duyệt, bug gốc rễ acronym case-insensitive
đã sửa tận gốc (đảo thứ tự resolver, không phải vá whitelist), cache đã wiring, full 30 video Giai
đoạn 2 đã chạy xong, hunspell-vi xác nhận là wordlist phẳng (không cần affix-expansion, merge cũ đã
đủ — KHÔNG cần tải lại/sinh lại file hunspell), bảng tần suất bigram đã build (3.2M câu, 1.65M cặp,
KHÔNG cần build lại trừ khi muốn full corpus), bigram re-rank đã tích hợp + đánh giá LẦN 2 trên 304
dòng (07-25: 68.9% recall / ~12-13% FP thật ở chế độ chỉ-cảnh-báo — XEM ĐÂY LÀ SỐ MỚI NHẤT, số cũ
55%/1.7% đo trên mẫu nhỏ 38/59 dòng đã lỗi thời), `SearchPipeline` đã nối đúng multi-field query,
`build_ocr_search_pipeline()` đã có sẵn (không còn thiếu), `requirements.txt` đã bổ sung
`elasticsearch`+`pytest`, `domain_vocab.json` đã rebuild đúng path (1.186 từ), thứ tự box
detect→recognize đã xác nhận đúng (89.5% khớp thuật toán `sorted_boxes()` gốc của PaddleOCR, không
liên quan lỗi lặp Nhóm 2 — KHÔNG cần điều tra lại), lọc watermark/logo ở tầng retrieval đã thiết kế
+ code + test xong (module `watermark_vocab.py`, wiring `search_multi_field()`/`SearchPipeline`/
`factory.py`, tạo mới `configs/ocr.yaml` — file này trước đây chưa từng tồn tại), bộ test mới đã viết
(42 test pass + 7 test ES-gated sẵn sàng chạy khi có Docker), ground truth real_word_error-family đã
đạt mốc 90 dòng đề ra (304 dòng tổng, xem entry 07-24 đêm + 07-25 về bug ocr_text không dấu đã sửa),
acronym whitelist đã nhận + áp dụng 1 đợt bổ sung lớn từ đồng đội (55 acronym mới, xem entry 07-25).
