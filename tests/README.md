# Test suite

Chạy toàn bộ (từ `backend/`):

```bash
pip install -r requirements.txt pytest
pytest
```

## 2 loại test

**Không cần Elasticsearch** (chạy được ngay, mọi máy):
- `test_ocr_schemas_and_mapping.py` — `OCRDocument` (pydantic), cấu trúc `mapping()`/`settings()` (ES index config, kiểm tra không cần ES thật).
- `test_ocr_indexing_pipeline.py` — `IndexPipeline.index_json()` với repository giả, kiểm tra parse đúng cả 2 schema JSON (2 phần tử/3 phần tử tùy `save_confidences`).
- `test_post_ocr_correction.py` — resolver 4 bước (dict_exact → regex → domain_vocab → suggest), thứ tự ưu tiên, cache.
- `test_bigram_rerank.py` — bigram re-rank (real-word-error flagging), cần file `vi_bigram_freq.tsv`/`vi_wordlist.txt` có sẵn trong `src/ocr_extraction/pipeline/` (tự skip nếu thiếu).

**Cần Elasticsearch thật** (`test_ocr_search_live_es.py`):
- Test mapping multi-field tạo index thật không lỗi, và `search_multi_field()` (6-tier) trả đúng thứ tự ưu tiên (phrase > bỏ dấu AND > bỏ dấu 85% > ngram fuzzy).
- Tự **skip** (không FAIL) nếu không kết nối được `localhost:9200` — chạy full khi có máy có Docker:

```bash
docker compose up -d elastic   # đợi vài giây cho ES sẵn sàng
pytest tests/test_ocr_search_live_es.py -v
```

- Mỗi lần chạy tạo 1 index test tên random (`ocr_test_<random>`), tự xóa sau khi test xong — không đụng index thật đang dùng.

## Vì sao tách 2 loại

Sandbox môi trường phát triển hiện tại không có Docker nên không dựng được Elasticsearch thật để test end-to-end. Tách riêng để phần lớn logic (schema, parse JSON, resolver chính tả, bigram re-rank) vẫn kiểm chứng được ngay, không phải đợi có máy ES mới biết code có bug hay không — phần thật sự cần ES thì đã viết sẵn, chỉ cần người có Docker (leader hoặc máy có infra) chạy 1 lệnh là biết ngay.
