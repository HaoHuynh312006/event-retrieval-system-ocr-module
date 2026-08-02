"""
Test KHONG can Elasticsearch song -- chi kiem tra cau truc du lieu
(OCRDocument pydantic model) va mapping/settings dict (repository.py).
Chay duoc ngay trong bat ky moi truong nao co pip install -r requirements.txt,
khong can Docker/ES.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.retrieval.indexer.elasticsearch.ocr.schemas import OCRDocument
from src.retrieval.indexer.elasticsearch.ocr.repository import (
    OCRRepository,
    strip_watermark_tokens,
)


class TestOCRDocument:
    def test_valid_document_without_confidences(self):
        """Schema CU (2 phan tu [boxes, texts]) -- confidences=None mac dinh,
        tuong thich nguoc voi du lieu da index truoc khi co save_confidences."""
        doc = OCRDocument(
            dataset="L26",
            video_id="L26_V001",
            keyframe_id="001",
            bboxs=[[0.0, 0.0, 10.0, 10.0]],
            texts=["Xin chào"],
        )
        assert doc.confidences is None
        assert doc.texts == ["Xin chào"]

    def test_valid_document_with_confidences(self):
        """Schema MOI (3 phan tu, save_confidences: true) -- confidences co
        gia tri, co the lan None (vd token khong qua VietOCR)."""
        doc = OCRDocument(
            dataset="L26",
            video_id="L26_V001",
            keyframe_id="001",
            bboxs=[[0.0, 0.0, 10.0, 10.0], [5.0, 5.0, 15.0, 15.0]],
            texts=["Xin chào", "HTV"],
            confidences=[0.93, None],
        )
        assert doc.confidences == [0.93, None]

    def test_texts_defaults_to_empty_list(self):
        doc = OCRDocument(
            dataset="L26", video_id="L26_V001", keyframe_id="001", bboxs=[],
        )
        assert doc.texts == []

    def test_missing_required_field_raises(self):
        """dataset/video_id/keyframe_id/bboxs la bat buoc (Field(...)) --
        thieu bat ky field nao phai raise NGAY, khop nguyen tac 'sai schema
        phai chet som' (AIC_Coding muc 10, xem indexing_pipeline.py)."""
        with pytest.raises(ValidationError):
            OCRDocument(video_id="L26_V001", keyframe_id="001", bboxs=[])


class TestOCRMapping:
    """Kiem tra CAU TRUC dict tra ve boi mapping()/settings() -- KHONG goi
    ES that (dict thuan Python, so sanh key/value). Muc dich: bat loi
    typo/thieu sub-field NGAY luc code review/CI, truoc khi ai do apply
    mapping sai vao ES that (sua mapping sau khi index da co du lieu rat
    ton kem -- phai reindex toan bo, xem AIC_Team_Contract)."""

    def test_mapping_has_multi_field_texts(self):
        mapping = OCRRepository.mapping()
        texts_field = mapping["properties"]["texts"]
        assert texts_field["type"] == "text"
        assert texts_field["analyzer"] == "vi_exact"
        assert "folded" in texts_field["fields"]
        assert "ngram" in texts_field["fields"]
        assert texts_field["fields"]["folded"]["analyzer"] == "vi_folded"
        assert texts_field["fields"]["ngram"]["analyzer"] == "vi_ngram"
        assert texts_field["fields"]["ngram"]["search_analyzer"] == "vi_folded"

    def test_mapping_keyword_fields(self):
        mapping = OCRRepository.mapping()
        for field in ("dataset", "video_id", "keyframe_id"):
            assert mapping["properties"][field]["type"] == "keyword"

    def test_settings_analyzers_reference_declared_filters(self):
        """Moi analyzer trong settings() phai chi dung filter DA duoc khai
        bao trong CHINH settings() do -- ES se raise loi tao index neu
        analyzer tham chieu filter khong ton tai. Kiem tra tinh nhat quan
        nay o day de bat SOM (khong can ES that), thay vi doi den luc
        create_index that moi phat hien."""
        settings = OCRRepository.settings()
        declared_filters = set(settings["analysis"]["filter"].keys())
        # Cac filter built-in cua ES (khong can khai bao trong "filter")
        # ma cac analyzer duoi day duoc phep dung thang.
        builtin_filters = {"lowercase", "asciifolding"}

        for name, analyzer in settings["analysis"]["analyzer"].items():
            for f in analyzer.get("filter", []):
                assert f in declared_filters or f in builtin_filters, (
                    f"Analyzer '{name}' dung filter '{f}' nhung filter nay "
                    f"khong duoc khai bao trong settings()['analysis']"
                    f"['filter'] va cung khong phai filter built-in cua ES."
                )

    def test_vi_ngram_uses_edge_ngram_filter(self):
        settings = OCRRepository.settings()
        vi_ngram = settings["analysis"]["analyzer"]["vi_ngram"]
        assert "vi_edge_ngram_filter" in vi_ngram["filter"]
        edge_ngram_filter = settings["analysis"]["filter"]["vi_edge_ngram_filter"]
        assert edge_ngram_filter["type"] == "edge_ngram"
        assert edge_ngram_filter["min_gram"] <= edge_ngram_filter["max_gram"]


class TestStripWatermarkTokens:
    """strip_watermark_tokens() -- ham thuan dung boi search_multi_field()
    de loc watermark khoi Case E (ngram), xem watermark_vocab.py."""

    def test_no_watermark_tokens_returns_unchanged(self):
        assert strip_watermark_tokens("chào mừng bạn", None) == "chào mừng bạn"
        assert strip_watermark_tokens("chào mừng bạn", set()) == "chào mừng bạn"

    def test_strips_matching_tokens_case_insensitive(self):
        result = strip_watermark_tokens("HTV chào mừng", {"htv"})
        assert result == "chào mừng"

    def test_keeps_original_text_when_all_tokens_are_watermark(self):
        """Khong duoc tra ve chuoi rong -- gui query rong cho 1 tier ES se
        gay hanh vi ky la, giu nguyen query goc thay the (xem docstring)."""
        result = strip_watermark_tokens("htv online", {"htv", "online"})
        assert result == "htv online"

    def test_partial_strip_keeps_relevant_tokens(self):
        result = strip_watermark_tokens("tin tức htv online hôm nay", {"htv", "online"})
        assert result == "tin tức hôm nay"
