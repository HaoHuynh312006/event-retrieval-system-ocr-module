"""
Test IndexPipeline.index_json() -- logic doc file JSON OCR va parse ca 2
schema (2 hoac 3 phan tu/frame, xem save_confidences trong ocr_extraction.yaml).
KHONG can Elasticsearch song: dung FakeRepository thay OCRRepository that,
chi ghi lai danh sach OCRDocument da "insert" de kiem tra, khong goi
network/ES gi ca.
"""

from __future__ import annotations

import json

import pytest

from src.retrieval.indexer.elasticsearch.ocr.indexing_pipeline import IndexPipeline
from src.retrieval.indexer.elasticsearch.ocr.schemas import OCRDocument


class FakeRepository:
    """Thay OCRRepository that -- chi ghi lai bulk_insert() da goi voi gi,
    khong dung Elasticsearch that. Du de test logic parse/schema cua
    IndexPipeline ma khong can infra ngoai."""

    def __init__(self):
        self.inserted_batches: list[list[OCRDocument]] = []

    def bulk_insert(self, documents: list[OCRDocument]) -> None:
        self.inserted_batches.append(documents)


@pytest.fixture
def fake_repo():
    return FakeRepository()


def _write_json(tmp_path, dataset: str, video_id: str, data: dict):
    dataset_dir = tmp_path / dataset
    dataset_dir.mkdir(parents=True, exist_ok=True)
    json_path = dataset_dir / f"{video_id}.json"
    json_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return json_path


class TestIndexJsonSchema:
    def test_two_element_schema_no_confidences(self, tmp_path, fake_repo):
        """Schema CU (save_confidences: false, mac dinh) -- [boxes, texts],
        confidences phai la None cho tat ca document."""
        data = {
            "kf001": [[[0, 0, 10, 10]], ["Xin chào"]],
            "kf002": [[[0, 0, 10, 10], [5, 5, 15, 15]], ["HTV", "18:30"]],
        }
        json_path = _write_json(tmp_path, "L26", "L26_V001", data)

        pipeline = IndexPipeline(repository=fake_repo)
        pipeline.index_json(json_path)

        assert len(fake_repo.inserted_batches) == 1
        docs = fake_repo.inserted_batches[0]
        assert len(docs) == 2
        assert all(d.confidences is None for d in docs)
        assert docs[0].dataset == "L26"
        assert docs[0].video_id == "L26_V001"

    def test_three_element_schema_with_confidences(self, tmp_path, fake_repo):
        """Schema MOI (save_confidences: true) -- [boxes, texts, confidences].
        Day chinh la bug that da tung crash truoc khi sua (xem comment
        trong indexing_pipeline.py 2026-07-19): code cu hard-unpack 2 gia
        tri se ValueError ngay o day neu khong sua."""
        data = {
            "kf001": [[[0, 0, 10, 10]], ["Xin chào"], [0.93]],
            "kf002": [
                [[0, 0, 10, 10], [5, 5, 15, 15]],
                ["HTV", "18:30"],
                [0.81, None],
            ],
        }
        json_path = _write_json(tmp_path, "L26", "L26_V002", data)

        pipeline = IndexPipeline(repository=fake_repo)
        pipeline.index_json(json_path)

        docs = fake_repo.inserted_batches[0]
        assert docs[0].confidences == [0.93]
        assert docs[1].confidences == [0.81, None]

    def test_invalid_element_count_raises(self, tmp_path, fake_repo):
        """Do dai khac 2/3 phai raise NGAY (nguyen tac 'sai schema phai
        chet som', AIC_Coding muc 10) -- KHONG duoc doan bua/bo qua."""
        data = {"kf001": [[[0, 0, 10, 10]]]}  # chi 1 phan tu
        json_path = _write_json(tmp_path, "L26", "L26_V003", data)

        pipeline = IndexPipeline(repository=fake_repo)
        with pytest.raises(ValueError, match="OCR JSON schema khong dung"):
            pipeline.index_json(json_path)

    def test_dataset_and_video_id_derived_from_path(self, tmp_path, fake_repo):
        """dataset = ten thu muc cha, video_id = ten file (khong duoi) --
        khop quy uoc <output_root>/<dataset>/<video_id>.json cua extract_ocr.py."""
        data = {"kf001": [[[0, 0, 10, 10]], ["A"]]}
        json_path = _write_json(tmp_path, "L30", "L30_V006", data)

        pipeline = IndexPipeline(repository=fake_repo)
        pipeline.index_json(json_path)

        doc = fake_repo.inserted_batches[0][0]
        assert doc.dataset == "L30"
        assert doc.video_id == "L30_V006"
        assert doc.keyframe_id == "kf001"

    def test_index_folder_finds_all_json_recursively(self, tmp_path, fake_repo):
        _write_json(tmp_path, "L26", "L26_V001", {"kf001": [[[0, 0, 1, 1]], ["A"]]})
        _write_json(tmp_path, "L27", "L27_V001", {"kf001": [[[0, 0, 1, 1]], ["B"]]})

        pipeline = IndexPipeline(repository=fake_repo)
        pipeline.index_folder(tmp_path)

        assert len(fake_repo.inserted_batches) == 2
