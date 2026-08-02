"""
Test watermark_vocab.py -- KHONG can Elasticsearch/network. Dung du lieu JSON
gia lap (tempdir), khong dung du lieu 30 video that (de test doc lap voi
moi truong, khong phu thuoc file ben ngoai).
"""

from __future__ import annotations

import json

import pytest

from src.ocr_extraction.pipeline.watermark_vocab import (
    MANUAL_EXCLUDE,
    build_watermark_vocab,
)


class FakeDictionary:
    """Tu dien gia -- chi 'sunfest'/'mekong' la KHONG co trong tu dien
    (gia lap tinh huong dia danh that khong nam trong tu dien chuan)."""

    _EXACT = {"chào", "mừng", "và", "hôm", "nay"}

    def exists(self, token: str) -> bool:
        return token.lower() in self._EXACT


def _write_json(tmp_path, dataset: str, video_id: str, texts: list[str]):
    dataset_dir = tmp_path / dataset
    dataset_dir.mkdir(parents=True, exist_ok=True)
    (dataset_dir / f"{video_id}.json").write_text(
        json.dumps({"kf001": [[[0, 0, 1, 1]] * len(texts), texts]}, ensure_ascii=False),
        encoding="utf-8",
    )


class TestBuildWatermarkVocab:
    def test_recurring_non_dict_token_is_flagged(self, tmp_path):
        """Token lap lai o HAU HET video (watermark that) va KHONG co trong
        tu dien -- phai duoc flag."""
        for i in range(10):
            _write_json(tmp_path, "L26", f"L26_V{i:03}", ["htv chào mừng"])

        dictionary = FakeDictionary()
        result = build_watermark_vocab(tmp_path, dictionary, ratio=0.3, min_videos_absolute=3)

        assert "htv" in result["watermark_tokens"]
        assert result["total_videos"] == 10

    def test_dictionary_word_never_flagged_even_if_recurring(self, tmp_path):
        """Tu THAT (co trong tu dien) du lap lai 100% video van KHONG duoc
        coi la watermark -- day la stopword thuong, khong phai watermark."""
        for i in range(10):
            _write_json(tmp_path, "L26", f"L26_V{i:03}", ["và chào mừng"])

        dictionary = FakeDictionary()
        result = build_watermark_vocab(tmp_path, dictionary, ratio=0.3, min_videos_absolute=3)

        assert "và" not in result["watermark_tokens"]
        assert "chào" not in result["watermark_tokens"]

    def test_rare_token_not_flagged(self, tmp_path):
        """Token chi xuat hien o 1-2 video (khong du document-frequency)
        khong duoc flag, du khong co trong tu dien."""
        _write_json(tmp_path, "L26", "L26_V001", ["ajinomoto"])
        for i in range(1, 10):
            _write_json(tmp_path, "L26", f"L26_V{i:03}", ["chào mừng"])

        dictionary = FakeDictionary()
        result = build_watermark_vocab(tmp_path, dictionary, ratio=0.3, min_videos_absolute=3)

        assert "ajinomoto" not in result["watermark_tokens"]

    def test_manual_exclude_list_never_flagged(self, tmp_path):
        """MANUAL_EXCLUDE (vd 'mekong' -- dia danh that, xem docstring
        module) phai KHONG BAO GIO bi flag du thoa man het dieu kien khac
        (lap lai nhieu video, khong co trong tu dien)."""
        assert "mekong" in MANUAL_EXCLUDE  # xac nhan entry nay van con trong danh sach loc tay
        for i in range(10):
            _write_json(tmp_path, "L26", f"L26_V{i:03}", ["mekong chào mừng"])

        dictionary = FakeDictionary()
        result = build_watermark_vocab(tmp_path, dictionary, ratio=0.3, min_videos_absolute=3)

        assert "mekong" not in result["watermark_tokens"]

    def test_min_videos_absolute_floor_applies_on_small_dataset(self, tmp_path):
        """Dataset qua nho (vd 3 video) -- du ratio 0.3 chi can 1 video la
        vuot, nhung floor tuyet doi (min_videos_absolute) van phai ap dung,
        tranh flag oan tu dataset qua nho chua du bang chung."""
        for i in range(3):
            _write_json(tmp_path, "L26", f"L26_V{i:03}", ["htv"])

        dictionary = FakeDictionary()
        result = build_watermark_vocab(
            tmp_path, dictionary, ratio=0.3, min_videos_absolute=5,
        )
        assert result["min_count_applied"] == 5
        assert "htv" not in result["watermark_tokens"]  # chi 3 video, chua du 5

    def test_short_single_char_tokens_excluded(self, tmp_path):
        """Token 1 ky tu (rac OCR le) khong duoc dua vao danh sach watermark
        du thoa cac dieu kien khac -- qua ngan de ket luan y nghia gi."""
        for i in range(10):
            _write_json(tmp_path, "L26", f"L26_V{i:03}", ["x chào mừng"])

        dictionary = FakeDictionary()
        result = build_watermark_vocab(tmp_path, dictionary, ratio=0.3, min_videos_absolute=3)

        assert "x" not in result["watermark_tokens"]
