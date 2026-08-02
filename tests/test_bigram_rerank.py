"""
Test bigram_rerank.py -- KHONG can Elasticsearch/network. Can file
vi_bigram_freq.tsv that (co san trong src/ocr_extraction/pipeline/, xem
build_bigram.py) -- neu thieu, tu skip.

Ghi lai bang so (recall/false-positive) da do tren ground_truth_log.csv:
  - 2026-07-24 (mau nho, 38/59 dong): 21/38 (55%) real_word_error* duoc
    flag dung, 1/59 'correct' bi flag nham (~1.7%).
  - 2026-07-25 (CAP NHAT, mau lon hon, 90/78 dong sau khi sua bug ocr_text
    bi ghi khong dau -- xem TIEN_DO_OCR.md entry 07-25): 62/90 (68.9%)
    real_word_error* duoc flag dung (recall on dinh/khá hon o mau lon),
    nhung FP THAT cao hon nhieu: ~9-10/78 (~12-13%), chu KHONG phai 1.7%
    nhu uoc tinh cu -- nguyen nhan chinh la tu vung dia phuong/phuong ngu
    (vd "vam") va ten rieng/danh tu chuyen biet hiem gap trong corpus tin
    tuc tong quat dung build bang bigram. KET LUAN: CHUA nen noi nguong
    sang tu dong sua, can giam FP truoc (xem de xuat trong TIEN_DO_OCR.md).
Test o day chi kiem tra CO CHE (khong flag cau dung ro rang / co flag loi
real-word-error ro rang), KHONG lap lai full ground truth (qua nang cho
CI, xem README).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.ocr_extraction.pipeline import bigram_rerank
from src.ocr_extraction.pipeline.post_ocr_correction import correct_text

_BIGRAM_PATH = bigram_rerank.DEFAULT_BIGRAM_PATH
_WORDLIST_PATH = _BIGRAM_PATH.parent / "vi_wordlist.txt"


@pytest.fixture(scope="module")
def bigram_table():
    if not _BIGRAM_PATH.exists():
        pytest.skip(f"Thieu {_BIGRAM_PATH} -- bo qua test bigram_rerank.")
    table = bigram_rerank.load_bigram_table()
    if not table:
        pytest.skip("vi_bigram_freq.tsv rong hoac khong doc duoc.")
    return table


@pytest.fixture(scope="module")
def alphabet(bigram_table):
    return bigram_rerank.alphabet_from_bigram_table(bigram_table)


@pytest.fixture(scope="module")
def dictionary():
    if not _WORDLIST_PATH.exists():
        pytest.skip(f"Thieu {_WORDLIST_PATH}.")
    from src.ocr_extraction.pipeline.viet_dictionary import LexiconDictionary
    return LexiconDictionary()


class TestLoadBigramTable:
    def test_missing_file_returns_empty_dict(self, tmp_path):
        """load_bigram_table TUY CHON -- file khong ton tai phai tra ve {}
        (KHONG raise), de pipeline van chay duoc khi chua co bang bigram."""
        table = bigram_rerank.load_bigram_table(tmp_path / "khong_ton_tai.tsv")
        assert table == {}


class TestSuggestRealWordFlag:
    def test_correct_sentence_not_flagged(self, dictionary, bigram_table, alphabet):
        """Cau dung hoan toan (co dau day du) KHONG duoc flag gi -- day la
        yeu cau bao thu chinh cua tinh nang nay (uu tien precision)."""
        _, results = correct_text(
            "chào mừng bạn đến với việt nam hôm nay",
            dictionary, set(),
            bigram_table=bigram_table, bigram_alphabet=alphabet,
        )
        flagged = [r for r in results if r.source == "bigram_flagged"]
        assert flagged == []

    def test_real_word_error_is_flagged(self, dictionary, bigram_table, alphabet):
        """'nom' (tu that: nhin/nom) thay 'nam' trong ngu canh 'việt ... hôm
        nay' -- vi du real-word-error gia lap, phai duoc flag dung candidate."""
        _, results = correct_text(
            "chào mừng bạn đến với việt nom hôm nay",
            dictionary, set(),
            bigram_table=bigram_table, bigram_alphabet=alphabet,
        )
        flagged = {r.original: r.suggested for r in results if r.source == "bigram_flagged"}
        assert "nom" in flagged
        assert flagged["nom"] == "nam"

    def test_corrected_text_unchanged_when_flagged(self, dictionary, bigram_table, alphabet):
        """QUAN TRONG: du co flag, `corrected` (va text noi lai) phai GIU
        NGUYEN token goc -- pham vi tich hop lan dau CHI canh bao, KHONG tu
        sua (xem bigram_rerank.py docstring, thong nhat voi nguoi dung
        2026-07-24)."""
        corrected, results = correct_text(
            "chào mừng bạn đến với việt nom hôm nay",
            dictionary, set(),
            bigram_table=bigram_table, bigram_alphabet=alphabet,
        )
        assert "nom" in corrected  # van con "nom", KHONG bi doi thanh "nam"
        flagged = [r for r in results if r.source == "bigram_flagged"]
        assert flagged[0].corrected == flagged[0].original

    def test_no_bigram_table_disables_feature(self, dictionary):
        """bigram_table=None (mac dinh) -- hanh vi giong HET truoc khi co
        tinh nang nay, khong flag gi ca du token co the nghi van."""
        _, results = correct_text(
            "chào mừng bạn đến với việt nom hôm nay",
            dictionary, set(),
        )
        flagged = [r for r in results if r.source == "bigram_flagged"]
        assert flagged == []

    def test_single_word_no_context_not_flagged(self, dictionary, bigram_table, alphabet):
        """Token khong co ca prev lan next (cau/text 1 tu) -- khong du du
        lieu ngu canh de danh gia, phai None (xem suggest_real_word_flag)."""
        result = bigram_rerank.suggest_real_word_flag(
            "nom", None, None, dictionary, bigram_table, alphabet,
        )
        assert result is None
