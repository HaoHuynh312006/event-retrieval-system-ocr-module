"""
Test resolver post_ocr_correction.py -- KHONG can Elasticsearch, KHONG can
network. Dung LexiconDictionary that (doc vi_wordlist.txt/vi_word_freq_full.tsv
co san trong src/ocr_extraction/pipeline/) -- neu thieu file, cac test lien
quan tu skip (xem fixture `dictionary`), khong FAIL oan do moi truong thieu
du lieu tinh.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.ocr_extraction.pipeline.post_ocr_correction import (
    CorrectionResult,
    correct_text,
    correct_token,
)
from src.ocr_extraction.pipeline import regex_rules

_WORDLIST_PATH = (
    Path(__file__).resolve().parent.parent
    / "src" / "ocr_extraction" / "pipeline" / "vi_wordlist.txt"
)


@pytest.fixture(scope="module")
def dictionary():
    if not _WORDLIST_PATH.exists():
        pytest.skip(f"Thieu {_WORDLIST_PATH} -- bo qua test can LexiconDictionary that.")
    from src.ocr_extraction.pipeline.viet_dictionary import LexiconDictionary
    return LexiconDictionary()


class FakeDictionary:
    """Dictionary gia -- dung cho test resolver KHONG phu thuoc noi dung
    that cua wordlist (chi test THU TU/logic resolver, giong self-test
    cuoi post_ocr_correction.py)."""

    _EXACT = {"học", "sinh", "chào", "mừng", "và", "ai", "pin"}
    _SUGGEST = {"hoc": ["học"], "kuquan": []}

    def exists(self, token: str) -> bool:
        return token.lower() in self._EXACT

    def suggest(self, token: str) -> list[str]:
        return self._SUGGEST.get(token.lower(), [])


class TestResolverPriority:
    """Kiem tra dung THU TU 4 buoc (xem docstring correct_token()): Buoc 1
    dict_exact -> Buoc 2 regex -> Buoc 3 domain_exact -> Buoc 4 catch-all."""

    def test_step1_dict_exact_wins(self):
        result = correct_token("học", FakeDictionary(), set())
        assert result.source == "dict_exact"
        assert result.action == "pass"
        assert result.corrected == "học"

    def test_step2_regex_measurement(self):
        result = correct_token("500ml", FakeDictionary(), set())
        assert result.source == "regex"
        assert result.corrected == "500ml"

    def test_step3_domain_vocab_exact(self):
        result = correct_token("sunfest", FakeDictionary(), {"sunfest"})
        assert result.source == "domain_exact"
        assert result.corrected == "sunfest"

    def test_step4_dict_suggest_when_no_other_match(self):
        result = correct_token("hoc", FakeDictionary(), set())
        assert result.source == "dict_suggest"
        assert result.corrected == "học"
        assert result.action == "correct"

    def test_step4_unresolved_when_nothing_matches(self):
        result = correct_token("kuquan", FakeDictionary(), set())
        assert result.source == "unresolved"
        assert result.action == "uncertain"
        assert result.corrected == "kuquan"  # giu nguyen, KHONG doan bua

    def test_dict_exact_runs_before_acronym_regex(self):
        """Bug that da tung xay ra (xem comment 2026-07-23 trong
        post_ocr_correction.py): "ai" (dai tu, tu that) KHONG duoc de
        acronym-whitelist ep hoa thanh "AI". Dict exact-match (Buoc 1)
        phai chay TRUOC regex/acronym (Buoc 2)."""
        result = correct_token("ai", FakeDictionary(), set())
        assert result.source == "dict_exact"
        assert result.corrected == "ai"  # KHONG bi ep thanh "AI"

    def test_acronym_still_normalizes_non_dictionary_token(self):
        """Token KHONG phai tu dien (vd "vtv") van duoc regex/acronym
        chuan hoa binh thuong -- chi token DA la tu dien that moi duoc
        Buoc 1 chan lai truoc acronym."""
        result = correct_token("vtv", FakeDictionary(), set())
        assert result.source == "regex"
        assert result.corrected == "VTV"


class TestCorrectionCache:
    def test_cache_returns_same_object_on_repeat(self):
        cache: dict[str, CorrectionResult] = {}
        r1 = correct_token("hoc", FakeDictionary(), set(), cache=cache)
        r2 = correct_token("hoc", FakeDictionary(), set(), cache=cache)
        assert r1 is r2
        assert len(cache) == 1

    def test_cache_none_means_no_caching(self):
        r1 = correct_token("hoc", FakeDictionary(), set(), cache=None)
        r2 = correct_token("hoc", FakeDictionary(), set(), cache=None)
        assert r1 is not r2  # tinh lai moi lan, khong cache


class TestCorrectText:
    def test_full_sentence(self):
        corrected, results = correct_text(
            "Chào mừng sunfest 500ml hoc sinh", FakeDictionary(), {"sunfest"}
        )
        assert corrected == "Chào mừng sunfest 500ml học sinh"
        assert len(results) == 6

    def test_empty_string(self):
        corrected, results = correct_text("", FakeDictionary(), set())
        assert corrected == ""
        assert results == []


class TestWithRealDictionary:
    """Integration test voi LexiconDictionary that (vi_wordlist.txt) --
    xem fixture `dictionary` (tu skip neu thieu file)."""

    def test_common_words_exist(self, dictionary):
        for w in ("học", "sinh", "việt", "nam", "chào"):
            assert dictionary.exists(w), f"'{w}' phai co trong Viet74K/wordlist"

    def test_suggest_ranks_by_frequency_not_alphabet(self, dictionary):
        """Bug da fix (xem viet_dictionary.py docstring): "hoc" phai goi y
        'học' dau tien (tan suat cao) chu khong phai 'hec' (dung alphabet)."""
        candidates = dictionary.suggest("hoc")
        assert candidates, "phai co it nhat 1 candidate cho 'hoc'"
        assert candidates[0] == "học"
