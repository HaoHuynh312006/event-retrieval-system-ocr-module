"""
Test CAN Elasticsearch song -- dung fixture `live_es` (xem conftest.py):
TU DONG SKIP (khong FAIL) neu khong ket noi duoc ES tai localhost:9200.

Chay khi co may co ES that:
    cd backend && docker compose up -d elastic   # doi vai giay cho ES san sang
    pytest tests/test_ocr_search_live_es.py -v

Muc dich chinh: kiem chung DIEU MA sandbox nay KHONG the tu kiem chung --
mapping multi-field (texts / texts.folded / texts.ngram) tao index THAT
khong loi, va search_multi_field() (6-tier, xem repository.py) tra ve dung
thu tu uu tien nhu thiet ke (phrase > AND-fold > 85%-fold > ngram-fuzzy).
Day chinh la phan bi treo lau nay vi khong co infra ES de tu test (xem
TIEN_DO_OCR.md 2026-07-24) -- gio it nhat co san bo test, chi can ai co
Docker chay 1 lenh la biet ngay code co dung khong, khong con phai "tin
tuong mu" vao code chua bao gio chay that.
"""

from __future__ import annotations

import uuid

import pytest

from src.retrieval.indexer.elasticsearch.ocr.repository import OCRRepository
from src.retrieval.indexer.elasticsearch.ocr.schemas import OCRDocument


@pytest.fixture
def ocr_repo(live_es):
    """OCRRepository tro toi 1 index test RIENG (ten random moi lan chay,
    tranh dam vao index that dang dung), tu xoa sau khi test xong qua
    fixture live_es (xem conftest.py)."""
    live_es.index_name = f"ocr_test_{uuid.uuid4().hex[:8]}"
    repo = OCRRepository(live_es)
    repo.create_index()
    yield repo


def _seed(repo: OCRRepository, video_id: str, keyframe_id: str, texts: list[str]):
    repo.bulk_insert([
        OCRDocument(
            dataset="L26", video_id=video_id, keyframe_id=keyframe_id,
            bboxs=[[0.0, 0.0, 1.0, 1.0]] * len(texts), texts=texts,
        )
    ])
    # ES mac dinh refresh moi ~1s (near-real-time) -- force refresh ngay de
    # test khong bi flaky do doc phai truoc khi index kip refresh.
    repo.es.client.indices.refresh(index=repo.es.index_name)


class TestCreateIndex:
    def test_index_created_with_multi_field_mapping(self, ocr_repo):
        mapping = ocr_repo.es.client.indices.get_mapping(index=ocr_repo.es.index_name)
        props = mapping[ocr_repo.es.index_name]["mappings"]["properties"]
        assert "folded" in props["texts"]["fields"]
        assert "ngram" in props["texts"]["fields"]

    def test_create_index_is_idempotent(self, ocr_repo):
        """create_index() goi lan 2 khong duoc raise (index da ton tai thi
        bo qua, xem OCRRepository.create_index())."""
        ocr_repo.create_index()  # khong duoc raise


class TestSearchMultiField:
    def test_exact_phrase_ranks_first(self, ocr_repo):
        """Case A (match_phrase, giu dau, boost cao nhat) phai xep truoc
        cac case yeu hon khi co ca 2 loai document."""
        _seed(ocr_repo, "L26_V001", "kf001", ["chào mừng bạn đến Việt Nam"])
        _seed(ocr_repo, "L26_V002", "kf001", ["Việt Nam chào mừng đến bạn"])  # dao thu tu

        hits = ocr_repo.search_multi_field("chào mừng bạn đến Việt Nam", top_k=10)
        assert len(hits) >= 1
        assert hits[0]["_source"]["video_id"] == "L26_V001"

    def test_folded_search_ignores_diacritics(self, ocr_repo):
        """Case C/D (texts.folded, bo dau) phai tim ra document co dau dung
        khi nguoi dung go KHONG dau -- day la ly do chinh can multi-field
        (truoc day chi co field goc, khong tim duoc kieu nay)."""
        _seed(ocr_repo, "L27_V001", "kf001", ["Bánh mì Sài Gòn"])

        hits = ocr_repo.search_multi_field("banh mi sai gon", top_k=10)
        assert len(hits) >= 1
        assert hits[0]["_source"]["video_id"] == "L27_V001"

    def test_ngram_catches_ocr_cutoff(self, ocr_repo):
        """Case E (texts.ngram, edge_ngram 2-5) phai tim ra document khi
        query bi cat cut (mo phong OCR/nguoi dung go thieu chu, vd chi go
        'truyen hi' thay vi 'truyền hình')."""
        _seed(ocr_repo, "L28_V001", "kf001", ["Đài truyền hình Việt Nam"])

        hits = ocr_repo.search_multi_field("truyen hi", top_k=10)
        video_ids = {h["_source"]["video_id"] for h in hits}
        assert "L28_V001" in video_ids

    def test_no_match_returns_empty(self, ocr_repo):
        _seed(ocr_repo, "L29_V001", "kf001", ["Bản tin thời sự"])
        hits = ocr_repo.search_multi_field("xyzxyzxyz khong lien quan gi ca", top_k=10)
        # KHONG bat buoc rong tuyet doi (minimum_should_match=0 co the van
        # tra vai ket qua diem rat thap) -- chi kiem tra document GIEO
        # KHONG duoc dung dau (score cao nhat).
        if hits:
            assert hits[0]["_source"]["video_id"] != "L29_V001" or hits[0]["_score"] < 1.0

    def test_watermark_tokens_deprioritized_in_ngram_tier(self, ocr_repo):
        """MOI (2026-07-24, xem watermark_vocab.py + repository.py docstring
        watermark_tokens): document co noi dung THAT lien quan phai xep
        TREN document CHI trung watermark ngau nhien qua tang ngram, khi
        query khong thuc su nham tim watermark do.

        Kich ban: query "chuong trinh thoi su" (khong lien quan HTV). Doc A
        co noi dung that khop (Case C/D). Doc B CHI co watermark "htv" lap
        lai nhieu lan, khong co noi dung lien quan gi -- truoc khi co
        watermark_tokens filter, Doc B co the vo tinh duoc diem qua tang
        ngram (Case E) neu cac manh watermark trung ngau nhien voi 1 phan
        ky tu cua query. Sau khi loc, Doc B phai xep DUOI Doc A ro rang."""
        _seed(ocr_repo, "L26_V001", "kf001", ["chương trình thời sự hôm nay"])
        _seed(ocr_repo, "L26_V002", "kf001", ["htv", "htv", "htv online"])

        watermark_tokens = {"htv", "online"}
        hits = ocr_repo.search_multi_field(
            "chương trình thời sự", top_k=10, watermark_tokens=watermark_tokens,
        )
        assert len(hits) >= 1
        assert hits[0]["_source"]["video_id"] == "L26_V001"
        # Diem cua doc watermark-only (neu co xuat hien trong hits) phai
        # thap ro rang so voi doc noi dung that.
        video_ids_and_scores = {h["_source"]["video_id"]: h["_score"] for h in hits}
        if "L26_V002" in video_ids_and_scores:
            assert video_ids_and_scores["L26_V002"] < video_ids_and_scores["L26_V001"]
