"""
conftest.py -- cau hinh dung chung cho pytest.

QUAN TRONG: package repo dung layout `src/` o BACKEND ROOT (import kieu
`from src.retrieval... import ...` xuyen suot code), KHONG phai package da
cai dat qua pip -- nen can them backend root vao sys.path THU CONG, pytest
khong tu suy ra duoc neu chi chay `pytest` tu thu muc khac. Fixture nay
chay 1 lan dau tien truoc moi test.

Test duoc tach lam 2 loai (xem README trong thu muc nay):
    - Test THUONG (khong can ES song): schema, mapping, JSON-parsing logic
      -- chay duoc ngay trong sandbox, khong can infra ngoai.
    - Test can Elasticsearch that (index/search that qua network): dung
      fixture `es_client`/`live_es` ben duoi -- TU DONG SKIP (khong FAIL)
      neu khong ket noi duoc ES o localhost:9200 (dung config
      docker-compose.yaml o backend root). Chay full khi co may co ES that
      (vd lead host, hoac `docker compose up -d elastic` tren may co
      Docker).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(_BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(_BACKEND_ROOT))


@pytest.fixture(scope="session")
def live_es():
    """Tra ve ElasticsearchService da ping() thanh cong, hoac pytest.skip()
    ngay neu khong ket noi duoc (localhost:9200, khop docker-compose.yaml
    o backend root). Test nao can ES that (index/search) nen dung fixture
    nay -- TU DONG skip (khong bao gio FAIL do thieu infra), chi FAIL khi
    code that su sai luc ES da san sang."""
    from src.retrieval.indexer.elasticsearch.client import ElasticsearchService

    service = ElasticsearchService(
        host="localhost",
        port=9200,
        index_name="ocr_test_pytest",
        search_field="texts",
    )
    try:
        ok = service.ping()
    except Exception:
        ok = False
    if not ok:
        pytest.skip(
            "Khong ket noi duoc Elasticsearch tai localhost:9200 -- "
            "test nay can ES that dang chay (vd `docker compose up -d "
            "elastic` tu backend root, xem docker-compose.yaml). Bo qua, "
            "KHONG phai FAIL."
        )
    yield service
    # Don dep index test sau khi chay xong, tranh rac tich luy qua nhieu lan chay.
    try:
        service.delete_index()
    except Exception:
        pass
