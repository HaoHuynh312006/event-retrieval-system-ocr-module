"""
Do PRECISION cua candidate ma bigram_rerank de xuat (KHAC voi recall/FP da
do trong eval_post_correction.py) -- xem TIEN_DO_OCR.md entry 07-30 "quay
lai bigram/phobert". Cau hoi: NEU bat auto-correct (thay vi chi gan co),
candidate duoc chon co THAT SU dung khong, hay chi la "co ve hop ly nhung
sai"?

Phuong phap (THUC DUNG, khong hoan hao -- xem han che duoi day): voi moi
dong real_word_error* co bigram_flagged VA co trich duoc "gold text" tu
cot note (pattern "that la '...'" / "that co the la '...'", 64/90 dong co
pattern nay), kiem tra candidate bigram de xuat co XUAT HIEN trong gold
text hay khong (so sanh theo TU, khong theo VI TRI chinh xac -- tranh loi
align cung nhac khi cau co nhieu tu khac nhau giua OCR goc va gold).

HAN CHE (ghi ro, tranh hieu nham day la con so hoan hao):
  - So sanh theo "co xuat hien trong gold" LONG hon so sanh "dung vi tri" --
    co the OVERESTIMATE precision neu candidate trung ngau nhien voi 1 tu
    KHAC trong gold (hiem nhung co the).
  - Chi 64/90 dong co pattern note trich duoc -- 26 dong con lai (note tu
    do khong theo mau) KHONG duoc tinh vao mau precision nay.
  - Day la 1 PHEP DO PROXY, dung de CO Y NIEM ban dau ve chat luong candidate
    truoc khi quyet dinh bat auto-correct that, KHONG phai bang chung du de
    tu tin bat auto-correct ngay.
"""
from __future__ import annotations

import csv
import re
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.ocr_extraction.pipeline.viet_dictionary import LexiconDictionary
from src.ocr_extraction.pipeline.domain_vocab import load_domain_vocab
from src.ocr_extraction.pipeline import bigram_rerank
from src.ocr_extraction.pipeline.post_ocr_correction import correct_text

CSV_PATH = str(Path(__file__).resolve().parents[3] / "data" / "processed" / "keyframes_test_diverse_tuned" / "ground_truth_log.csv")
DOMAIN_VOCAB_PATH = "../data/processed/domain_vocab.json"
GOLD_PATTERN = re.compile(r"that (?:la|co the la) ['\"]([^'\"]+)")

REAL_ERROR_CATEGORIES = {
    "real_word_error", "real_word_error_HIGH_CONF", "real_word_error_tentative",
}


def normalize(s: str) -> str:
    return unicodedata.normalize("NFC", s).lower()


def load_rows(csv_path: Path) -> list[dict]:
    rows = []
    with csv_path.open(encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)
        for r in reader:
            if not r or not r[0] or r[0].startswith("#") or len(r) < 5:
                continue
            note = ",".join(r[5:]) if len(r) > 5 else ""
            rows.append({"video": r[0], "frame": r[1], "ocr_text": r[2], "category": r[4], "note": note})
    return rows


def main() -> None:
    dictionary = LexiconDictionary()
    domain_vocab = load_domain_vocab(DOMAIN_VOCAB_PATH)
    bigram_table = bigram_rerank.load_bigram_table(bigram_rerank.DEFAULT_BIGRAM_PATH)
    bigram_alphabet = bigram_rerank.alphabet_from_bigram_table(bigram_table)

    rows = load_rows(Path(CSV_PATH))
    real_rows = [r for r in rows if r["category"] in REAL_ERROR_CATEGORIES]
    print(f"Tong {len(real_rows)} dong real_word_error*")

    cache: dict = {}
    near_cache: dict = {}

    n_with_gold = 0
    n_flagged_with_gold = 0
    n_candidate_correct = 0
    examples_correct = []
    examples_wrong = []

    for r in real_rows:
        m = GOLD_PATTERN.search(r["note"])
        if not m:
            continue
        n_with_gold += 1
        gold_words = set(normalize(w) for w in m.group(1).split())

        _, results = correct_text(
            r["ocr_text"], dictionary, domain_vocab,
            cache=cache, bigram_table=bigram_table, bigram_alphabet=bigram_alphabet,
            bigram_near_words_cache=near_cache,
        )
        flagged = [res for res in results if res.source == "bigram_flagged"]
        if not flagged:
            continue
        n_flagged_with_gold += 1

        # Chi xet candidate DAU TIEN duoc flag trong cau (don gian hoa --
        # da so cau ground truth chi co 1 loi chinh, xem docstring dau file).
        candidate = normalize(flagged[0].suggested)
        if candidate in gold_words:
            n_candidate_correct += 1
            if len(examples_correct) < 8:
                examples_correct.append((r["video"], r["frame"], flagged[0].original, candidate, m.group(1)))
        else:
            if len(examples_wrong) < 8:
                examples_wrong.append((r["video"], r["frame"], flagged[0].original, candidate, m.group(1)))

    print(f"\nSo dong trich duoc gold text: {n_with_gold}/{len(real_rows)}")
    print(f"So dong (trong so do) DUOC bigram flag: {n_flagged_with_gold}/{n_with_gold}")
    if n_flagged_with_gold:
        pct = 100 * n_candidate_correct / n_flagged_with_gold
        print(f"\n*** PRECISION candidate (candidate co nam trong gold khong): "
              f"{n_candidate_correct}/{n_flagged_with_gold} = {pct:.1f}% ***")

    print("\n--- Vi du candidate DUNG (toi da 8) ---")
    for v, fr, orig, cand, gold in examples_correct:
        print(f"  [{v}/{fr}] {orig!r} -> goi y {cand!r}  (gold: {gold!r})")

    print("\n--- Vi du candidate SAI/khac gold (toi da 8) ---")
    for v, fr, orig, cand, gold in examples_wrong:
        print(f"  [{v}/{fr}] {orig!r} -> goi y {cand!r}  (gold: {gold!r})")


if __name__ == "__main__":
    main()
