"""
Grid-search nguong (MIN_CANDIDATE_COUNT, MIN_RATIO) cho diacritic_restoration.py
-- xem TIEN_DO_OCR.md entry 2026-07-31 "Huong 1: do lai nguong tren du lieu
san co". Muc tieu: nguong hien tai (30, 80.0) la TAI SU DUNG nguyen tu
bigram_rerank.py (calibrate cho bai toan KHAC -- flag tren _near_words(),
hang nghin candidate/token). O day candidate da bi thu hep con 2-3 lua chon
CUNG SKELETON (qua build_base_index()) -- ve ly thuyet co the chiu duoc
nguong long hon ma FP khong tang qua nhieu. Script nay do CA recall (tren 42
cap nhom 1) LAN FP (tren 55 dong "correct") cho NHIEU to hop nguong, KHONG
sua code production -- chi de CO SO QUYET DINH co nen doi nguong that hay
khong.

Tai su dung TOAN BO du lieu (ROWS_GROUP1, load_correct_rows) tu
test_diacritic_strict_threshold.py -- KHONG chep lai, tranh 2 nguon su that
lech nhau.
"""
from __future__ import annotations

import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.ocr_extraction.pipeline.viet_dictionary import LexiconDictionary  # noqa: E402
from src.ocr_extraction.pipeline import bigram_rerank  # noqa: E402
from src.ocr_extraction.pipeline.diacritic_restoration import (  # noqa: E402
    build_base_index,
    strip_diacritics,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_diacritic_strict_threshold import (  # noqa: E402
    ROWS_GROUP1,
    load_correct_rows,
    find_context,
    normalize,
    CSV_PATH,
)


def suggest_with_threshold(
    token: str, prev_tok: str | None, next_tok: str | None,
    base_index: dict[str, list[str]], bigram_table: dict,
    min_candidate_count: float, min_ratio: float,
) -> str | None:
    """Y het logic strict_suggest()/suggest_diacritic_autocorrect(), nhung
    NGUONG la THAM SO thay vi hang so module-level -- de grid-search."""
    if not bigram_table:
        return None
    if prev_tok is None and next_tok is None:
        return None

    original_evidence = bigram_rerank._context_evidence(bigram_table, prev_tok, token, next_tok)

    candidates = [v for v in base_index.get(strip_diacritics(token), []) if v != token]
    best_candidate = None
    best_evidence = 0
    for cand in candidates:
        ev = bigram_rerank._context_evidence(bigram_table, prev_tok, cand, next_tok)
        if ev > best_evidence:
            best_evidence = ev
            best_candidate = cand

    if best_candidate is None:
        return None
    if best_evidence < min_candidate_count:
        return None
    if best_evidence < (original_evidence + 1) * min_ratio:
        return None
    return best_candidate


def evaluate(min_candidate_count: float, min_ratio: float, base_index, bigram_table, group1_cases, correct_rows, dictionary):
    # Recall + precision-khi-trigger tren nhom 1.
    n_triggered = 0
    n_correct = 0
    for ocr_word, gold_word, prev_tok, next_tok in group1_cases:
        suggestion = suggest_with_threshold(
            normalize(ocr_word), prev_tok, next_tok, base_index, bigram_table,
            min_candidate_count, min_ratio,
        )
        if suggestion is not None:
            n_triggered += 1
            if suggestion == normalize(gold_word):
                n_correct += 1

    # FP tren nhom correct.
    n_tokens_checked = 0
    n_tokens_triggered = 0
    n_rows_triggered = 0
    for r in correct_rows:
        tokens = normalize(r["ocr_text"]).split()
        row_triggered = False
        for i, token in enumerate(tokens):
            if not dictionary.exists(token):
                continue
            n_tokens_checked += 1
            prev_tok = tokens[i - 1] if i > 0 else None
            next_tok = tokens[i + 1] if i + 1 < len(tokens) else None
            suggestion = suggest_with_threshold(
                token, prev_tok, next_tok, base_index, bigram_table,
                min_candidate_count, min_ratio,
            )
            if suggestion is not None:
                n_tokens_triggered += 1
                row_triggered = True
        if row_triggered:
            n_rows_triggered += 1

    return {
        "min_candidate_count": min_candidate_count,
        "min_ratio": min_ratio,
        "n_group1": len(group1_cases),
        "n_triggered": n_triggered,
        "recall_pct": 100 * n_triggered / len(group1_cases),
        "n_correct": n_correct,
        "precision_when_triggered_pct": (100 * n_correct / n_triggered) if n_triggered else None,
        "n_correct_rows": len(correct_rows),
        "n_rows_fp": n_rows_triggered,
        "fp_rows_pct": 100 * n_rows_triggered / len(correct_rows),
        "n_tokens_checked": n_tokens_checked,
        "n_tokens_fp": n_tokens_triggered,
        "fp_tokens_pct": 100 * n_tokens_triggered / max(n_tokens_checked, 1),
    }


def main() -> None:
    dictionary = LexiconDictionary()
    base_index = build_base_index(dictionary)
    bigram_table = bigram_rerank.load_bigram_table(bigram_rerank.DEFAULT_BIGRAM_PATH)
    if not bigram_table:
        print("Khong tim thay bigram table -- dung.")
        return

    group1_cases = []
    for ocr_text, pairs in ROWS_GROUP1:
        for ocr_word, gold_word in pairs:
            if strip_diacritics(ocr_word) == strip_diacritics(gold_word) and normalize(ocr_word) != normalize(gold_word):
                prev_tok, next_tok = find_context(ocr_text, ocr_word)
                group1_cases.append((ocr_word, gold_word, prev_tok, next_tok))

    correct_rows = load_correct_rows(Path(CSV_PATH))

    print(f"Grid-search tren {len(group1_cases)} cap nhom 1 (recall) + {len(correct_rows)} dong correct (FP)\n")

    # Nguong hien tai (production) lam moc so sanh, cong them 1 dai to hop
    # long dan de xem duong danh doi recall/FP.
    grid = [
        (30, 80.0),   # nguong hien tai (production, bigram_rerank goc)
        (20, 60.0),
        (15, 40.0),
        (10, 30.0),
        (10, 20.0),
        (5, 20.0),
        (5, 10.0),
        (3, 10.0),
        (3, 5.0),
        (1, 5.0),
        (1, 2.0),
    ]

    header = f"{'MIN_CNT':>8} {'MIN_RATIO':>10} {'recall':>8} {'triggered':>10} {'prec@trig':>10} {'FP dong':>9} {'FP token':>9}"
    print(header)
    print("-" * len(header))
    results = []
    for mcc, mr in grid:
        res = evaluate(mcc, mr, base_index, bigram_table, group1_cases, correct_rows, dictionary)
        results.append(res)
        prec_str = f"{res['precision_when_triggered_pct']:.1f}%" if res["precision_when_triggered_pct"] is not None else "  n/a"
        print(f"{mcc:>8} {mr:>10.1f} {res['recall_pct']:>7.1f}% {res['n_triggered']:>4}/{res['n_group1']:<5} "
              f"{prec_str:>10} {res['fp_rows_pct']:>7.1f}% {res['fp_tokens_pct']:>7.1f}%")

    print("\n(recall = % cap nhom 1 duoc trigger; prec@trig = % dung gold trong so DA trigger;")
    print(" FP dong/token = % dong/token 'correct' bi sua nham -- CANG THAP CANG TOT)")


if __name__ == "__main__":
    main()
