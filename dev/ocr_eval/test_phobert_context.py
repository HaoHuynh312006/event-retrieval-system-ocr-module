"""
Test THU NGHIEM (prototype) dung PhoBERT (masked-LM, doc toan cau qua self-
attention) lam tin hieu context THAY THE/BO SUNG cho bigram_rerank -- xem
TIEN_DO_OCR.md entry 2026-07-30 "huong context/multimodal" + "quay lai
bigram/phobert" ve ly do va tham khao (VSEC benchmark, arxiv 2111.00640; he
thong PhoBERT-syllable + GECToR-style tagging + masked-LM top-5, xem bai
bao "A Vietnamese Spelling Correction System").

CAP NHAT 2026-07-30 (lan 2) -- 2 THAY DOI CHINH so voi ban dau:
  1. THEM word-segmentation bang `underthesea` (da co san trong project,
     dung de export vi_wordlist.txt -- xem viet_dictionary.py) TRUOC khi
     dua text vao PhoBERT. Ban dau (lan 1) COV segmentation, dan den ket
     qua RAT TE (recall 70% < bigram 74.4%, FP 52.6% >> bigram 3.6% sau
     khi da don nhan CSV) -- nghi ngo chinh la do PhoBERT duoc train tren
     text DA tach tu ghep (noi bang dau "_", vd "hoc_sinh"), feed thang
     text tach am tiet (nhu bigram dang dung) la SAI dinh dang dau vao.
     Ban nay sua dung diem do -- CAN `pip install underthesea` (them vao
     yeu cau chay, xem CACH DUNG duoi).
  2. THEM do PRECISION cua candidate (khong chi recall/FP nhu ban dau) --
     dung CHUNG phuong phap voi `eval_bigram_autocorrect_precision.py` da
     do cho bigram (trich "gold text" tu cot note ground truth, kiem tra
     candidate co xuat hien trong gold hay khong). Ly do: bigram DO DUOC
     recall 74.4%/FP 3.6% (tot) NHUNG precision candidate CHI 6.7% (rat
     te -- xac dinh dung cho nghi ngo nhung doan sai nen sua thanh gi).
     Day la CHI SO QUAN TRONG NHAT de so sanh cong bang xem PhoBERT co
     dang dau tu hon bigram cho muc dich TU DONG SUA hay khong (khac hoan
     toan cau hoi "phat hien duoc loi khong").

CACH DUNG (may that, trong .venv cua project):
    pip install transformers underthesea
    cd backend
    python ../test_phobert_context.py

QUAN TRONG -- CHUA TEST DUOC ban nay trong sandbox Cowork (khong tai duoc
torch do proxy chan pytorch.org). Ban dau (khong segmentation) DA duoc user
chay that va co ket qua (xem TIEN_DO_OCR.md) -- ban nay (co segmentation +
precision) CHUA chay lan nao, co the co loi nho can sua (vd API
underthesea.word_tokenize doi giua cac phien ban).

THIET KE:
  - Dung PhoBERT-base (vinai/phobert-base, HuggingFace) qua pipeline
    "fill-mask". EP `use_safetensors=True` (xem ghi chu o main() -- tranh
    loi CVE-2025-32434 voi torch cu, KHONG nang cap torch de khong pha
    setup CUDA cu118 cua PaddleOCR).
  - `underthesea.word_tokenize(text, format="text")` tach tu ghep, noi
    bang "_" -- DUNG DINH DANG PhoBERT can. Sau khi PhoBERT flag 1 "tu"
    (co the la tu ghep nhieu am tiet noi "_"), khi so sanh voi
    dictionary/gold text PHAI thay "_" bang " " truoc (xem
    `_desegment()`).
  - Kiem tra dictionary.exists() cho candidate GHEP: LexiconDictionary
    goc chi check tu DON (khong khoang trang) qua `_single_token_words` --
    voi candidate ghep (co "_"), tach ra tung am tiet con, coi la hop le
    neu MOI am tiet con deu la tu that (xap xi, khong hoan hao 100% vi
    khong kiem tra duoc cum tu CO NGHIA hay khong, chi kiem tra TUNG chu
    co ton tai rieng le) -- xem `_compound_exists()`.
  - Do CA 3 chi so tren real_word_error*/correct: recall, FP, VA PRECISION
    candidate (dung gold text trich tu cot note, giong het phuong phap
    `eval_bigram_autocorrect_precision.py` da dung cho bigram) -- de so
    sanh cong bang tren dung chi so quan trong nhat cho quyet dinh auto-
    correct.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
import time
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.ocr_extraction.pipeline.viet_dictionary import LexiconDictionary  # noqa: E402

DEFAULT_CSV = str(Path(__file__).resolve().parents[3] / "data" / "processed" / "keyframes_test_diverse_tuned" / "ground_truth_log.csv")
MODEL_NAME = "vinai/phobert-base"
GOLD_PATTERN = re.compile(r"that (?:la|co the la) ['\"]([^'\"]+)")

REAL_ERROR_CATEGORIES = {
    "real_word_error",
    "real_word_error_HIGH_CONF",
    "real_word_error_tentative",
}
CORRECT_CATEGORY = "correct"


def load_ground_truth(csv_path: Path) -> list[dict]:
    """Giong het eval_post_correction.py::load_ground_truth() -- xem docstring
    o do de biet ly do xu ly cot cuoi bi commas thua."""
    rows = []
    with csv_path.open(encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)  # header
        for line_no, r in enumerate(reader, start=2):
            if not r or not r[0] or r[0].startswith("#"):
                continue
            if len(r) < 5:
                continue
            note = ",".join(r[5:]) if len(r) > 5 else ""
            rows.append({
                "line": line_no,
                "video": r[0],
                "frame": r[1],
                "ocr_text": r[2],
                "confidence": r[3],
                "category": r[4],
                "note": note,
            })
    return rows


def _normalize(token: str) -> str:
    return unicodedata.normalize("NFC", token).lower()


def _desegment(token: str) -> str:
    """'_' (noi tu ghep kieu underthesea/PhoBERT) -> khoang trang, de so
    sanh voi dictionary/gold text (ca 2 deu dung khoang trang, khong dung
    underscore)."""
    return token.replace("_", " ")


def _compound_exists(candidate: str, dictionary: LexiconDictionary) -> bool:
    """Kiem tra 1 candidate (co the la tu ghep noi '_') co "hop le" khong --
    XAP XI: neu la tu don, dung thang dictionary.exists(); neu la tu ghep,
    coi la hop le khi TAT CA am tiet con deu la tu that rieng le (KHONG
    kiem tra duoc ca cum co nghia lien ket hay khong, chi la proxy don
    gian -- chap nhan duoc cho ban prototype nay)."""
    desegmented = _desegment(candidate)
    parts = desegmented.split()
    if len(parts) <= 1:
        return dictionary.exists(desegmented)
    return all(dictionary.exists(p) for p in parts)


def _edit_distance_le2(a: str, b: str) -> bool:
    """Kiem tra nhanh edit-distance <=2 -- ap dung tren dang DA desegment
    (khoang trang) de so sanh cong bang voi token OCR goc (cung khong co
    underscore)."""
    if abs(len(a) - len(b)) > 2:
        return False
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[-1] <= 2


def phobert_flag_sentence(
    text: str,
    fill_mask_pipeline,
    dictionary: LexiconDictionary,
    segment_fn,
    top_k: int = 5,
) -> list[tuple[str, str]]:
    """Tra ve list (token_goc_DA_desegment, candidate_DA_desegment) cho MOI
    "tu" (co the la tu ghep) bi nghi ngo la real-word error theo PhoBERT.

    QUAN TRONG: `text` dau vao la text OCR GOC (chua segment) -- ham nay tu
    goi `segment_fn` (underthesea.word_tokenize) de tach tu ghep TRUOC khi
    lam viec voi PhoBERT, roi desegment lai khi tra ve ket qua (de caller
    so sanh voi dictionary/gold text o dang binh thuong, khong underscore).
    """
    segmented = segment_fn(text)
    tokens = segmented.split()
    flagged: list[tuple[str, str]] = []

    for i, token in enumerate(tokens):
        desegmented_original = _desegment(token)
        if len(desegmented_original.replace(" ", "")) < 2:
            continue  # bo qua tu qua ngan (1 ky tu thuc), it y nghia

        masked_tokens = tokens.copy()
        masked_tokens[i] = fill_mask_pipeline.tokenizer.mask_token
        masked_text = " ".join(masked_tokens)

        try:
            predictions = fill_mask_pipeline(masked_text, top_k=top_k)
        except Exception:
            continue  # cau qua dai/loi tokenize -- bo qua, khong crash toan batch

        candidates = [_normalize(p["token_str"].strip()) for p in predictions]
        original_norm = _normalize(desegmented_original)

        if original_norm in [_normalize(_desegment(c)) for c in candidates]:
            continue  # PhoBERT dong y token goc nam trong top-k -- khong nghi gi

        for cand in candidates:
            cand_desegmented = _normalize(_desegment(cand))
            if (
                _compound_exists(cand, dictionary)
                and cand_desegmented != original_norm
                and _edit_distance_le2(original_norm, cand_desegmented)
            ):
                flagged.append((desegmented_original, cand_desegmented))
                break

    return flagged


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default=DEFAULT_CSV)
    parser.add_argument("--limit-real", type=int, default=None)
    parser.add_argument("--limit-correct", type=int, default=None)
    parser.add_argument("--device", default="cpu", help="'cpu' hoac 'cuda' (GPU nhanh hon nhieu)")
    args = parser.parse_args()

    print("Dang load underthesea (word-segmentation)...")
    from underthesea import word_tokenize  # noqa: E402

    def segment_fn(text: str) -> str:
        return word_tokenize(text, format="text")

    print("Dang load PhoBERT (lan dau se tai model tu HuggingFace Hub, ~500MB)...")
    from transformers import pipeline  # import o day, sau khi bao loi neu chua cai

    # EP dung thang checkpoint .safetensors, KHONG de transformers tu dong
    # do/fallback tu .bin -> .safetensors -- ban torch cu (< 2.6) trong
    # .venv nay se bi chan boi check bao mat CVE-2025-32434 khi thu load
    # .bin truoc, roi moi fallback (gay tai file 2 lan). KHONG nang cap
    # torch (rui ro pha setup CUDA cu118 cua PaddleOCR) -- ep safetensors
    # an toan hon.
    fill_mask = pipeline(
        "fill-mask",
        model=MODEL_NAME,
        tokenizer=MODEL_NAME,
        device=0 if args.device == "cuda" else -1,
        model_kwargs={"use_safetensors": True},
    )
    print(f"Da load {MODEL_NAME} (device={args.device})")

    dictionary = LexiconDictionary()
    print(f"Da load LexiconDictionary ({len(dictionary._single_token_words)} tu)")

    rows = load_ground_truth(Path(args.csv))
    real_rows = [r for r in rows if r["category"] in REAL_ERROR_CATEGORIES]
    correct_rows = [r for r in rows if r["category"] == CORRECT_CATEGORY]
    if args.limit_real is not None:
        real_rows = real_rows[: args.limit_real]
    if args.limit_correct is not None:
        correct_rows = correct_rows[: args.limit_correct]

    # --- (1) Recall tren real_word_error* + (2) Precision candidate (MOI) ---
    print(f"\n=== Do recall + precision tren {len(real_rows)} dong real_word_error* ===")
    t0 = time.perf_counter()
    n_flagged = 0
    n_with_gold = 0
    n_flagged_with_gold = 0
    n_candidate_correct = 0
    for r in real_rows:
        flagged = phobert_flag_sentence(r["ocr_text"], fill_mask, dictionary, segment_fn)
        if flagged:
            n_flagged += 1

        m = GOLD_PATTERN.search(r["note"])
        if not m:
            continue
        n_with_gold += 1
        if not flagged:
            continue
        n_flagged_with_gold += 1
        gold_words = set(_normalize(w) for w in m.group(1).replace(",", " ").split())
        # Chi xet candidate DAU TIEN duoc flag trong cau (giong phuong phap
        # eval_bigram_autocorrect_precision.py, de so sanh cong bang).
        _, first_candidate = flagged[0]
        if first_candidate in gold_words:
            n_candidate_correct += 1

    elapsed = time.perf_counter() - t0
    if real_rows:
        print(f"phobert_flagged: {n_flagged}/{len(real_rows)} = {100*n_flagged/len(real_rows):.1f}% "
              f"(so sanh: bigram_flagged cung nhom = 74.4%)")
    if n_flagged_with_gold:
        pct = 100 * n_candidate_correct / n_flagged_with_gold
        print(f"*** PRECISION candidate: {n_candidate_correct}/{n_flagged_with_gold} = {pct:.1f}% "
              f"(so sanh: bigram = 6.7%, xem TIEN_DO_OCR.md) ***")
    print(f"Thoi gian: {elapsed:.1f}s ({elapsed/max(len(real_rows),1):.2f}s/dong)")

    # --- (3) False-positive tren correct ---
    print(f"\n=== Do false-positive tren {len(correct_rows)} dong 'correct' ===")
    t0 = time.perf_counter()
    n_fp = 0
    for r in correct_rows:
        flagged = phobert_flag_sentence(r["ocr_text"], fill_mask, dictionary, segment_fn)
        if flagged:
            n_fp += 1
    elapsed = time.perf_counter() - t0
    if correct_rows:
        print(f"phobert_flagged OAN: {n_fp}/{len(correct_rows)} = {100*n_fp/len(correct_rows):.1f}% "
              f"(so sanh: bigram FP THAT = 3.6% sau khi don nhan CSV, 07-30)")
    print(f"Thoi gian: {elapsed:.1f}s ({elapsed/max(len(correct_rows),1):.2f}s/dong)")

    print("\nSo sanh voi bigram (da do, xem TIEN_DO_OCR.md): recall 74.4%, FP 3.6%, "
          "PRECISION candidate 6.7% (chi so quan trong nhat cho quyet dinh auto-correct).")


if __name__ == "__main__":
    main()
