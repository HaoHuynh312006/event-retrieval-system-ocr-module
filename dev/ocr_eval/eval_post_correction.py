"""
Script cham diem (eval) cho post_ocr_correction, doc
data/processed/keyframes_test_diverse_tuned/ground_truth_log.csv.

TRA LOI cau hoi #1 cua lead ("co code cham diem khong"): TRUOC 07-30 la
KHONG CO -- cac con so recall/FP da bao cao trong TIEN_DO_OCR.md (vd 68.9%
recall / ~12-13% FP cua bigram re-rank, entry 07-25) duoc tinh THU CONG 1
lan, khong co script nao tai lap duoc. File nay lap khoang trong do: chay
LAI toan bo pipeline that (dictionary=merged, domain_vocab that,
bigram_table that -- giong het extract_ocr.py khi post_correction: true)
tren 310 dong ground truth, in ra bang so co the CHAY LAI BAT KY LUC NAO
de kiem chung.

CHAY: python3 eval_post_correction.py [--csv <duong dan khac>]

QUAN TRONG ve y nghia cot trong CSV -- "true_text_or_note" LUC LA text
dung that (vd cho real_word_error), LUC CHI LA GHI CHU tu do (khong phai
cau dung de so sanh string truc tiep) -- xem vi du dong L27_V003/165:
"that la 'Truong nghe lon thanh "cac loai" roi cac ban oi...'" la GHI CHU
GIAI THICH, khong phai 1 cau hoan chinh de lam gold string. VI VAY script
nay KHONG so sanh string chinh xac (qua gion, se sai vi format ghi chu
khong dong nhat) -- thay vao do do 2 tin hieu CO THE DO TU DONG, KHACH
QUAN, khop dung cach lead/team da danh gia thu cong truoc day (xem
tests/test_bigram_rerank.py docstring):

  1. Voi cac dong category = real_word_error* (co loi that-tu-sai trong
     cau): RECALL = ti le duoc bigram_rerank GAN NHAN "bigram_flagged"
     (danh dau nghi van, xem bigram_rerank.py -- day la co che DUY NHAT
     hien co the "phat hien" loai loi nay, vi day la loi "tu that nhung
     sai ngu canh", tu dien don thuan khong bat duoc).

  2. Voi cac dong category = "correct" (cau KHONG co loi): FALSE POSITIVE
     = ti le bi bigram_flagged oan, VA (MOI, quan trong hon voi phan hoi
     lead 07-30 "luc dung luc sai") RIENG so token bi luong 1 (dictionary
     suggest) "sua" thanh tu khac trong 1 cau von dung -- day CHINH LA co
     che gay ra bug loanword (tour->tout...) da phat hien 07-30. Neu con
     so nay > 0, nghia la co it nhat 1 tu dung bi ghi de sai trong sample
     "correct".

Cac category con lai (hard_blur_group1, noise_group1, htv_family,
inconclusive, minor_*, proper_noun_*, ...) CHUA co tieu chi cham diem tu
dong ro rang (lien quan nhieu hon toi repetition_guard/confidence_reject/
detection, khong phai post_correction texts) -- script chi dem so luong,
KHONG tinh recall/precision cho cac nhom nay (tranh bay ra con so gia
tao/vo nghia).
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.ocr_extraction.pipeline.viet_dictionary import LexiconDictionary, load_wordlist
from src.ocr_extraction.pipeline.domain_vocab import load_domain_vocab
from src.ocr_extraction.pipeline import bigram_rerank
from src.ocr_extraction.pipeline import diacritic_restoration
from src.ocr_extraction.pipeline.post_ocr_correction import correct_text

DEFAULT_CSV = str(Path(__file__).resolve().parents[3] / "data" / "processed" / "keyframes_test_diverse_tuned" / "ground_truth_log.csv")
DOMAIN_VOCAB_PATH = "../data/processed/domain_vocab.json"

REAL_ERROR_CATEGORIES = {
    "real_word_error",
    "real_word_error_HIGH_CONF",
    "real_word_error_tentative",
}
CORRECT_CATEGORY = "correct"


def load_ground_truth(csv_path: Path) -> list[dict]:
    """Doc ground_truth_log.csv. BO QUA dong comment (bat dau bang '#',
    dung de chia section cho nguoi doc, KHONG phai du lieu) va dong rong.

    Ve xu ly cot cuoi bi commas thua (35/309 dong, xem dieu tra 07-30):
    video/frame/ocr_text/confidence/category LUON o dung vi tri co dinh
    0-4 (da kiem chung: 0 sai lech tren toan bo 309 dong du lieu that,
    chi comment-line moi "sai" vi khong phai du lieu) -- moi truong hop
    o cot 5 (true_text_or_note) chua dau phay CHUA duoc quote dung chuan
    CSV se bi tach lam nhieu field boi csv.reader; noi lai bang ','.join()
    la khoi phuc dung y nghia goc (field nay chi dung de nguoi doc, KHONG
    parse may tren no) .
    """
    rows = []
    with csv_path.open(encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        assert header[:5] == ["video", "frame", "ocr_text", "confidence", "category"], (
            f"Header khac ky vong, kiem tra lai file CSV: {header}"
        )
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default=DEFAULT_CSV)
    parser.add_argument("--limit-real", type=int, default=None,
                         help="Gioi han so dong real_word_error* xu ly (de chay theo batch nho trong moi truong bi gioi han thoi gian).")
    parser.add_argument("--offset-real", type=int, default=0)
    parser.add_argument("--limit-correct", type=int, default=None,
                         help="Gioi han so dong 'correct' xu ly.")
    parser.add_argument("--offset-correct", type=int, default=0)
    parser.add_argument("--verbose-progress", action="store_true",
                         help="In tien do tung dong + thoi gian (debug hieu nang).")
    args = parser.parse_args()

    csv_path = Path(args.csv)
    rows = load_ground_truth(csv_path)
    print(f"Doc {len(rows)} dong du lieu (da bo comment/dong rong) tu {csv_path}")

    cat_counts = Counter(r["category"] for r in rows)
    print("\n=== Phan bo category ===")
    for cat, n in cat_counts.most_common():
        print(f"  {cat or '(rong)':30} {n:4}")

    # --- Setup pipeline THAT, GIONG HET extract_ocr.py khi dictionary:
    # "merged" (xem configs/ocr_extraction.yaml: post_correction_config).
    dictionary = LexiconDictionary()
    domain_vocab = load_domain_vocab(DOMAIN_VOCAB_PATH)
    bigram_table = bigram_rerank.load_bigram_table(bigram_rerank.DEFAULT_BIGRAM_PATH)
    bigram_alphabet = bigram_rerank.alphabet_from_bigram_table(bigram_table) if bigram_table else ""
    # (MOI, 2026-07-30) diacritic_base_index -- xem diacritic_restoration.py
    # + TIEN_DO_OCR.md entry 07-30 "chot". Dung load_wordlist() DOC LAP voi
    # dictionary._single_token_words (giong ly do da sua trong extract_ocr.py
    # -- an toan voi ca dictionary_kind="combined"/"hunspell").
    diacritic_base_index = diacritic_restoration.build_base_index(load_wordlist())
    print(f"\ndictionary={len(dictionary._single_token_words)} tu, domain_vocab={len(domain_vocab)} tu, "
          f"bigram_table={len(bigram_table)} cap, diacritic_base_index={len(diacritic_base_index)} skeleton")

    cache: dict = {}
    near_cache: dict = {}

    import time

    # --- (1) Recall tren real_word_error* ---
    real_error_rows_all = [r for r in rows if r["category"] in REAL_ERROR_CATEGORIES]
    end_real = args.offset_real + args.limit_real if args.limit_real is not None else None
    real_error_rows = real_error_rows_all[args.offset_real:end_real]
    print(f"\n(dang xu ly real_word_error* [{args.offset_real}:{end_real if end_real is not None else 'het'}] "
          f"tren tong {len(real_error_rows_all)} dong)")
    n_flagged = 0
    n_dict_fixed = 0  # rieng: co it nhat 1 token duoc luong 1 (dict_suggest) sua (tin hieu KHAC bigram)
    n_diacritic_fixed = 0  # (MOI) rieng: co it nhat 1 token duoc diacritic_autocorrect sua
    real_error_details = []
    for ridx, r in enumerate(real_error_rows):
        t0 = time.perf_counter()
        corrected, results = correct_text(
            r["ocr_text"], dictionary, domain_vocab,
            cache=cache, bigram_table=bigram_table, bigram_alphabet=bigram_alphabet,
            bigram_near_words_cache=near_cache, diacritic_base_index=diacritic_base_index,
        )
        if args.verbose_progress:
            print(f"  [real {ridx+1}/{len(real_error_rows)}] {time.perf_counter()-t0:.3f}s "
                  f"{r['video']}/{r['frame']}", flush=True)
        flagged = any(res.source == "bigram_flagged" for res in results)
        dict_fixed = any(res.source == "dict_suggest" for res in results)
        diacritic_fixed = any(res.source == "diacritic_autocorrect" for res in results)
        if flagged:
            n_flagged += 1
        if dict_fixed:
            n_dict_fixed += 1
        if diacritic_fixed:
            n_diacritic_fixed += 1
        real_error_details.append((r, flagged, dict_fixed, corrected))

    print(f"\n=== (1) RECALL tren {len(real_error_rows)} dong real_word_error* ===")
    if real_error_rows:
        recall = 100 * n_flagged / len(real_error_rows)
        print(f"bigram_flagged (nghi van, chi log KHONG tu sua): {n_flagged}/{len(real_error_rows)} "
              f"= {recall:.1f}%")
        print(f"dict_suggest thuc su sua duoc it nhat 1 token (luong 1, tu dong sua): "
              f"{n_dict_fixed}/{len(real_error_rows)} = {100 * n_dict_fixed / len(real_error_rows):.1f}%")
        print(f"diacritic_autocorrect thuc su sua duoc it nhat 1 token (MOI 07-30, "
              f"precision rieng da do 90.0%%): {n_diacritic_fixed}/{len(real_error_rows)} = "
              f"{100 * n_diacritic_fixed / len(real_error_rows):.1f}%")
    else:
        print("(khong co dong nao)")

    # --- (2) False-positive + over-correction tren "correct" ---
    correct_rows_all = [r for r in rows if r["category"] == CORRECT_CATEGORY]
    end_correct = args.offset_correct + args.limit_correct if args.limit_correct is not None else None
    correct_rows = correct_rows_all[args.offset_correct:end_correct]
    print(f"(dang xu ly 'correct' [{args.offset_correct}:{end_correct if end_correct is not None else 'het'}] "
          f"tren tong {len(correct_rows_all)} dong)")
    n_fp_flagged = 0
    n_text_changed = 0
    n_dict_overcorrected_tokens = 0
    n_rows_with_overcorrection = 0
    n_diacritic_fp_tokens = 0  # (MOI) rieng: token bi diacritic_autocorrect sua NHAM
    n_rows_with_diacritic_fp = 0
    diacritic_fp_examples = []
    overcorrection_examples = []
    for cidx, r in enumerate(correct_rows):
        t0 = time.perf_counter()
        corrected, results = correct_text(
            r["ocr_text"], dictionary, domain_vocab,
            cache=cache, bigram_table=bigram_table, bigram_alphabet=bigram_alphabet,
            bigram_near_words_cache=near_cache, diacritic_base_index=diacritic_base_index,
        )
        if args.verbose_progress:
            print(f"  [correct {cidx+1}/{len(correct_rows)}] {time.perf_counter()-t0:.3f}s "
                  f"{r['video']}/{r['frame']}", flush=True)
        flagged_results = [res for res in results if res.source == "bigram_flagged"]
        if flagged_results:
            n_fp_flagged += 1
            if args.verbose_progress:
                for fr in flagged_results:
                    print(f"    FP-FLAG [{r['video']}/{r['frame']}] {fr.original!r} -> nghi ngo la {fr.suggested!r}"
                          f" (cau goc: {r['ocr_text']!r})", flush=True)
        if corrected != " ".join(r["ocr_text"].split()):
            n_text_changed += 1
        dict_suggest_results = [res for res in results if res.source == "dict_suggest"]
        if dict_suggest_results:
            n_rows_with_overcorrection += 1
            n_dict_overcorrected_tokens += len(dict_suggest_results)
            if len(overcorrection_examples) < 15:
                overcorrection_examples.append((r, dict_suggest_results))
        diacritic_results = [res for res in results if res.source == "diacritic_autocorrect"]
        if diacritic_results:
            n_rows_with_diacritic_fp += 1
            n_diacritic_fp_tokens += len(diacritic_results)
            if len(diacritic_fp_examples) < 15:
                diacritic_fp_examples.append((r, diacritic_results))

    print(f"\n=== (2) FALSE POSITIVE tren {len(correct_rows)} dong 'correct' (cau von KHONG co loi) ===")
    if correct_rows:
        print(f"bigram_flagged oan (nghi van sai tren cau dung): {n_fp_flagged}/{len(correct_rows)} "
              f"= {100 * n_fp_flagged / len(correct_rows):.1f}%")
        print(f"Text bi doi (bat ky nguyen nhan gi, gom ca luong 1 sua): "
              f"{n_text_changed}/{len(correct_rows)} = {100 * n_text_changed / len(correct_rows):.1f}%")
        print(f"*** OVER-CORRECTION (luong 1 dict_suggest sua tu VON DUNG thanh tu khac -- "
              f"CHINH LA CO CHE BUG loanword tour->tout da phat hien 07-30) ***")
        print(f"So dong co it nhat 1 token bi sua oan: "
              f"{n_rows_with_overcorrection}/{len(correct_rows)} = "
              f"{100 * n_rows_with_overcorrection / len(correct_rows):.1f}%")
        print(f"Tong so token bi sua oan (tren toan bo {len(correct_rows)} dong): {n_dict_overcorrected_tokens}")
        if overcorrection_examples:
            print("\nVi du (toi da 15):")
            for r, dict_results in overcorrection_examples:
                changes = ", ".join(f"{res.original!r}->{res.corrected!r}" for res in dict_results)
                print(f"  [{r['video']}/{r['frame']}] {changes}")

        print(f"\n*** DIACRITIC-AUTOCORRECT FALSE-POSITIVE (MOI 07-30 -- xem TIEN_DO_OCR.md "
              f"entry 'chot', da do rieng tren mau nho la 1.8%, day la ket qua chay THAT tren "
              f"toan bo {len(correct_rows)} dong voi cache/pipeline giong het production) ***")
        print(f"So dong co it nhat 1 token bi diacritic_autocorrect sua nham: "
              f"{n_rows_with_diacritic_fp}/{len(correct_rows)} = "
              f"{100 * n_rows_with_diacritic_fp / len(correct_rows):.1f}%")
        print(f"Tong so token bi sua nham: {n_diacritic_fp_tokens}")
        if diacritic_fp_examples:
            print("\nVi du (toi da 15):")
            for r, d_results in diacritic_fp_examples:
                changes = ", ".join(f"{res.original!r}->{res.corrected!r}" for res in d_results)
                print(f"  [{r['video']}/{r['frame']}] {changes}  (cau: {r['ocr_text']!r})")
    else:
        print("(khong co dong nao)")

    # --- (3) Cac category con lai -- chi dem, KHONG cham diem ---
    other_cats = {c for c in cat_counts if c not in REAL_ERROR_CATEGORIES | {CORRECT_CATEGORY, "inconclusive", ""}}
    if other_cats:
        print(f"\n=== (3) Category khac (CHUA co tieu chi cham diem tu dong, chi liet ke) ===")
        for c in sorted(other_cats):
            print(f"  {c}: {cat_counts[c]} dong")


if __name__ == "__main__":
    main()
