"""
Rut CONFUSION-MATRIX (bang cac phep sua ky tu OCR hay gap: thay/xoa/them) tu
chinh du lieu ground_truth_log.csv da co (khong can them du lieu moi, khong
can train model) -- xem TIEN_DO_OCR.md entry 07-30 "van de ngu canh: huong
tiep theo" ve ly do. Y tuong: ca bigram (precision 6.7%) lan PhoBERT
(precision 0%) deu chon candidate theo "hop nghia/tan suat" -- SAI muc tieu,
vi loi OCR la loi ve MAT CHU (hinh dang ky tu bi doc nham), khong phai loi
ve nghia. Neu biet duoc "OCR hay nham ky tu nao voi ky tu nao" (vd r<->t do
hinh dang gan giong, mat dau, n<->m...), co the uu tien candidate KHOP dung
KIEU nham do khi rank, thay vi coi moi phep sua (Levenshtein) ngang nhau.

PHUONG PHAP:
  1. Voi moi dong real_word_error* co trich duoc gold text tu cot note
     (pattern "that la '...'" / "that co the la '...'"), align tung TU giua
     ocr_text va gold text (dung difflib.SequenceMatcher tren list tu) de
     tim ra cap (tu_ocr, tu_goc) khac nhau.
  2. Voi moi cap tu khac nhau, dung Levenshtein DP backtrace de tim chuoi
     cac phep sua KY TU (substitution/deletion/insertion) bien tu_ocr thanh
     tu_goc.
  3. Dem tan suat tung phep sua -- day chinh la "confusion matrix" (khong
     phai ma tran day du NxN, ma la bang dem thua cac cap (a,b) hay gap).

HAN CHE (ghi ro): mau nho (~90 dong, it hon nua co gold text trich duoc,
va nhieu dong ocr/gold giong het nhau tai vi tri tu khac -- se it du lieu
hon con so 90 rat nhieu). Day la buoc THAM DO xem co pattern ro rang khong
truoc khi quyet dinh co dang xay dung weighted edit-distance hay khong.
"""
from __future__ import annotations

import csv
import difflib
import re
import unicodedata
from collections import Counter
from pathlib import Path

CSV_PATH = str(Path(__file__).resolve().parents[3] / "data" / "processed" / "keyframes_test_diverse_tuned" / "ground_truth_log.csv")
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


def find_word_pairs(ocr_text: str, gold_text: str) -> list[tuple[str, str]]:
    """Dung SequenceMatcher tren list tu de tim cac cap tu (ocr, gold) bi
    thay the khac nhau (bo qua cac tu giong nhau, chi lay phan 'replace')."""
    ocr_words = normalize(ocr_text).split()
    gold_words = normalize(gold_text).split()
    sm = difflib.SequenceMatcher(None, ocr_words, gold_words)
    pairs = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "replace":
            # Ghep cac tu lien tiep bi thay the thanh 1 cap (xu ly truong
            # hop 1-nhieu tu khong deu nhau don gian bang cach noi lai).
            ocr_chunk = " ".join(ocr_words[i1:i2])
            gold_chunk = " ".join(gold_words[j1:j2])
            pairs.append((ocr_chunk, gold_chunk))
    return pairs


def char_edit_ops(a: str, b: str) -> list[tuple[str, str, str]]:
    """Levenshtein DP + backtrace, tra ve list phep sua dang (loai, tu_a, tu_b):
    ('sub', ky_tu_a, ky_tu_b) | ('del', ky_tu_a, '') | ('ins', '', ky_tu_b)."""
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if a[i - 1] == b[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])

    ops = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and a[i - 1] == b[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
            i, j = i - 1, j - 1
            continue
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            ops.append(("sub", a[i - 1], b[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(("del", a[i - 1], ""))
            i -= 1
        elif j > 0 and dp[i][j] == dp[i][j - 1] + 1:
            ops.append(("ins", "", b[j - 1]))
            j -= 1
        else:
            break
    ops.reverse()
    return ops


def main() -> None:
    rows = load_rows(Path(CSV_PATH))
    real_rows = [r for r in rows if r["category"] in REAL_ERROR_CATEGORIES]
    print(f"Tong {len(real_rows)} dong real_word_error*")

    n_with_gold = 0
    n_pairs = 0
    sub_counter: Counter = Counter()
    del_counter: Counter = Counter()
    ins_counter: Counter = Counter()
    examples: list[tuple[str, str, list]] = []

    for r in real_rows:
        m = GOLD_PATTERN.search(r["note"])
        if not m:
            continue
        n_with_gold += 1
        gold_text = m.group(1)
        pairs = find_word_pairs(r["ocr_text"], gold_text)
        for ocr_w, gold_w in pairs:
            if not ocr_w or not gold_w:
                continue  # thuan xoa/them ca tu -- khong phai loi ky tu, bo qua
            # LOC NHIEU: chi giu cap 1-TU-doi-1-TU that su (khong phai ca
            # cum/cau khac nhau -- truong hop do la loi align do gold text
            # trich tu note la 1 CAU dai trong khi ocr_text cung la 1 cau,
            # khong phan anh dung 1 loi ky tu don le).
            if " " in ocr_w or " " in gold_w:
                continue
            if abs(len(ocr_w) - len(gold_w)) > 3:
                continue
            n_pairs += 1
            ops = char_edit_ops(ocr_w, gold_w)
            if len(examples) < 20:
                examples.append((ocr_w, gold_w, ops))
            for kind, ca, cb in ops:
                if kind == "sub":
                    sub_counter[(ca, cb)] += 1
                elif kind == "del":
                    del_counter[ca] += 1
                elif kind == "ins":
                    ins_counter[cb] += 1

    print(f"So dong trich duoc gold text: {n_with_gold}/{len(real_rows)}")
    print(f"So cap tu (ocr, gold) khac nhau tim duoc (tu opcodes 'replace'): {n_pairs}")

    print(f"\n--- Vi du cap tu + phep sua (toi da 20) ---")
    for ocr_w, gold_w, ops in examples:
        ops_str = ", ".join(f"{k}:{a!r}->{b!r}" for k, a, b in ops)
        print(f"  {ocr_w!r} -> {gold_w!r}  [{ops_str}]")

    print(f"\n--- Top 20 SUBSTITUTION (ky_tu_ocr -> ky_tu_goc), tan suat ---")
    for (ca, cb), cnt in sub_counter.most_common(20):
        print(f"  {ca!r} -> {cb!r}: {cnt}")

    print(f"\n--- Top 10 DELETION (ky tu OCR thua, can xoa), tan suat ---")
    for ca, cnt in del_counter.most_common(10):
        print(f"  xoa {ca!r}: {cnt}")

    print(f"\n--- Top 10 INSERTION (ky tu OCR thieu, can them), tan suat ---")
    for cb, cnt in ins_counter.most_common(10):
        print(f"  them {cb!r}: {cnt}")

    total_ops = sum(sub_counter.values()) + sum(del_counter.values()) + sum(ins_counter.values())
    print(f"\nTong so phep sua ky tu quan sat duoc: {total_ops} "
          f"(sub={sum(sub_counter.values())}, del={sum(del_counter.values())}, "
          f"ins={sum(ins_counter.values())})")
    print("\nLUU Y: mau nho, tu goc tu du lieu 'tu trich xuat gold text trong note' -- "
          "day la buoc THAM DO xem co pattern lap lai ro rang khong (vd 1 cap ky tu "
          "chiem % lon trong tong so phep sua), chua phai bang confusion-matrix day du.")


if __name__ == "__main__":
    main()
