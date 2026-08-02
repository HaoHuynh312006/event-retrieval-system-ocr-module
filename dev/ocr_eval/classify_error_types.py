"""
Phan loai 90 dong real_word_error* thanh cac nhom loi: SAI DAU (thuan tuy mat/
doi dau, giu nguyen khung chu cai), SAI KY TU (khac 1-2 ky tu, khong chi la
dau), SAI TU KHAC HAN (tu hoan toan khac, khong lien quan ve mat chu), MAT/
THEM TU (thieu hoac du ca tu), KHONG DOI CHIEU TIN CAY DUOC (do do dai
ocr_text vs gold text lech qua nhieu -- kha nang gold trong note la 1 cum/
paraphrase, khong phai full-line 1-1, xem HAN CHE duoi).

Muc dich: TRUOC KHI quyet dinh dau tu vao 1 huong cu the (weighted edit-
distance / diacritics-restoration / khac), can biet ty trong THAT SU cua
tung loai loi trong data hien co -- tranh dau tu vao huong chi giai quyet
duoc 1 phan nho.

HAN CHE quan trong (đọc trước khi tin so lieu):
  - Chi 64/90 dong trich duoc gold text tu note (con lai 26 dong note khong
    theo mau "that la '...'").
  - Trong 64 dong do, nhieu dong gold text trong note la 1 CUM/tu duoc nhac
    toi (khong phai luon la ban sua FULL CAU tuong ung 1-1 tung tu voi
    ocr_text) -- nhung dong nay se roi vao nhom "KHONG DOI CHIEU TIN CAY
    DUOC" thay vi bi ep phan loai sai.
  - Mau con lai (sau khi loai nhom khong tin cay) rat nho -- ty le % chi
    mang tinh THAM KHAO DINH HUONG, KHONG phai con so thong ke chac chan.
"""
from __future__ import annotations

import csv
import difflib
import re
import unicodedata
from pathlib import Path

CSV_PATH = str(Path(__file__).resolve().parents[3] / "data" / "processed" / "keyframes_test_diverse_tuned" / "ground_truth_log.csv")
GOLD_PATTERN = re.compile(r"that (?:la|co the la) ['\"]([^'\"]+)")
REAL_ERROR_CATEGORIES = {
    "real_word_error", "real_word_error_HIGH_CONF", "real_word_error_tentative",
}

# Bang bo dau (chu co dau -> chu khong dau) de tach "khung chu cai" (base)
_VOWEL_MAP = {
    "à": "a", "á": "a", "ả": "a", "ã": "a", "ạ": "a",
    "ă": "a", "ằ": "a", "ắ": "a", "ẳ": "a", "ẵ": "a", "ặ": "a",
    "â": "a", "ầ": "a", "ấ": "a", "ẩ": "a", "ẫ": "a", "ậ": "a",
    "è": "e", "é": "e", "ẻ": "e", "ẽ": "e", "ẹ": "e",
    "ê": "e", "ề": "e", "ế": "e", "ể": "e", "ễ": "e", "ệ": "e",
    "ì": "i", "í": "i", "ỉ": "i", "ĩ": "i", "ị": "i",
    "ò": "o", "ó": "o", "ỏ": "o", "õ": "o", "ọ": "o",
    "ô": "o", "ồ": "o", "ố": "o", "ổ": "o", "ỗ": "o", "ộ": "o",
    "ơ": "o", "ờ": "o", "ớ": "o", "ở": "o", "ỡ": "o", "ợ": "o",
    "ù": "u", "ú": "u", "ủ": "u", "ũ": "u", "ụ": "u",
    "ư": "u", "ừ": "u", "ứ": "u", "ử": "u", "ữ": "u", "ự": "u",
    "ỳ": "y", "ý": "y", "ỷ": "y", "ỹ": "y", "ỵ": "y",
    "đ": "d",
}


def normalize(s: str) -> str:
    return unicodedata.normalize("NFC", s).lower()


def strip_diacritics(word: str) -> str:
    return "".join(_VOWEL_MAP.get(ch, ch) for ch in word)


def edit_distance(a: str, b: str) -> int:
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i][j] = dp[i - 1][j - 1] if a[i - 1] == b[j - 1] else 1 + min(
                dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1]
            )
    return dp[n][m]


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


def classify_row(ocr_text: str, gold_text: str) -> str:
    ocr_words = normalize(ocr_text).split()
    gold_words = normalize(gold_text).split()

    # Neu do dai lech qua nhieu -> gold trong note nhieu kha nang la 1 cum/
    # tu duoc nhac toi, khong phai ban sua full-cau 1-1 -- KHONG doi chieu.
    if abs(len(ocr_words) - len(gold_words)) > 2:
        return "khong_doi_chieu_tin_cay"

    sm = difflib.SequenceMatcher(None, ocr_words, gold_words)
    opcodes = [op for op in sm.get_opcodes() if op[0] != "equal"]
    if not opcodes:
        return "khong_co_khac_biet"  # trung khop het (khong nen xay ra vi day la loi that)

    # Neu co bat ky opcode 'delete'/'insert' o muc TU (mat/thua ca tu)
    # roi thi day chinh la nhom "mat/thua tu", tach rieng truoc.
    has_word_level_indel = any(op[0] in ("delete", "insert") for op in opcodes)

    # Xet cac opcode 'replace' 1-tu-doi-1-tu de phan loai dau/ky tu/tu khac
    replace_word_pairs = [
        (ocr_words[i1], gold_words[j1])
        for (tag, i1, i2, j1, j2) in opcodes
        if tag == "replace" and (i2 - i1) == 1 and (j2 - j1) == 1
    ]
    has_multi_word_replace = any(
        (tag == "replace" and ((i2 - i1) != 1 or (j2 - j1) != 1))
        for (tag, i1, i2, j1, j2) in opcodes
    )

    if has_multi_word_replace:
        return "khong_doi_chieu_tin_cay"  # cum tu thay the khong deu -- kho ket luan ro

    if not replace_word_pairs:
        if has_word_level_indel:
            return "mat_them_tu"
        return "khong_doi_chieu_tin_cay"

    # Co it nhat 1 cap tu 1-1 khac nhau -- phan loai theo cap DAU TIEN
    # (da so dong ground truth chi co 1 loi chinh trong cau).
    ocr_w, gold_w = replace_word_pairs[0]
    base_ocr = strip_diacritics(ocr_w)
    base_gold = strip_diacritics(gold_w)

    if base_ocr == base_gold and ocr_w != gold_w:
        result = "sai_dau"
    else:
        d = edit_distance(base_ocr, base_gold)
        if d <= 1 and len(base_ocr) >= 3:
            result = "sai_ky_tu"
        else:
            result = "sai_tu_khac_han"

    if has_word_level_indel:
        result += "+mat_them_tu"
    return result


def main() -> None:
    rows = load_rows(Path(CSV_PATH))
    real_rows = [r for r in rows if r["category"] in REAL_ERROR_CATEGORIES]
    print(f"Tong {len(real_rows)} dong real_word_error*")

    counts: dict[str, int] = {}
    examples: dict[str, list[tuple[str, str, str]]] = {}
    n_no_gold = 0

    for r in real_rows:
        m = GOLD_PATTERN.search(r["note"])
        if not m:
            n_no_gold += 1
            continue
        gold_text = m.group(1)
        label = classify_row(r["ocr_text"], gold_text)
        counts[label] = counts.get(label, 0) + 1
        examples.setdefault(label, [])
        if len(examples[label]) < 5:
            examples[label].append((r["video"] + "/" + r["frame"], r["ocr_text"], gold_text))

    print(f"Khong trich duoc gold text tu note: {n_no_gold}/{len(real_rows)}")
    n_with_gold = len(real_rows) - n_no_gold
    print(f"Co gold text: {n_with_gold}/{len(real_rows)}\n")

    print("=== Phan bo loai loi (tren so dong CO gold text) ===")
    for label, cnt in sorted(counts.items(), key=lambda x: -x[1]):
        pct = 100 * cnt / n_with_gold
        print(f"  {label}: {cnt}/{n_with_gold} = {pct:.1f}%")

    print("\n=== Vi du tung nhom (toi da 5) ===")
    for label in sorted(counts.keys(), key=lambda k: -counts[k]):
        print(f"\n--- {label} ---")
        for loc, ocr, gold in examples[label]:
            print(f"  [{loc}] ocr={ocr!r}  gold={gold!r}")


if __name__ == "__main__":
    main()
