"""
Test candidate generation kieu KHOI PHUC DAU TIENG VIET cho nhom loi "sai dau"
(nhom 1, dong nhat -- xem TIEN_DO_OCR.md entry 07-30 "chot: doc lai toan bo 90
note"). Khac hoan toan bigram (doan theo tan suat cap tu lan can) va PhoBERT
(doan theo xac suat ngu nghia): huong nay CHI tim candidate CUNG KHUNG PHU AM/
NGUYEN AM voi token OCR, chi khac o DAU THANH/KY TU PHU (a/a-breve/a-hat,
e/e-hat, o/o-hat/o-horn, u/u-horn, d/dj) -- thu hep khong gian tim kiem dung
theo dung ban chat loi da xac dinh duoc (khong phai edit-distance chung chung
tren toan bo alphabet).

DU LIEU EVAL: KHONG dung lai "gold text" trich tu regex `that la '...'` (da
biet 55/64 dong khong doi chieu duoc, xem classify_error_types.py). Thay vao
do, dung TRUC TIEP cac cap (ocr_word, gold_word) da doc THU CONG tu toan bo 90
note (moi note deu ghi ro dang `tu_A(nghia)->tu_B(nghia)` hoac nguoc lai --
quy uoc: tu o dau mui ten = tu OCR quan sat duoc (sai), tu o duoi mui ten = tu
dung/gold). Day la nguon dang tin CAO HON full-sentence align vi lay dung
tung cap tu da duoc annotator xac nhan ro rang, KHONG suy doan tu do lech cau.

HAN CHE (ghi ro): danh sach cap tu duoi day la ket qua doc thu cong 90 note
(khong phai script tu dong parse), CO THE sai sot o vai dong (dac biet cac
dong garbled nang, da danh dau "SKIP/uncertain" va bo qua khong dua vao list).
Chi giu cap nao doc ro rang, khong bat buoc suy doan.
"""
from __future__ import annotations

import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.ocr_extraction.pipeline.viet_dictionary import LexiconDictionary  # noqa: E402

# (ocr_word, gold_word) doc thu cong tu 90 note real_word_error* (xem docstring).
# Bo qua (khong dua vao list) cac dong: qua nhieu loi gop (12,21), dong am/
# khong co khac biet chu (127-mang/dai/khoang, 211-khoe, 271-tra/gia), qua
# nhieu/khong chac chan (226, 253), va cac cap la ten rieng/tu muon tieng Anh
# khong thuoc pham vi "dau tieng Viet" (65-Quoi, 209-Matcha).
MANUAL_PAIRS: list[tuple[str, str]] = [
    ("loan", "loại"), ("do", "ơi"),
    ("phạt", "Hạt"),
    ("Khi", "Khía"),
    ("Phát", "Phật"), ("Hào", "Hảo"),
    ("MẤT", "MẮT"),
    ("THẾ", "THỂ"),
    ("việt", "VỊT"), ("ninh", "NON"),
    ("động", "Đông"),
    ("LẦU", "LẨU"),
    ("lai", "la"), ("nui", "núi"), ("dep", "đẹp"),
    ("lan", "la"),
    ("Thanh", "Thạnh"), ("Trùng", "Trung"),
    ("MÌN", "MI"),
    ("thái", "xúc"),
    ("ĐỘI", "ĐÔI"), ("MÁT", "MẮT"),
    ("ĐOI", "ĐÔI"), ("MAT", "MẮT"),
    ("HÓT", "HỚT"),
    ("nhiêu", "ghiền"),
    ("Cập", "Tạp"), ("chi", "chép"),
    ("phong", "phần"), ("kha", "khía"), ("dưng", "đường"),
    ("NGUY", "NGHỆ"),
    ("thí", "thì"),
    ("NHƯ", "NHU"),
    ("nga", "ngay"),
    ("với", "và"),
    ("vở", "vỏ"),
    ("CHỞ", "CHỢ"), ("MỜI", "MỚI"),
    ("Tầm", "Tấm"), ("gian", "Giòn"),
    ("nơi", "sợi"),
    ("hơn", "Hóa"),
    ("nhân", "Nhơn"),
    ("TUẦN", "TUẤN"),
    ("Đổ", "Đốc"),
    ("cần", "cân"), ("năm", "nặng"),
    ("ĐÌNH", "ĐỈNH"),
    ("LỌ", "LỘ"),
    ("niệu", "hiệu"), ("nang", "nặng"),
    ("nóng", "nặng"),
    ("bài", "bãi"), ("quân", "quán"), ("biên", "biển"),
    ("NỐT", "HỚT"),
    ("Lầu", "Lẩu"),
    ("NGUY", "UỶ"), ("TÍNH", "TỈNH"),
    ("mà", "mẻ"),
    ("THẬT", "PHẬT"),
    ("TUẦN", "HUYỆN"),
    ("Sống", "Sông"),
    ("trường", "trưởng"),
    ("câu", "cầu"),
    ("Chảo", "Chào"),
    ("chuyển", "Chuyên"),
    ("tăng", "tặng"),
    ("tai", "ta"),
    ("LẠNG", "LÀNG"), ("CHẬU", "CHÂU"),
    ("vấn", "vần"), ("tiến", "tiền"),
    ("hoàn", "Hóa"),
    ("cách", "Ếch"),
]

_STRIP_MAP = {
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
    return "".join(_STRIP_MAP.get(ch, ch) for ch in normalize(word))


def build_base_index(dictionary: LexiconDictionary) -> dict[str, list[str]]:
    """Dao nguoc wordlist: base_skeleton (khong dau) -> list cac tu THAT
    trong tu dien co cung khung phu am/nguyen am nhung khac dau. Day la
    KHONG GIAN TIM KIEM cho candidate -- CHI gom tu cung skeleton, khong
    phai toan bo edit-distance."""
    index: dict[str, list[str]] = {}
    for w in dictionary._single_token_words:
        base = strip_diacritics(w)
        index.setdefault(base, []).append(w)
    return index


def suggest_diacritic_variants(
    token: str, base_index: dict[str, list[str]], freq: dict[str, int]
) -> list[str]:
    """Tra ve cac tu THAT cung khung phu am/nguyen am voi `token` (khac
    token o dau/ky tu phu), rank theo tan suat GIAM DAN. Neu chi co 1 bien
    the (chinh no) thi tra ve rong -- khong co gi de goi y."""
    base = strip_diacritics(token)
    variants = base_index.get(base, [])
    token_norm = normalize(token)
    candidates = [v for v in variants if v != token_norm]
    if not candidates:
        return []
    return sorted(candidates, key=lambda w: (-freq.get(w, 0), w))


def main() -> None:
    dictionary = LexiconDictionary()
    print(f"Da load LexiconDictionary ({len(dictionary._single_token_words)} tu)")
    base_index = build_base_index(dictionary)
    print(f"Da xay base_index: {len(base_index)} skeleton khac nhau")

    # Loc cap thuoc NHOM 1 (sai dau) -- dinh nghia: base(ocr) == base(gold)
    # NHUNG token khac nhau (co that su khac o dau/ky tu phu).
    group1_pairs = []
    other_pairs = []
    for ocr_w, gold_w in MANUAL_PAIRS:
        if strip_diacritics(ocr_w) == strip_diacritics(gold_w) and normalize(ocr_w) != normalize(gold_w):
            group1_pairs.append((ocr_w, gold_w))
        else:
            other_pairs.append((ocr_w, gold_w))

    print(f"\nTong {len(MANUAL_PAIRS)} cap tu doc thu cong tu note.")
    print(f"Nhom 1 (sai dau, cung skeleton): {len(group1_pairs)} cap")
    print(f"Nhom khac (sai ky tu that/khac skeleton): {len(other_pairs)} cap")

    print(f"\n=== Do precision candidate-khoi-phuc-dau tren {len(group1_pairs)} cap nhom 1 ===")
    n_has_candidate = 0
    n_top1_correct = 0
    n_top3_correct = 0
    examples_correct = []
    examples_wrong = []

    for ocr_w, gold_w in group1_pairs:
        candidates = suggest_diacritic_variants(ocr_w, base_index, dictionary._freq)
        if not candidates:
            examples_wrong.append((ocr_w, gold_w, candidates, "KHONG co candidate (gold khong nam trong wordlist?)"))
            continue
        n_has_candidate += 1
        gold_norm = normalize(gold_w)
        if candidates[0] == gold_norm:
            n_top1_correct += 1
            examples_correct.append((ocr_w, gold_w, candidates[:3]))
        else:
            examples_wrong.append((ocr_w, gold_w, candidates[:3], ""))
        if gold_norm in candidates[:3]:
            n_top3_correct += 1

    print(f"Co candidate (>=1 bien the khac trong wordlist): {n_has_candidate}/{len(group1_pairs)}")
    if group1_pairs:
        print(f"*** PRECISION TOP-1: {n_top1_correct}/{len(group1_pairs)} = "
              f"{100*n_top1_correct/len(group1_pairs):.1f}% "
              f"(so sanh: bigram 6.7%, PhoBERT 0%) ***")
        print(f"PRECISION TOP-3 (candidate dung nam trong 3 goi y dau): "
              f"{n_top3_correct}/{len(group1_pairs)} = {100*n_top3_correct/len(group1_pairs):.1f}%")

    print(f"\n--- Vi du DUNG (top-1 khop gold) ---")
    for ocr_w, gold_w, cands in examples_correct[:15]:
        print(f"  {ocr_w!r} -> top candidates {cands} (gold={gold_w!r}) OK")

    print(f"\n--- Vi du SAI/khong co candidate ---")
    for ocr_w, gold_w, cands, note in examples_wrong[:15]:
        print(f"  {ocr_w!r} -> top candidates {cands} (gold={gold_w!r}) {note}")

    print(f"\n=== Doi chieu: cac cap KHONG thuoc nhom 1 (sai ky tu that, khac skeleton) ===")
    print(f"{len(other_pairs)} cap -- huong khoi-phuc-dau se KHONG tim ra (dung thiet ke, "
          f"khong phai loi): {other_pairs[:10]}{'...' if len(other_pairs) > 10 else ''}")


if __name__ == "__main__":
    main()
