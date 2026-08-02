"""
Lap lai phep do precision (nhom 1, 42 cap) VA FP (nhom correct, 55 dong) --
nhung LAN NAY dung DUNG nguong that bigram_rerank.py dang dung trong
production (MIN_CANDIDATE_COUNT=30, MIN_RATIO=80.0 -- candidate phai co
bang chung MANH HON token goc it nhat 80 lan, khong chi "co bang chung > 0"
nhu ban test_diacritic_fp_check.py truoc, qua long nen FP len toi 55-93%).

Y tuong: ket hop CA HAI cai tien mot luc — (1) THU HEP khong gian tim kiem
(base_index, chi candidate cung skeleton, khong phai toan bo tu vung nhu
_near_words() goc), VA (2) NGUONG THAT NGHIEM (giong bigram_flagged dang
dung, khong phai nguong long "evidence>0" da chung minh la qua nhieu FP).
"""
from __future__ import annotations

import csv
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.ocr_extraction.pipeline.viet_dictionary import LexiconDictionary  # noqa: E402
from src.ocr_extraction.pipeline import bigram_rerank  # noqa: E402

CSV_PATH = str(Path(__file__).resolve().parents[3] / "data" / "processed" / "keyframes_test_diverse_tuned" / "ground_truth_log.csv")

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

MIN_CANDIDATE_COUNT = bigram_rerank.MIN_CANDIDATE_COUNT  # 30
MIN_RATIO = bigram_rerank.MIN_RATIO  # 80.0


def normalize(s: str) -> str:
    return unicodedata.normalize("NFC", s).lower()


def strip_diacritics(word: str) -> str:
    return "".join(_STRIP_MAP.get(ch, ch) for ch in normalize(word))


def build_base_index(dictionary: LexiconDictionary) -> dict[str, list[str]]:
    index: dict[str, list[str]] = {}
    for w in dictionary._single_token_words:
        base = strip_diacritics(w)
        index.setdefault(base, []).append(w)
    return index


def strict_suggest(
    token: str, prev_tok: str | None, next_tok: str | None,
    base_index: dict[str, list[str]], bigram_table: dict,
) -> str | None:
    """Ban SAO Y HET logic bigram_rerank.suggest_real_word_flag() (nguong
    MIN_CANDIDATE_COUNT + MIN_RATIO that), CHI khac nguon candidate: dung
    base_index (cung skeleton, khac dau) thay vi _near_words() (edit-
    distance-1 toan bo tu vung)."""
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
    if best_evidence < MIN_CANDIDATE_COUNT:
        return None
    if best_evidence < (original_evidence + 1) * MIN_RATIO:
        return None
    return best_candidate


# --- Du lieu nhom 1 (giong test_diacritic_bigram_rerank.py) ---
ROWS_GROUP1: list[tuple[str, list[tuple[str, str]]]] = [
    ("Trường nghe lộn thành các loan rồi các bạn do", [("loan", "loại"), ("do", "ơi")]),
    ("phạt NÊM HEO 1/3m", [("phạt", "Hạt")]),
    ("HTV Online BA KHI BÀ NA Na INAFOOD", [("Khi", "Khía")]),
    ("chinh Phát giáo Hòa Hào", [("Phát", "Phật"), ("Hào", "Hảo")]),
    ("ĐÔI MẤT", [("MẤT", "MẮT")]),
    ("dong VĂN nghệ THẾ", [("THẾ", "THỂ")]),
    ("việt KHO DƯA GỪNG ninh", [("việt", "VỊT"), ("ninh", "NON")]),
    ("Lớp từ THCS Ban mai Hà động Hà Nội", [("động", "Đông")]),
    ("LẦU NGƯU BÀNG", [("LẦU", "LẨU")]),
    ("Cảnh sắc thì muôn trùng, biển nui dep bao lai", [("lai", "la"), ("nui", "núi"), ("dep", "đẹp")]),
    ("Cảnh sắc thì muôn trùng, biển nui dep bao lan", [("lan", "la")]),
    ("An Thanh Trùng ấp Thị Th", [("Thanh", "Thạnh"), ("Trùng", "Trung")]),
    ("BÁNH MÌN", [("MÌN", "MI")]),
    ("dẫn lưu loát lời văn vừa có thái", [("thái", "xúc")]),
    ("ĐỘI MÁT", [("ĐỘI", "ĐÔI"), ("MÁT", "MẮT")]),
    ("ĐOI MAT", [("ĐOI", "ĐÔI"), ("MAT", "MẮT")]),
    ("HÓT TÓC NAM", [("HÓT", "HỚT")]),
    ("Đi là nhiêu", [("nhiêu", "ghiền")]),
    ("Cập chi", [("Cập", "Tạp"), ("chi", "chép")]),
    ("Thành phong Ba kha muối dưng", [("phong", "phần"), ("kha", "khía"), ("dưng", "đường")]),
    ("CÁC HOẠT ĐỘNG VĂN NGUY", [("NGUY", "NGHỆ")]),
    ("Cảnh sắc thí muôn trùng, biển núi đẹp bao la", [("thí", "thì")]),
    ("NHƯ BINH", [("NHƯ", "NHU")]),
    ("nga này", [("nga", "ngay")]),
    ("cho các hoạt động Đội với sy", [("với", "và")]),
    ("vở trứng", [("vở", "vỏ")]),
    ("CHỞ MỜI", [("CHỞ", "CHỢ"), ("MỜI", "MỚI")]),
    ("Bột Tầm Khô Chiên gian", [("Tầm", "Tấm"), ("gian", "Giòn")]),
    ("Xúc xích cắt nơi", [("nơi", "sợi")]),
    ("BỘ TRƯỞNG BỘ VĂN hơn THẾ THAO VÀ DU LỊCH", [("hơn", "Hóa"), ("THẾ", "THỂ")]),
    ("nhân Mỹ", [("nhân", "Nhơn")]),
    ("TUẦN LÂM", [("TUẦN", "TUẤN")]),
    ("Sông Đổ ngày và tháng 3 năm 2024", [("Đổ", "Đốc")]),
    ("cần năm", [("cần", "cân"), ("năm", "nặng")]),
    ("HTV Online BỆ ĐÁ SA THẠCH Ở ĐÌNH NÚI SAM NÀY LÀ NƠI NGỰ CỦA NG TƯƠNG BÀ của XỨC xức BONG an GRATTER rand Reconcention",
     [("ĐÌNH", "ĐỈNH")]),
    ("HTV online KINH CHÚC QUY KHÁCH THƯỢNG LỌ BÌNKHÁC", [("LỌ", "LỘ")]),
    ("HTV ONLINENGUYÊN LIÊU Cá chép 1kg Chanh 1 trái Nước cốt tác 1M Tỏi băm 1M Ớt sừng băm 1M Ớt hiểm 2 trái Hành lá 2 nhánh Đậu phộng rang 2M Bột Tầm Khô Chiên gian",
     [("gian", "Giòn")]),
    ("tuoitrerv Hatars Cuộc thi Lan tỏa năng lượng tích cực quân Nh thương niệu cần nang Chàng trai thổi sinh xe đạp tặng người nghèo số cức khoa tiên thế giới",
     [("niệu", "hiệu"), ("nang", "nặng")]),
    ("tusitretv rand NGUYỄN HÂY TÍNH NGUYÊN Costicking Kinderblands các Do Motar?? thương hiệu Tác giả: Trần Minh Khải quân ly cân nóng viên Người 8 cho von",
     [("nóng", "nặng")]),
    ("HTV Online Tại bài biển còn có rất nhiều quân phục vy các món đặc sản của biên hà Tiên",
     [("bài", "bãi"), ("quân", "quán"), ("biên", "biển")]),
    ("HTV Online LÊ PHÁT NỐT TÓC NAM", [("NỐT", "HỚT")]),
    ("HTV Online Lầu gà nấu măng chua", [("Lầu", "Lẩu")]),
    ("HTV Online NGUY BAN NHÂN DÂN TÍNH CA MAU VƯỜN QUỐC GIAU MINH HẠ UMINHHANATIONALKA monorogonomonomon",
     [("NGUY", "UỶ"), ("TÍNH", "TỈNH")]),
    ("HTV Onlines mà lưới cuộn minh vàng tráng ngà quên Quây tung bọt nước Con cá bộng t claukk",
     [("mà", "mẻ")]),
    ("HTV Online giáo HỘI THẬT GIÁO HÓA HAO BAN TRI trung VONG BANGUẦN TỰ AN HÓA TỰ KHAN b40 TRON",
     [("THẬT", "PHẬT")]),
    ("HTV Online kỳ BAN NHÂN DÂN TUẦN VĂN THỜI THUY KHAIJMACA CÁC hoạt ĐỘNG VĂN nghệ THỂ THAO h Theo CHÀO MỪNG LÊ HỘI nguy HU NHÀNG ĐỐC NĂM 2024 t",
     [("TUẦN", "HUYỆN")]),
    ("HTV Online Nơi Con Sống Mekong ĐỔ VÀO ĐẤT VIỆT", [("Sống", "Sông")]),
    ("HTV Online DI SẢN VĂN HÓA PHI VI TẬT THẾ QUỐC GIA Vi Hội Chi Trong Sang Nghiệp A Quyết định số 600/QD. BVHTTDL ngày 0310212021 của Bộ trường Bộ Văn hóa Thể thao và Du lịch real",
     [("trường", "trưởng")]),
    ("HTV Online câu ÔNG CHƯƠNG LÝ trình KM24 4 b40 CHIẾU dài 278 CHIẾU RỘNG 7 2 1 19",
     [("câu", "cầu")]),
    ("HTV VUONCO tuy SU kinh Chảo Quy Khách da XUYÊN Á ẤP QUYỀN thiện X BIỂN BẠCH đông hà THỜI bình CÀ MAU 01:0919918995",
     [("Chảo", "Chào")]),
    ("HTV hội BAO TRỢ NGƯỜI KHUYẾT TẬT TRE MỖ CÔI HUYỆN thời BÌNH TỈNH CÀ MAU CÂU LẠC BỘ PHỤ NỮ KHUYẾT TẬT XÃ TÂN BẰNG chuyển DẠY nghêu SẢN XUẤT KINH CÁC SẢN PHẨM THỦ CÔNG MỸ nghệ CÁC MẶT HÀNG THUỶ SẢN độ Ấp Lê Hoàng thái Xã Tân bằng Huyện Tỉnh Cà Mau Thu 01:0948.993.404-0972.620.565",
     [("chuyển", "Chuyên")]),
    ("tusitretv Horsing XE CŨ tăng người nghèo MIDHSONOMY", [("tăng", "tặng")]),
    ("HTV Snitter Giờ phải làm sao tai", [("tai", "ta")]),
    ("HTV Đơn vị chủ quản Online VIỆTNAM BAN CHƯƠNG TRÌNH Đilughiên Tổ chức sản xuất THANH HÀ MỸ HẠNH Đạo diễn TRÍ NHÂN Biên tập KIM PHƯƠNG MINH KỲ KIỂU GIANG GIỚI THIỆU TẬP b40 khám PHÁ Quayphim LẠNG NỔI CA BÊ CHẬU ĐỐC NHADAM 11:50 THỨ 6 TRÊN HTV7 Dưng phim",
     [("LẠNG", "LÀNG"), ("CHẬU", "CHÂU")]),
    ("HTV Online cơm nguội để dụ cá tôm và hạnh trong xóm nhờ họ sáng gia dỡ chà với gia đình mình từ mười đến khoảng hai mươi nam theo kiểu vấn công nghĩa nhau mà không cần lấy tiến con tôm đủ ăn một ngày Đến",
     [("vấn", "vần"), ("tiến", "tiền")]),
    ("HTV Online Thị cho com UBND Tỉnh Cà mau Sở Văn hoàn Thể Thao và Du Lịch Ca Man",
     [("hoàn", "Hóa")]),
    ("HTV NGUYÊN LIỆU ĐÙI cách CHIÊN MỀ - ĐÙI ẾCH 200g - MỀ ĐEN 1/2M NƯỚC CỐT hành TỎI GIẤM GẠO LÊN MEN XỐT MAYONNAISE VỊ NGUYÊN BẢN BỘT CHIÊN GIÒN",
     [("cách", "Ếch")]),
]


def find_context(ocr_text: str, ocr_word: str) -> tuple[str | None, str | None]:
    tokens = ocr_text.split()
    target = normalize(ocr_word)
    for i, tok in enumerate(tokens):
        if normalize(tok) == target:
            prev_tok = tokens[i - 1] if i > 0 else None
            next_tok = tokens[i + 1] if i + 1 < len(tokens) else None
            return prev_tok, next_tok
    return None, None


def load_correct_rows(csv_path: Path) -> list[dict]:
    rows = []
    with csv_path.open(encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)
        for r in reader:
            if not r or not r[0] or r[0].startswith("#") or len(r) < 5:
                continue
            rows.append({"video": r[0], "frame": r[1], "ocr_text": r[2], "category": r[4]})
    return [r for r in rows if r["category"] == "correct"]


def main() -> None:
    dictionary = LexiconDictionary()
    base_index = build_base_index(dictionary)
    bigram_table = bigram_rerank.load_bigram_table(bigram_rerank.DEFAULT_BIGRAM_PATH)
    print(f"Dung nguong THAT: MIN_CANDIDATE_COUNT={MIN_CANDIDATE_COUNT}, MIN_RATIO={MIN_RATIO}\n")

    # --- (1) Precision tren nhom 1 (42 cap) ---
    group1_cases = []
    for ocr_text, pairs in ROWS_GROUP1:
        for ocr_word, gold_word in pairs:
            if strip_diacritics(ocr_word) == strip_diacritics(gold_word) and normalize(ocr_word) != normalize(gold_word):
                prev_tok, next_tok = find_context(ocr_text, ocr_word)
                group1_cases.append((ocr_word, gold_word, prev_tok, next_tok))

    n_triggered = 0
    n_correct = 0
    for ocr_word, gold_word, prev_tok, next_tok in group1_cases:
        suggestion = strict_suggest(normalize(ocr_word), prev_tok, next_tok, base_index, bigram_table)
        if suggestion is not None:
            n_triggered += 1
            ok = suggestion == normalize(gold_word)
            if ok:
                n_correct += 1
            print(f"  TRIGGERED: {ocr_word!r} (prev={prev_tok!r}, next={next_tok!r}) -> {suggestion!r} "
                  f"(gold={gold_word!r}) {'OK' if ok else 'SAI'}")

    print(f"=== (1) PRECISION tren {len(group1_cases)} cap nhom 1 (nguong that) ===")
    print(f"So cap DUOC trigger (vuot nguong): {n_triggered}/{len(group1_cases)} "
          f"({100*n_triggered/len(group1_cases):.1f}% -- day chinh la RECALL cua co che nguong that)")
    if n_triggered:
        print(f"Trong so DA trigger, dung gold: {n_correct}/{n_triggered} = "
              f"{100*n_correct/n_triggered:.1f}% (PRECISION khi DA quyet dinh sua)")

    # --- (2) FP tren nhom correct (55 dong) ---
    rows = load_correct_rows(Path(CSV_PATH))
    n_tokens_checked = 0
    n_tokens_triggered = 0
    n_rows_triggered = 0
    fp_examples = []

    for r in rows:
        tokens = normalize(r["ocr_text"]).split()
        row_triggered = False
        for i, token in enumerate(tokens):
            if not dictionary.exists(token):
                continue
            n_tokens_checked += 1
            prev_tok = tokens[i - 1] if i > 0 else None
            next_tok = tokens[i + 1] if i + 1 < len(tokens) else None
            suggestion = strict_suggest(token, prev_tok, next_tok, base_index, bigram_table)
            if suggestion is not None:
                n_tokens_triggered += 1
                row_triggered = True
                if len(fp_examples) < 20:
                    fp_examples.append((r["video"], r["frame"], token, suggestion, r["ocr_text"]))
        if row_triggered:
            n_rows_triggered += 1

    print(f"\n=== (2) FALSE-POSITIVE tren {len(rows)} dong 'correct' (nguong that) ===")
    print(f"Token bi sua nham: {n_tokens_triggered}/{n_tokens_checked} = "
          f"{100*n_tokens_triggered/max(n_tokens_checked,1):.1f}%")
    print(f"Dong co it nhat 1 tu bi sua nham: {n_rows_triggered}/{len(rows)} = "
          f"{100*n_rows_triggered/len(rows):.1f}%")

    print(f"\n--- Vi du FP (toi da 20) ---")
    for video, frame, token, suggestion, ocr_text in fp_examples:
        print(f"  [{video}/{frame}] {token!r} -> {suggestion!r} | cau: {ocr_text!r}")


if __name__ == "__main__":
    main()
