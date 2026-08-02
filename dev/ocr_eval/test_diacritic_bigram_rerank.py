"""
Cai tien test_diacritic_restoration.py: thay vi rank candidate (cung skeleton,
khac dau) theo TAN SUAT TU CHUNG (khong nhin ngu canh), dung BIGRAM de rerank
CHI TRONG SO 2-3 candidate da thu hep do base_index sinh ra -- khac hoan toan
lan thu bigram truoc (bigram_rerank.py ban goc tim tren TOAN BO tu vung qua
_near_words(), qua nhieu candidate nhieu, dan den precision 6.7%).

Y tuong: bigram co the HIEU NGU CANH tot (do la diem manh cua no), nhung can
choi trong 1 "san choi" nho (2-3 tu cung nghia-gia/khac dau) thay vi ca ngan
tu vung -- gia thuyet la no se hoat dong tot hon nhieu trong pham vi hep nay.

DU LIEU: dung LAI 76 cap (ocr_word, gold_word) da doc thu cong tu note (xem
test_diacritic_restoration.py), nhung LAN NAY kem theo CA CAU GOC (ocr_text)
de lay duoc prev_token/next_token that cho tung cap -- bigram CAN ngu canh
that, khong the danh gia tach roi tung tu nhu truoc.
"""
from __future__ import annotations

import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.ocr_extraction.pipeline.viet_dictionary import LexiconDictionary  # noqa: E402
from src.ocr_extraction.pipeline import bigram_rerank  # noqa: E402

# Moi phan tu: (ocr_text_goc_ca_cau, [(ocr_word, gold_word), ...]) -- doc thu
# cong tu 90 note (xem test_diacritic_restoration.py ve quy uoc mui ten va
# cac dong bi loai/SKIP).
ROWS: list[tuple[str, list[tuple[str, str]]]] = [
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
    index: dict[str, list[str]] = {}
    for w in dictionary._single_token_words:
        base = strip_diacritics(w)
        index.setdefault(base, []).append(w)
    return index


def find_context(ocr_text: str, ocr_word: str) -> tuple[str | None, str, str | None]:
    """Tim vi tri `ocr_word` (khop CHINH XAC, khong phan biet hoa/thuong) trong
    cau, tra ve (prev_token, token_that_trong_cau, next_token). Neu tu xuat
    hien nhieu lan, lay LAN DAU (du dong voi cach doc note thu cong o tren)."""
    tokens = ocr_text.split()
    target_norm = normalize(ocr_word)
    for i, tok in enumerate(tokens):
        if normalize(tok) == target_norm:
            prev_tok = tokens[i - 1] if i > 0 else None
            next_tok = tokens[i + 1] if i + 1 < len(tokens) else None
            return prev_tok, tok, next_tok
    return None, ocr_word, None


def rerank_with_bigram(
    ocr_word: str,
    prev_token: str | None,
    next_token: str | None,
    candidates: list[str],
    bigram_table: dict,
    freq: dict[str, int],
) -> list[str]:
    """Rerank candidate (DA THU HEP san boi base_index) bang bang chung ngu
    canh bigram(prev,cand)+bigram(cand,next). Neu TAT CA candidate co evidence
    = 0 (bang bigram khong co thong tin gi), fallback ve tan suat tu chung
    (giong ban truoc) -- tranh xao tron thu tu vo can cu khi bigram mu tit."""
    scored = []
    for cand in candidates:
        evidence = bigram_rerank._context_evidence(bigram_table, prev_token, cand, next_token)
        scored.append((cand, evidence))
    if any(ev > 0 for _, ev in scored):
        # Sap theo evidence giam dan, tie-break bang tan suat tu chung.
        return [c for c, _ in sorted(scored, key=lambda x: (-x[1], -freq.get(x[0], 0), x[0]))]
    return sorted(candidates, key=lambda w: (-freq.get(w, 0), w))


def main() -> None:
    dictionary = LexiconDictionary()
    base_index = build_base_index(dictionary)
    bigram_table = bigram_rerank.load_bigram_table(bigram_rerank.DEFAULT_BIGRAM_PATH)
    print(f"Da load {len(dictionary._single_token_words)} tu, "
          f"{len(bigram_table)} cap bigram")

    group1_cases = []  # (ocr_word, gold_word, prev, next)
    for ocr_text, pairs in ROWS:
        for ocr_word, gold_word in pairs:
            if strip_diacritics(ocr_word) == strip_diacritics(gold_word) and normalize(ocr_word) != normalize(gold_word):
                prev_tok, _, next_tok = find_context(ocr_text, ocr_word)
                group1_cases.append((ocr_word, gold_word, prev_tok, next_tok))

    print(f"Nhom 1 (sai dau): {len(group1_cases)} cap co ngu canh that\n")

    n_freq_top1 = 0
    n_bigram_top1 = 0
    n_has_bigram_evidence = 0
    examples = []

    for ocr_word, gold_word, prev_tok, next_tok in group1_cases:
        base = strip_diacritics(ocr_word)
        variants = [v for v in base_index.get(base, []) if v != normalize(ocr_word)]
        if not variants:
            continue
        gold_norm = normalize(gold_word)

        freq_ranked = sorted(variants, key=lambda w: (-dictionary._freq.get(w, 0), w))
        freq_top1_correct = freq_ranked[0] == gold_norm
        n_freq_top1 += int(freq_top1_correct)

        bigram_ranked = rerank_with_bigram(ocr_word, prev_tok, next_tok, variants, bigram_table, dictionary._freq)
        bigram_top1_correct = bigram_ranked[0] == gold_norm
        n_bigram_top1 += int(bigram_top1_correct)

        any_evidence = any(
            bigram_rerank._context_evidence(bigram_table, prev_tok, c, next_tok) > 0 for c in variants
        )
        n_has_bigram_evidence += int(any_evidence)

        examples.append((ocr_word, gold_word, prev_tok, next_tok, freq_ranked[0], bigram_ranked[0],
                          freq_top1_correct, bigram_top1_correct, any_evidence))

    total = len(group1_cases)
    print(f"So cap CO candidate hop le: {sum(1 for e in examples)}/{total}")
    print(f"So cap co bigram-evidence (>=1 candidate xuat hien canh prev/next trong corpus): "
          f"{n_has_bigram_evidence}/{total}")
    print(f"\n*** Precision top-1 CHI DUNG TAN SUAT CHUNG (nhu lan truoc): "
          f"{n_freq_top1}/{total} = {100*n_freq_top1/total:.1f}% ***")
    print(f"*** Precision top-1 SAU KHI rerank bang BIGRAM (thu hep, chi trong candidate cung skeleton): "
          f"{n_bigram_top1}/{total} = {100*n_bigram_top1/total:.1f}% ***")

    print(f"\n--- Chi tiet tung cap ---")
    for ocr_word, gold_word, prev_tok, next_tok, freq_c, bigram_c, freq_ok, bigram_ok, has_ev in examples:
        marker = "  "
        if bigram_ok and not freq_ok:
            marker = "+ "  # bigram sua dung cai tan suat sai
        elif freq_ok and not bigram_ok:
            marker = "- "  # bigram lam sai cai tan suat dung
        ctx = f"[{prev_tok or '<dau>'} _{ocr_word}_ {next_tok or '<cuoi>'}]"
        print(f"{marker}{ctx:50s} gold={gold_word!r:12s} freq->{freq_c!r:10s}({'OK' if freq_ok else 'sai'})  "
              f"bigram->{bigram_c!r:10s}({'OK' if bigram_ok else 'sai'})  evidence={'co' if has_ev else 'KHONG'}")


if __name__ == "__main__":
    main()
