"""
Do RECALL THAT cua diacritic_autocorrect (module chinh thuc, qua correct_text()
that -- KHONG phai script test rieng) -- khac voi con so 52.2% da bao cao
trong TIEN_DO_OCR.md entry "chot that", con so do BI THOI PHONG vi chi kiem
tra "co it nhat 1 token TRONG CA CAU bi doi" (khong can dung TU DA BIET la
loi), rat de an theo cac tu KHAC trong cau (nhieu dong real_word_error la
cau dai, garbled, nhieu loi chong cheo).

Ban nay do CHINH XAC: voi tung cap (ocr_word, gold_word) DA XAC DINH ro rang
(nhom 1 -- sai dau, doc thu cong tu note, xem test_diacritic_bigram_rerank.py),
chay correct_text() THAT tren CA CAU, roi kiem tra DUNG VI TRI token do co
duoc "diacritic_autocorrect" sua thanh DUNG gold hay khong -- day moi la
RECALL dung nghia (ty le loi DA BIET duoc sua dung), khong phai "cau co doi
gi do".
"""
from __future__ import annotations

import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.ocr_extraction.pipeline.viet_dictionary import LexiconDictionary, load_wordlist  # noqa: E402
from src.ocr_extraction.pipeline.domain_vocab import load_domain_vocab  # noqa: E402
from src.ocr_extraction.pipeline import bigram_rerank  # noqa: E402
from src.ocr_extraction.pipeline import diacritic_restoration  # noqa: E402
from src.ocr_extraction.pipeline.post_ocr_correction import correct_text  # noqa: E402

DOMAIN_VOCAB_PATH = "../data/processed/domain_vocab.json"

# Cung du lieu ROWS_GROUP1 nhu test_diacritic_bigram_rerank.py /
# test_diacritic_strict_threshold.py (76 cap doc thu cong, day CHI la phan
# NHOM 1 -- sai dau, xem TIEN_DO_OCR.md).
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


def normalize(s: str) -> str:
    return unicodedata.normalize("NFC", s).lower()


def strip_diacritics(word: str) -> str:
    return diacritic_restoration.strip_diacritics(word)


def find_token_index(ocr_text: str, ocr_word: str) -> int | None:
    tokens = ocr_text.split()
    target = normalize(ocr_word)
    for i, tok in enumerate(tokens):
        if normalize(tok) == target:
            return i
    return None


def main() -> None:
    dictionary = LexiconDictionary()
    domain_vocab = load_domain_vocab(DOMAIN_VOCAB_PATH)
    bigram_table = bigram_rerank.load_bigram_table(bigram_rerank.DEFAULT_BIGRAM_PATH)
    bigram_alphabet = bigram_rerank.alphabet_from_bigram_table(bigram_table) if bigram_table else ""
    diacritic_base_index = diacritic_restoration.build_base_index(load_wordlist())
    cache: dict = {}
    near_cache: dict = {}

    n_total_pairs = 0
    n_group1_pairs = 0
    n_true_recall_correct = 0  # DUNG token, DUNG gold
    n_wrong_correction = 0     # DUNG token bi doi, nhung SANG tu KHAC (khong phai gold)
    n_missed = 0               # DUNG token KHONG bi dong den (bo sot, an toan)
    examples = []

    for ocr_text, pairs in ROWS_GROUP1:
        corrected, results = correct_text(
            ocr_text, dictionary, domain_vocab,
            cache=cache, bigram_table=bigram_table, bigram_alphabet=bigram_alphabet,
            bigram_near_words_cache=near_cache, diacritic_base_index=diacritic_base_index,
        )
        tokens = ocr_text.split()

        for ocr_word, gold_word in pairs:
            n_total_pairs += 1
            if strip_diacritics(ocr_word) != strip_diacritics(gold_word) or normalize(ocr_word) == normalize(gold_word):
                continue  # khong phai nhom 1 (sai dau) -- bo qua, module nay khong nham toi
            n_group1_pairs += 1

            idx = find_token_index(ocr_text, ocr_word)
            if idx is None or idx >= len(results):
                continue
            res = results[idx]

            if res.source == "diacritic_autocorrect":
                if normalize(res.corrected) == normalize(gold_word):
                    n_true_recall_correct += 1
                    examples.append(("DUNG", ocr_word, gold_word, res.corrected, ocr_text[:60]))
                else:
                    n_wrong_correction += 1
                    examples.append(("SAI", ocr_word, gold_word, res.corrected, ocr_text[:60]))
            else:
                n_missed += 1

    print(f"Tong cap kiem tra: {n_total_pairs}, thuoc nhom 1 (sai dau): {n_group1_pairs}\n")
    print(f"*** RECALL THAT (dung VI TRI, dung GOLD): {n_true_recall_correct}/{n_group1_pairs} = "
          f"{100*n_true_recall_correct/n_group1_pairs:.1f}% ***")
    print(f"Sua NHAM (dung token bi doi nhung SAI gold): {n_wrong_correction}/{n_group1_pairs} = "
          f"{100*n_wrong_correction/n_group1_pairs:.1f}%")
    print(f"BO SOT (token KHONG duoc dong den -- an toan, giong bigram_flagged khi chua du bang chung): "
          f"{n_missed}/{n_group1_pairs} = {100*n_missed/n_group1_pairs:.1f}%")

    print("\n--- Chi tiet ---")
    for status, ocr_word, gold_word, got, ctx in examples:
        print(f"  [{status}] {ocr_word!r} (gold={gold_word!r}) -> {got!r}  | {ctx}...")


if __name__ == "__main__":
    main()
