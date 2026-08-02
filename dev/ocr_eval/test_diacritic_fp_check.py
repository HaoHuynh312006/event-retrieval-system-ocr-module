"""
Do FALSE-POSITIVE cua huong khoi-phuc-dau + bigram-rerank-thu-hep (xem
TIEN_DO_OCR.md entry 07-30 "rerank bang bigram: 50%->64.3%") tren nhom
"correct" (55 dong, DA DUNG SAN) -- buoc BAT BUOC phai lam TRUOC KHI quyet
dinh gop thanh module chinh thuc/auto-correct, giong tinh than da lam voi
bigram va PhoBERT (do CA precision LAN FP, khong chi rieng 1 chi so).

Ly do quan trong: precision 64.3% (test_diacritic_bigram_rerank.py) CHI do
tren cac dong DA BIET la loi (nhom 1). Neu dua vao pipeline that, thuat toan
se chay tren MOI token, ke ca tu VON DA DUNG -- base_index (tra bien the
cung khung, khac dau) gan nhu luon tim duoc >=1 bien the khac dau cho phan
lon tu tieng Viet (vd "la" co "là/lá/lả/lã/lạ", "ma" co "má/mà/mả/mã/mạ"...).
Neu ap dung VO DIEU KIEN, co nguy co tu sua NHAM ca tu dang dung.

THIET KE (giong tinh than bigram_rerank.py hien tai -- CHI ap dung cho token
DA "pass" Buoc 1 dict_exact, tuc la DA la 1 tu that trong tu dien -- day
dung la truong hop can xu ly: real-word error, token goc VAN hop le nen
khong bi Buoc 4 (dict_suggest) bat duoc):
  - Voi MOI token trong cau (nhom 'correct'), neu dictionary.exists(token):
    tim candidate cung skeleton (base_index), neu co thi rerank bang bigram
    (dung ham giong test_diacritic_bigram_rerank.py).
  - Do 2 kich ban:
    (a) "TRIGGER VO DIEU KIEN" (khong nhin bigram evidence, luon lay top-1
        neu co candidate) -- day la GIOI HAN TREN cua rui ro (worst case).
    (b) "TRIGGER CO DIEU KIEN" (chi tinh la trigger khi >=1 candidate CO
        bigram evidence > 0 canh prev/next) -- day la THIET KE DU DINH dua
        vao production (giong bigram_flagged hien tai: chi bao dong khi CO
        bang chung, khong phai chi vi ton tai candidate).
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
CORRECT_CATEGORY = "correct"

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


def load_correct_rows(csv_path: Path) -> list[dict]:
    rows = []
    with csv_path.open(encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)
        for r in reader:
            if not r or not r[0] or r[0].startswith("#") or len(r) < 5:
                continue
            rows.append({"video": r[0], "frame": r[1], "ocr_text": r[2], "category": r[4]})
    return [r for r in rows if r["category"] == CORRECT_CATEGORY]


def main() -> None:
    dictionary = LexiconDictionary()
    base_index = build_base_index(dictionary)
    bigram_table = bigram_rerank.load_bigram_table(bigram_rerank.DEFAULT_BIGRAM_PATH)
    print(f"Da load {len(dictionary._single_token_words)} tu, {len(bigram_table)} cap bigram")

    rows = load_correct_rows(Path(CSV_PATH))
    print(f"So dong 'correct' (da dung san): {len(rows)}\n")

    n_rows_unconditional_trigger = 0
    n_rows_conditional_trigger = 0
    n_tokens_checked = 0
    n_tokens_with_candidate = 0
    n_tokens_unconditional_trigger = 0
    n_tokens_conditional_trigger = 0
    fp_examples = []

    for r in rows:
        tokens = normalize(r["ocr_text"]).split()
        row_has_unconditional = False
        row_has_conditional = False

        for i, token in enumerate(tokens):
            if not dictionary.exists(token):
                continue  # chi ap dung cho token DA la tu that (dict_exact) -- giong thiet ke bigram_rerank
            n_tokens_checked += 1

            base = strip_diacritics(token)
            candidates = [v for v in base_index.get(base, []) if v != token]
            if not candidates:
                continue
            n_tokens_with_candidate += 1

            prev_tok = tokens[i - 1] if i > 0 else None
            next_tok = tokens[i + 1] if i + 1 < len(tokens) else None

            scored = [
                (c, bigram_rerank._context_evidence(bigram_table, prev_tok, c, next_tok))
                for c in candidates
            ]
            has_evidence = any(ev > 0 for _, ev in scored)

            if has_evidence:
                top1 = sorted(scored, key=lambda x: (-x[1], -dictionary._freq.get(x[0], 0), x[0]))[0][0]
            else:
                top1 = sorted(candidates, key=lambda w: (-dictionary._freq.get(w, 0), w))[0]

            # (a) Trigger VO DIEU KIEN: bat ky candidate top-1 nao khac token goc.
            if top1 != token:
                n_tokens_unconditional_trigger += 1
                row_has_unconditional = True
                if len(fp_examples) < 20:
                    fp_examples.append((r["video"], r["frame"], r["ocr_text"], token, top1, has_evidence))

            # (b) Trigger CO DIEU KIEN: chi tinh khi CO bigram evidence va top1 khac token goc.
            if has_evidence and top1 != token:
                n_tokens_conditional_trigger += 1
                row_has_conditional = True

        if row_has_unconditional:
            n_rows_unconditional_trigger += 1
        if row_has_conditional:
            n_rows_conditional_trigger += 1

    print(f"Tong token da la tu that (dict_exact, dieu kien ap dung): {n_tokens_checked}")
    print(f"Token co candidate cung skeleton (khac dau): {n_tokens_with_candidate}\n")

    print(f"*** (a) TRIGGER VO DIEU KIEN (khong nhin bigram evidence, luon lay top-1) ***")
    print(f"  Token bi sua nham: {n_tokens_unconditional_trigger}/{n_tokens_checked} = "
          f"{100*n_tokens_unconditional_trigger/max(n_tokens_checked,1):.1f}%")
    print(f"  Dong (cau) co it nhat 1 tu bi sua nham: {n_rows_unconditional_trigger}/{len(rows)} = "
          f"{100*n_rows_unconditional_trigger/len(rows):.1f}%")

    print(f"\n*** (b) TRIGGER CO DIEU KIEN (chi khi CO bigram evidence -- thiet ke du dinh dua vao production) ***")
    print(f"  Token bi sua nham: {n_tokens_conditional_trigger}/{n_tokens_checked} = "
          f"{100*n_tokens_conditional_trigger/max(n_tokens_checked,1):.1f}%")
    print(f"  Dong (cau) co it nhat 1 tu bi sua nham: {n_rows_conditional_trigger}/{len(rows)} = "
          f"{100*n_rows_conditional_trigger/len(rows):.1f}%")

    print(f"\n--- Vi du token bi sua NHAM (toi da 20, tu nhom (a) vo dieu kien) ---")
    for video, frame, ocr_text, token, top1, has_ev in fp_examples:
        print(f"  [{video}/{frame}] {token!r} -> {top1!r} (co bigram evidence: {has_ev}) | cau: {ocr_text!r}")


if __name__ == "__main__":
    main()
