"""
Tinh bang tan suat tu tieng Viet tu dataset binhvq/news-corpus (ban mirror
tren Hugging Face: vietgpt/binhvq_news_vi, cung nguon du lieu, license MIT
-- xem README goc https://github.com/binhvq/news-corpus).

CHAY TREN MAY CO MANG THAT (khong chay duoc trong sandbox cua Claude o day
-- da xac nhan network bi chan boi allowlist trong moi truong do).

Muc dich: dung cho buoc rank suggest() trong luong 1 (dictionary-based post-
correction) -- xem ocr_post_correction_plan.md muc 3.3 va viet_dictionary.py.
Sau khi co bang tan suat nay, se sua LexiconDictionary.suggest() de rank
candidate theo tan suat THAT thay vi alphabet (hien tai dang la proxy tam,
xem canh bao dau file viet_dictionary.py).

Cach dung:
    pip install datasets
    python build_frequency_table.py

Output: file `vi_word_freq.tsv` (2 cot: tu, so_lan_xuat_hien), sap xep giam
dan theo tan suat. File nay NHO (vai chuc-vai tram MB tuy so luong tu duy
nhat trong corpus), KHONG giu lai corpus goc -- dung streaming=True de
KHONG tai full 4.78GB ve dia truoc, doc tuan tu qua mang va dem luon.

CO THE CHINH:
    - MAX_SENTENCES: gioi han so cau doc (de test nhanh truoc khi chay full
      19.3 trieu dong). Dat None de chay het.
    - MIN_COUNT: bo cac tu xuat hien qua it lan (giam kich thuoc file output,
      nhung tu hiem van co the la ten rieng/domain-term that -- can can nhac
      truoc khi loc mach, xem plan muc 3.4 ve rui ro tuong tu domain_vocab).
"""

from __future__ import annotations

import unicodedata
from collections import Counter

from datasets import load_dataset
from tqdm import tqdm

DATASET_NAME = "vietgpt/binhvq_news_vi"
OUTPUT_PATH = "vi_word_freq.tsv"

# Dat 1 so nho (vd 100_000) de TEST TRUOC xem script chay dung khong, roi
# moi doi ve None de chay full 19.3 trieu dong (co the mat vai tieng tuy
# toc do mang -- streaming doc tuan tu tung dong qua HTTP).
MAX_SENTENCES: int | None = None

# Bo tu xuat hien duoi nguong nay khoi file output (giam kich thuoc, nhung
# xem canh bao o docstring dau file truoc khi doi so nay).
MIN_COUNT = 2


def normalize_token(token: str) -> str:
    """Dung CHUNG logic voi post_ocr_correction.normalize_token() -- NFC
    normalize + lowercase, KHONG xoa dau thanh (xem plan muc 3.2)."""
    return unicodedata.normalize("NFC", token).lower()


def main() -> None:
    print(f"Dang mo dataset {DATASET_NAME} (streaming, khong tai full ve dia)...")
    dataset = load_dataset(DATASET_NAME, split="train", streaming=True)

    counter: Counter[str] = Counter()
    n_sentences = 0

    progress = tqdm(dataset, desc="Dem tan suat tu", unit=" cau")
    for row in progress:
        text = row.get("text", "")
        if not text:
            continue

        for raw_token in text.split():
            counter[normalize_token(raw_token)] += 1

        n_sentences += 1
        if MAX_SENTENCES is not None and n_sentences >= MAX_SENTENCES:
            break

    print(f"Da doc {n_sentences:,} cau, {len(counter):,} tu duy nhat.")

    filtered = [(word, count) for word, count in counter.items() if count >= MIN_COUNT]
    filtered.sort(key=lambda x: x[1], reverse=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for word, count in filtered:
            f.write(f"{word}\t{count}\n")

    print(f"Da luu {len(filtered):,} tu (tan suat >= {MIN_COUNT}) vao {OUTPUT_PATH}")
    print("Gui file nay lai de tich hop vao viet_dictionary.py (rank suggest theo tan suat that).")


if __name__ == "__main__":
    main()
