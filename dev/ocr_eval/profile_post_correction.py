"""Profile post_ocr_correction.correct_text() o che do dictionary=lexicon
(khong Hunspell), tren du lieu OCR that (data/ocr/L28_a/*.json), de tim
diem nghen CON LAI sau khi da xac nhan Hunspell la thu pham chinh (xem
TIEN_DO_OCR.md 2026-07-22 toi).

Chay: python3 profile_post_correction.py
"""
import cProfile
import glob
import json
import pstats
import sys
import time
from pathlib import Path

# File nay nam o backend/dev/ocr_eval/ -- parents[2] = backend/, parents[3] =
# thu muc goc project (chua ca backend/ lan data/).
BACKEND_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = Path(__file__).resolve().parents[3]

sys.path.insert(0, str(BACKEND_ROOT))

from src.ocr_extraction.pipeline.viet_dictionary import LexiconDictionary
from src.ocr_extraction.pipeline.domain_vocab import load_domain_vocab
from src.ocr_extraction.pipeline import bigram_rerank
from src.ocr_extraction.pipeline.post_ocr_correction import correct_text

DATA_ROOT = str(PROJECT_ROOT)

# --- Setup giong het extract_ocr.py khi dictionary: "lexicon"/"merged" ---
dictionary = LexiconDictionary()
domain_vocab = load_domain_vocab(f"{DATA_ROOT}/data/processed/domain_vocab.json")
bigram_table = bigram_rerank.load_bigram_table(
    str(BACKEND_ROOT / "src" / "ocr_extraction" / "pipeline" / "vi_bigram_freq.tsv")
)
bigram_alphabet = bigram_rerank.alphabet_from_bigram_table(bigram_table)

print(f"dictionary words={len(dictionary._single_token_words)} domain_vocab={len(domain_vocab)} "
      f"bigram_pairs={len(bigram_table)}")

# --- Lay TAT CA text tu 1 video that (L28_V001, 403 keyframe) ---
video_json = f"{DATA_ROOT}/data/ocr/L28_a/L28_V001.json"
with open(video_json, encoding="utf-8") as f:
    data = json.load(f)

all_texts = []
for kf_id, entry in data.items():
    texts = entry[1]
    all_texts.extend(texts)

FULL_TOTAL = len(all_texts)
N_LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else FULL_TOTAL
all_texts = all_texts[:N_LIMIT]

print(f"video={video_json} keyframes={len(data)} total_text_boxes(full)={FULL_TOTAL} "
      f"dang dung {len(all_texts)} box dau tien (sandbox nay khong co GPU/PaddleOCR nen "
      f"gioi han quy mo de chay kip trong thoi gian cho phep)")

# --- Chay 1 lan CO cache (dung tinh trang thuc te: cache dung chung
#     toan pipeline nhung video dau tien / token moi gap van phai tinh tu
#     dau -- profile ca 2 che do de so sanh) ---
correction_cache = {}
bigram_near_words_cache = {}

t0 = time.perf_counter()
profiler = cProfile.Profile()
profiler.enable()
for text in all_texts:
    if not text:
        continue
    correct_text(
        text, dictionary, domain_vocab,
        cache=correction_cache,
        bigram_table=bigram_table,
        bigram_alphabet=bigram_alphabet,
        bigram_near_words_cache=bigram_near_words_cache,
    )
profiler.disable()
t1 = time.perf_counter()

n_frames = len(data)
elapsed = t1 - t0
print(f"\n=== KET QUA (1 video, {n_frames} keyframe, {len(all_texts)} text box, "
      f"CO cache tich luy trong luot chay nay) ===")
print(f"Tong thoi gian correct_text(): {elapsed:.3f}s  ->  {elapsed / n_frames * 1000:.2f} ms/frame "
      f"({elapsed / n_frames:.4f} s/frame)")
print(f"cache size sau khi chay: {len(correction_cache)} token duy nhat "
      f"(tren {len(all_texts)} text box)")

stats = pstats.Stats(profiler)
stats.sort_stats("cumulative")
print("\n--- Top 20 ham theo CUMULATIVE time ---")
stats.print_stats(20)

stats.sort_stats("tottime")
print("\n--- Top 20 ham theo TOTAL time (self time, khong tinh ham con goi) ---")
stats.print_stats(20)

# --- Chay lan 2: KHONG cache, de mo phong "worst case" - moi token deu
#     phai tinh moi (giong nhu neu KHONG co cache wiring, hoac video dau
#     tien voi toan token la) ---
print("\n\n=== So sanh: KHONG dung cache (moi token tinh lai tu dau) ===")
t0 = time.perf_counter()
for text in all_texts:
    if not text:
        continue
    correct_text(text, dictionary, domain_vocab)  # cache=None
t1 = time.perf_counter()
elapsed_nocache = t1 - t0
print(f"Tong thoi gian KHONG cache: {elapsed_nocache:.3f}s -> {elapsed_nocache / n_frames * 1000:.2f} ms/frame")
print(f"Speedup nho cache (trong 1 video, hit-rate thap vi la lan dau gap phan lon token): "
      f"{elapsed_nocache / elapsed:.2f}x")
