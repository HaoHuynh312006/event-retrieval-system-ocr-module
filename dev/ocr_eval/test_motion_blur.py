"""
Test gia lap motion-blur (rung may quay hanh trinh) tren keyframe hien co,
do confidence VietOCR rot bao nhieu so voi nguong confidence_reject_threshold
hien tai (0.25, xem configs/ocr_extraction.yaml).

QUAN TRONG -- TAI SAO SCRIPT NAY PHAI CHAY TREN MAY THAT (khong chay duoc
trong sandbox Cowork): can PaddleOCR (detect) + VietOCR (recognize) that,
GPU cu118 -- moi truong sandbox Linux dung de chay Cowork KHONG co GPU/cac
model nay (da kiem tra: khong co paddle/torch/vietocr cai san, khong co
nvidia-smi). .venv cua project la Windows-native (.exe), khong goi duoc tu
sandbox Linux du co GPU hay khong.

CACH CHAY (tren may Windows, trong .venv da active):
    cd backend
    python dev/ocr_eval/test_motion_blur.py
(script doc CONFIG_PATH = "configs/ocr_extraction.yaml" tuong doi theo cwd
-- BAT BUOC chay voi cwd = backend/, khong phai cwd = dev/ocr_eval/)

Thiet ke:
  1. Chon N keyframe DA CO OCR ket qua (tu data/processed/ocr_test_diverse_tuned,
     save_confidences=true nen co san confidence goc) -- uu tien frame co
     NHIEU box text VA da qua duoc post-correction (de vao dung dang "chu
     that" da biet, khong phai rac).
  2. Voi moi keyframe, tao 3 ban blur (nhe/vua/nang) bang Gaussian blur +
     giam-tang do phan giai (downscale-upscale, mo phong mat chi tiet do
     rung/nen video) -- xem BLUR_LEVELS ben duoi.
  3. Chay LAI VietOCR recognize (dung LAI box da detect tu anh GOC, KHONG
     detect lai) tren crop tu anh blur, so sanh confidence moi vs confidence
     goc da luu san trong JSON. Dung nguyen box goc de cach ly bien so:
     "confidence rot bao nhieu do blur" (khong tron voi "detection co con
     tim thay box khong" -- neu muon do ca detection, xem ham
     also_test_detection() o cuoi file, TUY CHON, mac dinh tat vi cham hon
     nhieu).
  4. In bang: % box roi xuong duoi 0.25 (bi confidence_reject xoa oan) o
     tung muc blur, cho tung frame va tong hop.

KET QUA MONG DOI: so lieu cu the de bao lead thay vi suy doan -- vd "o muc
blur vua, X% box tu tren nguong roi xuong duoi 0.25 va se bi xoa oan".
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

# Chay tu thu muc backend/ (giong cac script khac trong scripts/ocr/).
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.ocr_extraction.models.engine import load_ocr_model  # noqa: E402
from src.ocr_extraction.models.vietocr_engine import (  # noqa: E402
    crop_box,
    load_vietocr_model,
    recognize_crops,
)

CONFIG_PATH = "configs/ocr_extraction.yaml"
CONFIDENCE_REJECT_THRESHOLD = 0.25  # doc lai tu config ben duoi, gia tri nay chi la fallback hien thi

# Bao nhieu keyframe lay mau -- uu tien da dang loai chu (bien hieu, banner,
# phu de) qua cach chon RAI RAC nhieu dataset con thay vi lay het 1 video.
N_FRAMES = 18

# Muc blur: (ten, ksize Gaussian (phai le), sigma, ty le downscale-upscale).
# ksize/sigma tang dan mo phong rung nhe -> nang; downscale_ratio < 1 lam
# mat chi tiet gioi han nhu khi video nen/bit-rate thap luc may di chuyen.
BLUR_LEVELS = [
    ("nhe", 5, 1.5, 0.85),
    ("vua", 9, 3.0, 0.65),
    ("nang", 15, 5.0, 0.45),
]


def apply_motion_blur_sim(img: np.ndarray, ksize: int, sigma: float, downscale_ratio: float) -> np.ndarray:
    """Gia lap rung may + mat chi tiet do nen video: Gaussian blur roi
    downscale-upscale (khong dung linear motion blur kernel vi huong rung
    thuc te khong biet truoc -- Gaussian symmetric la proxy hop ly hon cho
    "mat net noi chung" thay vi 1 huong cu the)."""
    h, w = img.shape[:2]
    blurred = cv2.GaussianBlur(img, (ksize, ksize), sigma)
    small = cv2.resize(blurred, (int(w * downscale_ratio), int(h * downscale_ratio)), interpolation=cv2.INTER_AREA)
    restored = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return restored


def pick_sample_frames(ocr_root: Path, keyframes_root: Path, n: int) -> list[tuple[Path, str, list, list, list]]:
    """Tra ve list (image_path, keyframe_id, boxes, texts, confidences) cho
    N frame co nhieu box text nhat, rai deu qua cac dataset con (L26..L30)."""
    candidates = []
    for dataset_dir in sorted(ocr_root.iterdir()):
        if not dataset_dir.is_dir():
            continue
        for json_file in sorted(dataset_dir.glob("*.json")):
            video_id = json_file.stem
            with json_file.open(encoding="utf-8") as f:
                data = json.load(f)
            for kf_id, entry in data.items():
                if len(entry) < 3:
                    continue  # can save_confidences=true (3 phan tu)
                boxes, texts, confidences = entry
                img_path = keyframes_root / dataset_dir.name / video_id / f"{kf_id}.jpg"
                if not img_path.exists():
                    continue
                candidates.append((img_path, f"{video_id}/{kf_id}", boxes, texts, confidences, len(texts)))

    # Rai deu: sap theo (dataset, -so_box), lay round-robin qua dataset.
    candidates.sort(key=lambda c: -c[5])
    by_dataset: dict[str, list] = {}
    for c in candidates:
        ds = c[0].parent.parent.name
        by_dataset.setdefault(ds, []).append(c)

    picked = []
    while len(picked) < n and any(by_dataset.values()):
        for ds in list(by_dataset.keys()):
            if by_dataset[ds]:
                picked.append(by_dataset[ds].pop(0))
                if len(picked) >= n:
                    break
    return [(p[0], p[1], p[2], p[3], p[4]) for p in picked]


def main() -> None:
    with open(CONFIG_PATH, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    extraction_cfg = cfg["extraction"]
    threshold = float(extraction_cfg.get("postprocess", {}).get("confidence_reject_threshold", CONFIDENCE_REJECT_THRESHOLD))
    ocr_root = Path(extraction_cfg["output_root"])  # data/processed/ocr_test_diverse_tuned
    keyframes_root = Path(extraction_cfg["input_keyframes_root"])

    print(f"Nguong confidence_reject_threshold hien tai: {threshold}")
    print(f"Dang chon {N_FRAMES} keyframe mau tu {ocr_root} ...")
    samples = pick_sample_frames(ocr_root, keyframes_root, N_FRAMES)
    print(f"Da chon {len(samples)} frame.")

    # Chi can VietOCR (recognize), KHONG can PaddleOCR detect lai -- dung
    # LAI box da co de co lap bien so blur.
    vietocr_cfg = extraction_cfg.get("vietocr", {})
    predictor = load_vietocr_model(
        base_config=vietocr_cfg.get("base_config", "vgg_seq2seq"),
        device=vietocr_cfg.get("device", "cuda"),
        weights_path=vietocr_cfg.get("weights_path"),
        beamsearch=bool(vietocr_cfg.get("beamsearch", False)),
    )
    beamsearch = bool(vietocr_cfg.get("beamsearch", False))

    # results[level_name] = list of (orig_conf, new_conf, delta, crossed_threshold)
    results: dict[str, list[tuple[float, float, float, bool]]] = {name: [] for name, *_ in BLUR_LEVELS}
    per_frame_report = []

    for img_path, kf_label, boxes, texts, confidences in samples:
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        frame_row = {"frame": kf_label, "n_boxes": len(boxes)}
        for level_name, ksize, sigma, ratio in BLUR_LEVELS:
            blurred_img = apply_motion_blur_sim(img, ksize, sigma, ratio)
            crops = [crop_box(blurred_img, box) for box in boxes]
            valid = [(i, c) for i, c in enumerate(crops) if c is not None]
            if not valid:
                continue
            idxs, valid_crops = zip(*valid)
            new_texts, new_probs = recognize_crops(predictor, list(valid_crops), use_beamsearch=beamsearch)

            n_crossed = 0
            for local_i, global_i in enumerate(idxs):
                orig_conf = confidences[global_i]
                new_conf = new_probs[local_i]
                if orig_conf is None or new_conf is None:
                    continue
                crossed = (orig_conf >= threshold) and (new_conf < threshold)
                if crossed:
                    n_crossed += 1
                results[level_name].append((orig_conf, new_conf, orig_conf - new_conf, crossed))
            frame_row[level_name] = f"{n_crossed}/{len(valid)} box roi qua nguong"

        per_frame_report.append(frame_row)

    print("\n=== Ket qua tung frame ===")
    for row in per_frame_report:
        print(row)

    print(f"\n=== Tong hop ({sum(len(v) for v in results.values())} phep so sanh box, nguong={threshold}) ===")
    for level_name, *_ in BLUR_LEVELS:
        data = results[level_name]
        if not data:
            print(f"[{level_name}] khong co du lieu")
            continue
        deltas = [d for _, _, d, _ in data]
        n_crossed = sum(1 for *_, c in data if c)
        avg_orig = sum(o for o, *_ in data) / len(data)
        avg_new = sum(n for _, n, *_ in data) / len(data)
        avg_delta = sum(deltas) / len(deltas)
        pct_crossed = 100 * n_crossed / len(data)
        print(
            f"[{level_name:5}] n={len(data):4}  avg_conf: {avg_orig:.3f} -> {avg_new:.3f} "
            f"(giam trung binh {avg_delta:.3f})  |  {n_crossed}/{len(data)} box ({pct_crossed:.1f}%) "
            f"roi tu >= nguong xuong DUOI nguong (se bi confidence_reject xoa oan)"
        )


if __name__ == "__main__":
    main()
