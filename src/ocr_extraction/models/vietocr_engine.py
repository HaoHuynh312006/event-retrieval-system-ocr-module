from __future__ import annotations

import logging
import warnings

import numpy as np
from PIL import Image

# --- Compatibility shims -----------------------------------------------
# 1) Pillow >= 10 removed the old `Image.ANTIALIAS` alias (it was always
#    just Lanczos resampling under a misleading name). vietocr's internal
#    resize code still references it, so we restore the name here rather
#    than pinning an old, wheel-less Pillow version.
if not hasattr(Image, "ANTIALIAS"):
    Image.ANTIALIAS = Image.Resampling.LANCZOS

# 2) Silence noisy-but-harmless UserWarnings that come from *inside*
#    vietocr's dependencies (torchvision's deprecated `pretrained=`/
#    `weights=` argument handling, and a PyTorch TransformerEncoder
#    `batch_first` perf hint). These do not affect OCR correctness, only
#    log verbosity, and we can't edit the vietocr package itself.
warnings.filterwarnings(
    "ignore",
    message=r".*'pretrained' is deprecated.*",
    category=UserWarning,
)
warnings.filterwarnings(
    "ignore",
    message=r".*Arguments other than a weight enum or `None`.*",
    category=UserWarning,
)
warnings.filterwarnings(
    "ignore",
    message=r".*enable_nested_tensor is True.*",
    category=UserWarning,
)

from vietocr.tool.config import Cfg  # noqa: E402
from vietocr.tool.predictor import Predictor  # noqa: E402


def load_vietocr_model(
    base_config: str = "vgg_transformer",
    device: str = "cpu",
    weights_path: str | None = None,
    beamsearch: bool = False,
    logger: logging.Logger | None = None,
) -> Predictor:
    """Load a VietOCR Predictor.

    base_config: one of vietocr's built-in configs, e.g. "vgg_transformer"
        or "vgg_seq2seq" (both ship pretrained weights for Vietnamese).
    weights_path: optional path/URL to a fine-tuned .pth checkpoint that
        overrides the default pretrained weights of base_config.
    beamsearch: IMPORTANT -- this flag is stored on the predictor's config
        and only takes effect when you call `predictor.predict(...)`
        one crop at a time (see `recognize_crops` below). It has NO effect
        on `predictor.predict_batch(...)`, which vietocr's own source
        always routes through greedy `translate()` regardless of this
        flag. Previously this was hardcoded to True here while
        `recognize_crops` called `predict_batch` -- meaning beam search
        was silently never actually running. Default is now False
        (greedy + confidence score, batched) since that combination is
        what `recognize_crops` uses unless `use_beamsearch=True` is
        passed through explicitly.
    """
    if logger:
        logger.info(
            "Loading VietOCR model: base_config=%s device=%s weights_path=%s "
            "beamsearch=%s",
            base_config,
            device,
            weights_path or "<default pretrained>",
            beamsearch,
        )

    config = Cfg.load_config_from_name(base_config)
    config["device"] = device
    config["predictor"]["beamsearch"] = beamsearch

    if weights_path:
        config["weights"] = weights_path

    return Predictor(config)


def crop_box(image_bgr: np.ndarray, box: list[float]) -> Image.Image | None:
    """Crop an axis-aligned [x1, y1, x2, y2] box from a BGR (OpenCV) image
    and return it as an RGB PIL.Image ready for vietocr.tool.predictor.Predictor.

    Returns None if the box is degenerate / out of bounds.
    """
    h, w = image_bgr.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box]

    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(x1 + 1, min(x2, w))
    y2 = max(y1 + 1, min(y2, h))

    crop = image_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return None

    return Image.fromarray(crop[:, :, ::-1])  # BGR -> RGB


def recognize_crops(
    predictor: Predictor,
    crops: list[Image.Image],
    use_beamsearch: bool = False,
    logger: logging.Logger | None = None,
) -> tuple[list[str], list[float | None]]:
    """Run VietOCR recognition over a list of cropped text-region images.

    Returns (texts, probs) -- probs[i] is a confidence score in [0, 1]
    for texts[i], usable as a second signal (alongside bbox size) to flag
    likely-garbled boxes (e.g. dense small-text map regions).

    Two mutually exclusive modes, because vietocr's own library ties
    "batched" and "beam search" to different, non-combinable code paths:

    - use_beamsearch=False (default): uses `predictor.predict_batch(...,
      return_prob=True)`, which buckets crops by resized width and runs
      ONE forward pass per bucket (fast), and DOES return a real
      confidence score per text (greedy decoding under the hood).

    - use_beamsearch=True: `predict_batch` ignores the beamsearch config
      entirely (verified in vietocr's source -- it always calls greedy
      `translate()`), so real beam search can only run by calling
      `predictor.predict()` ONE crop at a time. This is slower (no
      bucketed batching) and vietocr's beam-search branch returns
      prob=None (the library does not compute a confidence score for
      beam-search decoding) -- so probs will be all None in this mode.
      Use this only to specifically re-test whether beam search helps
      with the Nhom 2 repetition-loop errors; it cannot also give you
      confidence scores at the same time.
    """
    if not crops:
        return [], []

    if use_beamsearch:
        texts: list[str] = []
        probs: list[float | None] = []
        for crop in crops:
            try:
                s = predictor.predict(crop, return_prob=False)
            except Exception as e:
                if logger:
                    logger.warning("VietOCR (beamsearch) failed on a crop: %s", e)
                s = ""
            texts.append(s)
            probs.append(None)  # vietocr's beam-search path never returns a prob
        return texts, probs

    try:
        texts, probs = predictor.predict_batch(crops, return_prob=True)
        return list(texts), list(probs)
    except Exception as e:
        if logger:
            logger.warning(
                "VietOCR predict_batch failed for a batch of %d crops, "
                "falling back to per-crop predict: %s",
                len(crops),
                e,
            )

    texts = []
    probs = []
    for crop in crops:
        try:
            s, p = predictor.predict(crop, return_prob=True)
        except Exception as e:
            if logger:
                logger.warning("VietOCR failed on a crop: %s", e)
            s, p = "", None
        texts.append(s)
        probs.append(p)
    return texts, probs
