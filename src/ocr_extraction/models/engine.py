from __future__ import annotations

import logging

from paddleocr import PaddleOCR


def load_ocr_model(
    ocr_version: str,
    text_detection_model_name: str,
    text_recognition_model_name: str,
    use_doc_orientation_classify: bool = False,
    use_doc_unwarping: bool = False,
    use_textline_orientation: bool = False,
    device: str = "cpu",
    text_det_thresh: float | None = None,
    text_det_box_thresh: float | None = None,
    text_det_unclip_ratio: float | None = None,
    text_det_limit_side_len: int | None = None,
    text_det_limit_type: str | None = None,
    logger: logging.Logger | None = None,
) -> PaddleOCR:
    """Initialize a PaddleOCR (PP-OCR) pipeline instance.

    Mirrors the model construction previously done in PaddleOCR/main.py,
    but reads all parameters from configs/ocr.yaml instead of config.py.

    NOTE: when extraction.recognizer == "vietocr" (see extract_ocr.py), this
    model is used ONLY as a text-region detector -- res["rec_boxes"] is kept,
    res["rec_texts"] (PaddleOCR's own recognizer, which does not support
    Vietnamese) is discarded and replaced by VietOCR output.

    text_det_thresh / text_det_box_thresh / text_det_unclip_ratio /
    text_det_limit_side_len / text_det_limit_type: detection-tuning knobs.
    Leave as None to keep PaddleOCR's own per-model default (each det model
    bakes its own default inside its config -- passing None here means
    "don't override it"). Only set these once you have a concrete reason
    (e.g. dense small text like map regions getting merged/garbled boxes).
    """
    if logger:
        logger.info(
            "Loading PaddleOCR model: version=%s det=%s rec=%s device=%s "
            "det_thresh=%s det_box_thresh=%s det_unclip_ratio=%s "
            "det_limit_side_len=%s det_limit_type=%s",
            ocr_version,
            text_detection_model_name,
            text_recognition_model_name,
            device,
            text_det_thresh,
            text_det_box_thresh,
            text_det_unclip_ratio,
            text_det_limit_side_len,
            text_det_limit_type,
        )

    kwargs = dict(
        ocr_version=ocr_version,
        text_detection_model_name=text_detection_model_name,
        text_recognition_model_name=text_recognition_model_name,
        use_doc_orientation_classify=use_doc_orientation_classify,
        use_doc_unwarping=use_doc_unwarping,
        use_textline_orientation=use_textline_orientation,
        device=device,
    )
    # Only pass detection-tuning kwargs when explicitly set, so unset ones
    # fall back to PaddleOCR's own per-model defaults instead of being
    # forced to a Python None (which PaddleOCR would treat differently).
    if text_det_thresh is not None:
        kwargs["text_det_thresh"] = text_det_thresh
    if text_det_box_thresh is not None:
        kwargs["text_det_box_thresh"] = text_det_box_thresh
    if text_det_unclip_ratio is not None:
        kwargs["text_det_unclip_ratio"] = text_det_unclip_ratio
    if text_det_limit_side_len is not None:
        kwargs["text_det_limit_side_len"] = text_det_limit_side_len
    if text_det_limit_type is not None:
        kwargs["text_det_limit_type"] = text_det_limit_type

    return PaddleOCR(**kwargs)
