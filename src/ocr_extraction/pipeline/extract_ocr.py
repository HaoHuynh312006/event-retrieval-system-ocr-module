from __future__ import annotations

import json
import logging
from pathlib import Path

from tqdm import tqdm

from src.ocr_extraction.models.engine import load_ocr_model

# LƯU Ý (fix DLL cuDNN Windows, 2026-07-17): KHÔNG import dataset.py hay
# vietocr_engine.py o dau file (module-level) nua -- ca hai deu keo theo
# `torch`. Neu torch duoc import truoc khi PaddleOCR() (ben trong
# load_ocr_model()) kip chay, torch se preload san ban cudnn64_9.dll rieng
# cua no (nam trong torch\lib, version cu hon) vao tien trinh. Windows
# resolve DLL trung ten theo kieu "ai load truoc thang", bat ke khac
# duong dan -- nen khi Paddle sau do can ban cudnn64_9.dll moi hon cua no
# (vi du 9.9.0.52), Windows lai tra ve nham ban cu cua torch (thieu ham
# moi) -> OSError [WinError 127] "The specified procedure could not be
# found". Ca hai import nay gio la LAZY (import ngay trong ham/method can
# dung), chay SAU khi self.model = load_ocr_model(...) da khoi tao xong,
# de Paddle luon duoc quyen load cudnn cua no truoc tien.
#
# LUU Y CHOT: rot cuoc nguyen nhan that cua loi DLL la bug dong goi
# paddlepaddle-gpu ban cu126 tren Windows (xem HANDOFF_addendum_3.md) --
# fix that su la doi sang ban cu118. Refactor lazy-import o day KHONG phai
# nguyen nhan chinh, nhung van giu lai vi la thuc hanh tot hon khi 1
# process dung ca Paddle lan Torch.
from src.ocr_extraction.pipeline.repetition_guard import is_repetition_garbage

# --- Hậu xử lý (mới, chưa có trong bản leader gốc) ---------------------
#   1) filter_repetition_garbage — loại chuỗi bị "kẹt lặp" (Nhóm 2), PHẢI
#      chạy TRƯỚC vì không đáng tốn công sửa chính tả cho rác sắp bị vứt.
#   2) confidence hard-reject (2026-07-18) — loại phần cực thấp của
#      Nhóm 1 (bản đồ/chữ nát), chạy SAU repetition_guard.
#   3) post_ocr_correction (2026-07-22, MỚI NỐI DÂY) — sửa chính tả
#      (Nhóm 3), chạy sau cùng. Xem post_ocr_correction.py + viet_dictionary.py
#      + domain_vocab.py + regex_rules.py (4 module luồng 1/2/3 + resolver,
#      xem ocr_post_correction_plan.md và addendum). Trước đây cờ
#      enable_post_correction chỉ log cảnh báo, KHÔNG sửa gì cả — giờ đã
#      thật sự chạy được vì luồng 1 (dictionary) đã có implementation thật
#      (LexiconDictionary/HunspellDictionary), không còn là NullDictionary
#      stub nữa.
from src.ocr_extraction.pipeline.post_ocr_correction import correct_text
from src.ocr_extraction.pipeline.domain_vocab import load_domain_vocab
from src.ocr_extraction.pipeline.viet_dictionary import (
    LexiconDictionary,
    HunspellDictionary,
    CombinedDictionary,
    load_wordlist,
)
from src.ocr_extraction.pipeline import bigram_rerank
from src.ocr_extraction.pipeline import diacritic_restoration


class ExtractOCRPipeline:
    """Runs text DETECTION with PaddleOCR and text RECOGNITION with either
    PaddleOCR's own recognizer or VietOCR (extraction.recognizer: "vietocr"),
    then writes one JSON file per video in the shape consumed by
    src.retrieval.indexer.elasticsearch.ocr.indexing_pipeline.IndexPipeline:

        {
          "<keyframe_id>": [ [[x1,y1,x2,y2], ...], ["text1", "text2", ...] ],
          ...
        }

    If extraction.postprocess.save_confidences is true (default false --
    this is a SCHEMA CHANGE, see warning below), the shape becomes:

        {
          "<keyframe_id>": [
              [[x1,y1,x2,y2], ...], ["text1", ...], [0.93, ...]
          ],
          ...
        }

    !!! SCHEMA WARNING !!!: turning save_confidences on changes downstream
    consumers of this JSON (schemas.py / indexing_pipeline.py, which are
    shared with the leader's code) from a 2-element [boxes, texts] list to
    a 3-element [boxes, texts, confidences] list. Do NOT flip this to true
    without checking those files don't unpack this list assuming exactly
    2 elements, and without announcing the schema change per team rules
    (AIC_Team_Contract: "Không đổi format output âm thầm").

    Input layout:
        <input_keyframes_root>/<dataset>/<video_id>/<keyframe>.jpg
    Output layout:
        <output_root>/<dataset>/<video_id>.json

    Hậu xử lý (MỚI so với bản gốc leader): sau khi VietOCR recognize xong mỗi
    frame, text được lọc qua các bước trước khi lưu — xem `_postprocess()`.
    """

    def __init__(self, cfg: dict, logger: logging.Logger | None = None):
        self.cfg = cfg
        self.logger = logger or logging.getLogger(__name__)

        extraction_cfg = cfg["extraction"]

        self.input_root = Path(extraction_cfg["input_keyframes_root"])
        self.output_root = Path(extraction_cfg["output_root"])
        self.visualize_dir = extraction_cfg.get("visualize_dir")

        self.batch_size = int(extraction_cfg.get("batch_size", 16))
        self.num_workers = int(extraction_cfg.get("num_workers", 0))
        self.skip_existing = bool(extraction_cfg.get("skip_existing", True))
        self.visualized = bool(extraction_cfg.get("visualized", False))

        # "paddleocr" (default rec model, no Vietnamese support) or
        # "vietocr" (crops from PaddleOCR detection, recognized by VietOCR).
        self.recognizer = str(extraction_cfg.get("recognizer", "paddleocr")).lower()

        # --- Config hậu xử lý (mới) ---
        postprocess_cfg = extraction_cfg.get("postprocess", {})
        self.enable_repetition_guard = bool(postprocess_cfg.get("repetition_guard", True))

        # Tham số repetition_guard đọc từ yaml, KHÔNG hard-code trong code --
        # xem configs/ocr_extraction.yaml mục extraction.postprocess.
        # repetition_guard_params. Dùng .get() với default trùng khớp
        # default trong repetition_guard.py, để yaml không có mục này vẫn
        # chạy được (tương thích ngược).
        rg_params_cfg = postprocess_cfg.get("repetition_guard_params", {}) or {}
        self.repetition_guard_params = {
            "min_repeat_hard": int(rg_params_cfg.get("min_repeat_hard", 5)),
            "min_repeat_soft": int(rg_params_cfg.get("min_repeat_soft", 3)),
            "soft_confidence_threshold": float(rg_params_cfg.get("soft_confidence_threshold", 0.5)),
            "exempt_numeric": bool(rg_params_cfg.get("exempt_numeric", True)),
        }

        # (2026-07-18): Bước 2 — confidence hard-reject cho phần cực
        # thấp của Nhóm 1 (bản đồ/chữ nát). Chạy SAU repetition_guard, chỉ
        # áp dụng khi có confidence thật (self.recognizer == "vietocr");
        # nếu confidence là None (vd recognizer == "paddleocr") thì KHÔNG
        # xóa gì (không có tín hiệu để phán đoán, giữ nguyên hành vi cũ).
        # Ngưỡng CHƯA CHỐT SỐ CUỐI -- xem report_ocr_postprocess_pipeline.md
        # mục 3: đây là ước lượng ban đầu từ quan sát thủ công 400 frame
        # L28_V001, cần chạy thêm nhiều video/dataset con trước khi tin
        # tưởng hoàn toàn con số này.
        self.enable_confidence_reject = bool(postprocess_cfg.get("confidence_reject", True))
        self.confidence_reject_threshold = float(
            postprocess_cfg.get("confidence_reject_threshold", 0.25)
        )

        # (2026-07-22, MỚI NỐI DÂY): Bước 3 — sửa chính tả (Nhóm 3).
        # Xem ocr_post_correction_plan.md muc 3 + addendum 2026-07-22.
        self.enable_post_correction = bool(postprocess_cfg.get("post_correction", False))
        pc_cfg = postprocess_cfg.get("post_correction_config", {}) or {}

        # (2026-07-30, MOI) Dem so box bi confidence_reject loai theo TUNG
        # VIDEO -- xem TIEN_DO_OCR.md entry 2026-07-30 "test motion-blur":
        # da do duoc thuc te blur (rung may) co the lam 39-56% box bi xoa
        # oan boi nguong co dinh 0.25, nhung KHONG co du lieu video hanh
        # trinh that de tune lai nguong ngay bay gio (rui ro doan mo, co
        # the mo lai duong cho rac Nhom 1 ma nguong nay dang chan). Quyet
        # dinh (tu quyet trong pham vi module OCR, khong can hoi lead --
        # day la tham so noi bo, KHONG doi schema output): GIU NGUYEN
        # nguong 0.25, nhung THEM canh bao TU DONG khi 1 video co ty le bi
        # loai bat thuong cao (dau hieu co the la video rung/mo nang) --
        # xem process_video_dir() cuoi ham, bien nay reset moi video.
        self._video_reject_stats = {"total": 0, "confidence_rejected": 0}
        # Nguong canh bao (KHONG phai nguong loai bo -- chi de LOG WARNING
        # cho nguoi review biet video nay dang mat nhieu text hon binh
        # thuong, xem process_video_dir()). Uoc luong ban dau tu phan phoi
        # do duoc tren keyframe TINH (it rung) -- CHUA co video hanh trinh
        # that de tune chinh xac, se dieu chinh khi co.
        self._reject_rate_warn_threshold = 0.30

        self.dictionary = None
        self.domain_vocab: set[str] = set()
        # (2026-07-22 toi, MOI): cache dung chung cho toan bo pipeline --
        # token da gap (o BAT KY frame/video nao truoc do) tra ve ngay tu
        # cache, khong tinh lai correct_token()/correct_text(). Xem docstring
        # cache trong post_ocr_correction.py -- day la nguyen nhan chinh giup
        # Giai doan 2 chay full 30 video khong bi treo hang gio vi token rac
        # lap lai (watermark, logo kenh...) bi suggest() lai tu dau moi lan
        # gap. Khoi tao O DAY (1 lan cho ca doi tuong pipeline), KHONG tao
        # cache rieng moi video/frame -- se mat het loi ich cache.
        self.correction_cache: dict = {}

        if self.enable_post_correction:
            # "lexicon" / "merged" (alias, xem duoi -- LexiconDictionary,
            # edit-distance tren wordlist tinh), "hunspell" (HunspellDictionary,
            # file .dic/.aff that qua spylls -- hieu bien the tu tot hon nhung
            # can 4 file vi-DauCu/vi-DauMoi VA cham, xem HUONG_DAN muc 5),
            # hoac "combined" (gop CA HAI qua spylls runtime -- CHAM NHAT, da
            # xac nhan treo hang chuc phut/video, KHONG dung cho lan chay
            # that). Doc tu config, KHONG hard-code, giong tinh than cac muc
            # postprocess khac.
            #
            # LUU Y (2026-07-22 toi): "lexicon" gio doc vi_wordlist.txt DA
            # LA ban gop Viet74K + hunspell-vi (74,165 tu, xem TIEN_DO_OCR.md)
            # -- ten "lexicon" khong con phan anh dung dieu nay. Them alias
            # "merged" ro nghia hon, tro ve CUNG LexiconDictionary -- khong
            # doi hanh vi, chi la ten khac cho cung 1 gia tri. Yaml co the
            # dung "lexicon" (cu, tuong thich nguoc) hoac "merged" (moi, ro
            # nghia hon) -- ca hai deu chay giong het nhau.
            dictionary_kind = str(pc_cfg.get("dictionary", "combined")).lower()
            if dictionary_kind == "hunspell":
                self.dictionary = HunspellDictionary()
            elif dictionary_kind in ("lexicon", "merged"):
                self.dictionary = LexiconDictionary()
            elif dictionary_kind == "combined":
                self.dictionary = CombinedDictionary([LexiconDictionary(), HunspellDictionary()])
            else:
                raise ValueError(
                    f"post_correction_config.dictionary khong hop le: "
                    f"{dictionary_kind!r} (chi nhan 'lexicon', 'merged', "
                    f"'hunspell', hoac 'combined')."
                )

            # domain_vocab la TUY CHON -- neu chua chay build_domain_vocab.py
            # (vd chua co du JSON OCR that de build), dung set rong. Luong 2
            # coi nhu tam tat, KHONG loi, chi giam do bao phu (xem
            # domain_vocab.py va addendum ve rui ro/gioi han cua luong nay).
            domain_vocab_path = pc_cfg.get("domain_vocab_path")
            if domain_vocab_path and Path(domain_vocab_path).exists():
                self.domain_vocab = load_domain_vocab(domain_vocab_path)
                self.logger.info(
                    "post_correction: da nap domain_vocab (%d tu) tu %s",
                    len(self.domain_vocab), domain_vocab_path,
                )
            else:
                self.logger.warning(
                    "post_correction: KHONG tim thay domain_vocab (path=%s) -- "
                    "luong 2 tam thoi tat (dung set rong), chi con luong 1 + "
                    "luong 3 hoat dong. Chay build_domain_vocab.py khi co du "
                    "JSON OCR that de bat lai luong 2.",
                    domain_vocab_path,
                )

            # (MOI, 2026-07-24) Bigram context re-rank -- xem bigram_rerank.py
            # docstring de biet co che day du. TUY CHON hoan toan: neu khong
            # tim thay vi_bigram_freq.tsv, load_bigram_table() tra ve {} ,
            # correct_text() se tu bo qua buoc nay (xem docstring do), hanh
            # vi giong het truoc khi co tinh nang nay -- an toan.
            # QUAN TRONG (pham vi tich hop LAN DAU, theo yeu cau nguoi dung
            # 2026-07-24): buoc nay CHI GAN NHAN "uncertain"/"bigram_flagged"
            # de LOG/REVIEW, KHONG tu dong sua text output -- xem
            # correct_text() va CorrectionResult.suggested trong
            # post_ocr_correction.py.
            bigram_path = pc_cfg.get("bigram_table_path")
            self.bigram_table = bigram_rerank.load_bigram_table(
                bigram_path if bigram_path else bigram_rerank.DEFAULT_BIGRAM_PATH
            )
            self.bigram_alphabet = (
                bigram_rerank.alphabet_from_bigram_table(self.bigram_table)
                if self.bigram_table else ""
            )
            if self.bigram_table:
                self.logger.info(
                    "post_correction: da nap bigram_table (%d cap tu) -- "
                    "buoc bigram re-rank (danh nhan real-word-error nghi van) "
                    "DA BAT, chi gan nhan 'uncertain', khong tu sua.",
                    len(self.bigram_table),
                )
            else:
                self.logger.warning(
                    "post_correction: KHONG tim thay vi_bigram_freq.tsv -- "
                    "buoc bigram re-rank tam thoi tat."
                )

            # (MOI, 2026-07-30) Diacritic-autocorrect -- xem
            # diacritic_restoration.py + TIEN_DO_OCR.md entry 07-30 "chot".
            # base_index dao nguoc wordlist -- CHI can xay 1 LAN o day (giong
            # tinh than bigram_table), KHONG xay lai moi token/frame.
            #
            # QUAN TRONG: dung `viet_dictionary.load_wordlist()` DOC LAP voi
            # `self.dictionary` (KHONG dung self.dictionary._single_token_words
            # truc tiep) -- vi self.dictionary co the la HunspellDictionary
            # hoac CombinedDictionary (dictionary_kind="combined", GIA TRI
            # MAC DINH), CA HAI deu KHONG co attribute `_single_token_words`.
            # Neu dung truc tiep se am tham tat tinh nang nay cho cau hinh
            # mac dinh ma khong bao loi gi (AttributeError bi nuot boi
            # hasattr check truoc day) -- da PHAT HIEN va SUA truoc khi chay
            # that, xem lai ky truoc khi giao module.
            wordlist = load_wordlist()
            self.diacritic_base_index = diacritic_restoration.build_base_index(wordlist)
            self.logger.info(
                "post_correction: da xay diacritic_base_index (%d skeleton tu %d tu) -- "
                "buoc tu dong sua loi dau tieng Viet (nhom real-word-error "
                "'sai dau', CHI khi bigram evidence du manh) DA BAT. Xem "
                "TIEN_DO_OCR.md entry 07-30 'chot' ve pham vi/gioi han "
                "(precision 90.0%%, FP 1.8%% tren mau kiem chung).",
                len(self.diacritic_base_index), len(wordlist),
            )
        else:
            self.bigram_table = {}
            self.bigram_alphabet = ""
            self.diacritic_base_index = {}

        # Cache RIENG cho candidate edit-distance-1 cua bigram re-rank (xem
        # bigram_rerank.py docstring _near_words()) -- KHAC correction_cache
        # (cache do luu KET QUA CUOI CUNG theo token don, cache nay chi luu
        # PHAN SINH CANDIDATE, con context evidence van tinh lai moi lan vi
        # phu thuoc prev/next). Dung chung 1 dict cho ca doi tuong pipeline,
        # giong tinh than correction_cache.
        self.bigram_near_words_cache: dict = {}

        # MỚI: xem SCHEMA WARNING ở docstring class trước khi bật cái này.
        self.save_confidences = bool(postprocess_cfg.get("save_confidences", False))

        # QUAN TRỌNG: self.model (Paddle) PHẢI được khởi tạo TRƯỚC bất kỳ
        # import torch nào trong tiến trình (xem note DLL cuDNN ở đầu
        # file) -- không di chuyển các import vietocr/dataset lên trước
        # dòng này.
        model_cfg = extraction_cfg["model"]
        self.model = load_ocr_model(
            ocr_version=model_cfg["ocr_version"],
            text_detection_model_name=model_cfg["text_detection_model_name"],
            text_recognition_model_name=model_cfg["text_recognition_model_name"],
            use_doc_orientation_classify=model_cfg.get("use_doc_orientation_classify", False),
            use_doc_unwarping=model_cfg.get("use_doc_unwarping", False),
            use_textline_orientation=model_cfg.get("use_textline_orientation", False),
            device=model_cfg.get("device", "cpu"),
            # MỚI: detection-tuning knobs (bbox-size / dense-small-text
            # investigation). Mỗi key đọc None nếu không có trong yaml ->
            # load_ocr_model() sẽ giữ nguyên default gốc của model detect.
            text_det_thresh=model_cfg.get("text_det_thresh"),
            text_det_box_thresh=model_cfg.get("text_det_box_thresh"),
            text_det_unclip_ratio=model_cfg.get("text_det_unclip_ratio"),
            text_det_limit_side_len=model_cfg.get("text_det_limit_side_len"),
            text_det_limit_type=model_cfg.get("text_det_limit_type"),
            logger=self.logger,
        )

        self.vietocr_predictor = None
        # MỚI: lưu lại để _recognize() biết gọi recognize_crops() với
        # use_beamsearch nào (2 nhánh không tương thích, xem
        # vietocr_engine.recognize_crops() docstring).
        self.vietocr_beamsearch = False
        # Cac ham nay chi ton tai sau khi import lazy ben duoi (chi khi
        # recognizer == "vietocr"). Khoi tao None truoc de _recognize()
        # khong bao gio AttributeError khi recognizer != "vietocr".
        self._crop_box = None
        self._recognize_crops = None
        if self.recognizer == "vietocr":
            # Import LAZY o day (sau self.model), khong dua len dau file --
            # xem giai thich DLL cuDNN o dau file.
            from src.ocr_extraction.models.vietocr_engine import (
                crop_box,
                load_vietocr_model,
                recognize_crops,
            )

            self._crop_box = crop_box
            self._recognize_crops = recognize_crops

            vietocr_cfg = extraction_cfg.get("vietocr", {})
            self.vietocr_beamsearch = bool(vietocr_cfg.get("beamsearch", False))
            self.vietocr_predictor = load_vietocr_model(
                base_config=vietocr_cfg.get("base_config", "vgg_transformer"),
                device=vietocr_cfg.get("device", model_cfg.get("device", "cpu")),
                weights_path=vietocr_cfg.get("weights_path"),
                beamsearch=self.vietocr_beamsearch,
                logger=self.logger,
            )

    # ------------------------------------------------------------------
    # Discovery
    # ------------------------------------------------------------------

    def scan_video_dirs(self) -> list[Path]:
        if not self.input_root.exists():
            raise FileNotFoundError(f"Keyframes root not found: {self.input_root}")

        video_dirs = []
        for dataset_dir in sorted(self.input_root.iterdir()):
            if not dataset_dir.is_dir():
                continue
            for video_dir in sorted(dataset_dir.iterdir()):
                if video_dir.is_dir():
                    video_dirs.append(video_dir)
        return video_dirs

    def output_json_for(self, video_dir: Path) -> Path:
        dataset = video_dir.parent.name
        video_id = video_dir.name
        return self.output_root / dataset / f"{video_id}.json"

    # ------------------------------------------------------------------
    # Core processing
    # ------------------------------------------------------------------

    def _recognize(
        self, img, boxes: list[list[float]], paddle_texts: list[str]
    ) -> tuple[list[str], list[float | None]]:
        """Return (texts, confidences) for one image's detected boxes,
        according to self.recognizer.

        confidences[i] is None when self.recognizer == "paddleocr" (that
        path doesn't go through VietOCR, no comparable score is computed
        here) or when using real beam search (vietocr never returns a
        prob for that decode path -- see vietocr_engine.recognize_crops).
        """
        if self.recognizer != "vietocr":
            return paddle_texts, [None for _ in paddle_texts]

        crops = []
        keep_idx = []
        for i, box in enumerate(boxes):
            crop = self._crop_box(img, box)
            if crop is not None:
                crops.append(crop)
                keep_idx.append(i)

        if not crops:
            return ["" for _ in boxes], [None for _ in boxes]

        recognized_texts, recognized_probs = self._recognize_crops(
            self.vietocr_predictor,
            crops,
            use_beamsearch=self.vietocr_beamsearch,
            logger=self.logger,
        )

        texts = ["" for _ in boxes]
        confidences: list[float | None] = [None for _ in boxes]
        for idx, text, prob in zip(keep_idx, recognized_texts, recognized_probs):
            texts[idx] = text
            confidences[idx] = prob
        return texts, confidences

    def _postprocess(
        self,
        boxes: list[list[float]],
        texts: list[str],
        confidences: list[float | None],
    ) -> tuple[list[list[float]], list[str], list[float | None]]:
        """Hậu xử lý: lọc rác lặp (Nhóm 2), rồi confidence hard-reject
        (Nhóm 1 cực thấp), rồi sửa chính tả (Nhóm 3).

        QUAN TRỌNG: `boxes`, `texts`, `confidences` phải LUÔN khớp index
        với nhau — khi loại bỏ 1 text, PHẢI loại bỏ luôn box VÀ confidence
        tương ứng ở cùng vị trí, không được chỉ lọc mỗi `texts` (sẽ làm
        lệch index). Bước 3 (sửa chính tả) SỬA TẠI CHỖ text, không loại
        box/confidence nào cả (số lượng phần tử không đổi).

        Thứ tự CỐ Ý (xem report_ocr_postprocess_pipeline.md mục 1 +
        ocr_post_correction_plan.md):
          Bước 1: repetition_guard (lặp vô nghĩa, Nhóm 2) — chạy trước vì
                  không đáng tốn công cho 1 chuỗi sắp bị loại vì rác lặp.
          Bước 2: confidence hard-reject (Nhóm 1 cực thấp) — chạy sau, trên
                  phần còn lại sau bước 1.
          Bước 3: post-correction (Nhóm 3, sửa chính tả) — chạy CUỐI CÙNG,
                  trên phần còn lại sau bước 1+2 (không đáng tốn công sửa
                  chính tả cho text sắp bị loại ở 2 bước trước).
        """
        if self.enable_repetition_guard:
            kept_boxes: list[list[float]] = []
            kept_texts: list[str] = []
            kept_confidences: list[float | None] = []
            for box, text, conf in zip(boxes, texts, confidences):
                # Truyền confidence + tham số từ yaml vào is_repetition_garbage()
                # -- xem repetition_guard.py để hiểu logic kết hợp số-lần-lặp +
                # confidence (fix banner/quảng cáo lặp chữ thật bị xóa oan).
                if not is_repetition_garbage(
                    text, confidence=conf, **self.repetition_guard_params
                ):
                    kept_boxes.append(box)
                    kept_texts.append(text)
                    kept_confidences.append(conf)
            boxes, texts, confidences = kept_boxes, kept_texts, kept_confidences

        if self.enable_confidence_reject:
            # (2026-07-30) Dem cho canh bao ty le loai/video -- xem
            # __init__ va process_video_dir(). Chi dem box CO confidence
            # that (conf is not None) vao mau so "total", vi box khong co
            # confidence khong bao gio bi buoc nay xoa (xem ghi chu duoi).
            self._video_reject_stats["total"] += sum(1 for c in confidences if c is not None)

            kept_boxes = []
            kept_texts = []
            kept_confidences = []
            for box, text, conf in zip(boxes, texts, confidences):
                # conf is None -> khong co tin hieu de phan doan (vd
                # recognizer="paddleocr" khong tra confidence) -> GIU
                # nguyen, khong xoa gi ca. Chi xoa khi CO confidence VA
                # confidence duoi nguong.
                if conf is not None and conf < self.confidence_reject_threshold:
                    self._video_reject_stats["confidence_rejected"] += 1
                    continue
                kept_boxes.append(box)
                kept_texts.append(text)
                kept_confidences.append(conf)
            boxes, texts, confidences = kept_boxes, kept_texts, kept_confidences

        if self.enable_post_correction and self.dictionary is not None:
            corrected_texts = []
            for text in texts:
                if not text:
                    corrected_texts.append(text)
                    continue
                corrected, _results = correct_text(
                    text, self.dictionary, self.domain_vocab,
                    cache=self.correction_cache,
                    bigram_table=self.bigram_table,
                    bigram_alphabet=self.bigram_alphabet,
                    bigram_near_words_cache=self.bigram_near_words_cache,
                    diacritic_base_index=self.diacritic_base_index,
                )
                corrected_texts.append(corrected)
            texts = corrected_texts

        return boxes, texts, confidences

    def process_video_dir(self, video_dir: Path) -> int:
        # Import LAZY o day (khong dua len dau file) -- dataset.py keo
        # theo torch, xem giai thich DLL cuDNN o dau file. Method nay chi
        # chay sau khi self.model (Paddle) da khoi tao xong trong
        # __init__, nen luc nay import torch moi an toan.
        from src.ocr_extraction.models.dataset import build_loader

        output_file = self.output_json_for(video_dir)

        if output_file.exists() and self.skip_existing:
            self.logger.info("Skip existing: %s", output_file)
            return 0

        loader, total_images = build_loader(
            image_dir=video_dir,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
        )

        if total_images == 0:
            self.logger.warning("No keyframes found: %s", video_dir)
            return 0

        # (2026-07-30) Reset counter canh bao ty le confidence_reject --
        # PHAI reset O DAY (dau moi video), khong phai o __init__ (chi
        # chay 1 lan cho ca pipeline) -- xem __init__ va _postprocess().
        self._video_reject_stats = {"total": 0, "confidence_rejected": 0}

        data: dict[str, list] = {}

        for batch in tqdm(loader, desc=f"OCR {video_dir.name}", leave=False):
            if not batch:
                continue

            paths, imgs = zip(*batch)
            results = self.model.predict(list(imgs))

            if results is None:
                continue

            for path, img, res in zip(paths, imgs, results):
                keyframe_id = Path(path).stem
                boxes: list[list[float]] = []
                paddle_texts: list[str] = []

                if res:
                    raw_boxes = res.get("rec_boxes", [])
                    boxes = [[float(v) for v in box] for box in raw_boxes]
                    paddle_texts = list(res.get("rec_texts", []))

                    if self.visualized and self.visualize_dir:
                        vis_path = Path(self.visualize_dir) / video_dir.parent.name / video_dir.name / f"{keyframe_id}.jpg"
                        vis_path.parent.mkdir(parents=True, exist_ok=True)
                        res.save_to_img(str(vis_path))

                texts, confidences = self._recognize(img, boxes, paddle_texts)
                boxes, texts, confidences = self._postprocess(boxes, texts, confidences)  # MỚI: lọc rác + sửa chính tả, giữ đồng bộ index

                # Nếu hậu xử lý loại hết text (frame chỉ toàn rác lặp), bỏ
                # qua frame này khỏi output, khớp đúng quy ước "Frame không
                # có text không được lưu" (README).
                if texts:
                    if self.save_confidences:
                        data[keyframe_id] = [boxes, texts, confidences]
                    else:
                        data[keyframe_id] = [boxes, texts]

        output_file.parent.mkdir(parents=True, exist_ok=True)
        with output_file.open("w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        self.logger.info("Saved %d keyframes -> %s", len(data), output_file)

        # (2026-07-30) Canh bao som neu video nay bi confidence_reject
        # loai bat thuong nhieu box -- dau hieu co the la rung may/blur
        # nang (xem TIEN_DO_OCR.md entry 2026-07-30 "test motion-blur": do
        # thuc te blur nhe da co the lam ~39% box bi loai). KHONG tu doi
        # nguong o day (quyet dinh da ghi trong __init__: chua co du lieu
        # video hanh trinh that de tune, tranh doan mo) -- chi LOG de
        # nguoi review biet video nao can chu y, khong chan pipeline chay
        # tiep.
        stats = self._video_reject_stats
        if stats["total"] > 0:
            reject_rate = stats["confidence_rejected"] / stats["total"]
            if reject_rate >= self._reject_rate_warn_threshold:
                self.logger.warning(
                    "%s: ty le box bi confidence_reject loai CAO BAT THUONG "
                    "(%d/%d = %.1f%%, nguong canh bao %.0f%%) -- co the video "
                    "nay bi rung may/mo nang, nen review thu cong truoc khi tin "
                    "day du output OCR cua video nay.",
                    video_dir.name, stats["confidence_rejected"], stats["total"],
                    reject_rate * 100, self._reject_rate_warn_threshold * 100,
                )
        return len(data)

    def run(self) -> None:
        video_dirs = self.scan_video_dirs()
        self.logger.info("Found %d video keyframe folders", len(video_dirs))

        total_saved = 0
        for video_dir in tqdm(video_dirs, desc="Videos"):
            try:
                total_saved += self.process_video_dir(video_dir)
            except Exception as e:
                self.logger.error("Failed %s: %s", video_dir, e)

        self.logger.info("Total keyframes OCR'd: %d", total_saved)
