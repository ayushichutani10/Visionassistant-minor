"""Read-only audit, provisional classification, and assisted review loader for self-captured INR photos.

Never modifies, renames, moves, or deletes original source photographs.
All inferred fields are explicitly marked provisional and require human confirmation
before any dataset manifest creation or model training.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import socket
from tempfile import NamedTemporaryFile
from threading import Lock
from typing import Any, Literal

import cv2
import numpy as np
from PIL import ExifTags, Image, ImageOps
from pydantic import BaseModel, ConfigDict, Field, model_validator

try:
    import pi_heif

    pi_heif.register_heif_opener()
    HEIF_SUPPORTED = True
except ImportError:
    HEIF_SUPPORTED = False

from ml.tools.currency_design import Circulation, LegalTender, Series, Side

DENOMINATIONS = ("10", "20", "50", "100", "200", "500", "2000")
ACTIVE_DENOMINATIONS = ("10", "20", "50", "100", "200", "500")
ACTIVE_LABELS = (*ACTIVE_DENOMINATIONS, "background")
VALID_LABELS = (*DENOMINATIONS, "background")
SUPPORTED_REVIEW_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"}
API_SUPPORTED_FORMATS = {"JPEG", "PNG", "WEBP"}
MAX_API_DIMENSION = 4096
EXIF_TAGS = {v: k for k, v in ExifTags.TAGS.items()}

SelfCapturedLabel = Literal["10", "20", "50", "100", "200", "500", "2000", "background", "uncertain"]
SelfCapturedPartition = Literal["unassigned", "train", "validation", "calibration", "camera_holdout", "exclude"]
SelfCapturedQuality = Literal[
    "unknown",
    "clear",
    "useful_variation",
    "excessive_blur",
    "poor_lighting",
    "multiple_notes",
    "heavy_occlusion",
]
SelfCapturedQualityFlag = Literal[
    "blur",
    "poor_lighting",
    "glare",
    "heavy_occlusion",
    "folded",
    "cropped",
    "multiple_notes",
    "low_resolution",
]
VALID_ROTATIONS = frozenset({0, 90, 180, 270})
BULK_ALLOWED_FIELDS = frozenset({
    "denomination",
    "series",
    "legal_tender",
    "circulation",
    "side",
    "image_quality",
    "physical_id",
    "session_id",
    "partition",
    "notes",
})


class SelfCapturedDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    action: Literal["confirm", "reject", "uncertain", "possible_duplicate"]
    denomination: SelfCapturedLabel = "uncertain"
    series: Series = "unknown"
    legal_tender: LegalTender = "unknown"
    circulation: Circulation = "unknown"
    side: Side = "unknown"
    physical_id: str = Field(default="", max_length=64, pattern=r"^[A-Za-z0-9_-]*$")
    session_id: str = Field(default="", max_length=64, pattern=r"^[A-Za-z0-9_-]*$")
    image_quality: SelfCapturedQuality = "unknown"
    quality_flags: list[SelfCapturedQualityFlag] = Field(default_factory=list, max_length=8)
    partition: SelfCapturedPartition = "unassigned"
    notes: str = Field(default="", max_length=600)

    @model_validator(mode="after")
    def require_concrete_denomination_when_confirming(self) -> "SelfCapturedDecision":
        if self.quality_flags:
            self.quality_flags = list(dict.fromkeys(self.quality_flags))
        if self.action == "confirm" and self.denomination == "uncertain":
            raise ValueError("Confirming requires a concrete denomination (10..500 or background); use Flag Uncertain otherwise.")
        return self


class SelfCapturedBulkDecision(BaseModel):
    """Bulk decision applying only explicitly selected attributes after human visual inspection."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    indices: list[int] = Field(min_length=1, max_length=60)
    action: Literal["confirm", "reject", "uncertain", "possible_duplicate"]
    confirmed: Literal[True]
    apply_fields: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_bulk(self) -> "SelfCapturedBulkDecision":
        if len(set(self.indices)) != len(self.indices):
            raise ValueError("Select each image only once")
        unknown = set(self.apply_fields) - BULK_ALLOWED_FIELDS
        if unknown:
            raise ValueError(f"Unsupported bulk fields: {', '.join(sorted(unknown))}")
        return self


def write_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(data, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def safe_source_path(source_root: Path, relative_path: str) -> Path:
    root = source_root.resolve(strict=True)
    rel = Path(relative_path)
    resolved = (root / rel).resolve()
    if (
        rel.is_absolute()
        or ".." in rel.parts
        or not resolved.is_relative_to(root)
        or resolved.suffix.lower() not in SUPPORTED_REVIEW_SUFFIXES
        or not resolved.is_file()
    ):
        raise ValueError("Invalid self-captured image path")
    return resolved


def render_browser_jpeg(path: Path, *, thumb: bool = False, rotate: int = 0) -> bytes:
    """Render any readable photo (including HEIC/MPO) to browser-safe JPEG in memory."""
    angle = rotate % 360
    if angle not in VALID_ROTATIONS:
        raise ValueError("Rotation must be a multiple of 90 degrees (0, 90, 180, 270)")
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        if angle == 90:
            image = image.transpose(Image.Transpose.ROTATE_270)
        elif angle == 180:
            image = image.transpose(Image.Transpose.ROTATE_180)
        elif angle == 270:
            image = image.transpose(Image.Transpose.ROTATE_90)
        if thumb:
            image.thumbnail((240, 180), Image.Resampling.LANCZOS)
        elif max(image.size) > 1600:
            image.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=85 if thumb else 90)
        return buffer.getvalue()


def _parse_folder_hint(relative_path: Path) -> tuple[str, str | None]:
    if len(relative_path.parts) <= 1:
        return "<unsorted-root>", None
    raw_folder = relative_path.parts[0]
    cleaned = raw_folder.strip().lower()
    if cleaned in VALID_LABELS:
        return raw_folder, cleaned
    if cleaned == "uncertain":
        return raw_folder, "uncertain"
    return raw_folder, None


def _parse_filename_timestamp(name: str) -> str:
    match = re.search(r"PHOTO-(\d{4})-(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{2})", name)
    if not match:
        return ""
    y, mo, d, h, mi, s = match.groups()
    return f"{y}:{mo}:{d} {h}:{mi}:{s}"


def _parse_dt(value: str) -> datetime | None:
    if not value:
        return None
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(value[:19], fmt)
        except ValueError:
            continue
    return None


def _compute_dhash(rgb: Image.Image) -> int:
    # 9x8 horizontal + 8x9 vertical = 128-bit perceptual difference hash
    small_h = np.asarray(rgb.convert("L").resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
    diff_h = small_h[:, 1:] > small_h[:, :-1]
    small_v = np.asarray(rgb.convert("L").resize((8, 9), Image.Resampling.BILINEAR), dtype=np.int16)
    diff_v = small_v[1:, :] > small_v[:-1, :]
    bits = np.concatenate([diff_h.flatten(), diff_v.flatten()])
    value = 0
    for b in bits:
        value = (value << 1) | int(bool(b))
    return value


def _hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def _hsv_histogram(rgb: Image.Image) -> np.ndarray:
    resized = rgb.resize((256, 256), Image.Resampling.BILINEAR)
    hsv = cv2.cvtColor(np.asarray(resized), cv2.COLOR_RGB2HSV)
    # Focus slightly inward to reduce tabletop border bias
    crop = hsv[32:224, 32:224]
    hist = cv2.calcHist([crop], [0, 1], None, [24, 8], [0, 180, 0, 256]).flatten()
    norm = float(np.linalg.norm(hist))
    return hist / norm if norm > 0 else hist


def _dominant_color_hint(rgb: Image.Image) -> dict[str, Any]:
    """Infer advisory modern-series color hint from center foreground HSV distribution."""
    resized = rgb.resize((256, 256), Image.Resampling.BILINEAR)
    hsv = cv2.cvtColor(np.asarray(resized), cv2.COLOR_RGB2HSV)
    crop = hsv[48:208, 48:208]
    h = crop[:, :, 0].astype(np.float32)
    s = crop[:, :, 1].astype(np.float32)
    v = crop[:, :, 2].astype(np.float32)

    median_s = float(np.median(s))
    median_v = float(np.median(v))
    colored_mask = (s >= 35) & (v >= 40) & (v <= 245)
    colored_ratio = float(np.mean(colored_mask))

    if colored_ratio < 0.25 or median_s < 32:
        return {
            "palette": "stone_grey_or_neutral",
            "candidate_denominations": ["500"],
            "median_hue": None,
            "median_sat": round(median_s, 1),
            "median_val": round(median_v, 1),
        }

    hues = h[colored_mask]
    # Circular-safe dominant hue bin (OpenCV hue in [0, 180))
    hist, edges = np.histogram(hues, bins=36, range=(0, 180))
    peak_bin = int(np.argmax(hist))
    dom_hue = float((edges[peak_bin] + edges[peak_bin + 1]) / 2.0)

    if 82 <= dom_hue <= 112:
        palette, cands = "fluorescent_blue", ["50"]
    elif 112 < dom_hue <= 145:
        palette, cands = "lavender", ["100"]
    elif 145 < dom_hue <= 172:
        palette, cands = "magenta_or_pink", ["2000", "50"]
    elif 28 <= dom_hue <= 58:
        palette, cands = "greenish_yellow", ["20"]
    elif 14 <= dom_hue < 28:
        if median_s >= 95:
            palette, cands = "bright_orange_yellow", ["200"]
        else:
            palette, cands = "brown_or_yellow_brown", ["10", "200"]
    else:
        palette, cands = "red_orange_or_warm_brown", ["10", "20"]

    return {
        "palette": palette,
        "candidate_denominations": cands,
        "median_hue": round(dom_hue, 1),
        "median_sat": round(median_s, 1),
        "median_val": round(median_v, 1),
    }


def _assess_image_quality(rgb: Image.Image) -> dict[str, Any]:
    # Downscale to <= 2048px matching production preprocessing for consistent Laplacian scale
    work = rgb
    if max(rgb.size) > 2048:
        work = rgb.copy()
        work.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
    gray = cv2.cvtColor(np.asarray(work), cv2.COLOR_RGB2GRAY)
    laplacian = cv2.Laplacian(gray, cv2.CV_32F)
    _, std = cv2.meanStdDev(laplacian)
    variance = float(std[0, 0]) ** 2
    brightness = float(cv2.mean(gray)[0])
    if work is not rgb:
        work.close()

    flags: list[str] = []
    if variance < 50.0:
        flags.append("very_blurry")
    elif variance < 100.0:
        flags.append("blurry")
    if brightness < 45.0:
        flags.append("too_dark")
    elif brightness > 215.0:
        flags.append("too_bright")
    if min(rgb.size) < 300:
        flags.append("low_resolution")

    if "very_blurry" in flags:
        provisional_quality = "excessive_blur"
    elif any(f in flags for f in ("blurry", "too_dark", "too_bright", "low_resolution")):
        provisional_quality = "useful_variation"
    else:
        provisional_quality = "clear"

    return {
        "laplacian_variance": round(variance, 2),
        "mean_brightness": round(brightness, 2),
        "flags": flags,
        "provisional_quality": provisional_quality,
    }


def _extract_ocr_cues(rgb: Image.Image, ocr_api: Any | None) -> dict[str, Any]:
    """Run fast local Tesseract English OCR (offline) for advisory denomination/side/series cues."""
    if ocr_api is None:
        return {"text_snippet": "", "denominations": [], "side_hint": "unknown", "series_hint": "unknown", "rbi_cue": False}

    # Resize to <= 800px max side for fast CPU OCR across hundreds of photos
    work = rgb.copy()
    work.thumbnail((800, 800), Image.Resampling.LANCZOS)
    orientations = [work]
    if work.height > work.width:
        orientations.append(work.rotate(90, expand=True))

    collected_text: list[str] = []
    for idx, candidate in enumerate(orientations):
        ocr_api.SetImage(candidate)
        txt = (ocr_api.GetUTF8Text() or "").strip()
        if txt:
            collected_text.append(txt)
        upper = txt.upper()
        if idx == 0 and any(k in upper for k in ("RESERVE BANK", "GOVERNOR", "SWACHH", "PROMISE", "RUPEES")):
            break

    for im in orientations:
        im.close()

    combined = "\n".join(collected_text)
    upper = combined.upper()

    # Denomination cues from OCR text
    denom_hits: list[str] = []
    # Check larger denominations first to avoid matching "20" inside "200" or "2000"
    for d in ("2000", "500", "200", "100", "50", "20", "10"):
        if re.search(rf"(?<!\d){d}(?!\d)", upper):
            denom_hits.append(d)
    word_map = {
        "TWO THOUSAND": "2000",
        "FIVE HUNDRED": "500",
        "TWO HUNDRED": "200",
        "ONE HUNDRED": "100",
        "FIFTY RUPEES": "50",
        "TWENTY RUPEES": "20",
        "TEN RUPEES": "10",
        "पाँच सौ": "500",
        "दो सौ": "200",
        "एक सौ": "100",
        "पचास": "50",
        "बीस": "20",
        "दस रुपये": "10",
    }
    for phrase, d in word_map.items():
        if phrase in upper or phrase in combined:
            if d not in denom_hits:
                denom_hits.insert(0, d)

    front_cues = any(
        k in upper or k in combined
        for k in (
            "PROMISE TO PAY",
            "I PROMISE",
            "GOVERNOR",
            "GUARANTEED BY",
            "MAHATMA GANDHI",
            "गवर्नर",
            "मैं धारक को",
            "प्रत्याभूत",
        )
    ) or bool(re.search(r"\b\d[A-Z]{2}\s*\d{5,6}\b", upper))

    back_cues = any(
        k in upper or k in combined
        for k in (
            "SWACHH",
            "BHARAT",
            "स्वच्छ",
            "एक कदम",
            "ELLORA",
            "KONARK",
            "HAMPI",
            "SANCHI",
            "RED FORT",
            "RANI KI VAV",
            "MANGALYAAN",
            "रानी की वाव",
            "लाल किला",
        )
    )

    if front_cues and not back_cues:
        side_hint = "front"
    elif back_cues and not front_cues:
        side_hint = "back"
    else:
        side_hint = "unknown"

    modern_cue = any(
        k in upper or k in combined
        for k in ("SWACHH", "स्वच्छ", "एक कदम", "ELLORA", "KONARK", "HAMPI", "SANCHI", "RED FORT", "RANI KI VAV", "MANGALYAAN")
    )
    rbi_cue = any(
        k in upper or k in combined
        for k in ("RESERVE BANK", "RUPEES", "GOVERNOR", "SWACHH", "BHARAT", "भारतीय", "रुपये", "रिजर्व बैंक")
    )

    snippet = re.sub(r"\s+", " ", combined).strip()[:180]
    return {
        "text_snippet": snippet,
        "denominations": denom_hits,
        "side_hint": side_hint,
        "series_hint": "modern" if modern_cue else "unknown",
        "rbi_cue": rbi_cue,
    }


def _load_classifiers(models_dir: Path) -> list[tuple[str, Any]]:
    from backend.app.services.currency_model import CurrencyClassifier

    loaded = []
    for name in (
        "currency_mobilenetv3_small_v2_a_full.pth",
        "currency_mobilenetv3_small_v2_d_full.pth",
        "currency_mobilenetv3_small.pth",
    ):
        path = models_dir / name
        if path.is_file():
            loaded.append((name, CurrencyClassifier(path, "cpu")))
    return loaded


def _run_ml_ensemble(classifiers: list[tuple[str, Any]], rgb: Image.Image) -> dict[str, Any]:
    if not classifiers:
        return {"label": "unknown", "confidence": 0.0, "agreement": False, "votes": {}}
    votes: dict[str, dict[str, Any]] = {}
    score_by_label: dict[str, float] = defaultdict(float)
    for name, clf in classifiers:
        pred = clf.predict(rgb)
        votes[name] = {
            "label": pred.label,
            "confidence": round(pred.confidence, 4),
            "margin": round(pred.confidence - pred.runner_up_confidence, 4),
        }
        score_by_label[pred.label] += pred.confidence
    top_label = max(score_by_label, key=score_by_label.get)
    avg_conf = score_by_label[top_label] / len(classifiers)
    labels = [v["label"] for v in votes.values()]
    return {
        "label": top_label,
        "confidence": round(avg_conf, 4),
        "agreement": len(set(labels)) == 1,
        "votes": votes,
    }


def _load_existing_dataset_hashes(existing_dataset_dir: Path) -> tuple[dict[str, list[str]], list[tuple[str, int]]]:
    sha_index: dict[str, list[str]] = defaultdict(list)
    dhash_index: list[tuple[str, int]] = []

    for csv_rel in ("a14-local/review.csv", "a14-local/manifests/train.csv"):
        path = existing_dataset_dir / csv_rel
        if path.is_file():
            with path.open(newline="", encoding="utf-8") as stream:
                for row in csv.DictReader(stream):
                    sha = row.get("sha256", "")
                    if sha:
                        sha_index[sha].append(f"{csv_rel}:{row.get('path', '')}")

    for json_rel in ("assisted-review-local/proposals.json", "modern-expansion-local/intake.json"):
        path = existing_dataset_dir / json_rel
        if path.is_file():
            rows = json.loads(path.read_text(encoding="utf-8"))
            for row in rows if isinstance(rows, list) else []:
                sha = row.get("sha256", "")
                if sha:
                    sha_index[sha].append(f"{json_rel}:{row.get('path', '')}")

    # Compute dHashes for existing 165 train.csv images so we check cross-dataset perceptual overlap too
    train_csv = existing_dataset_dir / "a14-local/manifests/train.csv"
    raw_dir = existing_dataset_dir / "raw"
    if train_csv.is_file() and raw_dir.is_dir():
        with train_csv.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                img_file = raw_dir / row["path"]
                if img_file.is_file():
                    try:
                        with Image.open(img_file) as im:
                            rgb = ImageOps.exif_transpose(im).convert("RGB")
                            dhash_index.append((row["path"], _compute_dhash(rgb)))
                            rgb.close()
                    except Exception:
                        pass
    return sha_index, dhash_index


def _orb_similarity(gray_a: np.ndarray, gray_b: np.ndarray) -> int:
    orb = cv2.ORB_create(nfeatures=400)
    kp1, des1 = orb.detectAndCompute(gray_a, None)
    kp2, des2 = orb.detectAndCompute(gray_b, None)
    if des1 is None or des2 is None or len(kp1) < 10 or len(kp2) < 10:
        return 0
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    matches = matcher.knnMatch(des1, des2, k=2)
    good = 0
    for pair in matches:
        if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
            good += 1
    return good


def _infer_provisional_fields(
    *,
    folder_hint: str | None,
    ml_info: dict[str, Any],
    ocr_info: dict[str, Any],
    color_info: dict[str, Any],
    quality_info: dict[str, Any],
) -> tuple[dict[str, Any], list[str], str]:
    """Combine independent local signals conservatively. Never auto-approve."""
    reasons: list[str] = []
    ocr_denoms = ocr_info["denominations"]
    ml_label = ml_info["label"]
    ml_conf = ml_info["confidence"]
    color_cands = color_info["candidate_denominations"]

    # 1. Provisional denomination
    if folder_hint in VALID_LABELS:
        provisional_denom = folder_hint
        # Cross-check folder hint against OCR & ML; flag strong contradictions
        if ocr_denoms and folder_hint not in ocr_denoms and folder_hint != "background":
            reasons.append(f"ocr_numeral_mismatch(folder={folder_hint},ocr={ocr_denoms[0]})")
        if ml_info["agreement"] and ml_conf >= 0.85 and ml_label != folder_hint:
            reasons.append(f"ml_ensemble_disagrees(folder={folder_hint},ml={ml_label}@{ml_conf:.2f})")
        if not ocr_denoms and ml_label != folder_hint:
            reasons.append("folder_hint_unconfirmed_by_ocr_or_ml")
        denom_source = "folder_hint_cross_checked"
    else:
        # Unsorted root or uncertain folder: infer purely from OCR + ML + color
        reasons.append("unsorted_source_requires_denomination_confirmation")
        votes: Counter[str] = Counter()
        if ocr_denoms:
            votes[ocr_denoms[0]] += 3
        if ml_label in VALID_LABELS and ml_conf >= 0.55:
            votes[ml_label] += 2 if ml_info["agreement"] else 1
        for c in color_cands[:1]:
            if c in DENOMINATIONS:
                votes[c] += 1

        if ocr_denoms and ml_label == ocr_denoms[0] and ml_conf >= 0.65:
            provisional_denom = ocr_denoms[0]
            denom_source = "inferred_ocr_and_ml_agree"
        elif ocr_denoms and ocr_denoms[0] in color_cands:
            provisional_denom = ocr_denoms[0]
            denom_source = "inferred_ocr_and_color_agree"
            reasons.append("ml_did_not_confirm_inferred_denomination")
        elif ocr_denoms and ocr_info["rbi_cue"]:
            provisional_denom = ocr_denoms[0]
            denom_source = "inferred_ocr_with_rbi_cue"
            reasons.append("inferred_from_ocr_only")
        elif ml_label == "background" and ml_info["agreement"] and ml_conf >= 0.80 and not ocr_info["rbi_cue"]:
            provisional_denom = "background"
            denom_source = "inferred_background"
            reasons.append("inferred_background_requires_check")
        elif votes:
            top, top_score = votes.most_common(1)[0]
            provisional_denom = top if top_score >= 2 else "uncertain"
            denom_source = "inferred_low_confidence"
            reasons.append("low_signal_agreement_uncertain_denomination")
        else:
            provisional_denom = "uncertain"
            denom_source = "unresolved"
            reasons.append("no_reliable_denomination_signal")

    # 2. Provisional side (front / back / unknown)
    provisional_side: Side = ocr_info["side_hint"]  # type: ignore[assignment]
    if provisional_side == "unknown":
        reasons.append("side_unconfirmed_by_ocr")

    # 3. Provisional series (modern / older / unknown)
    provisional_series: Series = "unknown"
    if provisional_denom in {"200", "2000"}:
        provisional_series = "modern"
    elif ocr_info["series_hint"] == "modern":
        provisional_series = "modern"
    elif provisional_denom in DENOMINATIONS and provisional_denom in color_cands:
        # Color matches modern MG New Series palette, keep noted as color-inferred
        provisional_series = "modern"
        reasons.append("series_inferred_from_color_confirm_design")
    elif provisional_denom == "background":
        provisional_series = "unknown"
    else:
        reasons.append("series_unconfirmed")

    # 4. Legal tender / circulation (advisory only, never approved)
    legal_tender: LegalTender = "unknown"
    circulation: Circulation = "unknown"
    if provisional_denom in DENOMINATIONS and provisional_series == "modern":
        legal_tender = "legal_tender"
        if provisional_denom == "2000":
            circulation = "withdrawn"

    if quality_info["provisional_quality"] != "clear":
        reasons.append(f"quality_{quality_info['provisional_quality']}")

    # Uncertainty level
    high_uncertainty_triggers = {
        "low_signal_agreement_uncertain_denomination",
        "no_reliable_denomination_signal",
        "inferred_background_requires_check",
    }
    if (
        provisional_denom == "uncertain"
        or any(r.startswith("ocr_numeral_mismatch") or r.startswith("ml_ensemble_disagrees") for r in reasons)
        or any(r in high_uncertainty_triggers for r in reasons)
        or quality_info["provisional_quality"] == "excessive_blur"
    ):
        uncertainty = "high"
    elif folder_hint is None or provisional_side == "unknown" or "series_unconfirmed" in reasons:
        uncertainty = "medium"
    else:
        uncertainty = "low"

    fields = {
        "denomination": provisional_denom,
        "denomination_source": denom_source,
        "series": provisional_series,
        "legal_tender": legal_tender,
        "circulation": circulation,
        "side": provisional_side,
        "image_quality": quality_info["provisional_quality"],
    }
    return fields, reasons, uncertainty


def _assign_sessions_and_notes(records: list[dict[str, Any]], grays: dict[str, np.ndarray]) -> None:
    """Cluster provisional capture sessions and physical-note groups without overwriting facts."""
    # Step 1: Group into provisional sessions by (camera_key, date, time gap > 30 min)
    def session_bucket(rec: dict[str, Any]) -> tuple[str, str]:
        v = rec["verified"]
        model = v["camera_model"] or ""
        if model:
            dt_str = v["exif_datetime"] or ""
            day = dt_str[:10].replace(":", "") if len(dt_str) >= 10 else "nodate"
            cam_slug = re.sub(r"[^a-z0-9]+", "", model.lower())
            return f"{day}_{cam_slug}", "exif_camera_and_timestamp"
        # EXIF stripped (e.g. WhatsApp/AirDrop PHOTO-YYYY-MM-DD-...)
        fn_dt = v["filename_timestamp"] or ""
        day = fn_dt[:10].replace(":", "") if len(fn_dt) >= 10 else "nodate"
        res_tag = f"{v['width']}x{v['height']}"
        return f"{day}_stripped_exif_{res_tag}", "filename_timestamp_and_resolution_exif_stripped"

    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    bucket_evidence: dict[str, str] = {}
    for rec in records:
        if not rec["verified"]["readable"]:
            rec["inferred"]["provisional_session_id"] = "unreadable"
            rec["inferred"]["session_evidence"] = "unreadable"
            continue
        key, ev = session_bucket(rec)
        by_bucket[key].append(rec)
        bucket_evidence[key] = ev

    session_counter = 0
    for key in sorted(by_bucket):
        items = by_bucket[key]
        items.sort(key=lambda r: (r["verified"]["effective_timestamp"], r["verified"]["relative_path"]))
        sub_clusters: list[list[dict[str, Any]]] = []
        for item in items:
            dt = _parse_dt(item["verified"]["effective_timestamp"])
            if not sub_clusters:
                sub_clusters.append([item])
                continue
            prev_dt = _parse_dt(sub_clusters[-1][-1]["verified"]["effective_timestamp"])
            if dt and prev_dt and abs((dt - prev_dt).total_seconds()) > 1800:
                sub_clusters.append([item])
            else:
                sub_clusters[-1].append(item)
        for sub_idx, cluster in enumerate(sub_clusters, 1):
            session_counter += 1
            suffix = f"_p{sub_idx}" if len(sub_clusters) > 1 else ""
            sid = f"sc_sess_{session_counter:02d}_{key}{suffix}"[:64]
            for item in cluster:
                item["inferred"]["provisional_session_id"] = sid
                item["inferred"]["session_evidence"] = bucket_evidence[key]

    # Step 2: Within each (provisional_session_id, provisional_denomination), cluster likely physical notes
    # Split a new provisional physical-note group when timestamp gap > 25 seconds OR low ORB/color continuity
    by_sess_denom: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        if not rec["verified"]["readable"]:
            rec["inferred"]["provisional_physical_id"] = ""
            continue
        sid = rec["inferred"]["provisional_session_id"]
        denom = rec["inferred"]["fields"]["denomination"]
        by_sess_denom[(sid, denom)].append(rec)

    note_counter: Counter[str] = Counter()
    for (sid, denom), items in sorted(by_sess_denom.items()):
        items.sort(key=lambda r: (r["verified"]["effective_timestamp"], r["verified"]["relative_path"]))
        groups: list[list[dict[str, Any]]] = []
        for item in items:
            dt = _parse_dt(item["verified"]["effective_timestamp"])
            if not groups:
                groups.append([item])
                continue
            prev = groups[-1][-1]
            prev_dt = _parse_dt(prev["verified"]["effective_timestamp"])
            gap_sec = abs((dt - prev_dt).total_seconds()) if (dt and prev_dt) else None
            # Also check if near-duplicate lead connects them
            rel = item["verified"]["relative_path"]
            prev_rel = prev["verified"]["relative_path"]
            linked_near = any(lead["other_path"] == prev_rel for lead in item["inferred"]["near_duplicate_leads"])
            if linked_near or (gap_sec is not None and gap_sec <= 22.0):
                groups[-1].append(item)
            else:
                # Check ORB match against previous item in case user paused while flipping same note
                orb_matches = _orb_similarity(grays[rel], grays[prev_rel]) if (rel in grays and prev_rel in grays) else 0
                if orb_matches >= 28:
                    groups[-1].append(item)
                else:
                    groups.append([item])

        for group in groups:
            note_counter[denom] += 1
            nid = f"sc_note_{denom}_{note_counter[denom]:03d}"
            for item in group:
                item["inferred"]["provisional_physical_id"] = nid


def _propose_leakage_safe_partitions(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Propose leakage-safe partitions strictly at session and physical-note boundaries.

    Rule: Never split a single physical note OR a single capture session across
    training and evaluation/holdout partitions. When a denomination currently exists
    in only 1 capture session, assign provisionally to `train` (or `unassigned` if
    uncertain) and explicitly record an independent-session coverage gap for
    validation/calibration/holdout!
    """
    readable = [r for r in records if r["verified"]["readable"]]
    sessions_by_denom: dict[str, set[str]] = defaultdict(set)
    for r in readable:
        d = r["inferred"]["fields"]["denomination"]
        if d in VALID_LABELS:
            sessions_by_denom[d].add(r["inferred"]["provisional_session_id"])

    # Deterministic session ranking: hold out smaller independent sessions for validation/holdout
    # ONLY when >= 2 distinct sessions exist for a denomination AND not shared with single-session classes.
    # Because sessions contain multiple denominations, evaluate session-level allocation cleanly:
    all_sessions = sorted({r["inferred"]["provisional_session_id"] for r in readable})
    session_denoms = {
        sid: sorted({r["inferred"]["fields"]["denomination"] for r in readable if r["inferred"]["provisional_session_id"] == sid})
        for sid in all_sessions
    }
    session_counts = {
        sid: sum(1 for r in readable if r["inferred"]["provisional_session_id"] == sid)
        for sid in all_sessions
    }

    # Determine proposed partition per session without leaking any session across splits:
    # - Keep all uncertain/unsorted/high-uncertainty items as "unassigned" until human review!
    # - For structured EXIF sessions:
    #   Check if a denomination appears in multiple sessions.
    session_default_partition: dict[str, str] = {}
    session_rationale: dict[str, str] = {}
    for sid in all_sessions:
        if "stripped_exif" in sid:
            session_default_partition[sid] = "unassigned"
            session_rationale[sid] = (
                "Unsorted root export with stripped EXIF; requires human confirmation of denomination, "
                "source device, and independence before partition assignment."
            )
        else:
            # Check if every denomination in this session also appears in another EXIF session
            denoms = session_denoms[sid]
            shared_elsewhere = all(
                len([s for s in sessions_by_denom[d] if "stripped_exif" not in s]) >= 2
                for d in denoms
                if d in VALID_LABELS
            )
            if shared_elsewhere:
                session_default_partition[sid] = "camera_holdout"
                session_rationale[sid] = "Independent camera session with overlapping denominations in another session."
            else:
                session_default_partition[sid] = "train"
                session_rationale[sid] = (
                    "Only verified EXIF capture session currently covering these denominations; "
                    "keep intact as one session unit (do not split across train/val/holdout)."
                )

    for rec in records:
        if not rec["verified"]["readable"]:
            rec["inferred"]["proposed_partition"] = "exclude"
            continue
        if rec["inferred"]["uncertainty"] == "high" or rec["inferred"]["fields"]["denomination"] == "uncertain":
            rec["inferred"]["proposed_partition"] = "unassigned"
        elif rec["inferred"]["fields"]["image_quality"] == "excessive_blur":
            rec["inferred"]["proposed_partition"] = "unassigned"
        else:
            rec["inferred"]["proposed_partition"] = session_default_partition[rec["inferred"]["provisional_session_id"]]

    # Compute honest coverage gaps
    proposed_denom_counts = Counter(
        r["inferred"]["fields"]["denomination"] for r in readable
    )
    missing_denoms = [d for d in VALID_LABELS if proposed_denom_counts.get(d, 0) == 0]
    low_count_denoms = [d for d in VALID_LABELS if 0 < proposed_denom_counts.get(d, 0) < 15]
    single_session_denoms = [
        d for d in VALID_LABELS
        if proposed_denom_counts.get(d, 0) > 0
        and len([s for s in sessions_by_denom[d] if "stripped_exif" not in s]) < 2
    ]

    return {
        "status": "PROVISIONAL_UNAPPROVED",
        "leakage_policy": (
            "Strict group isolation: no physical banknote ID and no capture session ID may be split "
            "across training, validation, calibration, and independent camera_holdout partitions."
        ),
        "sessions": {
            sid: {
                "count": session_counts[sid],
                "provisional_denominations": session_denoms[sid],
                "proposed_partition": session_default_partition[sid],
                "rationale": session_rationale[sid],
            }
            for sid in all_sessions
        },
        "proposed_partition_counts": dict(Counter(r["inferred"]["proposed_partition"] for r in records)),
        "coverage_gaps": {
            "missing_classes_zero_photos": missing_denoms,
            "low_count_classes_under_15": {d: proposed_denom_counts[d] for d in low_count_denoms},
            "classes_lacking_two_independent_exif_sessions": single_session_denoms,
            "format_conversion_needed_for_api_or_training": {
                "heif_count": sum(1 for r in readable if r["verified"]["pillow_format"] == "HEIF"),
                "mpo_count": sum(1 for r in readable if r["verified"]["pillow_format"] == "MPO"),
                "exceeds_4096px_count": sum(1 for r in readable if r["verified"]["exceeds_api_4096px"]),
            },
        },
    }


def analyze_self_captured(
    source_root: Path,
    *,
    models_dir: Path,
    existing_dataset_dir: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Run complete read-only analysis and write provisional artifacts to output_dir."""
    source_root = source_root.resolve(strict=True)
    existing_sha, existing_dhashes = _load_existing_dataset_hashes(existing_dataset_dir)
    classifiers = _load_classifiers(models_dir)
    ocr_model_dir = models_dir / "ocr"

    all_files = sorted(
        p for p in source_root.rglob("*") if p.is_file() and p.name != ".DS_Store" and not p.name.startswith("._")
    )

    records: list[dict[str, Any]] = []
    dhashes: dict[str, int] = {}
    histograms: dict[str, np.ndarray] = {}
    grays: dict[str, np.ndarray] = {}
    sha_groups: dict[str, list[str]] = defaultdict(list)

    with ExitStack() as stack:
        ocr_api = None
        if (ocr_model_dir / "eng.traineddata").is_file():
            import tesserocr

            ocr_api = stack.enter_context(
                tesserocr.PyTessBaseAPI(path=str(ocr_model_dir), lang="eng", psm=tesserocr.PSM.AUTO)
            )
        for path in all_files:
            rel = path.relative_to(source_root)
            rel_str = str(rel)
            raw_folder, folder_hint = _parse_folder_hint(rel)
            raw_bytes = path.read_bytes()
            sha = hashlib.sha256(raw_bytes).hexdigest()
            sha_groups[sha].append(rel_str)
            stat = path.stat()
            mtime_iso = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat()
            fn_ts = _parse_filename_timestamp(path.name)

            verified: dict[str, Any] = {
                "relative_path": rel_str,
                "filename": path.name,
                "source_folder": raw_folder,
                "folder_hint": folder_hint,
                "sha256": sha,
                "file_size_bytes": len(raw_bytes),
                "extension": path.suffix.lower(),
                "mtime_utc": mtime_iso,
                "filename_timestamp": fn_ts,
                "previously_reviewed_exact_matches": existing_sha.get(sha, []),
                "readable": False,
                "corrupted_error": None,
                "pillow_format": None,
                "api_format_compatible": False,
                "width": None,
                "height": None,
                "exceeds_api_4096px": False,
                "exif_datetime": "",
                "effective_timestamp": fn_ts,
                "camera_make": "",
                "camera_model": "",
            }

            if path.suffix.lower() not in SUPPORTED_REVIEW_SUFFIXES:
                verified["corrupted_error"] = f"Unsupported file extension: {path.suffix.lower()}"
                records.append({
                    "verified": verified,
                    "inferred": {
                        "status": "UNREADABLE",
                        "needs_human_review": True,
                        "uncertainty": "high",
                        "uncertainty_reasons": ["unsupported_extension"],
                        "fields": {
                            "denomination": "uncertain",
                            "denomination_source": "unreadable",
                            "series": "unknown",
                            "legal_tender": "unknown",
                            "circulation": "unknown",
                            "side": "unknown",
                            "image_quality": "unknown",
                        },
                        "near_duplicate_leads": [],
                        "existing_dataset_near_matches": [],
                    },
                })
                continue

            try:
                with Image.open(path) as im:
                    im.load()
                    fmt = im.format or "UNKNOWN"
                    exif = im.getexif()
                    make = str(exif.get(EXIF_TAGS.get("Make"), "") or "").strip()
                    model = str(exif.get(EXIF_TAGS.get("Model"), "") or "").strip()
                    dt = ""
                    try:
                        sub = exif.get_ifd(0x8769)
                        dt = str(sub.get(36867, "") or sub.get(36868, "") or "").strip()
                    except Exception:
                        pass
                    if not dt:
                        dt = str(exif.get(EXIF_TAGS.get("DateTime"), "") or "").strip()
                    rgb = ImageOps.exif_transpose(im).convert("RGB")
            except Exception as exc:
                verified["corrupted_error"] = f"{type(exc).__name__}"
                records.append({
                    "verified": verified,
                    "inferred": {
                        "status": "CORRUPTED",
                        "needs_human_review": True,
                        "uncertainty": "high",
                        "uncertainty_reasons": ["corrupted_image"],
                        "fields": {
                            "denomination": "uncertain",
                            "denomination_source": "corrupted",
                            "series": "unknown",
                            "legal_tender": "unknown",
                            "circulation": "unknown",
                            "side": "unknown",
                            "image_quality": "unknown",
                        },
                        "near_duplicate_leads": [],
                        "existing_dataset_near_matches": [],
                    },
                })
                continue

            w, h = rgb.size
            verified.update({
                "readable": True,
                "pillow_format": fmt,
                "api_format_compatible": fmt in API_SUPPORTED_FORMATS,
                "width": w,
                "height": h,
                "exceeds_api_4096px": max(w, h) > MAX_API_DIMENSION,
                "exif_datetime": dt,
                "effective_timestamp": dt or fn_ts or mtime_iso[:19].replace("T", " "),
                "camera_make": make,
                "camera_model": model,
            })

            dhash = _compute_dhash(rgb)
            dhashes[rel_str] = dhash
            histograms[rel_str] = _hsv_histogram(rgb)
            gray_small = cv2.cvtColor(np.asarray(rgb.resize((360, 360), Image.Resampling.BILINEAR)), cv2.COLOR_RGB2GRAY)
            grays[rel_str] = gray_small

            quality_info = _assess_image_quality(rgb)
            color_info = _dominant_color_hint(rgb)
            ml_info = _run_ml_ensemble(classifiers, rgb)
            ocr_info = _extract_ocr_cues(rgb, ocr_api)
            rgb.close()

            fields, reasons, uncertainty = _infer_provisional_fields(
                folder_hint=folder_hint,
                ml_info=ml_info,
                ocr_info=ocr_info,
                color_info=color_info,
                quality_info=quality_info,
            )

            # Cross-dataset perceptual near-duplicate check against train.csv
            ext_near = [
                {"existing_path": ex_path, "dhash_distance": dist}
                for ex_path, ex_hash in existing_dhashes
                if (dist := _hamming(dhash, ex_hash)) <= 14
            ]

            records.append({
                "verified": verified,
                "inferred": {
                    "status": "PROVISIONAL_UNVERIFIED",
                    "needs_human_review": True,
                    "uncertainty": uncertainty,
                    "uncertainty_reasons": reasons,
                    "fields": fields,
                    "quality_metrics": quality_info,
                    "color_signal": color_info,
                    "ml_signal": ml_info,
                    "ocr_signal": ocr_info,
                    "near_duplicate_leads": [],
                    "existing_dataset_near_matches": ext_near[:5],
                },
            })

    # Exact duplicate annotation
    exact_dup_groups = {sha: paths for sha, paths in sha_groups.items() if len(paths) > 1}
    for rec in records:
        sha = rec["verified"]["sha256"]
        peers = [p for p in sha_groups[sha] if p != rec["verified"]["relative_path"]]
        rec["verified"]["exact_duplicate_peers"] = peers

    # Pairwise near-duplicate detection within self-captured photos
    rel_list = [r["verified"]["relative_path"] for r in records if r["verified"]["readable"]]
    rec_by_rel = {r["verified"]["relative_path"]: r for r in records}
    near_dup_pairs: list[dict[str, Any]] = []
    for i in range(len(rel_list)):
        a = rel_list[i]
        ha = dhashes[a]
        hista = histograms[a]
        for j in range(i + 1, len(rel_list)):
            b = rel_list[j]
            if rec_by_rel[a]["verified"]["sha256"] == rec_by_rel[b]["verified"]["sha256"]:
                continue
            dist = _hamming(ha, dhashes[b])
            cos_sim = float(np.dot(hista, histograms[b]))
            if dist <= 20 or (dist <= 30 and cos_sim >= 0.96):
                orb_good = _orb_similarity(grays[a], grays[b])
                if dist <= 16 or orb_good >= 35 or (dist <= 24 and cos_sim >= 0.97 and orb_good >= 20):
                    near_dup_pairs.append({
                        "path_a": a,
                        "path_b": b,
                        "dhash_distance_128": dist,
                        "color_cosine": round(cos_sim, 4),
                        "orb_good_matches": orb_good,
                    })
                    rec_by_rel[a]["inferred"]["near_duplicate_leads"].append({
                        "other_path": b,
                        "dhash_distance_128": dist,
                        "color_cosine": round(cos_sim, 4),
                        "orb_good_matches": orb_good,
                    })
                    rec_by_rel[b]["inferred"]["near_duplicate_leads"].append({
                        "other_path": a,
                        "dhash_distance_128": dist,
                        "color_cosine": round(cos_sim, 4),
                        "orb_good_matches": orb_good,
                    })

    # Assign provisional sessions & physical note identities
    _assign_sessions_and_notes(records, grays)

    # Propose leakage-safe partitions
    org_plan = _propose_leakage_safe_partitions(records)

    # Build assisted-review-compatible catalog items (preserving strict verified vs inferred split)
    review_items: list[dict[str, Any]] = []
    for idx, rec in enumerate(records):
        v = rec["verified"]
        inf = rec["inferred"]
        fields = inf["fields"]
        has_dups = bool(v["exact_duplicate_peers"] or inf["near_duplicate_leads"])
        if not v["readable"]:
            rec_action = "reject"
        elif has_dups:
            rec_action = "possible_duplicate"
        elif inf["uncertainty"] == "high" or fields["denomination"] == "uncertain":
            rec_action = "uncertain"
        else:
            rec_action = "confirm"

        review_items.append({
            "index": idx,
            "path": v["relative_path"],
            "sha256": v["sha256"],
            "source": "Self-captured (Desktop/Currency-Self-Captured)",
            "source_url": "",
            "attribution": "Ayushi (self-captured)",
            "license": "Self-captured project photograph (pending human review)",
            "rights": "self_captured_pending_confirmation",
            "training_eligible": False,
            "visual_evidence": True,
            "self_captured": True,
            "legacy_accepted": False,
            "roboflow": False,
            "priority": idx + 1 if inf["uncertainty"] == "high" else None,
            "duplicate": has_dups,
            "duplicate_leads": [
                *v["exact_duplicate_peers"],
                *[f"{lead['other_path']} (dHash={lead['dhash_distance_128']}, ORB={lead['orb_good_matches']})"
                  for lead in inf["near_duplicate_leads"]],
            ],
            "quality": (
                f"{fields['image_quality']} · blur={inf.get('quality_metrics', {}).get('laplacian_variance', '?')} · "
                f"bright={inf.get('quality_metrics', {}).get('mean_brightness', '?')} · "
                f"fmt={v['pillow_format']} {v['width']}x{v['height']}"
            ),
            "recommendation": rec_action,
            "uncertainty": inf["uncertainty"],
            "uncertainty_reasons": inf["uncertainty_reasons"],
            "verified": v,
            "inferred_signals": {
                "denomination_source": fields["denomination_source"],
                "ml_signal": inf.get("ml_signal"),
                "ocr_signal": inf.get("ocr_signal"),
                "color_signal": inf.get("color_signal"),
                "session_evidence": inf.get("session_evidence"),
                "proposed_partition": inf.get("proposed_partition"),
                "existing_dataset_near_matches": inf.get("existing_dataset_near_matches", []),
            },
            "fields": {
                "denomination": fields["denomination"] if fields["denomination"] in VALID_LABELS else "background",
                "provisional_denomination_raw": fields["denomination"],
                "series": fields["series"],
                "legal_tender": fields["legal_tender"],
                "circulation": fields["circulation"],
                "side": fields["side"],
                "physical_id": inf.get("provisional_physical_id", ""),
                "session_id": inf.get("provisional_session_id", ""),
                "image_quality": fields["image_quality"],
                "partition": inf.get("proposed_partition", "unassigned"),
                "notes": "",
            },
        })

    # Summary statistics
    readable_records = [r for r in records if r["verified"]["readable"]]
    summary = {
        "source_root": str(source_root),
        "generated_utc": datetime.now(tz=timezone.utc).isoformat(),
        "status": "PROVISIONAL_AWAITING_HUMAN_REVIEW",
        "totals": {
            "total_discovered": len(records),
            "readable": len(readable_records),
            "corrupted": sum(1 for r in records if r["inferred"]["status"] == "CORRUPTED"),
            "unsupported_extension": sum(1 for r in records if r["inferred"]["status"] == "UNREADABLE"),
            "api_directly_compatible_format": sum(1 for r in readable_records if r["verified"]["api_format_compatible"]),
            "needs_format_conversion": sum(1 for r in readable_records if not r["verified"]["api_format_compatible"]),
            "exceeds_4096px_dimension": sum(1 for r in readable_records if r["verified"]["exceeds_api_4096px"]),
            "previously_reviewed_exact_matches": sum(
                1 for r in records if r["verified"]["previously_reviewed_exact_matches"]
            ),
            "new_photographs": sum(1 for r in records if not r["verified"]["previously_reviewed_exact_matches"]),
            "exact_duplicate_groups": len(exact_dup_groups),
            "exact_duplicate_extra_files": sum(len(v) - 1 for v in exact_dup_groups.values()),
            "near_duplicate_pairs": len(near_dup_pairs),
            "images_with_near_duplicate_leads": sum(
                1 for r in readable_records if r["inferred"]["near_duplicate_leads"]
            ),
            "existing_dataset_near_matches": sum(
                1 for r in readable_records if r["inferred"]["existing_dataset_near_matches"]
            ),
        },
        "verified_format_counts": dict(Counter(r["verified"]["pillow_format"] for r in readable_records)),
        "verified_folder_counts": dict(Counter(r["verified"]["source_folder"] for r in records)),
        "provisional_denomination_distribution": dict(
            Counter(r["inferred"]["fields"]["denomination"] for r in readable_records)
        ),
        "provisional_side_distribution": dict(
            Counter(r["inferred"]["fields"]["side"] for r in readable_records)
        ),
        "provisional_series_distribution": dict(
            Counter(r["inferred"]["fields"]["series"] for r in readable_records)
        ),
        "provisional_quality_distribution": dict(
            Counter(r["inferred"]["fields"]["image_quality"] for r in readable_records)
        ),
        "uncertainty_distribution": dict(
            Counter(r["inferred"]["uncertainty"] for r in records)
        ),
        "provisional_session_count": len(org_plan["sessions"]),
        "provisional_physical_note_groups": len({
            r["inferred"]["provisional_physical_id"]
            for r in readable_records
            if r["inferred"]["provisional_physical_id"]
        }),
        "near_duplicate_pairs_sample": near_dup_pairs[:30],
        "organization_plan": org_plan,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(output_dir / "self-captured-proposals.json", review_items)
    write_json_atomic(output_dir / "self-captured-summary.json", summary)
    write_json_atomic(output_dir / "self-captured-organization-plan.json", org_plan)
    return summary


def reconcile_source_paths(source_root: Path, output_dir: Path) -> dict[str, Any]:
    """Reconcile moved source photographs by exact SHA-256 without modifying originals or losing human decisions.

    If original photographs were reorganized into subfolders after initial analysis, this locates
    moved files via read-only SHA-256 matching, refreshes folder-derived provisional hints using
    already-cached ML/OCR/color/quality signals (zero model re-inference), updates duplicate lead
    references, and migrates any matching keys in `self-captured-decisions.json`.
    """
    source_root = source_root.resolve(strict=True)
    catalog_path = output_dir / "self-captured-proposals.json"
    if not catalog_path.is_file():
        return {"reconciled": 0, "migrated_decisions": 0, "missing": 0}

    items: list[dict[str, Any]] = json.loads(catalog_path.read_text(encoding="utf-8"))
    missing_indices = [
        idx for idx, item in enumerate(items)
        if not (source_root / item["path"]).is_file()
    ]
    if not missing_indices:
        return {"reconciled": 0, "migrated_decisions": 0, "missing": 0}

    # Hash only disk files not already accounted for by existing catalog paths
    matched_disk_rels = {
        item["path"] for idx, item in enumerate(items) if idx not in set(missing_indices)
    }
    unmatched_by_sha: dict[str, list[str]] = defaultdict(list)
    for disk_path in sorted(source_root.rglob("*")):
        if not disk_path.is_file() or disk_path.name == ".DS_Store" or disk_path.name.startswith("._"):
            continue
        rel_str = str(disk_path.relative_to(source_root))
        if rel_str in matched_disk_rels:
            continue
        with disk_path.open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        unmatched_by_sha[sha].append(rel_str)

    renamed: dict[str, str] = {}
    still_missing = 0
    for idx in missing_indices:
        item = items[idx]
        sha = item["sha256"]
        candidates = unmatched_by_sha.get(sha, [])
        if not candidates:
            still_missing += 1
            continue
        new_rel = candidates.pop(0)
        old_rel = item["path"]
        renamed[old_rel] = new_rel

        rel_obj = Path(new_rel)
        raw_folder, folder_hint = _parse_folder_hint(rel_obj)
        item["path"] = new_rel
        verified = item.get("verified", {})
        verified["relative_path"] = new_rel
        verified["filename"] = rel_obj.name
        verified["source_folder"] = raw_folder
        verified["folder_hint"] = folder_hint

        # Refresh provisional fields from already-stored signals (never auto-approves)
        inf = item.get("inferred_signals", {})
        ml_info = inf.get("ml_signal") or {"label": "unknown", "confidence": 0.0, "agreement": False, "votes": {}}
        ocr_info = inf.get("ocr_signal") or {
            "text_snippet": "", "denominations": [], "side_hint": "unknown", "series_hint": "unknown", "rbi_cue": False
        }
        color_info = inf.get("color_signal") or {"palette": "unknown", "candidate_denominations": []}
        prev_quality = item.get("fields", {}).get("image_quality", "unknown")
        quality_info = {"provisional_quality": prev_quality}

        new_fields, new_reasons, new_uncertainty = _infer_provisional_fields(
            folder_hint=folder_hint,
            ml_info=ml_info,
            ocr_info=ocr_info,
            color_info=color_info,
            quality_info=quality_info,
        )
        item["uncertainty"] = new_uncertainty
        item["uncertainty_reasons"] = new_reasons
        item["priority"] = idx + 1 if new_uncertainty == "high" else None
        inf["denomination_source"] = new_fields["denomination_source"]
        item["fields"].update({
            "denomination": new_fields["denomination"] if new_fields["denomination"] in VALID_LABELS else "background",
            "provisional_denomination_raw": new_fields["denomination"],
            "series": new_fields["series"],
            "legal_tender": new_fields["legal_tender"],
            "circulation": new_fields["circulation"],
            "side": new_fields["side"],
        })
        has_dups = bool(verified.get("exact_duplicate_peers") or item.get("duplicate_leads"))
        if not verified.get("readable", True):
            item["recommendation"] = "reject"
        elif has_dups:
            item["recommendation"] = "possible_duplicate"
        elif new_uncertainty == "high" or new_fields["denomination"] == "uncertain":
            item["recommendation"] = "uncertain"
        else:
            item["recommendation"] = "confirm"

    if not renamed:
        return {"reconciled": 0, "migrated_decisions": 0, "missing": still_missing}

    # Update cross-references in duplicate leads and exact duplicate peers
    for item in items:
        v = item.get("verified", {})
        if v.get("exact_duplicate_peers"):
            v["exact_duplicate_peers"] = [renamed.get(p, p) for p in v["exact_duplicate_peers"]]
        if item.get("duplicate_leads"):
            updated_leads = []
            for lead in item["duplicate_leads"]:
                peer_path, sep, suffix = lead.partition(" (")
                mapped = renamed.get(peer_path, peer_path)
                updated_leads.append(f"{mapped}{sep}{suffix}" if sep else mapped)
            item["duplicate_leads"] = updated_leads

    write_json_atomic(catalog_path, items)

    # Refresh summary file if present so folder/distribution stats match disk
    summary_path = output_dir / "self-captured-summary.json"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["reconciled_utc"] = datetime.now(tz=timezone.utc).isoformat()
        summary["verified_folder_counts"] = dict(Counter(i["verified"]["source_folder"] for i in items))
        summary["provisional_denomination_distribution"] = dict(
            Counter(i["fields"].get("provisional_denomination_raw", i["fields"]["denomination"]) for i in items if i["verified"].get("readable"))
        )
        summary["uncertainty_distribution"] = dict(Counter(i["uncertainty"] for i in items))
        if summary.get("near_duplicate_pairs_sample"):
            for pair in summary["near_duplicate_pairs_sample"]:
                pair["path_a"] = renamed.get(pair["path_a"], pair["path_a"])
                pair["path_b"] = renamed.get(pair["path_b"], pair["path_b"])
        write_json_atomic(summary_path, summary)

    # Preserve and migrate any human decisions whose key referenced a moved path
    migrated_decisions = 0
    decisions_path = output_dir / "self-captured-decisions.json"
    if decisions_path.is_file():
        state = json.loads(decisions_path.read_text(encoding="utf-8"))
        old_decisions: dict[str, Any] = state.get("decisions", {})
        new_decisions: dict[str, Any] = {}
        key_remap: dict[str, str] = {}
        for key, val in old_decisions.items():
            sha, sep, old_rel = key.partition(":")
            if sep and old_rel in renamed:
                new_key = f"{sha}:{renamed[old_rel]}"
                new_decisions[new_key] = val
                key_remap[key] = new_key
                migrated_decisions += 1
            else:
                new_decisions[key] = val
        if migrated_decisions:
            state["decisions"] = new_decisions
            if state.get("undo") and isinstance(state["undo"], dict):
                if "key" in state["undo"] and state["undo"]["key"] in key_remap:
                    state["undo"]["key"] = key_remap[state["undo"]["key"]]
                if "changes" in state["undo"] and isinstance(state["undo"]["changes"], dict):
                    state["undo"]["changes"] = {
                        key_remap.get(k, k): v for k, v in state["undo"]["changes"].items()
                    }
            if state.get("undo_stack"):
                for entry in state["undo_stack"]:
                    if isinstance(entry, dict) and isinstance(entry.get("changes"), dict):
                        entry["changes"] = {
                            key_remap.get(k, k): v for k, v in entry["changes"].items()
                        }
            write_json_atomic(decisions_path, state)

    return {"reconciled": len(renamed), "migrated_decisions": migrated_decisions, "missing": still_missing}


class SelfCapturedReview:
    """Isolated assisted review state for self-captured photographs (never mutates originals)."""

    MAX_UNDO_STEPS = 50

    def __init__(self, source_root: Path, items: list[dict[str, Any]], state_path: Path):
        self.source_root = source_root.resolve(strict=True)
        self.items = items
        self.state_path = state_path
        self.lock = Lock()
        raw_state = (
            json.loads(state_path.read_text(encoding="utf-8"))
            if state_path.exists()
            else {}
        )
        # Backward-compatible state normalization (supports legacy single `undo` + new `undo_stack` & `position`)
        undo_stack = list(raw_state.get("undo_stack", []))
        if not undo_stack and raw_state.get("undo"):
            legacy = raw_state["undo"]
            if "key" in legacy:
                undo_stack.append({"changes": {legacy["key"]: legacy["previous"]}, "position": raw_state.get("position", 0)})
            elif "changes" in legacy:
                undo_stack.append(legacy)
        self.state = {
            "decisions": dict(raw_state.get("decisions", {})),
            "position": int(raw_state.get("position", 0)),
            "last_reviewed_index": raw_state.get("last_reviewed_index"),
            "last_saved_utc": raw_state.get("last_saved_utc"),
            "undo": undo_stack[-1] if undo_stack else None,
            "undo_stack": undo_stack[-self.MAX_UNDO_STEPS :],
        }

    def item(self, index: int) -> dict[str, Any]:
        if not 0 <= index < len(self.items):
            raise ValueError("Self-captured review image not found")
        return self.items[index]

    @staticmethod
    def key(item: dict[str, Any]) -> str:
        return item["sha256"] + ":" + item["path"]

    def _verify_source_hash(self, item: dict[str, Any]) -> None:
        target = safe_source_path(self.source_root, item["path"])
        with target.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != item["sha256"]:
                raise ValueError("Source photograph hash changed since audit")

    def _comparison_groups(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Build structured suspected-duplicate pairs and provisional physical-note groups for side-by-side UI."""
        index_by_path = {item["path"]: idx for idx, item in enumerate(self.items)}
        seen_pairs: set[tuple[int, int]] = set()
        dup_pairs: list[dict[str, Any]] = []
        for idx, item in enumerate(self.items):
            for peer in item.get("verified", {}).get("exact_duplicate_peers", []):
                other = index_by_path.get(peer)
                if other is not None and (pair := (min(idx, other), max(idx, other))) not in seen_pairs:
                    seen_pairs.add(pair)
                    dup_pairs.append({"index_a": pair[0], "index_b": pair[1], "kind": "exact_sha256", "detail": "Exact SHA-256 match"})
            for lead in item.get("duplicate_leads", []):
                peer_path = lead.split(" (")[0]
                other = index_by_path.get(peer_path)
                if other is not None and (pair := (min(idx, other), max(idx, other))) not in seen_pairs:
                    seen_pairs.add(pair)
                    dup_pairs.append({"index_a": pair[0], "index_b": pair[1], "kind": "near_duplicate", "detail": lead})

        by_note: dict[str, list[int]] = defaultdict(list)
        for idx, item in enumerate(self.items):
            review = self.state["decisions"].get(self.key(item))
            nid = (review.get("physical_id") if review else None) or item.get("fields", {}).get("physical_id", "")
            if nid:
                by_note[nid].append(idx)
        note_groups = [
            {"group_id": nid, "indices": idxs, "count": len(idxs)}
            for nid, idxs in sorted(by_note.items())
            if len(idxs) > 1
        ]
        return dup_pairs, note_groups

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            decisions = self.state["decisions"]
            item_keys = {self.key(item): idx for idx, item in enumerate(self.items)}
            matched_decisions = {k: v for k, v in decisions.items() if k in item_keys}
            action_counts = Counter(row["action"] for row in matched_decisions.values())
            confirmed_by_denom = Counter(
                row["denomination"]
                for row in matched_decisions.values()
                if row.get("action") == "confirm"
            )
            dup_pairs, note_groups = self._comparison_groups()
            last_idx = self.state.get("last_reviewed_index")
            if last_idx is None and matched_decisions:
                last_key = next(reversed(matched_decisions))
                last_idx = item_keys.get(last_key)
            return {
                "source_root": str(self.source_root),
                "supported_denominations": list(ACTIVE_LABELS),
                "items": [{**item, "review": decisions.get(self.key(item))} for item in self.items],
                "reviewed_count": len(matched_decisions),
                "pending_count": len(self.items) - len(matched_decisions),
                "total_count": len(self.items),
                "action_counts": dict(action_counts),
                "confirmed_by_denomination": {lbl: confirmed_by_denom.get(lbl, 0) for lbl in ACTIVE_LABELS},
                "position": self.state["position"],
                "last_reviewed_index": last_idx,
                "last_saved_utc": self.state.get("last_saved_utc"),
                "can_undo": bool(self.state["undo_stack"]),
                "undo_depth": len(self.state["undo_stack"]),
                "exact_duplicate_count": sum(1 for p in dup_pairs if p["kind"] == "exact_sha256"),
                "duplicate_pairs": dup_pairs,
                "note_groups": note_groups,
            }

    def set_position(self, index: int) -> None:
        self.item(index)
        with self.lock:
            if self.state["position"] != index:
                next_state = {**self.state, "position": index}
                write_json_atomic(self.state_path, next_state)
                self.state = next_state

    def decide(self, index: int, decision: SelfCapturedDecision) -> None:
        item = self.item(index)
        self._verify_source_hash(item)
        with self.lock:
            key = self.key(item)
            decisions = self.state["decisions"]
            entry = {"changes": {key: decisions.get(key)}, "position": index}
            undo_stack = [*self.state["undo_stack"], entry][-self.MAX_UNDO_STEPS :]
            next_state = {
                "decisions": {**decisions, key: decision.model_dump()},
                "position": index,
                "last_reviewed_index": index,
                "last_saved_utc": datetime.now(tz=timezone.utc).isoformat(),
                "undo": undo_stack[-1],
                "undo_stack": undo_stack,
            }
            write_json_atomic(self.state_path, next_state)
            self.state = next_state

    def bulk_decide(self, bulk: SelfCapturedBulkDecision) -> None:
        selected = [(idx, self.item(idx)) for idx in bulk.indices]
        for _, item in selected:
            self._verify_source_hash(item)

        with self.lock:
            decisions = dict(self.state["decisions"])
            previous_map: dict[str, Any] = {}
            updates: dict[str, dict[str, Any]] = {}
            for idx, item in selected:
                key = self.key(item)
                prev = decisions.get(key)
                previous_map[key] = prev
                # Preserve existing human-saved metadata or unknown/empty defaults;
                # NEVER silently auto-copy unverified provisional fields!
                base = dict(prev) if prev else {
                    "action": bulk.action,
                    "denomination": "uncertain",
                    "series": "unknown",
                    "legal_tender": "unknown",
                    "circulation": "unknown",
                    "side": "unknown",
                    "physical_id": "",
                    "session_id": "",
                    "image_quality": "unknown",
                    "quality_flags": [],
                    "partition": "unassigned",
                    "notes": "",
                }
                base["action"] = bulk.action
                for field_name, field_val in bulk.apply_fields.items():
                    base[field_name] = field_val
                validated = SelfCapturedDecision.model_validate(base)
                updates[key] = validated.model_dump()

            decisions.update(updates)
            entry = {"changes": previous_map, "position": bulk.indices[0]}
            undo_stack = [*self.state["undo_stack"], entry][-self.MAX_UNDO_STEPS :]
            next_state = {
                "decisions": decisions,
                "position": bulk.indices[0],
                "last_reviewed_index": bulk.indices[-1],
                "last_saved_utc": datetime.now(tz=timezone.utc).isoformat(),
                "undo": undo_stack[-1],
                "undo_stack": undo_stack,
            }
            write_json_atomic(self.state_path, next_state)
            self.state = next_state

    def undo(self) -> int | None:
        with self.lock:
            if not self.state["undo_stack"]:
                return None
            undo_stack = list(self.state["undo_stack"])
            change = undo_stack.pop()
            decisions = dict(self.state["decisions"])
            for key, prev in change["changes"].items():
                if prev is None:
                    decisions.pop(key, None)
                else:
                    decisions[key] = prev
            pos = int(change.get("position", self.state["position"]))
            next_state = {
                "decisions": decisions,
                "position": pos,
                "last_reviewed_index": self.state.get("last_reviewed_index"),
                "last_saved_utc": datetime.now(tz=timezone.utc).isoformat(),
                "undo": undo_stack[-1] if undo_stack else None,
                "undo_stack": undo_stack,
            }
            write_json_atomic(self.state_path, next_state)
            self.state = next_state
            return pos


def load_self_captured_review(source_root: Path, output_dir: Path) -> SelfCapturedReview | None:
    catalog = output_dir / "self-captured-proposals.json"
    if not catalog.exists():
        return None
    reconcile_source_paths(source_root, output_dir)
    items = json.loads(catalog.read_text(encoding="utf-8"))
    return SelfCapturedReview(source_root, items, output_dir / "self-captured-decisions.json")


def create_self_captured_app(review: SelfCapturedReview):
    """Standalone local-only FastAPI app for assisted self-captured currency review."""
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import FileResponse, JSONResponse, Response

    ui = Path(__file__).with_name("currency_self_captured.html")
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def restrict_host(request: Request, call_next):
        host = request.headers.get("host", "")
        origin = request.headers.get("origin")
        if not re.fullmatch(r"(?:127\.0\.0\.1|localhost)(?::[0-9]+)?", host) or (
            origin is not None and origin != f"http://{host}"
        ):
            return JSONResponse({"detail": "Local review only"}, status_code=403)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.get("/")
    @app.get("/self-captured")
    def index():
        return FileResponse(ui, media_type="text/html")

    @app.get("/self-captured/queue")
    def queue():
        return review.snapshot()

    @app.get("/self-captured/image/{index}")
    def image(index: int, thumb: bool = False, rotate: int = 0):
        if rotate % 360 not in VALID_ROTATIONS:
            raise HTTPException(400, "Rotation must be 0, 90, 180, or 270 degrees")
        try:
            item = review.item(index)
            path = safe_source_path(review.source_root, item["path"])
            return Response(render_browser_jpeg(path, thumb=thumb, rotate=rotate), media_type="image/jpeg")
        except (OSError, ValueError) as exc:
            raise HTTPException(404, "Review image unavailable") from exc

    @app.put("/self-captured/decision/{index}")
    def decide(index: int, decision: SelfCapturedDecision):
        try:
            review.decide(index, decision)
        except ValueError as exc:
            msg = str(exc)
            raise HTTPException(404 if "not found" in msg else 409, msg) from exc
        return review.snapshot()

    @app.post("/self-captured/bulk-decision")
    def bulk_decide(bulk: SelfCapturedBulkDecision):
        from pydantic import ValidationError

        try:
            review.bulk_decide(bulk)
        except ValidationError as exc:
            raise HTTPException(422, str(exc.errors()[0]["msg"])) from exc
        except ValueError as exc:
            msg = str(exc)
            status = 404 if "not found" in msg else 409 if "hash" in msg else 422
            raise HTTPException(status, msg) from exc
        return review.snapshot()

    @app.put("/self-captured/position/{index}", status_code=204)
    def set_position(index: int):
        try:
            review.set_position(index)
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.post("/self-captured/undo")
    def undo():
        position = review.undo()
        return {**review.snapshot(), "position": position}

    return app


def pick_available_port(preferred: int = 8766, *, host: str = "127.0.0.1", max_attempts: int = 30) -> int:
    """Return `preferred` if free on localhost, otherwise the next available port in range."""
    for candidate in range(preferred, preferred + max_attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((host, candidate))
                return candidate
            except OSError:
                continue
    raise OSError(f"No free localhost port found in range {preferred}..{preferred + max_attempts - 1}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_analyze = sub.add_parser("analyze", help="Analyze self-captured folder read-only and generate provisional catalog")
    p_analyze.add_argument("--source", type=Path, required=True)
    p_analyze.add_argument("--models-dir", type=Path, required=True)
    p_analyze.add_argument("--existing-dataset-dir", type=Path, required=True)
    p_analyze.add_argument("--output-dir", type=Path, required=True)

    p_sync = sub.add_parser("sync", help="Reconcile moved source photographs by SHA-256 without modifying originals")
    p_sync.add_argument("--source", type=Path, required=True)
    p_sync.add_argument("--review-dir", type=Path, required=True)

    p_serve = sub.add_parser("serve", help="Launch local browser assisted review UI for self-captured photos")
    p_serve.add_argument("--source", type=Path, required=True)
    p_serve.add_argument("--review-dir", type=Path, required=True)
    p_serve.add_argument("--port", type=int, default=8766)

    args = parser.parse_args()
    if args.command == "analyze":
        summary = analyze_self_captured(
            args.source,
            models_dir=args.models_dir,
            existing_dataset_dir=args.existing_dataset_dir,
            output_dir=args.output_dir,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    elif args.command == "sync":
        result = reconcile_source_paths(args.source, args.review_dir)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    elif args.command == "serve":
        import uvicorn

        review = load_self_captured_review(args.source, args.review_dir)
        if review is None:
            raise SystemExit(f"Catalog not found in {args.review_dir}. Run `analyze` first.")
        port = pick_available_port(args.port, host="127.0.0.1")
        if port != args.port:
            print(f"Port {args.port} is already in use; using free local port {port} instead.")
        print(f"Assisted Currency Review UI ready at: http://127.0.0.1:{port}/self-captured")
        uvicorn.run(create_self_captured_app(review), host="127.0.0.1", port=port)


if __name__ == "__main__":
    main()
