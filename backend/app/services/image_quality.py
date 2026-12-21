"""Reusable measurable image-quality & camera-positioning guidance service (Phases L3 & L5).

Computes strictly measurable visual signals (brightness, Laplacian sharpness, specular glare,
lens obstruction, edge-cutoff framing, and relative bounding-box coverage) without ever
fabricating physical distance measurements from a monocular camera.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from ..language import Language
from ..schemas import DetectedObject


@dataclass(frozen=True)
class ImageQualityReport:
    mean_brightness: float
    laplacian_variance: float
    glare_ratio: float
    dark_pixel_ratio: float
    too_dark: bool
    too_bright: bool
    blurry: bool
    glare_detected: bool
    obstructed_lens: bool
    edge_cutoff_sides: tuple[str, ...]
    framing_issue: str | None  # "too_close" | "too_far" | "edge_left" | "edge_right" | "edge_top" | "edge_bottom" | None
    warnings: tuple[str, ...]
    guidance_en: str | None
    guidance_hi: str | None
    guidance_ta: str | None

    def guidance(self, language: Language) -> str | None:
        return {"en": self.guidance_en, "hi": self.guidance_hi, "ta": self.guidance_ta}.get(language, self.guidance_en)


def assess_image_quality(
    image: Image.Image,
    detections: list[DetectedObject] | None = None,
    *,
    mirrored: bool = False,
) -> ImageQualityReport:
    """Measure brightness, blur, glare, lens obstruction, and framing signals."""
    rgb = image.convert("RGB")
    work = rgb.copy()
    work.thumbnail((320, 320))
    arr = np.asarray(work)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)

    mean_brightness = float(gray.mean())
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    dark_ratio = float((gray < 28).mean())
    # Specular glare: near-white pixels with very low saturation
    glare_mask = (hsv[:, :, 2] > 246) & (hsv[:, :, 1] < 22)
    glare_ratio = float(glare_mask.mean())

    too_dark = mean_brightness < 35.0
    too_bright = mean_brightness > 238.0
    blurry = lap_var < 35.0 and not too_dark
    glare_detected = glare_ratio > 0.16 and not too_bright and (mean_brightness < 225.0)
    # Obstructed lens: >= 45% very dark contiguous area with low texture variance
    obstructed = (dark_ratio >= 0.45 and lap_var < 25.0 and not too_dark) or (mean_brightness < 18.0)

    # Check bounding-box framing when reliable non-person foreground objects exist.
    edge_sides: list[str] = []
    framing_issue: str | None = None
    w_orig, h_orig = rgb.size
    non_person = [d for d in (detections or []) if d.label != "person"]
    if non_person and w_orig > 0 and h_orig > 0:
        primary = max(
            non_person,
            key=lambda d: (d.bounding_box.x_max - d.bounding_box.x_min) * (d.bounding_box.y_max - d.bounding_box.y_min),
        )
        b = primary.bounding_box
        area_ratio = ((b.x_max - b.x_min) * (b.y_max - b.y_min)) / float(w_orig * h_orig)
        margin_x = w_orig * 0.025
        margin_y = h_orig * 0.025
        if b.x_min <= margin_x:
            edge_sides.append("right" if mirrored else "left")
        if b.x_max >= w_orig - margin_x:
            edge_sides.append("left" if mirrored else "right")
        if b.y_min <= margin_y:
            edge_sides.append("top")
        if b.y_max >= h_orig - margin_y:
            edge_sides.append("bottom")

        if area_ratio > 0.80:
            framing_issue = "too_close"
        elif area_ratio < 0.018:
            framing_issue = "too_far"
        elif edge_sides:
            framing_issue = f"edge_{edge_sides[0]}"

    warnings: list[str] = []
    if obstructed:
        warnings.append("obstructed_lens")
    if too_dark:
        warnings.append("too_dark")
    if blurry:
        warnings.append("blurry")
    if glare_detected:
        warnings.append("glare")
    if too_bright:
        warnings.append("too_bright")
    if framing_issue:
        warnings.append(framing_issue)

    # Pick the single highest-priority actionable camera guidance message.
    g_en = g_hi = g_ta = None
    if obstructed:
        g_en = "Part of the camera lens appears blocked or covered. Please keep your fingers clear of the lens."
        g_hi = "कैमरे का लेंस थोड़ा ढका हुआ लग रहा है। कृपया अपनी उँगलियाँ लेंस से हटाएँ।"
        g_ta = "கேமரா லென்ஸ் பகுதியாக மூடப்பட்டுள்ளது போல் தெரிகிறது. தயவுசெய்து விரல்களை லென்ஸிலிருந்து விலக்கவும்."
    elif too_dark:
        g_en = "Lighting is too dark. Please move towards better light and try again."
        g_hi = "रोशनी बहुत कम है। कृपया बेहतर रोशनी में आकर दोबारा कोशिश करें।"
        g_ta = "வெளிச்சம் மிகவும் குறைவாக உள்ளது. தயவுசெய்து வெளிச்சமான இடத்தில் மீண்டும் முயற்சிக்கவும்."
    elif blurry:
        g_en = "The image looks blurry. Please hold the camera steady for a moment."
        g_hi = "तस्वीर धुंधली लग रही है। कृपया कैमरे को थोड़ा स्थिर रखें।"
        g_ta = "படம் மங்கலாகத் தெரிகிறது. தயவுசெய்து கேமராவை சிறிது நேரம் நிலையாகப் பிடியுங்கள்."
    elif glare_detected:
        g_en = "There appears to be bright glare on the surface. Please tilt the object slightly to reduce reflection."
        g_hi = "सतह पर तेज़ चमक दिख रही है। चमक कम करने के लिए वस्तु को थोड़ा झुकाएँ।"
        g_ta = "மேற்பரப்பில் அதிக ஒளி பிரதிபலிப்பு தெரிகிறது. பொருளைச் சிறிது சாய்த்துப் பிடியுங்கள்."
    elif framing_issue == "too_close":
        g_en = "The object is very close to the camera. Please move it slightly farther away so the whole item fits in view."
        g_hi = "वस्तु कैमरे के बहुत पास है। कृपया इसे थोड़ा दूर ले जाएँ ताकि पूरी वस्तु दिख सके।"
        g_ta = "பொருள் கேமராவிற்கு மிகவும் அருகில் உள்ளது. முழுப் பொருளும் தெரிய சற்று தூரமாகப் பிடியுங்கள்."
    elif framing_issue == "too_far":
        g_en = "The object appears small in the frame. Please bring it slightly closer to the center."
        g_hi = "वस्तु फ्रेम में बहुत छोटी दिख रही है। कृपया इसे थोड़ा पास और बीच में लाएँ।"
        g_ta = "பொருள் மிகவும் சிறியதாகத் தெரிகிறது. அதை சற்று அருகில் மையத்திற்குக் கொண்டு வாருங்கள்."
    elif framing_issue in {"edge_left", "edge_right", "edge_top", "edge_bottom"}:
        g_en = "The object is partially outside the frame. Please move it slightly towards the center."
        g_hi = "वस्तु फ्रेम के किनारे पर कटी हुई है। कृपया इसे थोड़ा बीच में लाएँ।"
        g_ta = "பொருள் சட்டகத்தின் விளிம்பில் பகுதியாக வெளியே உள்ளது. அதை மையத்திற்கு நகர்த்தவும்."

    return ImageQualityReport(
        mean_brightness=round(mean_brightness, 1),
        laplacian_variance=round(lap_var, 1),
        glare_ratio=round(glare_ratio, 3),
        dark_pixel_ratio=round(dark_ratio, 3),
        too_dark=too_dark,
        too_bright=too_bright,
        blurry=blurry,
        glare_detected=glare_detected,
        obstructed_lens=obstructed,
        edge_cutoff_sides=tuple(edge_sides),
        framing_issue=framing_issue,
        warnings=tuple(warnings),
        guidance_en=g_en,
        guidance_hi=g_hi,
        guidance_ta=g_ta,
    )
