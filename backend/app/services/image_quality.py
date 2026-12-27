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
    clipped_white_ratio: float = 0.0
    severely_overexposed: bool = False
    severely_underexposed: bool = False
    severely_blurry: bool = False

    def guidance(self, language: Language) -> str | None:
        return {"en": self.guidance_en, "hi": self.guidance_hi, "ta": self.guidance_ta}.get(language, self.guidance_en)

    def to_structured_guidance(self, language: Language = "en", *, task: str = "general") -> dict:
        """Expose machine-readable camera guidance metadata for frontend speech/haptics/auto-capture (Phase A6)."""
        directions: list[str] = []
        if self.obstructed_lens:
            directions.append("uncover_lens")
        if self.too_dark:
            directions.append("improve_lighting")
        if self.blurry:
            directions.append("hold_steady")
        if self.glare_detected or self.too_bright:
            directions.append("reduce_glare")
        if self.framing_issue == "too_close":
            directions.append("move_farther")
        elif self.framing_issue == "too_far":
            directions.append("move_closer")
        for side in self.edge_cutoff_sides:
            if side == "left":
                directions.append("move_left")
            elif side == "right":
                directions.append("move_right")
            elif side == "top":
                directions.append("tilt_up")
            elif side == "bottom":
                directions.append("tilt_down")

        # Weighted measurable quality score in [0.0, 1.0] (never claims metric distance).
        score = 1.0
        if self.obstructed_lens:
            score -= 0.75
        if self.too_dark:
            score -= 0.50
        if self.blurry:
            score -= 0.40
        if self.glare_detected:
            score -= 0.30
        if self.severely_overexposed:
            score -= 0.65
        elif self.too_bright:
            score -= 0.25
        if self.framing_issue is not None:
            score -= 0.20
        score = round(max(0.0, min(1.0, score)), 2)

        capture_ready = not (
            self.obstructed_lens
            or self.too_dark
            or self.severely_overexposed
            or self.blurry
            or (task == "ocr" and (self.glare_detected or self.too_bright))
        )
        object_resolution_ok = self.framing_issue != "too_far" and not self.blurry
        partial_visibility = bool(self.edge_cutoff_sides) or self.framing_issue == "too_close"
        text_cutoff_risk = partial_visibility or (task == "ocr" and self.framing_issue == "too_far")

        if self.obstructed_lens or self.too_dark or self.severely_overexposed:
            haptic = "warning"
        elif not capture_ready or partial_visibility or self.glare_detected or self.too_bright:
            haptic = "adjust"
        else:
            haptic = "ready"

        spoken = self.guidance(language)
        if spoken is None and capture_ready:
            if task == "ocr":
                spoken = {
                    "en": "The image is clear enough to read.",
                    "hi": "तस्वीर पढ़ने के लिए पर्याप्त साफ़ है।",
                    "ta": "படம் படிக்கப் போதுமான அளவு தெளிவாக உள்ளது.",
                }.get(language, "The image is clear enough to read.")
            else:
                spoken = {
                    "en": "Camera view looks clear and ready.",
                    "hi": "कैमरा दृश्य स्पष्ट और तैयार है।",
                    "ta": "கேமரா காட்சி தெளிவாகவும் தயாராகவும் உள்ளது.",
                }.get(language, "Camera view looks clear and ready.")

        return {
            "capture_ready": capture_ready,
            "quality_score": score,
            "issues": list(self.warnings),
            "directions": list(dict.fromkeys(directions)),
            "object_resolution_ok": object_resolution_ok,
            "partial_visibility": partial_visibility,
            "text_cutoff_risk": text_cutoff_risk,
            "spoken_guidance": spoken,
            "recommended_haptic": haptic,
            "metrics": {
                "mean_brightness": self.mean_brightness,
                "laplacian_variance": self.laplacian_variance,
                "glare_ratio": self.glare_ratio,
                "dark_pixel_ratio": self.dark_pixel_ratio,
            },
        }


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
    clipped_white_ratio = float((gray >= 250).mean())
    gray_std = float(gray.std())
    dynamic_range = float(np.percentile(gray, 99) - np.percentile(gray, 1))
    full_range = float(gray.max()) - float(gray.min())
    # Specular glare: near-white pixels with very low saturation
    glare_mask = (hsv[:, :, 2] > 246) & (hsv[:, :, 1] < 22)
    glare_ratio = float(glare_mask.mean())

    # High-contrast documents (white paper with crisp text) or glowing dark-mode screens
    # have strong Laplacian sharpness and wide intensity range — never mistake them for clipped frames.
    high_contrast_content = lap_var > 150.0 and (dynamic_range > 90.0 or full_range > 120.0)

    severely_overexposed = (
        (mean_brightness >= 246.0 and lap_var < 12.0 and gray_std < 12.0)
        or (clipped_white_ratio >= 0.90 and lap_var < 10.0 and dynamic_range < 25.0)
    )
    severely_underexposed = (
        (mean_brightness < 22.0 and lap_var < 15.0 and gray_std < 15.0)
        or (dark_ratio >= 0.95 and dynamic_range < 25.0)
    )
    severely_blurry = (
        lap_var < 3.5
        and gray_std < 22.0
        and not severely_underexposed
        and not severely_overexposed
    )

    too_dark = (mean_brightness < 35.0 and not high_contrast_content) or severely_underexposed
    too_bright = (mean_brightness > 238.0 and not high_contrast_content) or severely_overexposed
    blurry = lap_var < 35.0 and not too_dark and not severely_overexposed
    glare_detected = glare_ratio > 0.16 and not too_bright and (mean_brightness < 225.0)
    # Obstructed lens: >= 45% very dark contiguous area with low texture variance
    obstructed = (
        (dark_ratio >= 0.45 and lap_var < 25.0 and not too_dark)
        or (mean_brightness < 18.0 and not high_contrast_content)
    )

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
    elif severely_overexposed or too_bright:
        g_en = "The image is too bright or overexposed. Please move away from direct light or tilt the camera slightly and try again."
        g_hi = "तस्वीर बहुत अधिक उजली या ओवरएक्सपोज़्ड है। कृपया सीधी रोशनी से थोड़ा दूर हटें या कैमरा हल्का झुकाकर दोबारा कोशिश करें।"
        g_ta = "படம் மிகவும் பிரகாசமாக உள்ளது. தயவுசெய்து நேரடி வெளிச்சத்திலிருந்து சற்று விலகி அல்லது கேமராவை சிறிது சாய்த்து மீண்டும் முயற்சிக்கவும்."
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
    elif framing_issue == "edge_left":
        g_en = "The object is partially outside the left edge. Please move the camera slightly to the left."
        g_hi = "वस्तु बाएँ किनारे पर कटी हुई है। कृपया कैमरा थोड़ा बाईं ओर करें।"
        g_ta = "பொருள் இடது விளிம்பில் பகுதியாக உள்ளது. கேமராவைச் சற்று இடதுபுறம் நகர்த்தவும்."
    elif framing_issue == "edge_right":
        g_en = "The object is partially outside the right edge. Please move the camera slightly to the right."
        g_hi = "वस्तु दाएँ किनारे पर कटी हुई है। कृपया कैमरा थोड़ा दाईं ओर करें।"
        g_ta = "பொருள் வலது விளிம்பில் பகுதியாக உள்ளது. கேமராவைச் சற்று வலதுபுறம் நகர்த்தவும்."
    elif framing_issue == "edge_top":
        g_en = "The object is partially outside the top edge. Please tilt the camera slightly upwards."
        g_hi = "वस्तु ऊपर के किनारे पर कटी हुई है। कृपया कैमरा थोड़ा ऊपर की ओर झुकाएँ।"
        g_ta = "பொருள் மேல் விளிம்பில் பகுதியாக உள்ளது. கேமராவைச் சற்று மேல்நோக்கிச் சாய்க்கவும்."
    elif framing_issue == "edge_bottom":
        g_en = "The object is partially outside the bottom edge. Please tilt the camera slightly downwards."
        g_hi = "वस्तु नीचे के किनारे पर कटी हुई है। कृपया कैमरा थोड़ा नीचे की ओर झुकाएँ।"
        g_ta = "பொருள் கீழ் விளிம்பில் பகுதியாக உள்ளது. கேமராவைச் சற்று கீழ்நோக்கிச் சாய்க்கவும்."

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
        clipped_white_ratio=round(clipped_white_ratio, 3),
        severely_overexposed=severely_overexposed,
        severely_underexposed=severely_underexposed,
        severely_blurry=severely_blurry,
    )
