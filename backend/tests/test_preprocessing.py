from dataclasses import replace
from io import BytesIO

import pytest
from PIL import Image, ImageDraw, ImageFilter

from backend.app.config import PreprocessingSettings
from backend.app.services.preprocessing import preprocess_image

SETTINGS = PreprocessingSettings(
    max_width=2048, max_height=2048, blur_threshold=100, dark_threshold=45, bright_threshold=215
)


def encode(image, **kwargs):
    buffer = BytesIO()
    image.save(buffer, format="PNG", **kwargs)
    return buffer


def test_resize_preserves_original_and_aspect_ratio():
    upload = encode(Image.new("L", (120, 60), 128))
    settings = replace(SETTINGS, max_width=80, max_height=30)

    result = preprocess_image(upload, settings)

    assert result.original.mode == result.resized.mode == "RGB"
    assert result.original.size == (120, 60)
    assert result.resized.size == (60, 30)
    assert upload.tell() == 0


def test_exif_orientation():
    image = Image.new("RGB", (40, 20))
    image.putpixel((0, 0), (255, 0, 0))
    exif = image.getexif()
    exif[274] = 6

    result = preprocess_image(encode(image, exif=exif), SETTINGS)

    assert result.original.size == result.resized.size == (20, 40)
    assert result.original.getpixel((19, 0)) == (255, 0, 0)


@pytest.fixture
def sharp_image():
    image = Image.new("L", (64, 64), 80)
    draw = ImageDraw.Draw(image)
    for x in range(0, 64, 16):
        draw.rectangle((x, 0, x + 7, 63), fill=180)
    return image


def test_valid_sharp_image(sharp_image):
    result = preprocess_image(encode(sharp_image), SETTINGS)

    assert result.resized.size == sharp_image.size
    assert result.quality.laplacian_variance >= SETTINGS.blur_threshold
    assert result.quality.mean_brightness == 130
    assert result.quality.warnings == []


def test_blurry_image(sharp_image):
    blurred = sharp_image.filter(ImageFilter.GaussianBlur(radius=3))
    result = preprocess_image(encode(blurred), SETTINGS)

    assert result.quality.laplacian_variance < SETTINGS.blur_threshold
    assert [warning.code for warning in result.quality.warnings] == ["blurry"]
    assert result.quality.warnings[0].message == "The image is blurry. Please hold your camera steady."


@pytest.mark.parametrize(("brightness", "code"), [(20, "too_dark"), (235, "too_bright")])
def test_brightness_warnings(brightness, code):
    upload = encode(Image.new("RGB", (32, 24), (brightness,) * 3))
    result = preprocess_image(upload, SETTINGS)

    assert result.quality.mean_brightness == brightness
    assert code in {warning.code for warning in result.quality.warnings}
