from dataclasses import replace
from io import BytesIO

import pytest
from PIL import Image, ImageDraw, ImageFilter

from backend.app.config import PreprocessingSettings, load_settings
from backend.app.services.image_validation import ImageValidationError, validate_and_load_image, validate_image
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


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP"])
def test_single_pass_validate_and_preprocess_avoids_second_open_and_survives_stream_close(fmt, monkeypatch):
    buf = BytesIO()
    Image.new("RGB", (120, 80), (90, 110, 130)).save(buf, format=fmt)
    payload = buf.getvalue()

    open_count = 0
    real_open = Image.open

    def counted_open(*args, **kwargs):
        nonlocal open_count
        open_count += 1
        return real_open(*args, **kwargs)

    monkeypatch.setattr(Image, "open", counted_open)
    stream = BytesIO(payload)
    info, decoded = validate_and_load_image(stream, 1024 * 1024)
    result = preprocess_image(stream, SETTINGS, decoded=decoded)
    stream.close()

    # Open 1 = header/dimension + verify(); Open 2 = single pixel load(); zero Open 3 in preprocess_image.
    assert open_count == 2
    assert info.format == fmt
    assert info.width == 120 and info.height == 80
    assert result.original.mode == "RGB"
    assert result.original.size == (120, 80)
    assert result.original.getpixel((10, 10)) is not None
    result.original.close()


@pytest.mark.parametrize("orientation,expected_size", [(3, (60, 30)), (6, (30, 60)), (8, (30, 60))])
def test_single_pass_exif_rotated_matches_standalone_preprocess(orientation, expected_size):
    src = Image.new("RGB", (60, 30), (100, 100, 100))
    src.putpixel((0, 0), (255, 0, 0))
    exif = src.getexif()
    exif[274] = orientation
    buf = BytesIO()
    src.save(buf, format="PNG", exif=exif)
    payload = buf.getvalue()

    s1 = BytesIO(payload)
    _, decoded = validate_and_load_image(s1, 1024 * 1024)
    single_pass = preprocess_image(s1, SETTINGS, decoded=decoded)
    s1.close()

    s2 = BytesIO(payload)
    standalone = preprocess_image(s2, SETTINGS)
    s2.close()

    assert single_pass.original.size == expected_size == standalone.original.size
    assert single_pass.original.tobytes() == standalone.original.tobytes()
    assert single_pass.quality == standalone.quality
    single_pass.original.close()
    standalone.original.close()


@pytest.mark.parametrize("mode", ["L", "RGBA", "P"])
def test_single_pass_converts_non_rgb_modes_and_resizes(mode):
    img = Image.new(mode, (160, 100))
    buf = BytesIO()
    img.save(buf, format="PNG")
    stream = BytesIO(buf.getvalue())
    settings = replace(SETTINGS, max_width=80, max_height=80)

    info, decoded = validate_and_load_image(stream, 1024 * 1024)
    result = preprocess_image(stream, settings, decoded=decoded)

    assert info.format == "PNG"
    assert result.original.mode == result.resized.mode == "RGB"
    assert result.original.size == (160, 100)
    assert result.resized.size == (80, 50)
    result.original.close()
    result.resized.close()


@pytest.mark.parametrize("payload,expected_status", [
    (b"", 422),
    (b"corrupt-bytes", 422),
    (encode(Image.new("RGB", (32, 32))).getvalue()[:24], 422),
])
def test_validate_and_load_rejects_malformed_inputs(payload, expected_status):
    with pytest.raises(ImageValidationError) as exc_info:
        validate_and_load_image(BytesIO(payload), 1024 * 1024)
    assert exc_info.value.status_code == expected_status


def test_validate_and_load_rejects_oversized_bytes_dimensions_format_and_bomb(monkeypatch):
    valid = encode(Image.new("RGB", (32, 32))).getvalue()
    with pytest.raises(ImageValidationError) as too_big:
        validate_and_load_image(BytesIO(valid), len(valid) - 1)
    assert too_big.value.status_code == 413

    too_wide = encode(Image.new("RGB", (4097, 8))).getvalue()
    with pytest.raises(ImageValidationError) as bad_dim:
        validate_and_load_image(BytesIO(too_wide), 10 * 1024 * 1024)
    assert bad_dim.value.status_code == 422

    gif_buf = BytesIO()
    Image.new("RGB", (16, 16)).save(gif_buf, format="GIF")
    with pytest.raises(ImageValidationError) as bad_fmt:
        validate_and_load_image(BytesIO(gif_buf.getvalue()), 1024 * 1024)
    assert bad_fmt.value.status_code == 415

    monkeypatch.setattr(Image, "open", lambda _f: (_ for _ in ()).throw(Image.DecompressionBombError("bomb")))
    with pytest.raises(ImageValidationError) as bomb:
        validate_and_load_image(BytesIO(valid), 1024 * 1024)
    assert bomb.value.status_code == 422


def test_trusted_image_context_preserves_lease_protection_after_single_pass():
    from backend.app.agent.image_context import TrustedImageContext

    stream = encode(Image.new("RGB", (64, 48), (120, 120, 120)))
    ctx = TrustedImageContext.from_upload(stream, load_settings())
    assert ctx.claim()
    held = ctx.acquire_image()
    ctx.close()
    assert not ctx.closed  # Lease still active; image must remain alive
    assert held.original.getpixel((0, 0)) == (120, 120, 120)
    ctx.release_image()
    assert ctx.closed


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP"])
def test_validate_image_preserves_open_caller_stream_for_subsequent_preprocess(fmt):
    buf = BytesIO()
    Image.new("RGB", (64, 48), (100, 120, 140)).save(buf, format=fmt)
    buf.seek(0)

    info = validate_image(buf, 1024 * 1024)
    assert info.format == fmt
    assert not buf.closed
    assert buf.tell() == 0

    prepared = preprocess_image(buf, SETTINGS)
    assert not buf.closed
    assert prepared.original.size == (64, 48)
    prepared.original.close()
