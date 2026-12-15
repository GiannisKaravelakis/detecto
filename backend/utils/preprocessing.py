"""Image validation and preprocessing.

The steps applied before inference are:

1. Validation: the bytes must be a non-empty JPEG or PNG, checked by the
   file signature (magic bytes), not only by the file name.
2. Decoding into an OpenCV BGR array (grayscale and RGBA are converted).
3. Resizing: very large images are scaled down so the longest side is at
   most ``max_side`` pixels. This keeps upload decoding and drawing fast.
   Bounding boxes are scaled back to the original resolution afterwards.
4. Optional contrast adjustment with CLAHE on the lightness channel, which
   helps with dark or low-contrast CCTV footage.

The model itself then letterboxes the frame to the inference size (640 px
by default) and normalizes pixel values to the 0-1 range.
"""

from __future__ import annotations

import base64
import binascii
from dataclasses import dataclass

import cv2
import numpy as np

JPEG_SIGNATURE = b"\xff\xd8\xff"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

ALLOWED_FORMATS = ("jpeg", "png")


class ImageValidationError(ValueError):
    """Raised when an uploaded image is missing, empty, too big or unsupported."""

    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


@dataclass
class PreparedImage:
    """An image ready for inference, plus what is needed to map boxes back."""

    image: np.ndarray  # BGR image passed to the model
    original_width: int
    original_height: int
    scale: float  # processed size / original size
    image_format: str


def detect_format(data: bytes) -> str | None:
    """Return 'jpeg' or 'png' based on the file signature, otherwise None."""
    if data.startswith(JPEG_SIGNATURE):
        return "jpeg"
    if data.startswith(PNG_SIGNATURE):
        return "png"
    return None


def decode_base64_image(value: str) -> bytes:
    """Decode a base64 string, with or without a ``data:image/...;base64,`` prefix."""
    if not value or not value.strip():
        raise ImageValidationError("The base64 image is empty.")
    payload = value.strip()
    if payload.startswith("data:"):
        _, _, payload = payload.partition(",")
    try:
        return base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ImageValidationError("The base64 image could not be decoded.") from exc


def validate_image_bytes(data: bytes | None, max_bytes: int) -> str:
    """Check that the bytes are a supported image and return its format."""
    if data is None:
        raise ImageValidationError("No image was provided. Send a file or a base64 image.")
    if len(data) == 0:
        raise ImageValidationError("The uploaded file is empty.")
    if len(data) > max_bytes:
        raise ImageValidationError(
            f"The image is too large ({len(data) / 1024 / 1024:.1f} MB). "
            f"The limit is {max_bytes / 1024 / 1024:.0f} MB.",
            status_code=413,
        )
    image_format = detect_format(data)
    if image_format is None:
        raise ImageValidationError(
            "Unsupported file format. Only JPEG and PNG images are accepted.",
            status_code=415,
        )
    return image_format


def decode_image(data: bytes) -> np.ndarray:
    """Decode image bytes into a 3-channel BGR array."""
    array = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_UNCHANGED)
    if image is None or image.size == 0:
        raise ImageValidationError("The image file is corrupted and could not be read.")
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


def resize_max_side(image: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    """Downscale so the longest side is at most ``max_side``. Never upscales."""
    height, width = image.shape[:2]
    longest = max(height, width)
    if max_side <= 0 or longest <= max_side:
        return image, 1.0
    scale = max_side / longest
    resized = cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
    return resized, scale


def enhance_contrast(image: np.ndarray, clip_limit: float = 2.0, grid: int = 8) -> np.ndarray:
    """Apply CLAHE to the L channel in LAB space, leaving colors unchanged."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lightness, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid, grid))
    return cv2.cvtColor(cv2.merge((clahe.apply(lightness), a, b)), cv2.COLOR_LAB2BGR)


def normalize(image: np.ndarray) -> np.ndarray:
    """Convert a BGR uint8 image to RGB float32 in the 0-1 range.

    Ultralytics performs this step internally, so the API does not call it.
    It is kept here for custom models (for example OpenCV DNN or ONNX).
    """
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def prepare_image(data: bytes, max_bytes: int, max_side: int, contrast: bool = False) -> PreparedImage:
    """Run the full preprocessing pipeline on raw upload bytes."""
    image_format = validate_image_bytes(data, max_bytes)
    image = decode_image(data)
    height, width = image.shape[:2]
    image, scale = resize_max_side(image, max_side)
    if contrast:
        image = enhance_contrast(image)
    return PreparedImage(image=image, original_width=width, original_height=height, scale=scale, image_format=image_format)


def encode_jpeg_base64(image: np.ndarray, quality: int = 85) -> str:
    """Encode a BGR image as a ``data:image/jpeg;base64,...`` string."""
    ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("Could not encode the annotated image.")
    return "data:image/jpeg;base64," + base64.b64encode(buffer.tobytes()).decode("ascii")
