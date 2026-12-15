"""Try the preprocessing pipeline on one image from the command line.

Usage (from the backend/ folder):

    python try_preprocessing.py path/to/photo.jpg

It prints what each step did and saves `preprocessed.jpg` (resized) and
`preprocessed_contrast.jpg` (resized + CLAHE) next to this script, so you
can compare them with the original.
"""

import sys
from pathlib import Path

import cv2

from config import get_settings
from utils.preprocessing import ImageValidationError, prepare_image

if len(sys.argv) != 2:
    sys.exit("Usage: python try_preprocessing.py path/to/image")

settings = get_settings()
data = Path(sys.argv[1]).read_bytes()

try:
    plain = prepare_image(data, settings.max_upload_bytes, settings.max_image_side, contrast=False)
    enhanced = prepare_image(data, settings.max_upload_bytes, settings.max_image_side, contrast=True)
except ImageValidationError as error:
    sys.exit(f"Rejected ({error.status_code}): {error.message}")

height, width = plain.image.shape[:2]
print(f"Format:        {plain.image_format}")
print(f"Original size: {plain.original_width} x {plain.original_height}")
print(f"Processed:     {width} x {height}  (scale {plain.scale:.3f})")
print(f"Brightness spread (std) before CLAHE: {plain.image.std():.1f}, after: {enhanced.image.std():.1f}")

out = Path(__file__).resolve().parent
cv2.imwrite(str(out / "preprocessed.jpg"), plain.image)
cv2.imwrite(str(out / "preprocessed_contrast.jpg"), enhanced.image)
print("Saved preprocessed.jpg and preprocessed_contrast.jpg")
