
import numpy as np
import io
import os
import base64
from PIL import Image

# Image Loader Helper
def decode_image(image_field):
    """Decode an image field from the dataset into a PIL Image."""
    if isinstance(image_field, np.ndarray):
        image_field = image_field.tolist()
    if isinstance(image_field, list) and len(image_field) > 0:
        image_field = image_field[0]

    if isinstance(image_field, dict) and "bytes" in image_field:
        return Image.open(io.BytesIO(image_field["bytes"])).convert("RGB")
    elif isinstance(image_field, bytes):
        return Image.open(io.BytesIO(image_field)).convert("RGB")
    elif isinstance(image_field, str):
        return Image.open(io.BytesIO(base64.b64decode(image_field))).convert("RGB")

    raise ValueError(f"Unsupported image format: {type(image_field)}")
