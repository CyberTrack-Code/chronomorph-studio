"""Validate the wire payload before decoding any image or invoking a model."""

import base64
import binascii
from io import BytesIO

from PIL import Image

PREFIX = "data:image/jpeg;base64,"
MAX_ENCODED = 1_000_000
SETTINGS = {
    "age": (18, 80), "fullness": (-30, 30), "definition": (0, 100),
    "hydration": (0, 100), "hairLength": (0, 100), "lighting": (0, 100),
    "hairStyle": ("original", "straight", "wavy", "curly"),
    "lens": ("35mm", "50mm", "85mm"),
}


class InputError(ValueError):
    """A render request or its subject failed validation."""


def settings_from(data):
    if type(data) is not dict or data.keys() != SETTINGS.keys():
        raise InputError("Invalid settings.")
    for key, values in SETTINGS.items():
        value = data[key]
        if isinstance(values[0], int):
            if type(value) is not int or not values[0] <= value <= values[1]:
                raise InputError("Setting out of bounds.")
        elif type(value) is not str or value not in values:
            raise InputError("Unknown setting value.")
    return data


def validated_photo(image):
    if (image.format != "JPEG" or not 1 <= image.width <= 1024 or
            not 1 <= image.height <= 1024 or min(image.size) < 64):
        raise InputError("Invalid canonical image.")
    return image.convert("RGB")


def decode_photo(data):
    if not isinstance(data, str) or len(data) > MAX_ENCODED or not data.startswith(PREFIX):
        raise InputError("Invalid image encoding.")
    try:
        with Image.open(BytesIO(base64.b64decode(data[len(PREFIX):], validate=True))) as image:
            return validated_photo(image)
    except (OSError, binascii.Error, Image.DecompressionBombError) as error:
        raise InputError("Invalid JPEG.") from error
