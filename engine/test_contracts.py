import base64
import unittest
from io import BytesIO

from contracts import PREFIX, InputError, decode_photo, settings_from
from PIL import Image


class WireContract(unittest.TestCase):
    def test_exact_integer_settings(self):
        settings = {"age": 52, "fullness": -30, "definition": 100, "hydration": 0,
                    "hairLength": 50, "lighting": 50, "hairStyle": "original", "lens": "85mm"}
        self.assertEqual(settings_from(settings), settings)
        for invalid in (True, 17, "52", 81):
            with self.subTest(invalid=invalid), self.assertRaises(InputError):
                settings_from({**settings, "age": invalid})

    def test_canonical_jpeg(self):
        with BytesIO() as target:
            Image.new("RGB", (80, 100)).save(target, format="JPEG")
            encoded = base64.b64encode(target.getvalue()).decode()
        with decode_photo(PREFIX + encoded) as image:
            self.assertEqual(image.size, (80, 100))
        with self.assertRaises(InputError):
            decode_photo(PREFIX + "not base64")
        with self.assertRaises(InputError):
            decode_photo(PREFIX + "A" * 1_000_000)


if __name__ == "__main__":
    unittest.main()
