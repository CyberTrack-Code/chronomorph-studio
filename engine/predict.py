"""Replicate Cog entry point using the same licensed conditioning pipeline."""

import json
import os
from pathlib import Path as LocalPath
from tempfile import TemporaryDirectory

from cog import BasePredictor, Input, Path
from contracts import settings_from, validated_photo
from PIL import Image
from pipeline import Analyzer, Renderer, checked_assets

PRIMARY = Input(description="Primary photo")
SETTINGS = Input(description="Normalized studio settings")
OPTIONAL_ANGLE = Input(default=None)


class Predictor(BasePredictor):
    def setup(self):
        root = checked_assets()
        self.renderer = Renderer(root, Analyzer(root))
        self.output = None

    def predict(self, photo_1: Path = PRIMARY, settings_json: str = SETTINGS,
                photo_2: Path | None = OPTIONAL_ANGLE, photo_3: Path | None = OPTIONAL_ANGLE) -> Path:
        settings = settings_from(json.loads(settings_json))
        photos = []
        try:
            if self.output is not None:
                self.output.cleanup()
            self.output = TemporaryDirectory(prefix="chronomorph-", dir=os.environ.get("STUDIO_COG_TMP"))
            for photo in (photo_1, photo_2, photo_3):
                if photo is not None:
                    with Image.open(photo) as source:
                        photos.append(validated_photo(source))
            path = LocalPath(self.output.name) / "result.jpg"
            with self.renderer.render(photos, settings) as output:
                output.save(path, format="JPEG", quality=90)
            return Path(path)
        except Exception:
            if self.output is not None:
                self.output.cleanup()
                self.output = None
            raise
        finally:
            for photo in photos:
                photo.close()
