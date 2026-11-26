"""Replicate Cog contract for a separately approved private deployment."""
import json
from typing import Any
from uuid import UUID

from cog import BasePredictor, Input
from pipeline import Pipeline, RenderInput


class Predictor(BasePredictor):
    def setup(self):
        self.pipeline = Pipeline(cloud=True)

    def predict(self, request_id: str = Input(), photos_json: str = Input(), controls_json: str = Input()) -> Any:
        UUID(request_id)
        if len(photos_json) > 10_200_000 or len(controls_json) > 1024:
            raise ValueError("The prediction input exceeds the studio limit.")
        data = RenderInput.model_validate({"images": json.loads(photos_json), "controls": json.loads(controls_json)})
        return self.pipeline.run(data)
