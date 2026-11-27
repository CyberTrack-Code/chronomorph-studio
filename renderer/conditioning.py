"""ChronoMorph v2 wire contract and deterministic conflict resolution."""
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Signed = Annotated[float, Field(ge=-1, le=1)]
Positive = Annotated[float, Field(ge=0, le=1)]
FIELDS = ("age", "elasticity", "fullness", "definition", "neck", "brow", "hairLength", "hairDensity",
          "silver", "facialHair", "hydration", "tan", "fatigue", "focal", "temperature", "grain")


class Controls(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    matrixVersion: Literal[2]
    age: Positive
    elasticity: Signed
    fullness: Signed
    definition: Signed
    neck: Signed
    brow: Signed
    hairLength: Positive
    hairDensity: Signed
    silver: Positive
    facialHair: Positive
    hydration: Signed
    tan: Signed
    fatigue: Signed
    focal: Positive
    temperature: Positive
    grain: Positive

    @model_validator(mode="after")
    def quantized(self):
        for name, ticks in (("hairLength",4),("facialHair",3),("focal",3),("temperature",42)):
            steps = getattr(self,name)*ticks
            if abs(steps-round(steps)) > 1e-8:
                raise ValueError(f"{name} must be on its canonical slider grid.")
        return self


def resolve(values: Controls) -> Controls:
    raw = values.model_dump()
    maturity = max(0, min(1, (18 + 67 * values.age - 55) / 30))
    raw["elasticity"] = min(values.elasticity, 1 - .65 * maturity)
    raw["hydration"] = min(values.hydration, 1 - .4 * maturity)
    if values.fullness > 0 and values.definition > 0:
        raw["definition"] = min(values.definition, 1 - .7 * values.fullness)
    demand = abs(raw["fullness"]) + abs(raw["definition"]) + .7 * abs(raw["neck"]) + .55 * abs(raw["brow"])
    factor = 1.85 / demand if demand > 1.85 else 1
    for field in ("fullness", "definition", "neck", "brow"):
        raw[field] *= factor
    return Controls.model_validate(raw)


def kelvin(values):
    return round(2800 + 4200 * values.temperature)


def focal_mm(values):
    return (24, 50, 85, 135)[round(values.focal * 3)]


def conditioning_windows(values, geometry_retry=False):
    return {
        "control_mode": [1, 3],
        "controlnet_conditioning_scale": [.68 + (.1 if geometry_retry else 0),
                                          .44 + (.10 if geometry_retry else 0) - .08 * abs(values.fullness)],
        "control_guidance_start": [0., 0.],
        "control_guidance_end": [.64 + (.09 if geometry_retry else 0), 1.]
    }


def targets(values):
    result = {key: getattr(values, key) for key in FIELDS}
    result["age"] = 18 + values.age * 67
    return result
