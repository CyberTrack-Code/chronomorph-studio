import json
import subprocess
import unittest
from pathlib import Path

from pydantic import ValidationError
from conditioning import Controls, FIELDS, conditioning_windows, focal_mm, kelvin, resolve

ROOT=Path(__file__).resolve().parents[1]


def baseline():
    return {**dict.fromkeys(FIELDS,0.),"matrixVersion":2,"age":.4,"hairLength":.5,"focal":2/3,"temperature":2/3}


class MatrixTests(unittest.TestCase):
    def test_finite_and_quantized_fields(self):
        for field in FIELDS:
            with self.assertRaises(ValidationError):
                Controls.model_validate({**baseline(),field:float("nan")})
            with self.assertRaises(ValidationError):
                Controls.model_validate({**baseline(),field:1.01})
        with self.assertRaises(ValidationError):
            Controls.model_validate({**baseline(),"focal":.5})
        with self.assertRaises(ValidationError):
            Controls.model_validate({**baseline(),"matrixVersion":1})

    def test_client_and_python_exact_order(self):
        source = (
            "const {budgets}=require('./tests/v2-fixtures.ts');"
            "const {defaults,normalize,resolveConditioning}=require('./lib/controls.ts');"
            "const raw=normalize({...defaults,...budgets});"
            "console.log(JSON.stringify({raw,...resolveConditioning(raw)}));"
        )
        answer = json.loads(subprocess.check_output(["node","--import","tsx","-e",source],cwd=ROOT))
        controls=resolve(Controls.model_validate(answer["raw"]))
        self.assertEqual(set(answer["effective"]),set(controls.model_dump()))
        for name,value in controls.model_dump().items():
            self.assertAlmostEqual(value,answer["effective"][name],places=12)
        self.assertEqual(focal_mm(controls),answer["focalMm"])
        self.assertEqual(kelvin(controls),answer["kelvin"])

    def test_union_windows_cover_retained_loop(self):
        data=Controls.model_validate(baseline())
        default=conditioning_windows(data)
        retry=conditioning_windows(data,True)
        self.assertEqual(default["control_mode"],[1,3])
        self.assertEqual(default["control_guidance_start"],[0.,0.])
        self.assertEqual(default["control_guidance_end"][1],1.)
        self.assertGreater(retry["control_guidance_end"][0],default["control_guidance_end"][0])
        self.assertGreater(retry["controlnet_conditioning_scale"][1],default["controlnet_conditioning_scale"][1])
