"""Schema and offline model-output checks, independent of Qt and Lumerical."""
import json
from pathlib import Path
import subprocess
import sys
import unittest

from jsonschema import Draft202012Validator
from referencing import Registry, Resource

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from max_layout import constants as c, rf_defaults as rf


BAND = dict(wavelength_start_um=1.26, wavelength_stop_um=1.36)


def spec(kind, **params):
    return {"spec_version": 1, "components": [{"kind": kind, "id": "a", "params": params}]}


class SchemaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base = "https://schema.test/"
        registry = Registry()
        for path in (ROOT / "schema").rglob("*.schema.json"):
            schema = json.loads(path.read_text())
            Draft202012Validator.check_schema(schema)
            uri = base + path.relative_to(ROOT / "schema").as_posix()
            registry = registry.with_resource(uri, Resource.from_contents(schema))
        cls.split = Draft202012Validator({"$ref": base + "spec.schema.json"}, registry=registry)
        bundle = json.loads((ROOT / "schema/max-layout.bundle.json").read_text())
        Draft202012Validator.check_schema(bundle)
        cls.bundle = Draft202012Validator(bundle)

    def test_isolated_generation(self):
        subprocess.run([sys.executable, "-IS", str(ROOT / "scripts/generate_schema.py"),
                        "--check"], check=True)

    def test_all_defaults(self):
        for kind, params in c.DEFAULT_COMPONENT_VALUES.items():
            with self.subTest(kind=kind):
                data = spec(kind, **params)
                if kind in c.SIMULATION_COMPONENT_KINDS:
                    data = dict(spec("Straight"), objects=[{"kind": kind, "params": params}])
                self.bundle.validate(data)
                self.split.validate(data)
