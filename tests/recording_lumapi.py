"""Copied beside the generated driver for the offline subprocess only."""
import json
from pathlib import Path

from _optical_stub import FDTD as Stub


class FDTD(Stub):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.scene = {"ports": {}, "source": {}, "monitor": {}, "layers": {}}
        self.current = None

    def __getattr__(self, key):
        if key in {"addfdtd", "addlayerbuilder", "addrect", "addmesh", "addport",
                   "addprofile", "addgaussian", "addpower", "addstructuregroup"}:
            def create():
                self.current = {}
                self.scene.setdefault(key[3:], []).append(self.current)
            return create
        return super().__getattr__(key)

    def select(self, name):
        super().select(name)
        if name == "FDTD::ports":
            self.current = self.scene["ports"]
        else:
            self.current, = (p for p in self.scene["port"]
                             if name == "FDTD::ports::" + p["name"])

    def set(self, key, value=None):
        self.current[key] = value
        super().set(key, value)

    def addlayer(self, name):
        assert name not in self.scene["layers"]
        self.scene["layers"][name] = {}

    def setlayer(self, name, key, value):
        self.scene["layers"][name][key] = value

    def adduserprop(self, key, kind, value):
        self.current.setdefault("properties", {})[key] = value

    def setglobalsource(self, key, value):
        self.scene["source"][key] = value

    def setglobalmonitor(self, key, value):
        self.scene["monitor"][key] = value

    def run(self, solver, resource):
        Path("before-run.json").write_text(self.snapshot())
        super().run(solver, resource)

    def snapshot(self):
        return json.dumps(self.scene, default=lambda value: value.tolist(), allow_nan=False)

    def save(self, path):
        Path(path).with_suffix(".scene.json").write_text(self.snapshot())
        super().save(path)
