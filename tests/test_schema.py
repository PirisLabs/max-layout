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
from validate_spec import SpecValidator, unique_object
from max_layout import constants as c, rf_defaults as rf


BAND = dict(wavelength_start_um=1.26, wavelength_stop_um=1.36)


def spec(kind, **params):
    return {"spec_version": 1, "components": [{"kind": kind, "id": "a", "params": params}]}


class SchemaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.checker = SpecValidator()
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
        self.assertEqual(set(self.checker.entries), set(c.DEFAULT_COMPONENT_VALUES))
        for kind, params in c.DEFAULT_COMPONENT_VALUES.items():
            with self.subTest(kind=kind):
                data = spec(kind, **params)
                if kind in c.SIMULATION_COMPONENT_KINDS:
                    data = dict(spec("Straight"), objects=[{"kind": kind, "params": params}])
                self.bundle.validate(data)
                self.split.validate(data)
                self.assertEqual(self.checker.issues(data), [])

    def blocked(self, data, path):
        errors = self.checker.issues(data)
        self.assertIn(path, [e["path"] for e in errors], errors)

    def test_dimensions(self):
        for kind, field, value in [
            ("CPW", "length", -5), ("Straight", "width", -1), ("GC-SOI", "pitch", -1),
            ("Grating coupler", "fill_factor", 0), ("Grating coupler", "fill_factor", 1),
            ("Ring", "radius", -1), ("Grating coupler", "waveguide_layer", -4),
            ("Grating coupler", "waveguide_datatype", 65536),
        ]:
            data = spec(kind, **{field: value})
            self.assertFalse(self.bundle.is_valid(data))
            self.blocked(data, "components[0].params." + field)
        self.blocked(spec("Straight", made_up=5), "components[0].params")

    def test_rf(self):
        defaults = self.checker.defs["simulation__rf"]["x-defaults-by-kind"]
        for kind in rf.RF_SIMULATABLE_COMPONENT_KINDS:
            self.assertEqual(defaults[kind], rf.default_rf_configuration(kind))
            cfg = dict(defaults[kind], domain="rf", rf_port_strategy="component_endpoints")
            data = dict(spec(kind), simulation=cfg)
            self.assertEqual(self.checker.issues(data), [])
            cfg["resource_mode"] = "GPU" if kind == "CPW" else "CPU"
            self.blocked(data, "simulation")
        for extra in [dict(frequency_start_ghz=-5), dict(material_stack=[{"foo": 1}])]:
            data = dict(spec("CPW"), simulation=dict(domain="rf", **extra))
            self.assertFalse(self.bundle.is_valid(data))
            self.assertTrue(self.checker.issues(data))

    def test_cross_fields(self):
        data = dict(spec("Straight"), simulation={"domain": "optical"})
        self.blocked(dict(data, stack=[dict(role="geometry", material="Air", thickness_um=.4,
                                            etch_depth_um=.6)]), "stack[0].etch_depth_um")
        self.blocked(dict(data, wavelength=dict(wavelength_start_um=2, wavelength_stop_um=1)),
                     "wavelength.wavelength_stop_um")
        self.blocked(dict(data, simulation=dict(domain="optical", target="missing")), "simulation.target")
        self.blocked(dict(data, stack="TFLN on SiO2"), "simulation.tfln_crystal_cut")
        self.blocked(dict(data, unresolved=["What crystal cut?"]), "unresolved[0]")
        self.blocked(dict(data, assumptions=[dict(field="cut", reason="default")]), "assumptions[0]")
        self.blocked(dict(data, components=data["components"] * 2), "components[1].id")
        data["components"][0].update(position=dict(x=0, y=1), connect=dict(port="left", to="b.right"))
        self.blocked(data, "components[0]")

    def test_capabilities(self):
        for kind in ("Cross mark", "CPW"):
            self.blocked(dict(spec(kind), simulation=dict(domain="optical")), "simulation.target")
        self.blocked(dict(spec("Ring"), simulation=dict(domain="optical")), "objects")
        self.blocked(dict(spec("CPW bend"), simulation=dict(domain="rf")), "objects")
        ring = self.checker.entries["Ring"]
        self.assertEqual(ring["review_status"], "draft")
        self.assertEqual(ring["capabilities"]["status"], "needs_ports")

    def test_sweep(self):
        data = dict(spec("Grating coupler", angle_theta=7, fiber_offset=5),
                    simulation=dict(domain="optical", tfln_crystal_cut="X", propagation_direction="+Y"),
                    wavelength=dict(wavelength_start_um=1.26, wavelength_stop_um=1.36),
                    stack="TFLN on SiO2", report=["coupling_efficiency_db"])
        axes = [dict(parameter="pitch", start=.76, stop=.84, step=.02),
                dict(parameter="fill_factor", values=[.4, .5, .6])]
        self.assertEqual(self.checker.issues(dict(data, sweep=axes)), [])
        self.blocked(dict(data, sweep=[dict(parameter="absent", values=[1, 2])]), "sweep[0].parameter")
        self.blocked(dict(data, sweep=[dict(parameter="pitch", values=[-1, 1])]), "sweep[0].values[0]")
        self.blocked(dict(data, sweep=[dict(parameter="pitch", start=1, stop=1e9, step=.1)]), "sweep[0]")
        opt = dict(objective="grating_coupling_efficiency", center_wavelength_um=1.31,
                   bandwidth_nm=10, variables=[dict(parameter="pitch", minimum=.7, maximum=.9)])
        self.assertEqual(self.checker.issues(dict(data, optimization=opt)), [])
        opt["variables"][0]["parameter"] = "N"
        self.blocked(dict(data, optimization=opt), "optimization.variables[0].parameter")

    def test_untrusted(self):
        with self.assertRaises(ValueError):
            json.loads('{"N":2,"N":3}', object_pairs_hook=unique_object)
        self.blocked(spec("Straight", width=float("nan")), "$")

    def test_metadata_and_limits(self):
        for entry in self.checker.entries.values():
            schema = json.loads((ROOT / "schema" / entry["schema"]).read_text())
            for key, field in schema["properties"]["params"]["properties"].items():
                self.assertTrue(field["description"].strip(), key)
                if field["type"] in {"number", "integer"}:
                    self.assertTrue(field["x-unit"], key)
        for kind, key, value in [
            ("1x2 MMI", "port_sep", 0), ("1x2 MMI", "taper_points", 1),
            ("Ring", "points", 0), ("Grating coupler", "alpha_t", 180),
            ("Cascaded MMI", "N_levels", 9), ("Euler bend", "bend_angle_deg", 0),
        ]:
            self.assertFalse(self.bundle.is_valid(spec(kind, **{key: value})))
        for key in ("pitch", "wg_width", "L_extra", "taper_L"):
            self.assertEqual(self.checker.defs["components__grating_coupler"]["properties"]
                             ["params"]["properties"][key]["x-unit"], "um")

    def test_preset_override_and_active_crystal(self):
        from max_layout.simulation_settings import resolve_stack
        stack = {"preset": "TFLN on SiO2", "box_thickness_um": 4.0, "ln_thickness_um": .4,
                 "etch_depth_um": .2}
        self.assertEqual(resolve_stack(stack)[1]["thickness_um"], 4)
        self.assertEqual(resolve_stack(stack["preset"])[1]["thickness_um"], 5)
        sim = {"domain": "optical"}
        data = dict(spec("Straight"), simulation=sim, wavelength=BAND)
        for name in ("Custom", "Custom / start empty"):
            self.assertEqual([e["path"] for e in self.checker.issues(dict(data, stack=name))], ["stack"])
        self.assertEqual(self.checker.issues(dict(data, stack="Al2O3 on SiO2")), [])
        sim["tfln_crystal_cut"] = "X"
        self.blocked(dict(data, stack=stack), "simulation.propagation_direction")
        sim["propagation_direction"] = "-X"
        self.blocked(dict(data, stack=stack), "simulation.propagation_direction")
        sim["propagation_direction"] = "+Y"
        self.assertEqual(self.checker.issues(dict(data, stack=stack)), [])
        self.blocked(dict(data, stack=dict(stack, etch_depth_um=.5)), "stack[2].etch_depth_um")
        self.blocked(dict(data, stack={"preset": "SOI", "ln_thickness_um": .4}), "stack")

    def test_sequences_and_test_blocks(self):
        self.assertEqual(self.checker.issues(spec("Grating coupler", N=3, fill_factors="0.4,0.5,0.6")), [])
        self.blocked(spec("Grating coupler", N=3, fill_factors="0.4,0.6"), "components[0].params.fill_factors")
        self.blocked(spec("Double-ring test block", gap_values="oops"), "components[0].params.gap_values")
        for kind, params in [
            ("Photonic test block", dict(photonic_base_params={"width": -1})),
            ("RF test block", dict(rf_base_params={"oops": 3})),
            ("RF test block", dict(sweep_parameters=["foo"])),
            ("Photonic test block", dict(sweep_ranges={"length": {"values": []}})),
        ]:
            data = spec(kind, **params)
            self.assertFalse(self.bundle.is_valid(data))
            self.assertFalse(self.split.is_valid(data))
            self.assertTrue(self.checker.issues(data))
        data = spec("RF test block", rf_component_kind="CPW bend", rf_base_params={"gap": 2},
                    sweep_parameters=["gap"], sweep_ranges={"gap": {"values": [1, 2]}})
        self.assertEqual(self.checker.issues(data), [])
        data["components"][0]["params"]["sweep_ranges"]["gap"]["values"] = [-1]
        self.assertTrue(self.checker.issues(data))
        self.blocked(spec("Photonic test block", sweep_ranges={"length": {"values": [1, 2]}}),
                     "components[0].params.sweep_ranges")

    def test_context_selection(self):
        from model_context import context
        menu = context()
        self.assertEqual({k: v["description"] for k, v in menu.items()},
                         {k: v["description"] for k, v in self.checker.entries.items() if v["visible"]})
        self.assertIn("facet", menu["Linear edge coupler"]["description"])
        for kind, item in menu.items():
            expected = ("setup_object" if kind in c.SIMULATION_COMPONENT_KINDS
                        else self.checker.entries[kind]["capabilities"]["status"])
            self.assertEqual(item["simulation"], expected, kind)
        for kind, status in [("Grating coupler", "ready"), ("Ring", "needs_ports"),
                             ("Cross mark", "unsupported"), ("FDTD port", "setup_object")]:
            self.assertEqual(menu[kind]["simulation"], status)
        optical = context(["Grating coupler"], stack="TFLN on SiO2", sections=["fdtd"])
        self.assertEqual(set(optical), {"parameters", "stack", "fdtd"})
        self.assertNotIn("Al2O3 on SiO2", json.dumps(optical))
        self.assertEqual(context(rf_kind="CPW bend")["rf"]["resource_mode"], "GPU")
        self.assertNotIn("x-defaults-by-kind", json.dumps(context(rf_kind="CPW")))

    def test_crystal_frame(self):
        for cut, axes in {"X": "YZ", "Y": "ZX", "Z": "XY"}.items():
            for angle, sign, axis in [(0, "+", axes[0]), (90, "+", axes[1]),
                                      (180, "-", axes[0]), (-90, "-", axes[1])]:
                data = dict(spec("Straight"), stack="TFLN on SiO2", wavelength=BAND,
                            simulation=dict(domain="optical", tfln_crystal_cut=cut,
                                            propagation_direction=sign + axis))
                data["components"][0]["orientation_deg"] = angle
                self.assertEqual(self.checker.issues(data), [])
                data["simulation"]["propagation_direction"] = sign + (axes[1] if axis == axes[0] else axes[0])
                self.blocked(data, "simulation.propagation_direction")
        data["components"][0]["orientation_deg"] = 45
        self.blocked(data, "simulation.propagation_direction")

    def test_ports_and_connected_rotation(self):
        data = dict(spec("Straight"), stack="TFLN on SiO2", wavelength=BAND,
                    simulation=dict(domain="optical", target="b", tfln_crystal_cut="X",
                                    propagation_direction="+Z"))
        parent = data["components"][0]
        parent["orientation_deg"] = 90
        child = dict(kind="Straight", id="b", connect=dict(port="input", to="a.output"))
        data["components"].append(child)
        self.assertEqual(self.checker.issues(data), [])
        data["simulation"]["propagation_direction"] = "+Y"
        self.blocked(data, "simulation.propagation_direction")
        del data["simulation"], data["stack"], data["wavelength"]
        child["connect"]["port"] = "bogus"
        self.blocked(data, "components[1].connect.port")
        child["connect"] = dict(port="left", to="a.bogus")
        self.blocked(data, "components[1].connect.to")
        child["connect"]["to"] = "a.right"
        child["kind"] = "CPW"
        child["connect"]["port"] = "input"
        self.blocked(data, "components[1].connect")
        child["kind"] = "Straight"
        child["connect"]["port"] = "center"
        self.blocked(data, "components[1].connect")
        child["connect"]["port"] = "input"
        parent["connect"] = dict(port="left", to="b.output")
        self.assertTrue(any("loop" in e["message"] for e in self.checker.issues(data)))

    def test_missing_inputs_and_reports(self):
        data = dict(spec("Grating coupler", angle_theta=7, fiber_offset=5),
                    simulation={"domain": "optical"})
        self.blocked(data, "stack")
        self.blocked(data, "wavelength")
        data.update(stack="TFLN on SiO2", wavelength=dict(wavelength_start_um=1.26, wavelength_stop_um=1.36))
        self.blocked(data, "simulation.tfln_crystal_cut")
        data["simulation"].update(tfln_crystal_cut="X", propagation_direction="+Y")
        self.assertEqual(self.checker.issues(data), [])
        reports = ["bandwidth_1db", "bandwidth_3db", "fiber_mode_reflection"]
        self.assertEqual(self.checker.issues(dict(data, report=reports)), [])
        data["components"][0]["params"]["excitation_type"] = "gaussian_beam"
        self.blocked(dict(data, report=["fiber_mode_reflection"]), "report[0]")
        for metric in ["banana", "S11"]:
            self.blocked(dict(data, report=[metric]), "report[0]")
        self.blocked(dict(data, assumptions=[dict(field="cut", reason="default", confirmed=True)]),
                     "assumptions[0]")

    def test_all_optical_inputs(self):
        from max_layout.simulation_settings import AUTOMATIC_PORTS
        for kind in AUTOMATIC_PORTS:
            with self.subTest(kind=kind):
                data = dict(spec(kind), simulation=dict(domain="optical"))
                self.blocked(data, "stack")
                self.blocked(data, "wavelength")
                data.update(stack="TFLN on SiO2", wavelength=BAND)
                self.blocked(data, "simulation.tfln_crystal_cut")

    def test_connected_geometry_budget(self):
        from unittest.mock import patch
        for data in [spec("Tapered CPW", length=1e6), spec("Tapered CPW", length=1e9),
                     spec("Symmetric CPW taper", taper_length=1e9),
                     spec("comb_RF_IDE", signal_width=1e9),
                     spec("comb_RF_IDE", finger_width=1e-12, finger_gap=0)]:
            data["components"].append(dict(kind="Straight", id="b", connect=dict(port="left", to="a.right")))
            with patch("max_layout.ports.component_global_ports") as ports:
                errors = self.checker.issues(data)
                ports.assert_not_called()
                self.assertIn("resource_limit", [e["code"] for e in errors], errors)

    def test_port_distance_relative_to_target(self):
        data = dict(spec("Ring"), simulation=dict(domain="optical"), stack="SOI", wavelength=BAND,
                    objects=[dict(kind="FDTD port", position=dict(x=5000, y=y)) for y in (0, 1)])
        for x, expected in [(0, 2), (5000, 0)]:
            data["components"][0]["position"] = dict(x=x, y=0)
            warnings = []
            self.assertEqual(self.checker.issues(data, warnings=warnings), [])
            self.assertEqual(sum(w["code"] == "distant_port" for w in warnings), expected)

    def test_zeroes_and_off_grid_stop(self):
        from max_layout.utils import inclusive_sweep
        self.blocked(spec("Euler bend", bend_angle_deg=0), "components[0].params.bend_angle_deg")
        self.assertEqual(self.checker.issues(spec("Racetrack", coupling_length=0)), [])
        self.assertEqual(self.checker.issues(spec("Feedline", input_straight_length=0)), [])
        self.assertEqual(inclusive_sweep(0, 1, .6), [0, .6, 1])
        self.assertEqual(inclusive_sweep(0, .3, .1), [0, .1, .2, .3])
        self.assertEqual(inclusive_sweep(1, 1, .1), [1])
        block = spec("Photonic test block", sweep_parameters=["length"],
                     sweep_ranges={"length": dict(start=1, stop=2, step=.6)})
        self.assertEqual(self.checker.issues(block), [])

    def test_review_warnings_are_nonblocking(self):
        for data, code in [
            (spec("Grating coupler", wg_width=1200), "check_units"),
            (dict(spec("Straight"), simulation=dict(domain="optical"), wavelength=BAND,
                  stack=[dict(role="geometry", material="Air", thickness_um=400, etch_depth_um=200)]),
             "check_units"),
            (spec("CPW", gap=1200), "check_units"),
            (spec("Grating coupler", pitch=500), "check_units"),
            (dict(spec("MZI + CPW modulator", mzi_length=13000), stack="SOI", wavelength=BAND,
                  simulation={"domain": "optical"}), "large_simulation"),
        ]:
            warnings = []
            self.assertEqual(self.checker.issues(data, warnings=warnings), [])
            self.assertIn(code, [w["code"] for w in warnings])
