"""Resolve optical endpoints in the same global frame as the editor."""
import math

from ..ports import component_global_ports, normalize_port_name
from ..simulation_components import ComponentFactory, automatic_waveguide_port_span_um
from ..simulation_settings import automatic_port_names

EXPLICIT = {"Ring + feedline": ("left_gc_point", "right_gc_point"),
            "Linear edge coupler": ("tip", "waveguide_end"),
            "Exponential edge coupler": ("tip", "waveguide_end")}
ROUTES = {"Straight", "Taper", "S-bend", "Euler bend"}


def prepare(spec, design):
    components = design.components
    internal = set()
    if len(components) > 1:
        if any(c["kind"] not in ROUTES for c in components):
            raise ValueError("Connected optical circuits support " + ", ".join(sorted(ROUTES)))
        links = [c for c in components if c.get("attachment")]
        if len(links) != len(components) - 1:
            raise ValueError("Disconnected circuit. Join devices with connect")
        for c in links:
            link = c["attachment"]
            for endpoint in [(c["uid"], link["own_port"]), (link["target_uid"], link["target_port"])]:
                if endpoint in internal:
                    raise ValueError(f"Duplicate connection at {endpoint}")
                internal.add(endpoint)
    exposed = {}
    for c in components:
        endpoints = component_global_ports(c)
        for name in EXPLICIT.get(c["kind"], automatic_port_names(c)):
            key = (c["uid"], name)
            if key not in internal:
                exposed[key] = endpoints[name]
    if not design.objects:
        factory = ComponentFactory()
        factory.components.extend(components)
        factory.next_uid = max(c["uid"] for c in components) + 1
        order = 0
        for c in components:
            for obj in factory.automatic_simulation_companions(c):
                if (c["uid"], obj.get("simulation_parent_port")) in internal:
                    continue
                if internal:
                    order += 1
                    obj["params"]["order"] = order
                factory.components.append(obj)
        return factory.components
    if any(c["kind"] not in ROUTES | EXPLICIT.keys() for c in components):
        raise ValueError("Explicit objects replace all companions only on routes, edge couplers and Ring + feedline")
    parents = {c["uid"]: c for c in components}
    used, names, orders = set(), set(), set()
    for i, (item, obj) in enumerate(zip(spec["objects"], design.objects)):
        label = f"objects[{i}]"
        uid = obj.get("simulation_parent_uid")
        if uid not in parents:
            raise ValueError(f"{label} needs a parent")
        params = obj["params"]
        if obj["kind"] not in {"FDTD port", "Power monitor", "Field profile monitor"}:
            raise ValueError(f"{label} requires an FDTD port or power/field monitor")
        if params["name"] in names:
            raise ValueError(f"{label} duplicate object name")
        names.add(params["name"])
        if obj["kind"] != "FDTD port":
            if "position" not in item:
                raise ValueError(f"{label} needs an explicit monitor position")
            from ..gds.build import component_geometry_arrays
            polygons, _ = component_geometry_arrays(parents[uid])
            bounds = [point for points, _, _ in polygons for point in points]
            if not bounds or any(not min(p[d] for p in bounds) <= obj[axis] <= max(p[d] for p in bounds)
                                 for d, axis in enumerate(("x", "y"))):
                raise ValueError(f"{label} monitor center lies outside its parent")
            continue
        if params["order"] in orders or params["order"] < 1:
            raise ValueError(f"{label} duplicate or invalid port order")
        orders.add(params["order"])
        if "port" in item:
            if {"position", "orientation_deg", "mirrored"} & item.keys() or {"pos", "plane normal"} & item.get("params", {}).keys():
                raise ValueError(f"{label} named port determines placement and direction")
            key = (uid, normalize_port_name(parents[uid]["kind"], item["port"]))
            if key not in exposed:
                raise ValueError(f"{label} unknown or internal endpoint {item['port']}")
            endpoint = exposed[key]
            obj["x"], obj["y"] = map(float, endpoint["center"])
            obj["orientation_deg"] = float(endpoint["outward_orientation_deg"])
            params.update({"pos": "Right", "plane normal": "X"})
        else:
            if "position" not in item:
                raise ValueError(f"{label} requires port or position")
            directions = {"Left": 180, "Right": 0, "Top": 90, "Bottom": 270}
            if params["pos"] not in directions:
                raise ValueError(f"{label} unknown port direction")
            angle = obj["orientation_deg"] + directions[params["pos"]]
            matches = [k for k, e in exposed.items() if k[0] == uid and
                       math.dist(e["center"], (obj["x"], obj["y"])) < 1e-6 and
                       abs(math.remainder(angle - e["outward_orientation_deg"], 360)) < 1e-6]
            if len(matches) != 1 or params["plane normal"] != ("Y" if params["pos"] in ("Top", "Bottom") else "X"):
                raise ValueError(f"{label} misplaced port or incorrect outward direction")
            key, = matches
        if key in used or params["distance_um"]:
            raise ValueError(f"{label} duplicate or displaced endpoint {key}")
        # Match automatic route ports while preserving a user-specified aperture.
        if parents[uid]["kind"] in ROUTES and "span_um" not in item.get("params", {}):
            params["span_um"] = automatic_waveguide_port_span_um(parents[uid], key[1])
        used.add(key)
        obj["simulation_parent_port"] = key[1]
    if used != set(exposed) or 1 not in orders:
        raise ValueError(f"Require a source of order 1 and all exposed ports. Missing {sorted(set(exposed)-used)}")
    return components + design.objects
