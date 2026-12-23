"""Geometric lengths in micrometers, independent of material or wavelength."""
import math
from functools import lru_cache

import numpy as np

from ...geometry.landmarks import resolved_feedline_s_bend_length
from ...geometry.racetrack_electrode import euler_racetrack_metrics


@lru_cache(maxsize=512)
def smoothstep_length(length, offset):
    """Integrate the speed of make_s_bend_gdstk's fifth-order centerline."""
    if length <= 0 or not all(math.isfinite(x) for x in (length, offset)):
        raise ValueError("Invalid S-bend length or offset")
    previous = None
    for n in (64, 128, 256, 512, 1024, 2048, 4096):
        u = np.linspace(0, 1, n+1)
        speed = np.hypot(length, 30 * offset * u**2 * (1-u)**2)
        arc = float((speed[0] + speed[-1] + 4*speed[1:-1:2].sum() + 2*speed[2:-1:2].sum()) / (3*n))
        if previous is not None and math.isclose(arc, previous, rel_tol=1e-10, abs_tol=1e-9):
            return arc
        previous = arc
    raise ValueError("S-bend integration did not converge")


def curved_length(row):
    kind, p = row["kind"], row["effective"]
    required = {
        "S-bend": ["length", "offset"],
        "Euler bend": ["radius", "bend_angle_deg", "euler_fraction"],
        "Feedline": ["input_straight_length", "output_straight_length", "s_bend_length", "offset", "Lc"],
        "Euler racetrack": ["racetrack_length", "R_eff"],
    }[kind]
    missing = [key for key in required if key not in row["declared"]]
    if missing and row["uid"] is not None:
        raise ValueError("Missing native dimensions: " + ", ".join(missing))
    for key in required + ["pre_coupling_straight_length", "post_coupling_straight_length", "s_bend_radius"]:
        value = p.get(key, 0)
        if value is None and key == "s_bend_radius":
            continue
        if type(value) not in (int, float) or abs(value) > 100000 or (
                value < 0 and key not in ("offset", "bend_angle_deg")):
            raise ValueError("Invalid or out-of-budget dimension " + key)
    if kind == "Euler bend":
        theta = abs(math.radians(p["bend_angle_deg"]))
        if not 0 < theta <= math.pi or not 0 <= p["euler_fraction"] <= 1 or p["radius"] <= 0:
            raise ValueError("Invalid Euler bend")
        arc = p["radius"] * theta
        transition = arc * p["euler_fraction"]
        details = dict(method="two Euler transitions and circular arc",
                       transition_each_um=transition, circular_arc_um=arc-transition)
        length = arc + transition
    elif kind == "Euler racetrack":
        length = p["racetrack_length"]
        straight, arc, _ = euler_racetrack_metrics(length, p["R_eff"])
        details = dict(method="declared round trip with two full Euler bends",
                       straight_each_um=straight, bend_each_um=arc)
    elif kind == "S-bend":
        length = smoothstep_length(p["length"], p["offset"])
        details = dict(method="integrated smoothstep", longitudinal_span_um=p["length"])
    else:
        dx = resolved_feedline_s_bend_length(p)
        bends = 2 if p.get("add_output_s_bend", True) else 1
        straight = sum(p.get(k, 0) for k in ("input_straight_length", "pre_coupling_straight_length",
                                              "Lc", "post_coupling_straight_length", "output_straight_length"))
        arc = smoothstep_length(dx, p["offset"])
        length = straight + bends * arc
        details = dict(method="feedline straights and integrated smoothstep bends, excluding gratings",
                       longitudinal_span_um=straight + bends*dx, bend_each_um=arc, bends=bends,
                       straight_total_um=straight)
    return dict(status="available", geometric_length_um=length, defaulted=missing, **details)
