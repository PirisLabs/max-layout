"""Optical domain calculations shared by the preview and offline compiler."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .gds.build import component_geometry_arrays


def _anchored_stack_ranges(stack: list[dict[str, Any]]) -> list[tuple[dict[str, Any], float, float]]:
    active = [row for row in stack if float(row.get("thickness_um", 0.0)) > 0.0]
    if not active:
        return []
    anchor = next(
        (index for index, row in enumerate(active) if str(row.get("role", "background")) == "geometry"),
        len(active) // 2,
    )
    thickness = float(active[anchor]["thickness_um"])
    ranges: list[tuple[dict[str, Any], float, float] | None] = [None] * len(active)
    ranges[anchor] = (active[anchor], -0.5 * thickness, 0.5 * thickness)
    cursor = -0.5 * thickness
    for index in range(anchor - 1, -1, -1):
        thickness = float(active[index]["thickness_um"])
        ranges[index] = (active[index], cursor - thickness, cursor)
        cursor -= thickness
    cursor = 0.5 * float(active[anchor]["thickness_um"])
    for index in range(anchor + 1, len(active)):
        thickness = float(active[index]["thickness_um"])
        ranges[index] = (active[index], cursor, cursor + thickness)
        cursor += thickness
    return [value for value in ranges if value is not None]


def _stack_reference_z(
    params: dict[str, Any],
    stack_ranges: list[tuple[dict[str, Any], float, float]],
    device_top: float,
    stack_top: float,
) -> float:
    reference = str(params.get("z reference", "device top")).strip().lower()
    if reference in {"center of sio2 cladding", "center of silica cladding", "cladding center"}:
        silica_rows = []
        for row, row_z0, row_z1 in stack_ranges:
            label = (str(row.get("name", "")) + " " + str(row.get("material", ""))).lower()
            if ("sio2" in label or "silica" in label or "glass" in label) and row_z1 >= device_top - 1e-12:
                silica_rows.append((bool(row.get("conformal", False)), float(row_z0), float(row_z1)))
        candidates = [entry for entry in silica_rows if entry[0]] or silica_rows
        if candidates:
            _conformal, row_z0, row_z1 = max(candidates, key=lambda entry: entry[2])
            return 0.5 * (row_z0 + row_z1)
        return device_top
    if reference in {"top of sio2 cladding", "top of silica cladding", "top cladding"}:
        silica_rows = []
        for row, _z0, row_z1 in stack_ranges:
            label = (str(row.get("name", "")) + " " + str(row.get("material", ""))).lower()
            if ("sio2" in label or "silica" in label or "glass" in label) and row_z1 >= device_top - 1e-12:
                silica_rows.append((bool(row.get("conformal", False)), float(row_z1)))
        conformal_tops = [row_z1 for conformal, row_z1 in silica_rows if conformal]
        if conformal_tops:
            return max(conformal_tops)
        return max((row_z1 for _conformal, row_z1 in silica_rows), default=device_top)
    if reference == "top of stack":
        return stack_top
    return device_top


def domain_state(components, included, stack, padding):
    polygons: list[tuple[Any, int]] = []
    all_points = []
    for component in components:
        if component.get("kind") == "E-beam multipass" or component.get("kind") in {
            "FDTD port", "Fiber-axis FDTD port", "Gaussian source", "Fiber geometry", "Fiber port",
            "Power monitor", "Mode expansion monitor", "Field profile monitor",
        }:
            continue
        try:
            arrays, _ = component_geometry_arrays(component)
        except Exception:
            continue
        for points, layer, datatype in arrays:
            if (int(layer), int(datatype)) not in included:
                continue
            polygons.append((points, int(layer)))
            all_points.extend(points)
    x_values = [float(point[0]) for point in all_points]
    y_values = [float(point[1]) for point in all_points]
    for component in components:
        kind = str(component.get("kind", ""))
        if kind not in {"FDTD port", "Fiber-axis FDTD port", "Gaussian source", "Power monitor", "Mode expansion monitor", "Field profile monitor"}:
            continue
        params = component.get("params", {})
        span = float(params.get("span_um", max(params.get("x span", 0.0), params.get("y span", 0.0), 2.0)))
        half = 0.5 * max(0.0, span)
        cx, cy = float(component.get("x", 0.0)), float(component.get("y", 0.0))
        normal = str(
            params.get("plane normal", params.get("injection axis", "X"))
        ).upper()
        if normal != "Z":
            normal_angle = float(component.get("orientation_deg", 0.0)) + (90.0 if normal == "Y" else 0.0)
            nearest = int(round(normal_angle / 90.0) * 90) % 360
            normal = "X" if nearest in (0, 180) else "Y"
        if normal == "X":
            x_values.append(cx); y_values.extend((cy - half, cy + half))
        elif normal == "Y":
            x_values.extend((cx - half, cx + half)); y_values.append(cy)
        else:
            x_values.extend((cx - half, cx + half)); y_values.extend((cy - half, cy + half))
    if x_values:
        x_base = (min(x_values), max(x_values))
        y_base = (min(y_values), max(y_values))
    else:
        x_base = (-1.0, 1.0); y_base = (-1.0, 1.0)
    raw_stack_ranges = _anchored_stack_ranges(stack)
    stack_ranges = []
    for preview_id, (row, row_z0, row_z1) in enumerate(raw_stack_ranges):
        preview_row = dict(row)
        preview_row["_preview_id"] = preview_id
        stack_ranges.append((preview_row, row_z0, row_z1))
    if stack_ranges:
        z_base_min = stack_ranges[0][1]
        z_base_max = stack_ranges[-1][2]
        if len(stack_ranges) > 1 and str(stack_ranges[0][0].get("role", "background")) == "background":
            z_base_min = stack_ranges[0][2]
        if len(stack_ranges) > 1 and str(stack_ranges[-1][0].get("role", "background")) == "background":
            z_base_max = stack_ranges[-1][1]
    else:
        z_base_min, z_base_max = -1.0, 1.0
    geometry_ranges = [
        (z0, z1)
        for row, z0, z1 in stack_ranges
        if str(row.get("role", "background")) == "geometry"
    ]
    device_top = max((z1 for _z0, z1 in geometry_ranges), default=0.0)
    device_bottom = min((z0 for z0, _z1 in geometry_ranges), default=device_top)
    device_z = 0.5 * (device_bottom + device_top)
    stack_top = stack_ranges[-1][2] if stack_ranges else device_top
    for component in components:
        kind = str(component.get("kind", ""))
        params = component.get("params", {})
        if kind not in {"FDTD port", "Fiber-axis FDTD port", "Gaussian source", "Power monitor", "Mode expansion monitor", "Field profile monitor"}:
            continue
        plane_normal = str(
            params.get("plane normal", params.get("injection axis", "X"))
        ).upper()
        if plane_normal == "Z":
            reference_z = _stack_reference_z(params, stack_ranges, device_top, stack_top)
            plane_z = reference_z + float(params.get("distance_um", 0.0))
            z_base_min = min(z_base_min, plane_z)
            z_base_max = max(z_base_max, plane_z)
            continue
        z_span = max(
            0.0,
            float(params.get("z span", params.get("z_span_um", 2.0))),
        )
        if kind in {"Power monitor", "Mode expansion monitor", "Field profile monitor"} and str(
            params.get("monitor geometry", "surface")
        ).lower() == "line":
            z_span = 0.0
        z_base_min = min(z_base_min, device_z - 0.5 * z_span)
        z_base_max = max(z_base_max, device_z + 0.5 * z_span)
    return {
        "polygons": polygons,
        "x_base": x_base,
        "y_base": y_base,
        "z_base": (z_base_min, z_base_max),
        "stack_ranges": stack_ranges,
        "padding": padding,
        "components": components,
    }

def soi_padding(grating, state, wavelength, antisymmetry=False):
    offsets = {}
    theta = math.radians(float(grating.get("orientation_deg", 0.0)))
    cosine, sine = math.cos(theta), math.sin(theta)
    mirrored = bool(grating.get("mirrored", False))
    local_y_min = 0.0 if antisymmetry else -10.0
    local_y_max = 10.0
    # Keep the manually shifted waveguide port 2 um inside X-min. The
    # input waveguide crosses only the left PML; the complete output
    # grating, including its thick terminal arc, remains at least
    # lambda/4 inside the right boundary.
    local_x_max = 51.0
    try:
        grating_polygons, _ = component_geometry_arrays(grating)
        origin = np.asarray(
            [float(grating.get("x", 0.0)), float(grating.get("y", 0.0))],
            dtype=float,
        )
        local_x_values: list[float] = []
        local_y_values: list[float] = []
        mirror_sign = -1.0 if mirrored else 1.0
        for points, _layer, _datatype in grating_polygons:
            points_array = np.asarray(points, dtype=float)
            delta_x = points_array[:, 0] - origin[0]
            delta_y = points_array[:, 1] - origin[1]
            local_x_values.extend((delta_x * cosine + delta_y * sine).tolist())
            local_y_values.extend((mirror_sign * (-delta_x * sine + delta_y * cosine)).tolist())
        quarter_wave = 0.25 * wavelength
        local_x_max = max(local_x_values) + quarter_wave
        local_y_max = max(local_y_values) + quarter_wave
        if not antisymmetry:
            local_y_min = min(local_y_values) - quarter_wave
    except Exception:
        pass
    local_corners = (
        (0.0, local_y_min), (0.0, local_y_max),
        (local_x_max, local_y_min), (local_x_max, local_y_max),
    )
    transformed = []
    for local_x, local_y in local_corners:
        if mirrored:
            local_y = -local_y
        transformed.append(
            (
                float(grating.get("x", 0.0)) + local_x * cosine - local_y * sine,
                float(grating.get("y", 0.0)) + local_x * sine + local_y * cosine,
            )
        )
    geometry_ranges = [
        (z0, z1) for row, z0, z1 in state["stack_ranges"]
        if str(row.get("role", "background")) == "geometry"
    ]
    device_base = min((z0 for z0, _z1 in geometry_ranges), default=0.0)
    exact = {
        "x_min": min(point[0] for point in transformed),
        "x_max": max(point[0] for point in transformed),
        "y_min": min(point[1] for point in transformed),
        "y_max": max(point[1] for point in transformed),
        "z_min": device_base - 1.2,
        "z_max": device_base + 1.3,
    }
    for key, value in exact.items():
        base = state["z_base"] if key.startswith("z_") else state[key[0] + "_base"]
        padding = float(base[0]) - value if key.endswith("_min") else value - float(base[1])
        offsets[key] = round(padding, 6)
    return offsets
