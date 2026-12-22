"""Shared engineering vocabulary for generated schemas and model context."""
from __future__ import annotations

import re
from . import constants as c

# Supplement display labels that simply repeat the internal kind name.
DESCRIPTIONS = {
    "Exponential edge coupler": "Couples a chip facet to a waveguide using an exponential taper and slab.",
    "Linear edge coupler": "Couples a chip facet to a waveguide using a linear taper and slab.",
    "Boolean geometry": "Polygon geometry produced by a Boolean operation.",
    "CPW": "Uniform coplanar waveguide transmission line.",
    "CPW bend": "Changes direction while routing a coplanar waveguide.",
    "CPW open": "Open-circuit coplanar waveguide termination.",
    "CPW short": "Short-circuit coplanar waveguide termination.",
    "Chip marker block": "Groups alignment marks for chip registration.",
    "Chip outline": "Defines the chip boundary.",
    "Cross + squares mark": "Cross alignment mark surrounded by squares.",
    "Cross mark": "Cross-shaped alignment fiducial.",
    "E-beam multipass": "Plans overlapping electron-beam write fields.",
    "Elliptical ring": "Optical resonator following an elliptical path.",
    "Euler bend": "Waveguide bend with gradually varying curvature.",
    "Euler racetrack": "Racetrack resonator with Euler bends.",
    "Feedline": "Access waveguide with a straight coupling region.",
    "Field profile monitor": "Samples electromagnetic fields across a plane.",
    "Grating coupler": "Couples light between a fiber and an on-chip waveguide.",
    "Linear Slab Etch": "TFLN edge coupler with tapered rib and slab.",
    "Long MZI test block": "Test array of long Mach–Zehnder interferometers.",
    "Loopback mirror": "Returns light through a waveguide loop.",
    "MZI": "Mach–Zehnder interferometer with two optical arms.",
    "MZI + CPW module": "Mach–Zehnder interferometer with a coplanar waveguide.",
    "Mode expansion monitor": "Projects optical fields onto selected modes.",
    "Photonic crystal": "Patterned hole lattice with configurable defects.",
    "Pointy cross mark": "Alignment cross with pointed tips.",
    "Power monitor": "Measures optical power through a plane.",
    "Racetrack": "Closed resonator with straight sections and curved ends.",
    "Racetrack + feedline": "Racetrack resonator coupled to a bus waveguide.",
    "Ring": "Isolated circular optical resonator without a bus.",
    "Ring + feedline": "Circular resonator coupled to a bus waveguide.",
    "Ring + two feedlines": "Circular resonator coupled to two bus waveguides.",
    "S-bend": "Offsets a waveguide laterally between parallel endpoints.",
    "Segmented electrode": "Transmission line with repeated electrode segments.",
    "Square mark": "Square alignment fiducial.",
    "Straight": "Straight optical waveguide of fixed width.",
    "Symmetric CPW taper": "Symmetric coplanar transmission-line transition.",
    "Taper": "Transitions between two waveguide widths.",
    "Tapered CPW": "Coplanar waveguide with varying conductor dimensions.",
    "Text / Number": "Text or numeric annotation on a layout layer.",
    "Vernier mark": "Measures relative registration between layers.",
    "Vertical-GC MZI + CPW test block": "Vertical grating MZI array with continuous electrodes.",
    "Vertical-GC MZI + segmented electrode test block": "Vertical grating MZI array with segmented electrodes.",
    "comb_RF_IDE": "Coplanar waveguide with interdigitated capacitor fingers.",
    "modulator_RF2": "Parallel signal and ground conductors.",
    "modulator_RF2_bridge": "Two microstrip pairs joined by a narrow bridge.",
}


def describe_kind(kind):
    return DESCRIPTIONS.get(kind, c.component_display_name(kind))


def visible_catalog():
    """Only the library names and descriptions needed for the first model pass."""
    return {k: describe_kind(k) for k in sorted(c.COMPONENT_SPECS)
            if k not in c.LEGACY_PHOTONIC_TEST_BLOCK_KINDS and k != "Fiber port"}


# The unit code is machine-readable. Descriptions spell it out for readers.
UNITS = {
    "um": "micrometers", "deg": "degrees", "1": "dimensionless", "count": "count",
    "index": "index", "flag": "0 or 1", "ohm": "ohms", "GHz": "gigahertz",
    "dB": "decibels", "%": "percent", "dose": "BEAMER dose setting",
}
COUNTS = {
    "N", "gc_N", "N_levels", "rows", "columns", "defect_rows", "max_devices",
    "devices_per_field", "frequency points", "mode search count", "side_solid_square_count",
}
RATIOS = {
    "fill_factor", "gc_fill_factor", "nominal_fill", "fill_start", "fill_step", "fill_stop",
    "duty_cycle", "euler_fraction", "gc_euler_fraction", "gc_inward_run_fraction",
    "taper_power", "taper_exponent", "loc", "amplitude", "dimension_text_scale",
    "optical_group_index", "gaussian_input_monitor_span_scale", "minimum local TE fraction",
    "waveguide_neff_tolerance", "mode degeneracy tolerance", "neff tolerance", "target neff",
    "core index", "cladding index", "fiber_core_index", "fiber_cladding_index",
}
ANGLES = {"alpha_t", "gc_alpha_t", "angle_theta", "angle theta", "angle phi", "polarization angle"}
SIGNED = {
    "offset", "fiber_offset", "reference_dy", "reference_vertical_offset",
    "s_bend_offset", "output_s_bend_offset", "label_offset_x", "label_offset_y",
    "gaussian_distance_from_waist_um", "distance from waist_um", "distance_um",
    "rotation offset_um", "deembed_um", "endpoint_offset",
    "local_alignment_mark_vertical_offset", "edge_coupler_local_marker_vertical_offset",
    "gc_horizontal_stagger",
    "dimension_offset", "fiber_tox_offset_um", "pitch_delta", "vernier_pitch_delta",
}
ALLOW_ZERO = {
    "coupling_length", "input_straight_length", "output_straight_length",
    "square_gap", "side_mark_square_gap", "row_gap", "vernier_row_gap", "microstrip_separation",
    "side_solid_square_interval",
    "top_start_offset", "edge_coupler_top_start_offset", "L_extra", "Lc", "gap", "etch_depth", "defect_rows", "edge_clearance", "signal_recess",
    "transition_length", "inner_flat_length", "post_coupling_straight_length",
    "seg_end_flat_length", "rf_edge_straight_length", "cpw_end_straight_length",
    "input_transition_length", "output_transition_length", "t_electrode_transition_length",
    "x span", "y span", "z span", "z_span_um", "edge_spacing", "electrode_end_clearance",
    "electrode_bend_overlap", "gc_prebend_straight", "end_flat_length", "end_straight_length",
    "mode degeneracy tolerance", "neff tolerance", "waveguide_neff_tolerance",
    "output_length", "input_length", "amplitude",
}


def numeric_metadata(kind, name, definition):
    """Classify physical dimensions separately from counts, ratios and signed values."""
    tokens = set(name.split("_"))
    unit = "um"
    if tokens & {"layer", "datatype"}:
        unit = "index"
        definition.update({"$ref": "../common.schema.json#/$defs/layer", "type": "integer"})
    elif name in ("filled", "show_dimensions"):
        unit = "flag"
        definition.update(type="integer", enum=[0, 1])
    elif name in ("mode number", "order"):
        unit = "index"
        definition.update(type="integer", minimum=0 if name == "mode number" else 1)
    elif name in COUNTS or name.endswith(("_count", "_points")) or name == "points":
        unit = "count"
        definition.update(type="integer", minimum=0 if name in {"defect_rows", "side_solid_square_count"} else 1)
        if name == "N_levels":
            definition["maximum"] = 8
        elif name == "points":
            definition["minimum"] = 3
        elif name in {"taper_points", "bend_points", "cpw_points", "rf_edge_bend_points"}:
            definition["minimum"] = 2
    elif name in ANGLES or name.endswith("_deg"):
        unit = "deg"
        if name in {"alpha_t", "gc_alpha_t", "angle_start_deg", "angle_stop_deg", "nominal_angle_deg"}:
            definition.update(exclusiveMinimum=0, exclusiveMaximum=180)
        elif name in {"angle_theta", "angle theta"}:
            definition.update(minimum=0, exclusiveMaximum=90)
        elif name == "angle_step_deg":
            definition.update(exclusiveMinimum=0)
        elif name.endswith("bend_angle_deg"):
            definition.update(minimum=-180, maximum=180)
            definition["not"] = {"const": 0}
        else:
            definition.update(minimum=-360, maximum=360)
    elif name.endswith("_percent"):
        unit = "%"
        definition.update(minimum=0, maximum=99.999)
    elif name.endswith("_dose"):
        unit = "dose"
        definition.update(minimum=0, maximum=1e9)
    elif name in {"fill_factor", "gc_fill_factor", "nominal_fill", "fill_start", "fill_stop", "duty_cycle"}:
        unit = "1"
        definition.update(exclusiveMinimum=0, exclusiveMaximum=1)
    elif name.endswith("fraction") or name == "loc":
        unit = "1"
        definition.update(minimum=0, maximum=1)
    else:
        if name in RATIOS or name.endswith("exponential_factor"):
            unit = "1"
        elif name.endswith("_ghz"):
            unit = "GHz"
        elif name.endswith("_db"):
            unit = "dB"
        elif name.endswith("_ohm"):
            unit = "ohm"
        if name in SIGNED:
            definition["x-signed"] = True
        else:
            zero = name in ALLOW_ZERO or name.endswith("_clearance")
            if kind == "comb_RF_IDE" and name in {"gap", "finger_gap"}:
                zero = True
            elif kind == "Segmented electrode" and name in {"segment_spacing", "end_gap"}:
                zero = True
            elif name == "gap":
                zero = kind in {"Loopback mirror", "Segmented electrode", "modulator_RF2", "modulator_RF2_bridge", "CPW bend"}
            definition["minimum" if zero else "exclusiveMinimum"] = 0
    definition["x-unit"] = unit


LIST_EXAMPLES = {
    "fill_factors": ["", "linspace(0.4,0.6,N)", "0.4,0.5,0.6"],
    "gap_values": ["0.5,0.6,0.7"],
    "radius_values": ["20,50,100"],
    "beamer_marker_layers": ["3,11"],
}
MEANING = {
    "align to fiber axis": "Rotate the plane with the modeled fiber",
    "angle_start_deg": "First grating flare angle in the scan",
    "angle_stop_deg": "Upper limit of grating flare angles in the scan",
    "angle_step_deg": "Increment between adjacent grating flare angles",
    "center_connection": "How to join the facing electrode segments at the center",
    "cladding index": "Refractive index outside the fiber core",
    "core index": "Refractive index inside the fiber core",
    "columns": "Number of lattice sites along each row",
    "rows": "Number of lattice rows along the transverse axis",
    "cpw_align_to_mzi_s_bends": "Align the transmission line with the interferometer S-bends",
    "devices_per_field": "Maximum test structures in one electron-beam write field",
    "diameter": "Wafer diameter before cutting the flat",
    "dimension_offset": "Distance from the outline to the dimension annotations",
    "distance from waist_um": "Signed axial distance from beam waist to source plane",
    "distance_um": "Signed displacement of the sampling plane from its reference",
    "ebeam_global_marker_name": "Identifier for the global write-field alignment marks",
    "edge_coupler_exponential_factor": "Exponential profile coefficient for the facet transition",
    "edge_coupler_local_marker_vertical_offset": "Transverse displacement of the facet alignment mark",
    "edge_coupler_profile": "Choose a linear or exponential transition to the chip facet",
    "edge_coupler_top_start_offset": "Distance from the slab taper start to the upper taper start",
    "electrode_length_mode": "Fit the electrode to the available straight or specify its length",
    "endpoint_offset": "Shift of the terminal point relative to the nominal endpoint",
    "excitation_type": "Choose fiber eigenmode injection or a Gaussian beam source",
    "fdtd_port_offset_from_waveguide_end_um": "Inset of the mode port from the waveguide end",
    "fiber_cladding_index": "Refractive index of the modeled fiber cladding",
    "fiber_core_index": "Refractive index of the modeled fiber core",
    "fiber_power_monitor_below_source_um": "Separation between the source and passive fiber power monitor",
    "fiber_tox_offset_um": "Vertical offset of the fiber end relative to the top oxide",
    "frequency points": "Number of frequency samples for the source or monitor",
    "gaussian_distance_from_waist_um": "Signed axial distance between the source and beam waist",
    "gaussian_input_monitor_span_scale": "Input power monitor span relative to the Gaussian source span",
    "gaussian_multifrequency_points": "Frequencies used to calculate the Gaussian source profile",
    "gaussian_source_depth_in_cladding_um": "Depth of the beam source below the cladding surface",
    "gc_align_gc_to_mzi_center": "Align the grating couplers with the interferometer center",
    "gc_euler_tolerance": "Geometric approximation tolerance for the grating routing bends",
    "gc_horizontal_stagger": "Relative horizontal displacement between vertical grating routes",
    "gc_inward_run": "Straight routing distance toward the interferometer center",
    "gc_inward_run_fraction": "Fraction of device length used for the inward grating route",
    "gc_prebend_straight": "Straight section before the first grating routing bend",
    "gc_three_euler_inward": "Use three Euler bends to route the grating toward the center",
    "gc_vertical_run": "Vertical straight section along the grating route",
    "gc_vertical_side": "Side of the interferometer for the vertical grating route",
    "grating_end_to_end_distance": "Separation between the outer ends of paired grating couplers",
    "height": "Vertical extent of the component in the layout plane",
    "hole_radius_x": "Hole semi-axis along the local X direction",
    "hole_radius_y": "Hole semi-axis along the local Y direction",
    "hole_shape": "Choose circular or elliptical lattice openings",
    "injection axis": "Axis along which the beam enters the simulation",
    "input_port_offset": "Distance from the input facet to the source plane outside the chip",
    "input_reference_before_taper_um": "Distance from the input taper to the upstream reference plane",
    "label_offset_x": "Horizontal shift of the device label",
    "label_offset_y": "Vertical shift of the device label",
    "local_alignment_mark_name": "Identifier of the local alignment feature",
    "local_alignment_mark_vertical_offset": "Vertical displacement of the local alignment mark",
    "manual_layout_locked": "Prevent automatic repositioning of manually arranged fields",
    "max_devices": "Maximum number of devices in the generated test array",
    "mode degeneracy tolerance": "Effective index difference allowed for a near-degenerate mode pair",
    "mode search count": "Number of trial eigenmodes to consider during mode selection",
    "monitor geometry": "Shape of the monitor sampling region",
    "multifrequency beam calculation": "Compute the injected beam profile at multiple frequencies",
    "multifrequency mode injection": "Recalculate the injected mode across the frequency band",
    "nominal_angle_deg": "Reference flare angle when the angle is held fixed",
    "nominal_fill": "Reference tooth fraction when fill is held fixed",
    "nominal_pitch": "Reference grating period when pitch is held fixed",
    "output_s_bend_offset": "Transverse displacement through the output S-bend",
    "packing_pitch": "Center-to-center placement increment between test structures",
    "pitch_x": "Horizontal spacing between lattice sites",
    "pitch_y": "Vertical spacing between lattice rows",
    "polarization": "Polarization of the excitation field",
    "port geometry": "Shape of the solver port region",
    "preserve_manual_grid_position": "Keep the manually chosen write-grid origin on regeneration",
    "radius_x": "Horizontal semi-axis of the elliptical ring centerline",
    "radius_y": "Vertical semi-axis of the elliptical ring centerline",
    "reference_branch": "Output branch used as the reference path",
    "reference_dy": "Vertical displacement of the reference waveguide",
    "reference_vertical_offset": "Vertical shift between the reference and test paths",
    "rf_edge_bend_angle_deg": "Change of direction in each RF access bend",
    "rf_edge_bend_points": "Samples along each RF access bend",
    "rf_input_taper_profile": "Width transition law at the RF input",
    "rf_output_taper_profile": "Width transition law at the RF output",
    "rotation offset_um": "Offset of the fiber port rotation pivot",
    "s_bend_offset": "Transverse displacement across one S-bend",
    "seg_include_oxide_masks": "Generate oxide mask geometry around the segmented electrodes",
    "side_solid_square_interval": "Spacing of successive solid squares on a chip side",
    "signal_recess": "Longitudinal setback of the signal conductor",
    "size": "Overall span of the alignment mark",
    "slab_exponential_factor": "Exponential profile coefficient of the slab taper",
    "slab_shape": "Boundary shape of the patterned slab",
    "span_um": "Transverse extent of the port or monitor plane",
    "taper_test_center": "Conductor structure placed between the two test tapers",
    "taper_test_structure": "Build a paired RF taper test with a center section",
    "top_start_offset": "Longitudinal delay of the top taper relative to the slab taper",
    "waveguide_neff_tolerance": "Effective index tolerance used to select the waveguide mode",
    "waveguide_total_power_before_mode_um": "Offset of the total power monitor upstream of the mode plane",
    "mmi_length": "Propagation length of the multimode interference section",
    "mmi_width": "Transverse width of the multimode interference section",
    "taper_width": "Access taper width at the multimode section interface",
    "racetrack_length": "Round-trip centerline length of the racetrack resonator",
    "input_length": "Straight access waveguide length before the input taper",
    "output_length": "Straight access waveguide length beyond the output taper",
    "signal_width": "Width of the RF signal trace",
    "ground_width": "Width of each RF ground trace",
    "arm_separation": "Centerline spacing of the two interferometer arms",
    "segment_spacing": "Longitudinal gap between adjacent electrode T-tops, excluding the T-top length",
    "seg_auto_segment_count": "Calculate how many electrode segments fit in the available interaction length",
    "side_mark_count": "Number of alignment crosses placed along each chip edge",
    "side_solid_square_count": "Number of solid squares following each side cross, zero to omit",
    "ebeam_global_marker_count": "Number of global registration marks used for electron-beam alignment",
    "side_mark_square_gap": "Clearance between a side cross and its four surrounding squares",
    "square_gap": "Clearance from the edge of a cross arm to the nearest square",
    "row_gap": "Clearance between the opposing rows of vernier fingers",
    "finger_gap": "Transverse clearance between adjacent interdigitated fingers",
    "x_spacing": "Horizontal center distance between left and right corner marks",
    "y_spacing": "Vertical center distance between upper and lower corner marks",
    "device_x_spacing": "Horizontal pitch between adjacent test device anchors",
    "device_y_spacing": "Vertical pitch between adjacent test device anchors",
    "column_spacing": "Horizontal pitch between neighboring columns of test devices",
    "row_spacing": "Vertical pitch between neighboring rows of test devices",
    "vertical_spacing": "Vertical pitch between interferometers in the test array",
    "resonator_spacing": "Center-to-center distance between resonators along the bus",
    "output_gc_spacing": "Pitch of adjacent output grating couplers at the final splitter stage",
    "gc_output_separation": "Requested centerline separation of the MMI output grating routes",
    "microstrip_separation": "Clearance spanned by the bridge between the two inner conductors",
    "interaction_gap": "Electrode gap where the optical and RF fields interact",
    "external_gap": "Signal-to-ground clearance at the outer RF connections",
    "initial_gap": "Signal-to-ground clearance at the start of the RF taper",
    "final_gap": "Signal-to-ground clearance at the end of the RF taper",
    "middle_gap": "Signal-to-ground clearance at the narrow central section",
    "end_gap": "Signal-to-ground clearance at the unsegmented conductor ends",
    "ebeam_global_marker_spacing": "Pitch between adjacent global electron-beam alignment marks",
    "grating_coupler_separation": "Distance between the paired grating coupler centers",
    "overlap_x_enabled": "Enable overlap between horizontally adjacent write fields",
    "overlap_y_enabled": "Enable overlap between vertically adjacent write fields",
    "overlap_x_percent": "Horizontal overlap relative to write-field width",
    "overlap_y_percent": "Vertical overlap relative to write-field height",
    "alpha_t": "Full opening angle of the focusing grating taper at its focus",
    "waveguide_mode_search_count": "Number of trial eigenmodes the solver searches to identify the guided waveguide mode",
    "coupling_length": "Length of each straight coupling section between the racetrack bends, zero for a circular path",
    "input_straight_length": "Straight feedline length before the first S-bend, zero to omit",
    "output_straight_length": "Straight feedline length following the coupling region or final S-bend",
    "resonator_count": "Number of resonators placed along the bus waveguide",
    "segment_count": "Number of repeated electrode segments along the interaction region",
    "cascade_count": "Number of successive splitter and combiner stages",
    "mzi_count": "Number of interferometers placed in the test block",
    "finger_count": "Number of fingers in each vernier scale",
    "L_extra": "Solid extension beyond the final grating period, zero to omit",
    "Lc": "Length of the straight coupling section alongside the resonator",
    "taper_L": "Distance from the grating focus to the outer edge of the input flare",
    "pitch": "Grating period measured between consecutive teeth",
    "N": "Number of grating periods",
    "N_levels": "Splitter tree depth, giving 2^N_levels minus one multimode interferometers",
    "wg_width": "Transverse width of the access waveguide",
    "wg_length": "Length of the straight access waveguide before the taper",
    "angle_theta": "Fiber or beam tilt from the surface normal, shared with the measurement plane",
    "fiber_offset": "Signed local X distance from the first flare boundary to the fiber bottom center",
    "fill_factor": "Fraction of each grating period occupied by a tooth",
    "duty_cycle": "Fraction of the grating period occupied by silicon",
    "fill_factors": "Per-tooth fractions strictly between 0 and 1. Leave empty for the scalar setting, or supply a comma-separated list in tooth order or linspace(start,stop,N)",
    "gap_values": "Comma-separated coupling gaps in micrometers for the device scan",
    "radius_values": "Comma-separated ring radii in micrometers for the device scan",
    "tooth_shape": "Choose focusing arcs or straight rectangular grating teeth",
    "taper_power": "Exponent of the access taper width profile",
    "taper_exponent": "Exponent governing the grating taper profile",
    "port_sep": "Center-to-center distance between the two MMI output waveguides",
    "points": "Number of geometry samples used to approximate a curve or outline",
    "taper_points": "Number of samples along each MMI taper profile",
    "bend_points": "Number of samples used to draw each bend",
    "width": "Transverse width of the waveguide core",
    "length": "Longitudinal extent along the local propagation axis",
    "width_start": "Waveguide width at the taper input",
    "width_end": "Waveguide width at the taper output",
    "tolerance": "Geometric approximation tolerance for curved polygon boundaries",
    "R_eff": "Minimum centerline radius of the full Euler bend",
    "radius": "Bend or ring radius measured to the waveguide centerline",
    "euler_fraction": "Fraction of the bend assigned to linear curvature transitions",
    "bend_angle_deg": "Signed change in propagation direction across the bend",
    "offset": "Signed transverse displacement between the ends of the S-bend",
    "coupling_gap": "Edge-to-edge clearance between the resonator and bus waveguide",
    "resonator_side": "Side of the feedline on which to place the resonator",
    "coupling_side": "Racetrack straight next to the vertical bus",
    "gap": "Edge-to-edge spacing between signal and ground conductors",
    "Feed_length": "Straight waveguide length between the paired edge couplers",
    "IDE_Offset": "Longitudinal position of the interdigitated break in the signal conductor",
    "target_s11_db": "Target return loss magnitude for the transmission-line taper",
    "profile": "Width transition law along the taper",
    "exponential_factor": "Shape coefficient controlling how rapidly the exponential taper changes",
    "h_total": "Total silicon film thickness before etching",
    "etch_depth": "Vertical thickness removed from the device film",
    "target_length": "Requested grating length, rounded up to full periods",
    "y_span": "Full transverse aperture of the grating",
    "target_frequency_ghz": "Reference comb repetition frequency, informational only",
    "optical_group_index": "Reference optical group index for the resonator",
    "amplitude": "Relative electric field amplitude of the source",
    "angle phi": "Azimuth of the excitation about the surface normal",
    "angle theta": "Polar tilt of the excitation axis",
    "polarization angle": "Rotation of the electric field about the beam axis",
    "dir": "Wave propagation direction relative to the port plane",
    "direction": "Direction of propagation along the injection axis",
    "loc": "Normalized location along the selected boundary",
    "pos": "Boundary on which to place the port",
    "mode": "Guided mode selection rule for excitation or measurement",
    "mode number": "Solver mode index, with zero selecting automatic mode selection",
    "candidate mode numbers": "List of candidate solver mode indices for fiber polarization selection",
    "target neff": "Target effective refractive index for identifying the guided mode",
    "neff tolerance": "Allowed deviation from the target effective index",
    "minimum local TE fraction": "Minimum transverse-electric power fraction for mode selection",
    "plane normal": "Coordinate axis perpendicular to the sampling plane",
    "z reference": "Stack surface used as the vertical placement datum",
    "order": "Ordering index of the simulation port or monitor",
    "rf role": "Reference plane function for RF excitation or measurement",
    "expansion for": "Name of the associated field or power monitor",
    "expansion port": "Name of the RF port supplying the expansion basis",
    "reference impedance_ohm": "Impedance used to normalize the RF reference plane",
    "deembed_um": "Signed reference plane shift for removing propagation phase",
    "name": "Object name used to reference it in the solver",
    "operation": "Boolean operation applied to the selected polygon sets",
    "polygons": "Polygon boundaries represented by ordered pairs of X and Y coordinates in micrometers",
    "text": "Literal label to place on the layout",
    "beamer_marker_layers": "Comma-separated GDS layer numbers used for alignment marks",
    "sweep_parameters": "Ordered names of source component parameters varied across the test array",
    "sweep_ranges": "One explicit value list or start, stop and step object per selected parameter",
    "primary_sweep_parameter": "Selected parameter varied along the primary array axis",
    "primary_sweep_axis": "Axis along which the primary scan variable changes",
    "primary_axis": "Fast traversal axis for write fields",
    "serpentine": "Reverse traversal direction on alternating rows or columns",
    "start_corner": "Corner where write-field traversal begins",
    "photonic_component_kind": "Optical component instantiated at every scan point",
    "rf_component_kind": "RF component instantiated at every scan point",
    "photonic_base_params": "Fixed parameters of the selected optical component before applying the scan",
    "rf_base_params": "Fixed parameters of the selected RF component before applying the scan",
    "edge_spacing": "Minimum edge-to-edge spacing between test devices",
    "device_label_prefix": "Text prepended to each device identifier",
    "filled": "Draw a solid mark instead of an outline",
    "show_dimensions": "Draw dimension annotations on the outline",
    "pitch_delta": "Pitch difference between the two vernier scales",
    "lattice": "Arrangement of holes in the photonic crystal",
    "device_type": "Choose a bulk photonic crystal or a line defect",
    "mask_tone": "Choose hole polygons or a slab with the holes subtracted",
    "defect_rows": "Number of hole rows removed to form the line defect",
    "dimension_text_scale": "Multiplier applied to dimension label size",
}

OVERRIDES = {
    ("modulator_RF2_bridge", "signal_width"): "Width of the inner ground traces, stored under the legacy signal field",
    ("modulator_RF2_bridge", "ground_width"): "Width of the outer signal traces, stored under the legacy ground field",
    ("CPW bend", "R_eff"): "Radius of the signal trace centerline through the bend",
    ("Segmented electrode", "gap"): "Residual gap between opposing electrode T-tops",
    ("Vernier mark", "pitch"): "Center-to-center spacing of adjacent vernier fingers",
    ("Loopback mirror", "Lc"): "Length of each parallel straight before the return bends",
    ("Loopback mirror", "gap"): "Clearance between the two parallel waveguide edges",
    ("GC-SOI", "radius"): "Radius at which the SOI grating teeth begin",
    ("Chip outline", "width"): "Horizontal extent of the chip boundary",
    ("Photonic crystal", "width"): "Transverse extent of the photonic crystal slab",
    ("Photonic crystal", "length"): "Longitudinal extent of the photonic crystal slab",
    ("S-bend", "length"): "Longitudinal projection of the S-bend",
}

WORDS = {
    "wg": "waveguide", "gc": "grating coupler", "cpw": "coplanar waveguide",
    "mmi": "MMI", "mzi": "Mach–Zehnder", "rf": "RF", "seg": "segmented electrode",
    "tfln": "lithium niobate", "neff": "effective index", "ebeam": "electron-beam",
    "gnd": "ground", "s": "S", "t": "T", "x": "X", "y": "Y", "z": "Z",
    "fdtd": "FDTD", "toe": "toe", "3": "three",
}


def label(name):
    name = re.sub(r"_(um|deg|db|ghz)$", "", name)
    return " ".join(WORDS.get(word, word) for word in name.split("_"))


def meaning(kind, name):
    if (kind, name) in OVERRIDES:
        return OVERRIDES[kind, name]
    if name in MEANING:
        return MEANING[name]
    if name in ("layer_a", "layer_b"):
        return "GDS layer for vernier scale " + name[-1].upper()
    for suffix, noun in (("layer", "layer number"), ("datatype", "datatype")):
        if name == suffix or name.endswith("_" + suffix):
            subject = label(name[:-len(suffix)].strip("_")) or "main component"
            return f"GDS {noun} for the {subject} geometry"
    for suffix, text in (("_start", "First"), ("_step", "Increment in"), ("_stop", "Final")):
        if name.endswith(suffix) and name not in ("width_start", "slab_start"):
            return f"{text} {label(name[:-len(suffix)])} in the test array"
    for prefix, title in (("gc_", "Attached grating"), ("cpw_", "Coplanar waveguide"),
                          ("seg_", "Segmented electrode"), ("vernier_", "Vernier scale")):
        if name.startswith(prefix) and name[len(prefix):] in MEANING:
            return title + " — " + MEANING[name[len(prefix):]]
    if name.endswith("_dose"):
        return "BEAMER exposure setting for the " + label(name[7:-5]) + " layer"
    if name.endswith("_route"):
        return "Routing direction for the " + label(name[:-6]) + " path"
    if name.endswith("_direction"):
        return "Direction of the " + label(name[:-10]) + " displacement"
    for prefix, verb in (("add_", "Add"), ("include_", "Include"), ("show_", "Display")):
        if name.startswith(prefix):
            return verb + " " + label(name[len(prefix):]) + " in the layout"
    for suffix in ("width", "length", "height", "diameter", "radius", "spacing", "size",
                   "thickness", "separation", "clearance", "gap", "span", "overlap"):
        text = label(name)
        if text.endswith(" " + suffix):
            return suffix.capitalize() + " of the " + text[:-len(suffix)-1]
    raise KeyError(f"Add a description for {kind}.{name}")


def annotate(kind, name, definition):
    text = meaning(kind, name)
    if definition["type"] in {"number", "integer"}:
        numeric_metadata(kind, name, definition)
        text += " (" + UNITS[definition["x-unit"]] + ")"
    definition["description"] = text + "."
    if name == "candidate mode numbers":
        definition.update(minItems=2, uniqueItems=True, items={"type": "integer", "minimum": 1})
    if name in LIST_EXAMPLES:
        definition["examples"] = LIST_EXAMPLES[name]
