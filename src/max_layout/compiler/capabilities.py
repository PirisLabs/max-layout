"""Standalone export support, independent of the GUI's notebook capabilities."""

from ..rf_defaults import RF_SIMULATABLE_COMPONENT_KINDS
from ..constants import LINEAR_SLAB_ETCH_KIND

# Keep newly introduced editor devices opt-in until their parity tests pass.
OPTICAL_KINDS = frozenset({
    "Grating coupler", "Straight", "1x2 MMI", "Taper", "Euler bend", "S-bend",
    "GC-SOI", LINEAR_SLAB_ETCH_KIND, "Cascaded MMI", "MMI + Reference",
    "MZI + CPW modulator", "MZI + segmented-electrode modulator",
})

GRATING = "Grating coupler"
TFLN = "TFLN on SiO2"


def compiler_support(kind, *, gds):
    return {
        "layout": "offline_verified" if gds else "unsupported",
        "optical": "offline_verified" if kind in OPTICAL_KINDS | {"Ring + feedline", "Linear edge coupler", "Exponential edge coupler"} else "unsupported",
        "rf": "offline_verified" if kind in RF_SIMULATABLE_COMPONENT_KINDS else "unsupported",
        "licensed_project_verified": False,
    }
