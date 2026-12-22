"""Standalone export support, independent of the GUI's notebook capabilities."""

GRATING = "Grating coupler"
TFLN = "TFLN on SiO2"


def compiler_support(kind, *, gds):
    return {
        "layout": "offline_verified" if gds else "unsupported",
        "optical": "offline_verified" if kind == GRATING else "unsupported",
        "rf": "unsupported",
        "licensed_project_verified": False,
    }
