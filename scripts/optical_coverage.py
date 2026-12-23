"""Print a Markdown coverage inventory from the registry and benchmark references."""
from collections import defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from max_layout.spec_validation import SpecValidator


def render():
    entries = SpecValidator().entries
    cases = defaultdict(list)
    directory = ROOT / "prompts/optical-50"
    for path in sorted((directory / "expected").glob("*.json")):
        if not (directory / path.with_suffix(".txt").name).is_file():
            raise ValueError(f"Missing prompt for {path.name}")
        for kind in sorted({item["kind"] for item in json.loads(path.read_text())["components"]}):
            if kind not in entries:
                raise ValueError(f"Unknown component {kind}")
            cases[kind].append(path.name[:2])
    supported = {k for k, e in entries.items() if e["compiler"]["optical"] == "offline_verified"}
    lines = [
        "# Max Layout optical coverage", "",
        f"Optical-50 covers {len(supported.intersection(cases))} of {len(supported)} device types "
        f"with offline optical compiler support. The registry has {len(entries)} types, "
        f"including {sum(e['visible'] for e in entries.values())} visible types.", "",
        "Prompt IDs link English inputs to reference JSON by filename in "
        "[optical-50](../prompts/optical-50/). Only primary design components count. "
        "Automatic simulation objects and the eight stop cases do not add device coverage. "
        "Python indicates registry support for standalone optical export. FSP requires licensed "
        "verification. Inclusion here does not establish physical accuracy or a live pass rate.", "",
        "Regenerate with `python scripts/optical_coverage.py > docs/optical-coverage.md` "
        "using the project test environment.",
    ]
    for category in sorted({e["category"] for e in entries.values()}):
        lines.extend(["", "## " + category.title(), "",
                      "| Component | Visible | Prompt / JSON IDs | Optical Python | Licensed FSP |",
                      "|---|---|---|---|---|"])
        for kind, entry in sorted(entries.items()):
            if entry["category"] != category:
                continue
            visible = "Yes" if entry["visible"] else "No"
            ids = ", ".join(cases.get(kind, [])) or "—"
            python = "Offline verified" if kind in supported else "Unsupported"
            fsp = "Verified" if entry["compiler"]["licensed_project_verified"] else "Pending"
            if kind not in supported:
                fsp = "—"
            lines.append(f"| {kind} | {visible} | {ids} | {python} | {fsp} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(render(), end="")
