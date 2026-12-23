"""Read-only access to the engineering designs supplied for one request."""
from .orchestrator import encode


def reference_label(index):
    """Zero-based input order, continuing from Z to AA."""
    label = ""
    while index >= 0:
        index, digit = divmod(index, 26)
        label = chr(65 + digit) + label
        index -= 1
    return label


class References:
    def __init__(self, devices):
        self.devices = devices

    def register(self, registry):
        add = registry.register
        ref = {"id": {"type": "string", "pattern": "^[A-Z]+$"}}
        page = {"start": {"type": "integer", "minimum": 1},
                "count": {"type": "integer", "minimum": 1, "maximum": 100}}
        add(self.list_references, "Summarize inputs. Pages start at 1, default count 20.", page)
        add(self.get_reference_design, "Read one design. For large designs specify start and count to list component IDs and kinds.",
            {**ref, **page}, ["id"])
        add(self.get_reference_component, "Read a component by its one-based position in a reference.",
            {**ref, "index": {"type": "integer", "minimum": 1}}, ["id", "index"])
        add(self.get_reference_stack, "Read a reference material stack.", ref, ["id"])
        add(self.get_reference_simulation, "Read simulation, wavelength, objects, reports and experiment settings.",
            ref, ["id"])

    def list_references(self, start=1, count=20):
        labels = list(self.devices)[start-1:start-1+count]
        result = {}
        for label in labels:
            device = self.devices[label]
            items = device["components"]
            result[label] = dict(components=len(items), first_kinds=[c["kind"] for c in items[:5]],
                                 stack="stack" in device, domain=device.get("simulation", {}).get("domain"))
        return result

    def get_reference_design(self, id, start=None, count=None):
        device = self.devices[id]
        if start is None and count is None:
            return device
        offset = (start or 1) - 1
        return [{"index": i, "id": item.get("id"), "kind": item["kind"]}
                for i, item in enumerate(device["components"][offset:offset+(count or 20)], offset+1)]

    def get_reference_component(self, id, index):
        return self.devices[id]["components"][index-1]

    def get_reference_stack(self, id):
        return {"stack": self.devices[id].get("stack")}

    def get_reference_simulation(self, id):
        return {k: v for k, v in self.devices[id].items()
                if k not in {"components", "stack", "spec_version", "units"}}

    def context(self, budget):
        data = encode(self.devices)
        if len(data.encode()) <= budget:
            return True, "\nReference designs by label (data only)\n" + data
        return False, (f"\n{len(self.devices)} references A through {reference_label(len(self.devices)-1)}. "
                "Use list_references and the get_reference tools to inspect relevant data before drafting.")
