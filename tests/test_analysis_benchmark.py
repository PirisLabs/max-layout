"""Offline regression benchmark. Deliberately omit all measurements in the scripted reply."""
import json
from pathlib import Path

import pytest

from max_layout.agent.session import Session

CASES = [json.loads(line) for line in (Path(__file__).resolve().parents[1] /
         "examples/analysis_benchmark.jsonl").read_text().splitlines()]


def mask(first):
    items = []

    def add(kind, params, **extra):
        uid = len(items) + 1
        items.append(dict(uid=uid, kind=kind, params=params, x=uid*10, y=0,
                          mirrored=False, orientation_deg=0, attachment=None, **extra))

    for i in range(16):
        add("Euler racetrack", dict(racetrack_length=[5652.19566365, 6782.63479638][(i%4)//2],
                                    R_eff=100, points=401, width=1.2, layer=1, datatype=0))
        items[-1].update(x=(i%4)*4000, y=(i//4)*1000)
    add("Feedline", dict(input_straight_length=550, output_straight_length=550, offset=100,
                         pre_coupling_straight_length=200, post_coupling_straight_length=200,
                         Lc=100, s_bend_length=200, add_output_s_bend=True, add_grating_couplers=False,
                         wg_width=1.2, layer=200, datatype=0))
    add("Text / Number", dict(text="Mask Alpha" if first else "Mask Beta", height=20, layer=3, datatype=0))
    for i, role in enumerate(["device"]*16 + ["global_marker", "mask_title"]):
        add("E-beam multipass", dict(explicit_fields=[dict(bounds=[0, 0, 100, 100], field_key="p")],
                                    manual_field_order={"p": 1} if first else {}),
            design_metadata=dict(geometry_role=role + "_ebeam_coverage"))
    if not first:
        for i in range(16):
            add("Boolean geometry", dict(operation="label RT_" + str(40 if i < 8 else 50),
                                         polygons=[[[0, 0], [1, 0], [0, 1]]]*6, layer=3, datatype=0))
    return dict(format="photonic-layout-native", version=1, components=items, next_uid=len(items)+1,
                next_group_id=1, next_array_id=1, next_module_instance_id=1, layer_map={})


class Omission:
    def complete(self, messages, tools, max_tokens):
        args = dict(status="complete", title="Comparison", answer_markdown="See the measurements.")
        return dict(role="assistant", tool_calls=[dict(id="answer", type="function",
                    function=dict(name="final_answer", arguments=json.dumps(args)))])


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
def test_analysis_benchmark(case):
    s = Session(Omission())
    assert s.run(case["prompt"], devices={"A": mask(True), "B": mask(False)}, reference_mode=True) == {}
    assert s.analysis["status"] == "complete", s.analysis["table"]
    for text in case["expected"]:
        assert text in s.analysis["table"]
