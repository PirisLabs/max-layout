import pytest

from max_layout.agent.session import Session
from max_layout.agent.analysis.reporting import Evidence


def test_report_uses_tool_values_and_rejects_invented_citations():
    s = Session(None)
    s.evidence = Evidence(s.registry, {"A": {"components": []}})
    eid = s.evidence.record("measure_path_length", {"id": "A", "kind": "Feedline"},
                            {"total": 1, "items": [{"geometric_length_um": 2062.75513545,
                                                   "longitudinal_span_um": 2000.}]})
    with pytest.raises(ValueError, match="Unknown evidence"):
        s.final_answer("complete", "Feedline", "See measurements.", evidence_ids=["E1000"])
    assert not s.finished
    s.final_answer("complete", "Feedline", "See measurements.", evidence_ids=[eid])
    report = s.evidence.report(s.analysis)
    assert "2,062.755135 µm" in report and "2,000 µm" in report
    assert "measure_path_length" in report and s.evidence.revisions["A"] in report


def test_requested_measurements_survive_omission_and_wrong_count():
    import json
    from max_layout.agent.orchestrator import Limits

    class Wrong:
        def complete(self, messages, tools, max_tokens):
            if len(messages) > 2:
                assert "Revise final_answer" in messages[-1]["content"]
            return dict(role="assistant", tool_calls=[dict(id=str(len(messages)), type="function",
                        function=dict(name="final_answer", arguments=json.dumps(dict(
                            status="complete", title="Comparison", answer_markdown="There are 8 labels."))))])

    devices = {"A": {"spec_version": 1, "components": [
        {"kind": "Euler racetrack", "params": {"racetrack_length": 5000, "R_eff": 100}}]}}
    s = Session(Wrong(), limits=Limits(model_calls=2))
    s.run("Show racetrack lengths and labels.", reference_mode=True, devices=devices)
    assert "5,000 µm" in s.analysis["table"]
    assert "8 labels" not in s.analysis["answer_markdown"]
    assert s.analysis["status"] == "partial"
    assert s.calls == 2
