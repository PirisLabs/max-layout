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
