"""Scoring and isolation checks without billable calls."""
from copy import deepcopy
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import benchmark_optical as bench


def test_resolved_design_comparison():
    reference = bench.case("straight")[1]
    draft = deepcopy(reference)
    draft["components"][0]["id"] = draft["simulation"]["target"] = "straight_1"
    draft["components"][0]["params"]["layer"] = 1
    draft["stack"] = {"preset": draft["stack"]}
    draft["report"].reverse()
    assert not bench.differences(draft, reference)
    draft["components"][0]["params"]["length"] = 51
    assert "GEOMETRY" in bench.differences(draft, reference)


def test_request_failure_does_not_end_batch(monkeypatch, tmp_path):
    class Endpoint:
        model = "test"

        def __init__(self):
            _, spec, quotes = bench.case("straight")
            self.replay = bench.Replay(bench.validate(spec, quotes), *bench.finish(1))
            self.first = True

        def complete(self, *args, **kwargs):
            if self.first:
                self.first = False
                raise bench.StopAgent("Chat request failed (503)")
            return self.replay.complete(*args, **kwargs)

        def close(self):
            pass

    log = tmp_path / "results.jsonl"
    monkeypatch.setattr(bench, "Piris", Endpoint)
    monkeypatch.setattr(sys, "argv", ["benchmark_optical.py", "--live", "--repeat", "2",
                                     "--case", "straight", "--output", str(log)])
    assert bench.main() == 1
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert [row["status"] for row in rows] == ["infrastructure_error", "passed"]
    assert "503" in rows[0]["reason"]


def test_missing_bend_report_is_repaired_before_review():
    prompt, spec, quotes = bench.case("bend")
    incomplete = deepcopy(spec)
    del incomplete["report"]
    model = bench.Replay(bench.validate(incomplete, quotes), bench.validate(spec, quotes), *bench.finish(2))
    reviews = []
    session = bench.Session(model, review=lambda info: reviews.append(info) or "approve")
    session.run(prompt)
    assert [r["revision"] for r in reviews] == [2]
    assert reviews[0]["proposed_spec"]["report"] == ["transmission", "reflection"]
    result = json.loads(next(m["content"] for m in session.messages if m["role"] == "tool"))
    assert not result["valid"] and not result["requires_input"]
    assert result["issues"][0]["code"] == "missing_report"
    assert all(name in result["issues"][0]["message"] for name in spec["report"])


def test_report_requirements_follow_user_edits():
    from max_layout.agent.evidence import missing_reports

    for device in bench.DEVICES:
        prompt, spec, _ = bench.case(device)
        reports = spec.pop("report")
        issues = missing_reports(spec, [("request", prompt)])
        assert all(name in issues[0]["message"] for name in reports)
    prompt, spec, _ = bench.case("bend")
    spec["report"] = ["transmission"]
    assert missing_reports(spec, [("request", prompt)])
    for edit in ("Omit reflection", "Report only transmission", "Don't include reflection"):
        assert not missing_reports(spec, [("request", prompt), ("answer", edit)])
    for text in ("Build a low reflection bend.", "Do not report reflection."):
        assert not missing_reports(spec, [("request", text)])
