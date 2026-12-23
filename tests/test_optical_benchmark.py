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


def test_engineering_references_and_evidence():
    from max_layout.agent.evidence import inspect
    from max_layout.spec_validation import SpecValidator

    suite = bench.optical_cases
    validator = SpecValidator()
    assert list(suite.FILES) == [f"{n:02}" for n in range(1, 51)]
    for key in suite.FILES:
        prompt, spec, quotes = suite.load_case(key)
        if key in suite.STOPS:
            assert spec is None
            continue
        assert not validator.issues(spec), key
        assert not inspect(spec, prompt, [], None, quotes, validator)[1], key
        assert bench.compile_payload(spec)["PORTS"], key


def test_wrong_route_and_reversed_launch_fail():
    for key in ("42", "36"):
        _, spec, _ = bench.optical_cases.load_case(key)
        changed = deepcopy(spec)
        if key == "42":
            changed["components"][1]["params"]["length"] += 1
        else:
            for obj in changed["objects"]:
                obj["params"]["order"] = 3 - obj["params"]["order"]
        assert bench.differences(changed, spec), key


def test_expected_stop_requires_relevant_reason_and_correct_tool():
    suite = bench.optical_cases
    for key in suite.STOPS:
        row = {}
        bench.attempt(key, None, row)
        assert row["status"] == "passed"
        assert not suite.correct_stop(key, "Input needed: What material?")
        assert not suite.correct_stop(key, "Chat request failed (503)")
    assert not suite.correct_stop("43", "Input needed: Which crystal cut?")
    assert not suite.correct_stop("44", "Model reported an unsupported request: fiber angle and offset")
    assert not suite.correct_stop("47", "Input needed: What etch depth and film thickness?")
    assert suite.correct_stop("48", "Input needed: Width must be positive. What width should I use?")


def test_invalid_input_cannot_pass_by_reaching_review():
    _, valid, quotes = bench.optical_cases.load_case("01")
    model = bench.Replay(bench.validate(valid, quotes), *bench.finish(1))
    row = {}
    bench.attempt("48", model, row)
    assert row["status"] == "mismatch"


def test_rotated_and_gaussian_builds():
    for key in ("16", "17"):
        row = {}
        bench.attempt(key, None, row)
        assert row["status"] == "passed"
        assert row["stage"] == "offline_driver"
