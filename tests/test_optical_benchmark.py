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
