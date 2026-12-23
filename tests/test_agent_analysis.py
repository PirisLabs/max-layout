import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import prompt_to_spec as cli
from max_layout.agent.session import Session


class Model:
    model, host = "fake", "test.invalid"
    steps = []

    def complete(self, messages, tools, max_tokens):
        name, args = self.steps.pop(0)
        return dict(role="assistant", tool_calls=[dict(id=str(len(messages)), type="function",
                    function=dict(name=name, arguments=json.dumps(args)))])

    def close(self):
        pass


@pytest.mark.parametrize("output", [True, False])
def test_noninteractive_comparison(tmp_path, monkeypatch, capsys, output):
    monkeypatch.setattr(cli, "Piris", Model)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    Model.steps = [("list_references", {}), ("final_answer", dict(status="complete",
                   title="Findings", answer_markdown="No CPW.\n\n|A|B|"))]
    path = Path(__file__).resolve().parents[1] / "examples/connected_layout.json"
    args = ["--reference", str(path), "--prompt", "Check for CPW"]
    if output:
        args += ["-o", str(tmp_path / "unused"), "--verify"]
    assert cli.main(args) == 0
    assert "No CPW.\n\n|A|B|" in capsys.readouterr().out
    assert not list(tmp_path.iterdir())


def test_partial_notes_survive_unsupported():
    Model.steps = [("record_reference_notes", {"notes": "Found a straight."}),
                   ("report_unsupported", {"reason": "Electrical length unavailable"})]
    session = Session(Model())
    assert session.run("Compare", reference_mode=True,
                       devices={"A": {"spec_version": 1, "components": [{"kind": "Straight"}]}}) == {}
    assert session.analysis["status"] == "partial"
    assert session.analysis["limitations"] == ["Electrical length unavailable"]


def test_analysis_cannot_supply_approval():
    session = Session(None)
    with pytest.raises(ValueError):
        session.registry.execute("final_answer", json.dumps(dict(title="x", status="complete",
                                 answer_markdown="x", approved=True)))
    assert not session.finished and not session.artifacts
