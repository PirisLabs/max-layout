import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import prompt_to_spec as cli


def test_cli_with_scripted_tool_calls(tmp_path, monkeypatch, capsys):
    spec = json.loads((Path(__file__).resolve().parents[1] / "examples/tfln_grating_coupler.json").read_text())

    class Model:
        model, host = "fake", "test.invalid"

        def complete(self, messages, tools, max_tokens):
            i = len(messages) // 2
            name, args = [("validate_spec", {"spec": spec, "quotes": {
                "tfln_crystal_cut": "X-cut", "propagation_direction": "+Y", "angle_theta": "7 degrees",
                "fiber_offset": "+5 µm" if "+5 µm" in messages[1]["content"] else "5 um",
                "etch_depth_um": "200 nm etch"}}), ("check_compiler_support", {"revision": 1}),
                          ("compile_spec", {"revision": 1})][i - 1]
            return dict(role="assistant", tool_calls=[dict(id=str(i), type="function",
                        function=dict(name=name, arguments=json.dumps(args)))])

        def close(self):
            pass

    monkeypatch.setattr(cli, "Piris", Model)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    target = tmp_path / "result"
    args = ["--prompt", "TFLN grating, X-cut, propagation +Y, fiber angle 7 degrees, fiber offset 5 um", "-o", str(target), "--trace"]
    monkeypatch.setattr("builtins.input", lambda q: "approve 2")
    assert cli.main(args) == 2 and not target.exists()
    replies = iter(["", " ", "", "y"])
    monkeypatch.setattr("builtins.input", lambda q: next(replies))
    assert cli.main(args) == 0
    output = capsys.readouterr()
    assert output.out.count("No answer received") == 3
    assert "Confirm 1 of 4" not in output.out and "Final review" in output.out
    assert "[Call 1]" in output.err and "Python check passed" in output.err
    assert "Agent → LLM   Instructions, your request" in output.err
    assert "LLM → Agent   Check the proposed JSON" in output.err
    assert "History and tools plus draft 1 passed" in output.err
    assert "History and tools plus compiler check passed" in output.err
    assert args[1] not in output.err
    assert json.loads((target / "design.json").read_text()) == spec
    assert (target / "design.py").is_file()
    assert cli.main(args) == 2


def test_fixed_output_names(tmp_path):
    with pytest.raises(cli.StopAgent):
        cli.save(tmp_path / "out", {"../test": "bad"})
    assert not (tmp_path / "test").exists()


def test_failure_checkpoint_revalidates_on_resume(tmp_path, monkeypatch, capsys):
    root = Path(__file__).resolve().parents[1] / "examples"
    spec = json.loads((root / "tfln_grating_coupler.json").read_text())
    prompt = (root / "tfln_grating_request.txt").read_text()

    class Model:
        model, host = "fake", "test.invalid"
        fail = True

        def complete(self, messages, tools, max_tokens):
            i = len(messages) // 2
            if i == 2 and self.fail:
                raise cli.StopAgent("Rate limit")
            name, args = [("validate_spec", {"spec": spec, "quotes": {
                "tfln_crystal_cut": "X-cut", "propagation_direction": "+Y", "angle_theta": "7 degrees",
                "fiber_offset": "+5 µm" if "+5 µm" in messages[1]["content"] else "5 um",
                "etch_depth_um": "200 nm etch"}}), ("save_spec", {"revision": 1})][i - 1]
            return dict(role="assistant", tool_calls=[dict(id=str(i), type="function",
                        function=dict(name=name, arguments=json.dumps(args)))])

        def close(self):
            pass

    monkeypatch.setattr(cli, "Piris", Model)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda q: "approve 1")
    target = tmp_path / "result"
    assert cli.main(["--prompt", prompt, "--json-only", "-o", str(target)]) == 2
    assert not target.exists()
    checkpoint, = tmp_path.glob("unapproved-*.json")
    saved = json.loads(checkpoint.read_text())
    assert saved["draft"] == spec and "approved" not in saved and "messages" not in saved
    Model.fail = False
    assert cli.main(["--resume", str(checkpoint), "-o", str(target)]) == 0
    assert json.loads((target / "design.json").read_text()) == spec
    output = capsys.readouterr().out
    assert "Field" in output and "request: 200 nm etch" in output


@pytest.mark.parametrize("command,reason", [("pause", "Paused"), ("cancel", "Cancelled")])
def test_question_requires_explicit_exit(monkeypatch, command, reason):
    replies = iter(["", command])
    monkeypatch.setattr("builtins.input", lambda q: next(replies))
    with pytest.raises(cli.StopAgent, match=reason):
        cli.ask(["Which crystal cut?"])


def test_context_keeps_units_and_escapes_terminal_controls():
    assert cli.display("Offset\n5 µm at 7°") == "Offset 5 µm at 7°"
    assert "\x1b" not in cli.display("\x1b[31m")


def test_trace_groups_new_results_without_reprinting_replies():
    from types import SimpleNamespace

    session = SimpleNamespace(
        calls=2,
        trace=["list_components", "get_material_stack", "compile_spec"],
        messages=[
            {"role": "tool", "content": "{}"},
            {"role": "assistant"},
            {"role": "tool", "content": "{}"},
            {"role": "tool", "content": '{"user_edit":"private correction"}'},
        ],
    )
    assert cli.outgoing(session) == "History and tools plus layer definitions, your correction"
    session.messages.append({"role": "user"})
    assert "text-only reply" in cli.outgoing(session)


def test_consolidated_review_labels_beam_and_handles_a_correction(monkeypatch, capsys):
    replies = iter(["details", "n", "Change the tilt to 8 degrees"])
    monkeypatch.setattr("builtins.input", lambda q: next(replies))
    info = dict(revision=1, proposed_spec={"components": [
        {"kind": "Grating coupler", "params": {"excitation_type": "gaussian_beam"}}]},
        component_defaults=[{"pitch": 0.8}], warnings=[], summary=[
            dict(path="components[0].params.angle_theta", field="angle_theta",
                 value=7, unit="deg", source="request: tilt 7 degrees")])
    assert "Change the tilt" in cli.review(info)
    output = capsys.readouterr().out
    assert "Beam angle" in output and "7°" in output and '"pitch": 0.8' in output
