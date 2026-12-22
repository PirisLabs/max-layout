import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import prompt_to_spec as cli


def test_cli_with_scripted_tool_calls(tmp_path, monkeypatch):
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
    monkeypatch.setattr("builtins.input", lambda q: "yes" if "yes to confirm" in q else "approve 2")
    assert cli.main(args) == 2 and not target.exists()
    monkeypatch.setattr("builtins.input", lambda q: "yes" if "yes to confirm" in q else "approve 1")
    assert cli.main(args) == 0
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
    monkeypatch.setattr("builtins.input", lambda q: "yes" if "yes to confirm" in q else "approve 1")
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
