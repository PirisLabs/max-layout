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
            name, args = [("validate_spec", {"spec": spec}), ("check_compiler_support", {"revision": 1}),
                          ("compile_spec", {"revision": 1})][i - 1]
            return dict(role="assistant", tool_calls=[dict(id=str(i), type="function",
                        function=dict(name=name, arguments=json.dumps(args)))])

        def close(self):
            pass

    monkeypatch.setattr(cli, "Piris", Model)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    target = tmp_path / "result"
    args = ["--prompt", "Make a grating", "-o", str(target), "--trace"]
    monkeypatch.setattr("builtins.input", lambda _: "approve 2")
    assert cli.main(args) == 2 and not target.exists()
    monkeypatch.setattr("builtins.input", lambda _: "approve 1")
    assert cli.main(args) == 0
    assert json.loads((target / "design.json").read_text()) == spec
    assert (target / "design.py").is_file()
    assert cli.main(args) == 2


def test_fixed_output_names(tmp_path):
    with pytest.raises(cli.StopAgent):
        cli.save(tmp_path / "out", {"../test": "bad"})
    assert not (tmp_path / "test").exists()
