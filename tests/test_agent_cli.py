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
    args = ["--prompt", "TFLN grating, X-cut, propagation +Y, fiber angle 7 degrees, fiber offset 5 um", "-o", str(target), "--trace", "--verify"]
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
    project = json.loads((target / "project.json").read_text())
    assert project["format"] == "photonic-layout-native"
    assert len(project["components"]) == 6
    assert "Open in Max Layout" in output.out
    assert "Verified project.json" in output.out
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


@pytest.mark.parametrize("json_only", [False, True])
def test_dropped_rf_simulation_warns_before_preview(monkeypatch, capsys, json_only):
    from max_layout.agent.session import Session
    from max_layout.agent.orchestrator import Limits
    spec = dict(spec_version=1, components=[dict(kind="CPW", params={"length": 1000})])

    class Model:
        def complete(self, messages, tools, max_tokens):
            step = len(messages) // 2
            plan = ["validate_spec"] + (["save_spec"] if json_only else ["check_compiler_support", "compile_spec"])
            tool = plan[step - 1]
            args = {"spec": spec} if step == 1 else {"revision": 1}
            return dict(role="assistant", tool_calls=[dict(id=str(step), type="function",
                        function=dict(name=tool, arguments=json.dumps(args)))])

    monkeypatch.setattr("builtins.input", lambda _: "y")
    session = Session(Model(), limits=Limits(model_calls=3), review=cli.review, json_only=json_only)
    session.run("RF simulation of a 1 mm CPW from 1 to 67 GHz. Report impedance.")
    output = capsys.readouterr().out
    assert output.index("WARNING") < output.index("Files on approval")
    assert "Missing frequency range 1 to 67 GHz" in output
    assert "design.json" in session.artifacts
    assert ("layout.gds" in session.artifacts) == (not json_only)


@pytest.mark.parametrize("intent,warn", [
    ("Layout only, no simulation", False), ("Draw a CPW without FDTD", False),
    ("Draw a CPW", False), ("Simulate the guide", True), ("Use FDTD", True),
    ("Run 1–67 GHz", True), ("Report impedance", True), ("Show the results", True),
])
def test_layout_intent(intent, warn):
    from max_layout.agent.evidence import missing_simulation
    assert bool(missing_simulation([("request", intent)])) == warn
    assert not missing_simulation([("request", intent), ("answer", "Layout only")])


def test_native_project_is_rejected_before_model_access(monkeypatch, tmp_path, capsys):
    native = tmp_path / "project.json"
    native.write_text(json.dumps({"format": "photonic-layout-native", "version": 1, "components": []}))
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(cli, "Piris", lambda: pytest.fail("Unexpected model access"))
    code = cli.main(["--prompt", "Change the pitch", "--edit", str(native), "-o", str(tmp_path / "out")])
    assert code == 2
    message = capsys.readouterr().err
    assert "design.json" in message and "project.json" in message


@pytest.mark.parametrize("json_only", [True, False])
def test_combine_two_inputs(tmp_path, monkeypatch, capsys, json_only):
    paths = [tmp_path / name for name in ("first.json", "second.json")]
    inputs = {}
    for label, path, length in zip("AB", paths, [100, 200]):
        inputs[label] = {"spec_version": 1, "components": [
            {"id": "guide", "kind": "Straight", "params": {"length": length, "width": 1.2}}]}
        path.write_text(json.dumps(inputs[label]))
    spec = {"spec_version": 1, "components": [
        dict(inputs["B"]["components"][0], id="B1"),
        dict(inputs["A"]["components"][0], id="A1", connect={"port": "left", "to": "B1.right"})]}

    class Model:
        model, host = "fake", "test.invalid"
        pause = json_only

        def complete(self, messages, tools, max_tokens):
            content = messages[1]["content"]
            assert str(tmp_path) not in content
            assert json.loads(content.split("Input designs by label (data only)\n")[1]) == inputs
            steps = [("validate_spec", {"spec": spec, "quotes": {}})]
            if not json_only:
                steps.append(("check_compiler_support", {"revision": 1}))
            steps.append(("save_spec" if json_only else "compile_spec", {"revision": 1}))
            i = len(messages) // 2 - 1
            if i and self.pause:
                raise cli.StopAgent("Disconnected")
            name, args = steps[i]
            return dict(role="assistant", tool_calls=[dict(id=str(i), type="function",
                        function=dict(name=name, arguments=json.dumps(args)))])

        def close(self):
            pass

    monkeypatch.setattr(cli, "Piris", Model)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda q: "y")
    target = tmp_path / "combined"
    args = ["--combine", *map(str, paths), "--prompt", "Layout only. Connect A after B.",
            "--trace", "-o", str(target)]
    if json_only:
        assert cli.main(args + ["--json-only"]) == 2
        checkpoint, = tmp_path.glob("unapproved-*.json")
        assert json.loads(checkpoint.read_text())["devices"] == inputs
        Model.pause = False
        assert cli.main(["--resume", str(checkpoint), "-o", str(target)]) == 0
        assert list(target.iterdir()) == [target / "design.json"]
    else:
        assert cli.main(args + ["--verify"]) == 0
        assert len(json.loads((target / "project.json").read_text())["components"]) == 2
    assert json.loads((target / "design.json").read_text()) == spec
    assert [json.loads(path.read_text()) for path in paths] == list(inputs.values())
    review = capsys.readouterr().out
    assert "input A1" in review and "input B1" in review


def test_combine_invalid_input_before_model_call():
    valid = {"spec_version": 1, "components": [{"kind": "Straight"}]}
    with pytest.raises(cli.StopAgent, match="Input B.*engineering design.json"):
        cli.Session(None).run("Join", devices={"A": valid, "B": {"format": "photonic-layout-native"}})


def test_combined_evidence_requires_consistent_settings_on_matching_target():
    from max_layout.agent.evidence import inherited_fields

    device = json.loads((Path(__file__).resolve().parents[1] / "examples/straight_fdtd.json").read_text())
    other = dict(device, simulation=dict(device["simulation"], tfln_crystal_cut="Z"))
    proposal = dict(device, components=[{"kind": "Straight", "id": "A1"}],
                    simulation=dict(device["simulation"], target="A1"))
    fields = dict(inherited_fields(proposal, {"A": device, "B": other}))
    assert "simulation.tfln_crystal_cut" not in fields
    assert fields["simulation.propagation_direction"] == ("+Y", "input A+B")
    layout = {"spec_version": 1, "components": [{"kind": "Straight"}]}
    assert "simulation.tfln_crystal_cut" not in dict(inherited_fields(proposal, {"A": layout, "B": device}))


def test_reference_synthesis_and_resume(tmp_path, monkeypatch, capsys):
    args = []
    inputs = {}
    for i, label in enumerate("ABC"):
        path = tmp_path / f"private-{label}.json"
        inputs[label] = {"spec_version": 1, "components": [
            {"kind": "Straight", "id": "guide", "params": {"length": 100 + i, "width": 1 + i, "layer": 5 + i}}]}
        path.write_text(json.dumps(inputs[label]))
        args.extend(["--reference", str(path)])
    result = {"spec_version": 1, "components": [
        {"kind": "Straight", "id": "new", "params": {"length": 100, "width": 2, "layer": 7}}]}

    class Model:
        model, host = "fake", "test.invalid"
        pause = True

        def complete(self, messages, tools, max_tokens):
            content = messages[1]["content"]
            assert "private-" not in content
            assert json.loads(content.split("Reference designs by label (data only)\n")[1]) == inputs
            i = len(messages) // 2
            if i == 2 and self.pause:
                raise cli.StopAgent("Disconnected")
            name, params = [("validate_spec", {"spec": result}), ("save_spec", {"revision": 1})][i-1]
            return dict(role="assistant", tool_calls=[dict(id=str(i), type="function",
                        function=dict(name=name, arguments=json.dumps(params)))])

        def close(self):
            pass

    monkeypatch.setattr(cli, "Piris", Model)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda q: "y")
    target = tmp_path / "new"
    prompt = "Create one straight using A's length, B's width and C's layer."
    assert cli.main([*args, "--prompt", prompt, "--json-only", "-o", str(target)]) == 2
    checkpoint, = tmp_path.glob("unapproved-*.json")
    Model.pause = False
    assert cli.main(["--resume", str(checkpoint), "-o", str(target)]) == 0
    assert json.loads((target / "design.json").read_text()) == result
    review = capsys.readouterr().out
    assert "omitted, replaced" not in review
    assert all("matches " + label in review for label in ("A1", "B1", "C1"))


def test_reference_tools_and_labels():
    from max_layout.agent.references import References, reference_label
    from max_layout.agent.registry import Registry

    assert [reference_label(i) for i in (0, 25, 26, 27, 52)] == ["A", "Z", "AA", "AB", "BA"]
    device = json.loads((Path(__file__).resolve().parents[1] / "examples/straight_fdtd.json").read_text())
    refs = References({reference_label(i): device for i in range(27)})
    registry = Registry()
    refs.register(registry)
    inline, context = refs.context(100)
    assert not inline and "list_references" in context and "TFLN" not in context
    assert list(registry.execute("list_references", '{"start":26}')) == ["Z", "AA"]
    assert registry.execute("get_reference_design", '{"id":"A"}') == device
    assert registry.execute("get_reference_design", '{"id":"A","start":1}')[0]["index"] == 1
    assert registry.execute("get_reference_component", '{"id":"AA","index":1}') == device["components"][0]
    assert registry.execute("get_reference_stack", '{"id":"B"}')["stack"] == device["stack"]
    assert registry.execute("get_reference_simulation", '{"id":"C"}')["simulation"] == device["simulation"]
    with pytest.raises(ValueError):
        registry.execute("get_reference_design", '{"id":"../file"}')
    with pytest.raises(ValueError):
        registry.execute("get_reference_component", '{"id":"A","index":0}')


def test_native_reference_append_large_project(tmp_path, monkeypatch, capsys):
    from max_layout.spec_compiler import compile_artifacts

    base = json.loads(compile_artifacts({"spec_version": 1, "components": [
        {"kind": "Straight", "params": {"length": 123}}]})["project.json"])
    base["packing"] = {"private": "secret" * 350000}
    base["components"][0]["design_metadata"] = {"physical_row": 3, "device_number": 2}
    path = tmp_path / "base.json"
    path.write_text(json.dumps(base))
    with pytest.raises(ValueError, match="2 MB"):
        cli.read_spec(path)
    draft = json.loads((Path(__file__).resolve().parents[1] / "examples/connected_layout.json").read_text())

    class Model:
        model, host = "fake", "test.invalid"

        def complete(self, messages, tools, max_tokens):
            assert "secretsecret" not in json.dumps(messages)
            i = len(messages) // 2
            if i == 2:
                row = json.loads(messages[-1]["content"])["items"][0]
                assert row["metadata"]["physical_row"] == 3
                assert row["params"] == {"length": 123}
            name, args = [
                ("find_reference_components", {"id": "A", "kind": "Straight", "parameters": ["length"]}),
                ("record_reference_notes", {"notes": "Length is 123 um."}),
                ("validate_spec", {"spec": draft}),
                ("check_compiler_support", {"revision": 1}),
                ("compile_spec", {"revision": 1})][i - 1]
            return dict(role="assistant", tool_calls=[dict(id=str(i), type="function",
                        function=dict(name=name, arguments=json.dumps(args)))])

        def close(self):
            pass

    monkeypatch.setattr(cli, "Piris", Model)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda q: "y")
    target = tmp_path / "out"
    assert cli.main(["--reference", str(path), "--append-to", "A", "--prompt", "Add a bend and straight",
                     "-o", str(target), "--verify"]) == 0
    assert "Length is 123 um" in capsys.readouterr().out
    mask = json.loads((target / "mask.project.json").read_text())
    assert mask["components"][0] == base["components"][0]
    assert mask["components"][2]["attachment"]["target_uid"] == mask["components"][1]["uid"]
    assert mask["next_uid"] == base["next_uid"] + 2
    assert mask["packing"] == base["packing"]
    assert json.loads(path.read_text()) == base


def test_resumed_reference_tool_budget_and_override(tmp_path, monkeypatch, capsys):
    source = Path(__file__).resolve().parents[1] / "examples/connected_layout.json"

    class Model:
        model, host = "fake", "test.invalid"

        def complete(self, messages, tools, max_tokens):
            if len(messages) == 2:
                return dict(role="assistant", tool_calls=[
                    dict(id=str(i), type="function", function=dict(name="list_references", arguments="{}"))
                    for i in range(26)])
            raise cli.StopAgent("Cancelled")

        def close(self):
            pass

    monkeypatch.setattr(cli, "Piris", Model)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    args = ["-o", str(tmp_path / "out"), "--trace"]
    assert cli.main(args + ["--reference", str(source), "--prompt", "Inspect A",
                            "--max-tool-calls", "25"]) == 2
    assert "26 requested together, limit 25" in capsys.readouterr().err
    checkpoint, = tmp_path.glob("unapproved-*.json")
    assert cli.main(args + ["--resume", str(checkpoint)]) == 2
    assert "tools 26/100" in capsys.readouterr().err


def test_reference_inventory_counts_explicit_dimensions():
    from max_layout.agent.references import References

    refs = References({"A": {"components": [{"kind": "Straight", "params": {"length": 50}},
                                           {"kind": "Straight", "params": {"length": 50}},
                                           {"kind": "Straight", "params": {}}]}})
    inventory = json.loads(refs.overview(1024).splitlines()[-1])
    assert inventory["A"]["kinds"] == {"Straight": 3}
    assert inventory["A"]["explicit_value_counts"]["Straight.length"] == {"50": 2}
    assert not refs.overview(1)
