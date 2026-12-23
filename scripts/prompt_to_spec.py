#!/usr/bin/env python3
"""Ask questions about Max Layout references or prepare a reviewed design and optional driver."""
import argparse
import json
from contextlib import closing
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

from validate_spec import read_spec
from max_layout.spec_validation import unique_object
from max_layout.compiler.artifacts import save_artifacts
from max_layout.agent.orchestrator import Limits, StopAgent
from max_layout.agent.provider import Piris
from max_layout.agent.references import reference_label
from max_layout.agent.session import Session, pretty


LABELS = {
    "tfln_crystal_cut": "Crystal cut",
    "propagation_direction": "Propagation direction",
    "angle_theta": "Fiber angle",
    "fiber_offset": "Fiber offset",
    "h_total": "Silicon thickness",
    "frequency_start_ghz": "Start frequency",
    "frequency_stop_ghz": "Stop frequency",
    "ln_thickness_um": "LN thickness",
    "box_thickness_um": "BOX thickness",
    "etch_depth_um": "Etch depth",
    "wg_width": "Waveguide width",
    "N": "Periods",
    "alpha_t": "Taper angle",
    "target_wavelength_um": "Target wavelength",
    "wavelength_start_um": "Band start",
    "wavelength_stop_um": "Band stop",
}


def display(value):
    # Show text on one line without letting model content control the terminal.
    line = " ".join(str(value).split())
    return "".join(char if char.isprintable() else pretty(char)[1:-1] for char in line)


def label(row):
    return LABELS.get(row["field"], row["field"].replace("_", " ").capitalize())


def quantity(row):
    value = row["value"]
    if row["field"] == "tfln_crystal_cut" and value in ("X", "Y", "Z"):
        return f"{value}-cut"
    number = f"{value:.9g}" if isinstance(value, (int, float)) else display(value)
    unit = {"deg": "°", "um": " µm", "GHz": " GHz", "nm": " nm", "dB/cm": " dB/cm"}.get(row["unit"], "")
    return number + unit


def read_reply(prompt):
    while True:
        answer = input(prompt).strip()
        if not answer:
            print("No answer received. Please reply, type pause to save a draft, or cancel to exit.")
            continue
        if answer.lower() == "cancel":
            raise StopAgent("Cancelled")
        if answer.lower() == "pause":
            raise StopAgent("Paused")
        return answer


TOOL_PURPOSE = {
    "measure_footprints": "Measure component bounds",
    "measure_ebeam_fields": "Measure generated E-beam fields",
    "inspect_reference_metadata": "Read mask titles and packing",
    "inspect_component_fields": "Read selected nested settings",
    "compare_nested_fields": "Compare nested records",
    "group_components": "Count component groups",
    "inspect_ebeam_coverage": "Separate E-beam coverage roles",
    "inspect_layers": "Inspect generated layer occupancy",
    "get_bounding_box": "Measure layout bounds",
    "measure_geometry": "Measure polygon groups by layer",
    "compare_geometry": "Compare generated layouts",
    "measure_path_length": "Calculate geometric path lengths",
    "inspect_connections": "Inspect explicit connections",
    "inspect_polygon_groups": "Inspect Boolean polygon groups",
    "compare_components": "Compare component parameters",
    "diff_references": "Identify added, removed and changed components",
    "compare_placements": "Compare positions and orientations",
    "summarize_parameters": "Calculate parameter distributions",
    "compare_stacks": "Compare material stacks",
    "compare_simulations": "Compare simulation settings",
    "record_reference_notes": "Include comparison in the review",
    "find_reference_components": "Look up component dimensions and placement",
    "list_references": "List reference designs",
    "get_reference_design": "Read a reference design or component index",
    "get_reference_component": "Read a reference component",
    "get_reference_stack": "Read a reference material stack",
    "get_reference_simulation": "Read reference simulation settings",
    "get_spec_format": "Look up the JSON format and compiler limits",
    "list_components": "Find matching components",
    "get_component_capabilities": "Check available export workflows",
    "get_component_schema": "Look up parameter names, units and limits",
    "list_material_stacks": "Find material presets",
    "get_material_stack": "Read layers and allowed overrides",
    "get_simulation_schema": "Look up solver settings and available reports",
    "validate_spec": "Check the proposed JSON and its sources",
    "check_compiler_support": "Test the draft with the local compiler",
    "request_clarification": "Ask you for missing information",
    "compile_spec": "Request your review before saving checked files",
    "save_spec": "Request your review before saving JSON",
    "final_answer": "Return analytical findings",
    "report_unsupported": "Explain an unsupported request",
}


def result_summary(name, result):
    if isinstance(result, dict) and "error" in result:
        return "tool error"
    if name == "validate_spec":
        outcome = "passed" if result["valid"] else f'{len(result["issues"])} reported issues'
        return f'draft {result["revision"]} {outcome}'
    if name == "check_compiler_support":
        return "compiler check passed" if result["supported"] else "compiler feedback"
    if name in ("list_components", "list_material_stacks"):
        return f"{len(result)} matches"
    return {
        "compare_components": "matched component counts and parameter distributions",
        "diff_references": "component changes",
        "compare_placements": "placement differences",
        "compare_geometry": "generated layer comparisons",
        "inspect_layers": "source and exported layer counts",
        "measure_geometry": "GDS polygon measurements",
        "measure_path_length": "path measurements and limitations",
        "get_spec_format": "JSON format and limits",
        "get_component_capabilities": "available export workflows",
        "get_component_schema": "component parameters",
        "get_material_stack": "layer definitions",
        "get_simulation_schema": "simulation settings and reports",
        "request_clarification": "your answer",
        "compile_spec": "your correction",
        "save_spec": "your correction",
    }.get(name, "tool result")


def outgoing(session):
    # Summarize only the new messages. The provider receives the entire history.
    latest = []
    for message in reversed(session.messages):
        if message["role"] != "tool":
            break
        name = session.trace[-1 - len(latest)]
        latest.append(result_summary(name, json.loads(message["content"])))
    if latest:
        return "History and tools plus " + ", ".join(reversed(latest))
    if getattr(session, "rejected_batches", None) and session.rejected_batches[-1]["turn"] == session.calls - 1:
        batch = session.rejected_batches[-1]
        return f"Rejected {batch['requested']} calls before execution. {batch['remaining']} calls remain."
    if session.calls > 1:
        return "History and tools plus a reminder to choose a tool after a text-only reply"
    parts = ["Instructions", "your request"]
    if session.baseline is not None:
        parts.append("existing design")
    if session.devices is not None:
        if session.reference_mode:
            mode = "inline" if session.inline_references else "available through tools"
            parts.append(f"{len(session.devices)} reference designs {mode}")
        else:
            parts.append("input designs A and B")
    if session.design.spec is not None or session.answers:
        parts.append("saved session context")
    parts.append(f"{len(session.registry.definitions())} available tools")
    return ", ".join(parts)


def progress(trace, event, data, session):
    def status(line):
        print(line, file=sys.stderr, flush=True)

    if event == "model":
        if data == 1:
            status("\nProcessing your request.")
        if trace:
            status(f"\n[Call {data}] Agent → LLM   {outgoing(session)}"
                   f"  ·  tools {len(session.trace)}/{session.limits.tool_calls}"
                   f"  ·  model calls {data}/{session.limits.model_calls}")
    elif event == "tool":
        if trace:
            purpose = TOOL_PURPOSE.get(data, "Unknown tool")
            status(f"         LLM → Agent   {purpose} ({display(data)[:80]})")
        if data == "check_compiler_support":
            status("Checking geometry and preparing files locally. No simulation will run.")
    elif event == "validate_spec":
        revision = data["revision"]
        if data["valid"]:
            status(f"Draft {revision} passed validation.")
            return
        fields = ", ".join(dict.fromkeys(display(i["path"]) for i in data["issues"]))
        status(f"Draft {revision} needs changes ({fields}). Sending feedback to the model.")
        if trace:
            for issue in data["issues"]:
                message = display(issue["message"])
                if len(message) > 110:
                    message = message.split(" is not one of ")[0][:105] + " …"
                status(f"    {display(issue['path'])}  {message}")
    elif event == "check_compiler_support":
        status("Python check passed. Prepared " + ", ".join(data["outputs"]) if data["supported"] else
               "Compiler returned feedback to the model. " + display(data["reason"])[:180])
    elif event == "tool_error":
        status(f"Returning a tool error to the model ({display(data)}).")


def ask(questions):
    print("\nYour input is needed. Your response will be sent to the model.")
    for i, question in enumerate(questions, 1):
        print(f"  {i}. {display(question)}")
    return read_reply("Reply with field names and units > ")


def review(info):
    print(f"\nFinal review  ·  Draft {info['revision']}")
    for line in info.get("inputs", []):
        print(display(line))
    priority = {"source_change", "missing_simulation", "width_mismatch", "optical_export"}
    other_warnings = []
    for warning in info["warnings"]:
        if warning["code"] in priority:
            print("WARNING  " + display(warning["message"]))
        else:
            other_warnings.append(warning)
    spec = info["proposed_spec"]
    print("Files on approval  " + ", ".join(info.get("outputs", ["design.json"])))
    print("Components  " + ", ".join(display(item["kind"]) for item in spec["components"]))
    if "layout" in info:
        layout = info["layout"]
        print(f"GDS  {layout['polygon_count']} polygons · bounds {layout['bounding_box_um']} µm")
        for item in layout["components"]:
            link = item["attachment"]
            placement = f"({item['x']:.6g}, {item['y']:.6g}) µm · {item['orientation_deg']:g}°"
            if item["mirrored"]:
                placement += " · mirrored"
            if link:
                placement += (f" · {display(link['own_port'])} → "
                              f"#{link['target_uid']}.{display(link['target_port'])}")
            print(f"  #{item['uid']} {display(item['kind'])}  {placement}")
    print("Check the values and sources before saving.")
    for index, (item, defaults) in enumerate(zip(spec["components"], info["component_defaults"])):
        if defaults:
            print(f"  {display(item.get('id', index))} uses {len(defaults)} component defaults. Type details to inspect them.")
    print(f"{'Field':<24} {'Value':<15} Source")
    for row in info["summary"]:
        source = row["source"]
        name = label(row)
        if row["path"].startswith("components["):
            index = int(row["path"].split("]")[0].split("[")[1])
            item = spec["components"][index]
            if item.get("params", {}).get("excitation_type") == "gaussian_beam":
                name = name.replace("Fiber angle", "Beam angle").replace("Fiber offset", "Beam offset")
            if len(spec["components"]) > 1:
                name = display(item.get("id", index)) + " " + name
        print(f"{name:<24} {quantity(row):<15} {display(source)}")
    print("Simulation", pretty(spec.get("simulation", {}).get("domain", "layout only")))
    if info.get("preview"):
        print("Offline export", pretty(info["preview"]))
    if spec.get("objects"):
        print("Simulation objects", pretty(spec["objects"]))
    print("Reports", ", ".join(spec.get("report", [])) or "none")
    if not info["summary"]:
        print(pretty(spec))
    if other_warnings:
        print("Review these items")
        for warning in other_warnings:
            print(f"  - {display(warning['path'])}  {display(warning['message'])}")
    if info.get("changes"):
        print("\n".join(info["changes"]))
    while True:
        action = "approve " + str(info["revision"])
        answer = read_reply(f"Approve draft {info['revision']}? [y/n] or details > ")
        if answer != "details":
            break
        print(pretty({k: v for k, v in info.items() if k != "summary"}))
    if answer == action or answer.lower() in ("yes", "y"):
        return "approve"
    if answer.lower() in ("n", "no"):
        return "Correction: " + read_reply("Send the model your correction > ")
    if answer.lower().startswith("approve"):
        raise StopAgent("Approval did not match this revision")
    return answer


def positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return value


def save(directory, artifacts, *, verify=None):
    try:
        save_artifacts(directory, artifacts, verify=verify)
    except ValueError as exc:
        raise StopAgent(str(exc)) from exc


def checkpoint(session, parent):
    """Keep only design inputs, never credentials, assistant history or approval."""
    data = dict(version=1, request=session.prompt, draft=session.design.spec,
                answers=session.answers, baseline=session.baseline, json_only=session.json_only)
    if session.devices is not None:
        data["devices"] = session.devices
        data["reference_mode"] = session.reference_mode
        data["append_to"] = session.append_to
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
    if len(payload.encode()) > 64_000_000:
        raise ValueError("Checkpoint exceeds 64 MB")
    with NamedTemporaryFile(mode="w", encoding="utf-8", prefix="unapproved-", suffix=".json",
                            dir=parent, delete=False) as stream:
        stream.write(payload)
    return stream.name


def load_checkpoint(path):
    # A trusted checkpoint may contain several independently bounded designs.
    if path.stat().st_size > 64_000_000:
        raise ValueError("Checkpoint exceeds 64 MB")
    with path.open(encoding="utf-8") as stream:
        data = json.load(stream, object_pairs_hook=unique_object)
    if (not isinstance(data, dict) or data.get("version") != 1
            or not isinstance(data.get("reference_mode", False), bool)
            or (data.get("reference_mode") and not isinstance(data.get("devices"), dict))
            or not isinstance(data.get("request"), str)
            or not isinstance(data.get("json_only"), bool)
            or not isinstance(data.get("answers"), list)
            or not all(isinstance(a, dict) and isinstance(a.get("answer", a.get("requested_edit")), str)
                       for a in data["answers"])
            or not all(k in data and (data[k] is None or isinstance(data[k], dict))
                       for k in ("baseline", "draft"))):
        raise ValueError("Invalid draft checkpoint")
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt")
    source.add_argument("--prompt-file", type=Path)
    source.add_argument("--resume", type=Path, help="Resume a trusted local checkpoint with fresh checks")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--reference", type=Path, action="append", metavar="DESIGN",
                        help="Repeat for engineering or native project references A, B, C, ... in command order")
    parser.add_argument("--append-to", metavar="LABEL", help="Retain this native mask and add the new layout in mask.project.json")
    inputs.add_argument("--combine", type=Path, nargs=2, metavar=("A", "B"),
                        help="Use two engineering design.json files as inputs A and B")
    inputs.add_argument("--edit", type=Path, help="Engineering design.json to revise")
    parser.add_argument("-o", "--output-dir", type=Path, help="New directory for reviewed exports. Omit for read-only questions.")
    parser.add_argument("--json-only", action="store_true", help="Allow schema-valid designs outside compiler scope")
    parser.add_argument("--verify", action="store_true",
                        help="Recompile and check that Max Layout can open, save and reopen before publishing")
    parser.add_argument("--report", type=Path, help="Save an analytical Markdown report to a new file")
    parser.add_argument("--trace", action="store_true", help="Show live model requests, tool calls and validation feedback")
    for key in vars(Limits()):
        parser.add_argument("--max-" + key.replace("_", "-"), type=positive)
    args = parser.parse_args(argv)
    session = None
    try:
        if args.output_dir and (args.output_dir.exists() or args.output_dir.is_symlink() or not args.output_dir.parent.is_dir()):
            raise ValueError("Select a new output directory under an existing parent")
        if args.report and (args.report.exists() or args.report.is_symlink() or not args.report.parent.is_dir()):
            raise ValueError("Choose a new report path under an existing directory")
        interactive = sys.stdin.isatty()
        recovery = load_checkpoint(args.resume) if args.resume else None
        if recovery:
            if args.edit or args.combine or args.reference or args.append_to or (args.json_only and not recovery["json_only"]):
                raise ValueError("Resume uses the saved design and output mode")
            prompt, baseline, args.json_only = recovery["request"], recovery["baseline"], recovery["json_only"]
        else:
            prompt = args.prompt if args.prompt is not None else args.prompt_file.read_text(encoding="utf-8")
            baseline = read_spec(args.edit) if args.edit else None
        devices = recovery.get("devices") if recovery else None
        reference_mode = recovery.get("reference_mode", False) if recovery else bool(args.reference)
        defaults = Limits(tool_calls=100) if reference_mode else Limits()
        limits = Limits(**{key: getattr(args, "max_" + key) or value
                           for key, value in vars(defaults).items()})
        if args.combine or args.reference:
            devices = {}
            for i, path in enumerate(args.reference or args.combine):
                label_id = reference_label(i)
                try:
                    devices[label_id] = read_spec(path, limit_mb=16 if args.reference else 2)
                except ValueError as exc:
                    raise ValueError(f"Input {label_id}: {exc}") from exc
        append_to = recovery.get("append_to") if recovery else args.append_to
        if isinstance(baseline, dict) and baseline.get("format") == "photonic-layout-native":
            raise ValueError("Use --edit with engineering design.json. Open project.json in Max Layout.")
        verify = None
        if args.verify:
            if args.json_only:
                raise ValueError("--verify needs a compiled export. Remove --json-only.")
            from verify_export import verify
        with closing(Piris()) as model:
            context = "both input designs A and B" if devices else "optional input design"
            if reference_mode:
                context = f"data from {len(devices)} reference designs"
            print(f"Model {model.model} at {model.host} receives your request, {context}, "
                  "tool results and replies. Use authorized data only. No solver is run.", file=sys.stderr)
            def review_export(info):
                if not args.output_dir or not interactive:
                    raise StopAgent("Design export needs --output-dir and an interactive terminal for approval.")
                return review(info)

            session = Session(model, ask=ask if interactive else None, review=review_export,
                              json_only=args.json_only, limits=limits)
            session.progress = lambda event, data: progress(args.trace, event, data, session)
            if interactive and args.output_dir:
                print("You’ll review the design before saving. At any prompt, pause saves a draft "
                      "and cancel exits without saving.", file=sys.stderr)
            try:
                artifacts = session.run(prompt, baseline=baseline, recovery=recovery, devices=devices,
                                        reference_mode=reference_mode, append_to=append_to)
            except (StopAgent, KeyboardInterrupt, EOFError, OSError, ValueError) as exc:
                if args.output_dir and hasattr(session, "prompt") and str(exc) != "Cancelled":
                    try:
                        filename = checkpoint(session, args.output_dir.parent)
                        print("Unapproved draft saved. Resume with --resume", filename, file=sys.stderr)
                    except (OSError, ValueError, RecursionError) as save_error:
                        print("Could not save draft", save_error, file=sys.stderr)
                raise
        if session.analysis:
            result = session.analysis
            print(f"\n{display(result['title'])} ({result['status']})")
            if result["table"]:
                for line in result["table"].splitlines():
                    print(display(line))
                print("\nModel interpretation")
            for line in result["answer_markdown"].splitlines():
                print(display(line))
            for limitation in result["limitations"]:
                print("Limitation —", display(limitation))
            if args.report:
                with args.report.open("x", encoding="utf-8") as stream:
                    stream.write(session.evidence.report(result))
                print("Saved report", args.report)
            print("Analysis only. No design files created or verified.")
            return 0
        save(args.output_dir, artifacts, verify=verify)
        if verify:
            print("Verified project.json in Max Layout and matched the Python to a fresh compile.")
        for warning in session.export_warnings:
            print("Export notice", display(warning["message"]))
        for name in artifacts:
            print("Saved", args.output_dir / name)
        print("Engineering specification for --edit", args.output_dir / "design.json")
        if "mask.project.json" in artifacts:
            print("Open the combined mask in Max Layout", args.output_dir / "mask.project.json")
            print("The remaining files cover additions only.")
        elif "project.json" in artifacts:
            print("Open in Max Layout", args.output_dir / "project.json")
        if "design.py" in artifacts:
            print("Standalone build-only driver", args.output_dir / "design.py")
        print("No FSP was built or simulation run.")
        return 0
    except EOFError:
        print("Terminal input closed before review finished. No approved files written.", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrupted. No approved files written.", file=sys.stderr)
        return 1
    except ImportError as exc:
        parser.error(f"Missing dependency {exc.name}. Install the agent dependencies from the README.")
    except (StopAgent, ValueError, OSError, RecursionError, OverflowError) as exc:
        print("Stopped", pretty(str(exc)), file=sys.stderr)
        return 2
    finally:
        if session and args.trace:
            print(f"{session.calls} model calls · {len(session.trace)} tool calls", file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
