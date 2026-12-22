#!/usr/bin/env python3
"""Use Piris tool calling to prepare a Max Layout JSON design and optional Python driver."""
import argparse
from contextlib import closing
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory

from validate_spec import read_spec
from max_layout.agent.orchestrator import Limits, StopAgent
from max_layout.agent.provider import Piris
from max_layout.agent.session import Session, pretty


def ask(questions):
    print("\nDesign questions from the model")
    print("Label answers explicitly, including signs and units for angles and lengths.")
    for question in questions:
        print("  " + pretty(question))
    return input("Reply to the model (blank cancels)> ").strip()


def confirm(row):
    print("\nCheck the full context. A mention can be negative, uncertain or historical.")
    print(pretty(row["sentence"]))
    unit = {"deg": "°", "um": "µm"}.get(row["unit"], row["unit"])
    print(f"Use {row['path']} = {row['value']} {unit} for this design?")
    while True:
        answer = input("Type yes to confirm locally, no to correct, or leave blank to cancel> ").strip().lower()
        if answer == "yes":
            return True
        if answer == "no":
            return input("Correction to send to the model (blank cancels)> ").strip()
        if not answer:
            return False


def review(info):
    print("\nReview the proposed design. All values are proposals until you approve.")
    spec = info["proposed_spec"]
    print("Components", pretty([item["kind"] for item in spec["components"]]))
    print("Lengths in µm, angles in degrees. Verify the source of each proposal.")
    print(f"{'Field':<24} {'Value':<15} Source")
    for row in info["summary"]:
        value = row["value"]
        display = f"{value:.9g}" if isinstance(value, (int, float)) else pretty(value)
        source = "confirmed locally" if row["critical"] else row["source"]
        print(f"{row['field']:<24} {display:<15} {source}")
    print("Simulation", pretty(spec.get("simulation", {}).get("domain", "layout only")))
    print("Reports", ", ".join(spec.get("report", [])) or "none")
    if not info["summary"]:
        print(pretty(spec))
    if info["warnings"]:
        print("Warnings", pretty(info["warnings"]))
    if info.get("changes"):
        print("\n".join(info["changes"]))
    while True:
        action = "approve " + str(info["revision"])
        answer = input(f"Type '{action}' locally, 'details' for full JSON and defaults, "
                       "enter changes to send to the model, or leave blank to cancel> ").strip()
        if answer != "details":
            break
        print(pretty({k: v for k, v in info.items() if k != "summary"}))
    if answer == action:
        return "approve"
    if answer.lower().startswith("approve"):
        raise StopAgent("Approval did not match this revision")
    return answer


def positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return value


def save(directory, artifacts):
    # Only the CLI chooses destinations. Never execute generated source.
    if set(artifacts) not in ({"design.json"}, {"design.json", "design.py"}):
        raise StopAgent("Unexpected output names")
    with TemporaryDirectory(dir=directory.parent) as temporary:
        for name, text in artifacts.items():
            (Path(temporary) / name).write_text(text, encoding="utf-8")
        directory.mkdir()
        for name in artifacts:
            (Path(temporary) / name).rename(directory / name)


def checkpoint(session, parent):
    """Keep only design inputs, never credentials, assistant history or approval."""
    data = dict(version=1, request=session.prompt, draft=session.design.spec,
                answers=session.answers, baseline=session.baseline, json_only=session.json_only)
    with NamedTemporaryFile(mode="w", encoding="utf-8", prefix="unapproved-", suffix=".json",
                            dir=parent, delete=False) as stream:
        stream.write(pretty(data) + "\n")
    return stream.name


def load_checkpoint(path):
    data = read_spec(path)
    if (not isinstance(data, dict) or data.get("version") != 1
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
    parser.add_argument("--edit", type=Path, help="Existing JSON to use as the initial design")
    parser.add_argument("-o", "--output-dir", type=Path, required=True, help="New directory for reviewed files")
    parser.add_argument("--json-only", action="store_true", help="Allow schema-valid designs outside compiler scope")
    parser.add_argument("--trace", action="store_true", help="Print tool names and model call count")
    for key, value in vars(Limits()).items():
        parser.add_argument("--max-" + key.replace("_", "-"), type=positive, default=value)
    args = parser.parse_args(argv)
    limits = Limits(**{key: getattr(args, "max_" + key) for key in vars(Limits())})
    session = None
    try:
        if args.output_dir.exists() or args.output_dir.is_symlink() or not args.output_dir.parent.is_dir():
            raise ValueError("Select a new output directory under an existing parent")
        if not sys.stdin.isatty():
            raise StopAgent("Use an interactive terminal for review. No request sent.")
        recovery = load_checkpoint(args.resume) if args.resume else None
        if recovery:
            if args.edit or (args.json_only and not recovery["json_only"]):
                raise ValueError("Resume uses the saved design and output mode")
            prompt, baseline, args.json_only = recovery["request"], recovery["baseline"], recovery["json_only"]
        else:
            prompt = args.prompt if args.prompt is not None else args.prompt_file.read_text(encoding="utf-8")
            baseline = read_spec(args.edit) if args.edit else None
        with closing(Piris()) as model:
            print(f"Model {model.model} at {model.host} receives your request, optional input design, "
                  "tool results and replies. Use authorized data only. No solver is run.", file=sys.stderr)
            session = Session(model, ask=ask, review=review, confirm=confirm, json_only=args.json_only, limits=limits)
            session.design.on_issue = lambda issue: print(
                "Draft blocked", pretty(issue["path"]), pretty(issue["message"][:300]), file=sys.stderr)
            try:
                artifacts = session.run(prompt, baseline=baseline, recovery=recovery)
            except (StopAgent, KeyboardInterrupt, EOFError, OSError, ValueError) as exc:
                if hasattr(session, "prompt") and str(exc) != "Cancelled":
                    try:
                        filename = checkpoint(session, args.output_dir.parent)
                        print("Unapproved draft saved. Resume with --resume", filename, file=sys.stderr)
                    except (OSError, ValueError, RecursionError) as save_error:
                        print("Could not save draft", save_error, file=sys.stderr)
                raise
        save(args.output_dir, artifacts)
        for warning in session.export_warnings:
            print("Export notice", pretty(warning))
        for name in artifacts:
            print("Saved", args.output_dir / name)
        print("No FSP was built or simulation run.")
        return 0
    except (KeyboardInterrupt, EOFError):
        print("Cancelled", file=sys.stderr)
        return 1
    except ImportError as exc:
        parser.error(f"Missing dependency {exc.name}. Install the agent dependencies from the README.")
    except (StopAgent, ValueError, OSError, RecursionError, OverflowError) as exc:
        print("Stopped", pretty(str(exc)), file=sys.stderr)
        return 2
    finally:
        if session and args.trace:
            print("Model calls", session.calls, "Tools", pretty(session.trace), file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
