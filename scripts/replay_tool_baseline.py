"""Replay saved model decisions offline. Stop at the first changed tool observation."""
import argparse
from collections import Counter
import json
import subprocess
from pathlib import Path

from tool_baseline import DATA, ROOT, StopAgent, digest, metrics, score


class Recorded:
    def __init__(self, record):
        self.record = record
        self.costs = []
        self.usage = []
        self.index = 0
        self.checked = 0
        self.diverged = False

    def complete(self, messages, tools, max_tokens):
        # A different observation invalidates the rest of the recorded decisions.
        results = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
        for i in range(self.checked, len(results)):
            if results[i] != self.record["events"][i]["result"]:
                self.diverged = True
                raise StopAgent("Changed tool response requires a fresh model decision")
        self.checked = len(results)
        if self.index == len(self.record["replies"]):
            raise StopAgent(self.record["stop"] or "No recorded reply")
        reply = self.record["replies"][self.index]
        self.index += 1
        return dict(role="assistant", **reply)


def replay(record):
    model = Recorded(record)
    original = record["metrics"]
    result = score(record["case"], model, repeat=original["repeat"])
    if result["reference_hashes"] != original["reference_hashes"]:
        raise ValueError("Reference changed")
    result["original_metrics"] = original
    result["original_passed"] = original["passed"]
    result["original_stop"] = original["stop_reason"]
    result["needs_new_reply"] = model.diverged or model.index == 0 or (
        model.index == len(record["replies"]) and model.index < original["model_calls"]
        and not result["complete"])
    if result["needs_new_reply"]:
        result["outcome"] = "needs_new_reply"
    result["recorded_replies_used"] = model.index
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if ROOT in args.output.resolve().parents:
        parser.error("Keep replay details outside Git")
    cases = [json.loads(line) for line in (DATA / "cases-v2.jsonl").read_text().splitlines()]
    with args.trajectory.open() as stream:
        config = json.loads(next(stream))
        if config["cases_hash"] != digest(cases):
            parser.error("Case definitions differ")
        rows = []
        for line in stream:
            record = json.loads(line)
            if record["case"] not in cases:
                parser.error("Unknown case")
            rows.append(replay(record))
    totals = Counter("needs_new_reply" if r["needs_new_reply"] else "passed" if r["passed"]
                     else "failed" for r in rows)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    report = dict(replay_revision=revision, original_config=config, original_passed=sum(r["original_passed"] for r in rows),
                  replay=totals, replay_metrics=metrics([r for r in rows if not r["needs_new_reply"]]),
                  results=rows)
    with args.output.open("x") as out:
        args.output.chmod(0o600)
        json.dump(report, out, indent=2)
    print(report["original_passed"], "original passes.", dict(totals))


if __name__ == "__main__":
    main()
