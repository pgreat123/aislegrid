#!/usr/bin/env python3
"""Run v1 and v2 on the dev scenarios with identical seeds.

Uses the deterministic policy adapter (test-only): these numbers measure
simulator and policy behaviour, not a model. Real-model evaluation is a
separate phase with the OpenAI-compatible adapter.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from aislegrid.agent import run_scenario  # noqa: E402
from aislegrid.tracing import Tracer  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SUM_KEYS = ["orders", "delivered", "delivered_on_time", "delivered_late",
            "undelivered", "deadlock_episodes", "deadlock_ticks",
            "collision_events", "distance", "idle_ticks", "wait_ticks",
            "model_calls", "tool_calls", "tool_errors", "ticks"]


def main() -> None:
    scenario_files = sorted((ROOT / "scenarios" / "dev").glob("*.json"))
    rows = []
    for path in scenario_files:
        scenario = json.loads(path.read_text())
        for policy in ("v1", "v2"):
            tracer = Tracer(
                local_path=ROOT / "traces" / f"{scenario['name']}-{policy}.jsonl",
                conversation_id=f"{scenario['name']}-{policy}")
            result = run_scenario(scenario, policy, tracer=tracer)
            rows.append(result.metrics)
    summary = {}
    for policy in ("v1", "v2"):
        subset = [r for r in rows if r["policy"] == policy]
        summary[policy] = {key: sum(r[key] for r in subset)
                           for key in SUM_KEYS}
        summary[policy]["scenarios"] = len(subset)
        summary[policy]["fully_delivered_scenarios"] = sum(
            1 for r in subset if r["undelivered"] == 0)
    output = {
        "adapter": "deterministic-policy-test-only",
        "note": "Policy/simulator behaviour only; not model evaluation. "
                "Tokens are null because no model was called.",
        "summary": summary,
        "per_scenario": rows,
    }
    out = ROOT / "results" / "eval_dev.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(output, indent=2) + "\n")
    print(f"{'metric':<28}{'v1':>10}{'v2':>10}")
    for key in ["scenarios", "fully_delivered_scenarios"] + SUM_KEYS:
        print(f"{key:<28}{summary['v1'][key]:>10}{summary['v2'][key]:>10}")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
