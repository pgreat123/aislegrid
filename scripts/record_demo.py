#!/usr/bin/env python3
"""Record real simulator runs and build the single-file animated demo."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from aislegrid.agent import run_scenario  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DEMO_SCENARIOS = ["flagship-gridlock", "urgent-arrival", "offline-robot",
                  "low-battery-start", "larger-fleet"]


def main() -> None:
    scenarios = []
    for name in DEMO_SCENARIOS:
        scenario = json.loads(
            (ROOT / "scenarios" / "dev" / f"{name}.json").read_text())
        entry = {"name": name, "grid": scenario["grid"]}
        for policy in ("v1", "v2"):
            result = run_scenario(scenario, policy, record_frames=True)
            entry[policy] = {"metrics": result.metrics,
                             "frames": result.frames}
            print(name, policy,
                  f"delivered {result.metrics['delivered']}/"
                  f"{result.metrics['orders']}",
                  f"deadlock_ticks {result.metrics['deadlock_ticks']}")
        scenarios.append(entry)
    data = {"scenarios": scenarios,
            "note": "Recorded simulator runs; deterministic policy adapter "
                    "(test-only), synthetic data."}
    (ROOT / "demo" / "data.json").write_text(json.dumps(data) + "\n")
    template = (ROOT / "demo" / "template.html").read_text()
    html = template.replace("/*__DATA__*/null", json.dumps(data))
    (ROOT / "demo" / "index.html").write_text(html)
    print(f"wrote {ROOT / 'demo' / 'index.html'} "
          f"({len(html) // 1024} KiB)")


if __name__ == "__main__":
    main()
