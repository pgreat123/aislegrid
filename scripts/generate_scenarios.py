#!/usr/bin/env python3
"""Write the 40 seeded scenarios and seal the holdout with hashes."""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from aislegrid.scenarios import build_all  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    splits = build_all()
    manifest = {}
    for split, scenarios in splits.items():
        out_dir = ROOT / "scenarios" / split
        out_dir.mkdir(parents=True, exist_ok=True)
        for scenario in scenarios:
            text = json.dumps(scenario, indent=2, sort_keys=True) + "\n"
            (out_dir / f"{scenario['name']}.json").write_text(text)
            if split == "holdout":
                manifest[scenario["name"]] = hashlib.sha256(
                    text.encode()).hexdigest()
    combined = hashlib.sha256(
        "".join(manifest[k] for k in sorted(manifest)).encode()).hexdigest()
    (ROOT / "scenarios" / "holdout_manifest.json").write_text(
        json.dumps({"algorithm": "sha256", "files": manifest,
                    "combined": combined}, indent=2) + "\n")
    print(f"dev={len(splits['dev'])} holdout={len(splits['holdout'])} "
          f"holdout_combined_sha256={combined}")


if __name__ == "__main__":
    main()
