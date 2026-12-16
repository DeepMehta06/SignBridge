"""Run one pilot experiment from a JSON config (fields of ``PilotConfig``).

Usage:
    python -m scripts.phase3_pilot.train_pilot --config configs/phase3_pilot/E0.json [--set max_steps=50]
"""

from __future__ import annotations

import argparse
import json

from backend.phase3.training.pilot import PilotConfig, PilotTrainer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="overrides key=json_value")
    args = ap.parse_args()
    raw = json.loads(open(args.config, encoding="utf-8").read())
    for item in args.set:
        k, v = item.split("=", 1)
        try:
            raw[k] = json.loads(v)
        except json.JSONDecodeError:
            raw[k] = v
    summary = PilotTrainer(PilotConfig(**raw)).train()
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
