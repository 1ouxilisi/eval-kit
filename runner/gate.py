# -*- coding: utf-8 -*-
"""CI gate: fail the build if the published baseline drifts below its floor.

    python3 -m runner.gate --metrics out/metrics.json --min-accuracy 0.85 --min-kappa 0.55

The point is not to celebrate a number. It is that any change to the rubric or
the rules that quietly makes the baseline worse should break the build rather
than ship. A metric nobody gates on is a metric nobody maintains.
"""
from __future__ import annotations

import argparse
import json
import sys


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--min-accuracy", type=float, default=0.0)
    ap.add_argument("--min-kappa", type=float, default=0.0)
    args = ap.parse_args(argv)

    with open(args.metrics, "r", encoding="utf-8") as f:
        m = json.load(f)

    problems = []
    if m.get("accuracy", 0.0) < args.min_accuracy:
        problems.append(f"accuracy {m.get('accuracy')} < {args.min_accuracy}")
    if m.get("cohens_kappa", 0.0) < args.min_kappa:
        problems.append(f"kappa {m.get('cohens_kappa')} < {args.min_kappa}")

    if problems:
        for p in problems:
            print(f"gate failed: {p}", file=sys.stderr)
        return 1

    print(f"gate passed: accuracy {m['accuracy']} · kappa {m['cohens_kappa']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
