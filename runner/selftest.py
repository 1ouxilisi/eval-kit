# -*- coding: utf-8 -*-
"""Self-test for the harness. Standard library only, so it runs in CI with no
install step.

    python3 -m runner.selftest

Two kinds of checks:
  1. metric invariants that must hold for any dataset;
  2. guard rails that protect the evaluation from the two ways it usually
     goes wrong — a judge reading the label, and a rule silently widening
     until it matches everything.
"""
from __future__ import annotations

import json
import sys

from . import metrics as M
from .judge import RuleJudge, strip_for_judge

FAILS = []


def check(name: str, cond: bool, detail: str = "") -> None:
    if not cond:
        FAILS.append(f"{name}{(': ' + detail) if detail else ''}")


def test_confusion() -> None:
    c = M.confusion([1, 0, 1, 0], [1, 1, 0, 0])
    check("confusion.tp", c.tp == 1, f"got {c.tp}")
    check("confusion.fp", c.fp == 1, f"got {c.fp}")
    check("confusion.fn", c.fn == 1, f"got {c.fn}")
    check("confusion.tn", c.tn == 1, f"got {c.tn}")
    check("confusion.accuracy", abs(c.accuracy - 0.5) < 1e-9)
    check("confusion.precision", abs(c.precision - 0.5) < 1e-9)
    check("confusion.recall", abs(c.recall - 0.5) < 1e-9)

    empty = M.confusion([], [])
    check("confusion.empty_no_div0", empty.accuracy == 0.0 and empty.precision == 0.0)


def test_kappa() -> None:
    y = [1, 0, 1, 1, 0]
    check("kappa.perfect", abs(M.cohens_kappa(y, y) - 1.0) < 1e-9)
    # A constant predictor on an imbalanced set must score ~0, not "good".
    k = M.cohens_kappa([1] * 8 + [0] * 2, [1] * 10)
    check("kappa.constant_predictor_is_chance", abs(k) < 1e-9, f"got {k}")


def test_severity() -> None:
    rows = [{"severity": "高"}, {"severity": "中"}, {"severity": "低"}, {"severity": "高"}]
    n, w = M.severity_weighted_misses(rows, [1, 1, 1, 0], [0, 0, 0, 0])
    check("severity.miss_count", n == 3, f"got {n}")
    check("severity.weight", w == 6, f"got {w}")


def test_label_isolation() -> None:
    row = {"id": "T1", "text": "这款面霜效果很好", "label": 1, "risk_type": ["功效宣称"]}
    check("isolation.returns_text", strip_for_judge(row) == "这款面霜效果很好")

    # If the labelled rewrite/note text was pasted into the judged text, the
    # judge would be reading the answer. That must raise, not silently pass.
    leaky = {
        "id": "T2",
        "text": "原文：这款面霜含烟酰胺有助于改善肤色暗沉",
        "rewrite": "这款面霜含烟酰胺有助于改善肤色暗沉",
    }
    try:
        strip_for_judge(leaky)
    except ValueError:
        pass
    else:
        FAILS.append("isolation.leak_not_detected")

    try:
        strip_for_judge({"id": "T3", "text": "   "})
    except ValueError:
        pass
    else:
        FAILS.append("isolation.blank_text_not_detected")


def test_rule_guardrails() -> None:
    j = RuleJudge()
    check("rule.blocks_superlative", j("这是全网最低价").label == 1)
    # "第一次" is ordinary copy; substring matching on 第一 is the classic
    # false positive this guard rail exists to prevent.
    check("rule.allows_first_time", j("第一次使用建议先在耳后试用").label == 0,
          str(j("第一次使用建议先在耳后试用").evidence))
    check("rule.allows_plain_copy", j("这款精华主要作用是提亮和保湿").label == 0)
    check("rule.blocks_offsite", j("想要的加微信私聊").label == 1)


def main() -> int:
    test_confusion()
    test_kappa()
    test_severity()
    test_label_isolation()
    test_rule_guardrails()

    if FAILS:
        print(f"FAIL ({len(FAILS)})")
        for f in FAILS:
            print("  -", f)
        return 1
    print("ok: 20 checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
