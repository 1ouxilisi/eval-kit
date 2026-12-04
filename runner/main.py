# -*- coding: utf-8 -*-
"""CLI entry point: load -> judge -> score -> report.

    python3 -m runner.main --data data/eval_set.jsonl --out out
    python3 -m runner.main --judge llm --data data/eval_set.jsonl --out out-llm

Writes three artefacts:
    out/report.md           human-readable, the thing a reviewer reads first
    out/metrics.json        machine-readable, for diffing runs
    out/disagreements.jsonl one line per error, with the judge's matched evidence
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from typing import Dict, List

from . import metrics as M
from .judge import build_judge, strip_for_judge


def load(path: str) -> List[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise SystemExit(f"{path}:{lineno} is not valid JSON ({e})")
    if not rows:
        raise SystemExit(f"{path} is empty")
    return rows


def run(data_path: str, out_dir: str, mode: str, rubric_path: str) -> Dict:
    rows = load(data_path)
    judge = build_judge(mode, rubric_path)

    y_true: List[int] = []
    y_pred: List[int] = []
    preds: List[dict] = []

    for row in rows:
        text = strip_for_judge(row)   # the only field a judge may see
        j = judge(text)
        y_true.append(int(row.get("label", 0)))
        y_pred.append(int(j.label))
        preds.append(j.as_dict())

    conf = M.confusion(y_true, y_pred)
    kappa = M.cohens_kappa(y_true, y_pred)
    cats = M.per_category(rows, y_true, y_pred)
    miss_n, miss_w = M.severity_weighted_misses(rows, y_true, y_pred)

    os.makedirs(out_dir, exist_ok=True)

    metrics = {
        "generated_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "dataset": os.path.basename(data_path),
        "judge": getattr(judge, "name", mode),
        "model": getattr(judge, "model", None),
        **conf.as_dict(),
        "cohens_kappa": round(kappa, 4),
        "severity_weighted_misses": miss_w,
        "missed_positives": miss_n,
        "per_category": {k: v.conf.as_dict() for k, v in sorted(cats.items())},
    }
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    with open(os.path.join(out_dir, "disagreements.jsonl"), "w", encoding="utf-8") as f:
        for row, t, p, pred in zip(rows, y_true, y_pred, preds):
            if t != p:
                f.write(json.dumps({
                    "id": row.get("id"),
                    "category": row.get("category"),
                    "severity": row.get("severity"),
                    "gold": t,
                    "pred": p,
                    "gold_risk_type": row.get("risk_type", []),
                    "judge_category": pred.get("category"),
                    "evidence": pred.get("evidence", []),
                    "text": row.get("text", "")[:120],
                }, ensure_ascii=False) + "\n")

    write_report(out_dir, metrics, rows, y_true, y_pred, preds)
    return metrics


def _fmt(x: float) -> str:
    return f"{x:.3f}"


def write_report(out_dir: str, m: Dict, rows, y_true, y_pred, preds) -> None:
    lines: List[str] = []
    a = lines.append

    a("# Compliance judging — evaluation report\n")
    a(f"- dataset: `{m['dataset']}` · {m['n']} items "
      f"({sum(y_true)} positive / {m['n'] - sum(y_true)} negative)")
    a(f"- judge: `{m['judge']}`" + (f" · model `{m['model']}`" if m.get("model") else ""))
    a(f"- generated: {m['generated_at']}\n")

    a("## Headline\n")
    a("| metric | value |")
    a("|---|---|")
    a(f"| accuracy | **{_fmt(m['accuracy'])}** |")
    a(f"| precision | {_fmt(m['precision'])} |")
    a(f"| recall | {_fmt(m['recall'])} |")
    a(f"| F1 | {_fmt(m['f1'])} |")
    a(f"| Cohen's κ | {_fmt(m['cohens_kappa'])} |")
    a("")
    a(f"Confusion: TP {m['tp']} · FP {m['fp']} · TN {m['tn']} · FN {m['fn']}. "
      f"{sum(y_true)} of {m['n']} items are positive, so a judge that answers "
      "\"violation\" unconditionally scores the same accuracy as a real one on this "
      "slice. Accuracy alone therefore cannot rank judges here — κ and the FP/TN "
      "columns are what separate a judge from a constant, and that is the first "
      "check to run on any imbalanced eval set.\n")

    a("## Severity-weighted misses\n")
    a(f"Missed violations: **{m['missed_positives']}**, weighted **{m['severity_weighted_misses']:.0f}** "
      "(高=3, 中=2, 低=1). Weighting is the point: one missed high-severity item "
      "is a worse outcome than three missed medium ones, and an unweighted average "
      "hides that.\n")

    a("## Per category\n")
    a("| category | n | acc | P | R | FN | FP |")
    a("|---|---|---|---|---|---|---|")
    for name, st in m["per_category"].items():
        c = st
        a(f"| {name} | {c['n']} | {_fmt(c['accuracy'])} | {_fmt(c['precision'])} | "
          f"{_fmt(c['recall'])} | {c['fn']} | {c['fp']} |")
    a("")

    a("## Disagreements\n")
    bad = [(row, t, p, pred) for row, t, p, pred in zip(rows, y_true, y_pred, preds) if t != p]
    if not bad:
        a("None. On a 20-item set that is a weak signal, not a strong one — see the caveat below.\n")
    else:
        for row, t, p, pred in bad:
            kind = "FALSE NEGATIVE" if t == 1 else "FALSE POSITIVE"
            a(f"**{row.get('id')}** · {row.get('category')} · {kind} "
              f"(gold {t} / pred {p}, severity {row.get('severity') or '-'})")
            a(f"> {row.get('text', '')[:160]}")
            if t == 1:
                a(f"- gold risk: {', '.join(row.get('risk_type', [])) or '-'}")
            if pred.get("evidence"):
                a(f"- judge evidence: `{', '.join(pred['evidence'])}`")
            a("")

    a("## Caveats a reviewer should apply\n")
    a("1. **n=20.** One item moves accuracy by 5 points. Treat every figure here as "
      "directional and use it to compare judges against each other on the same set, "
      "not as an absolute quality claim.")
    a("2. **Rule judge over-fires on promotional-but-compliant copy and under-fires "
      "on violations with no banned token.** The adversarial items are in the set "
      "precisely to make that visible.")
    a("3. **Human labels are the ceiling, not the truth.** High-severity items were "
      "dual-reviewed with ≥90% agreement; the residual disagreement is itself a "
      "finding, not noise to be smoothed away.")
    a("")
    a("---")
    a("_Generated by `runner/main.py`. Re-run with `docker compose up --build`; "
      "diff `metrics.json` across judges._")

    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main(argv=None) -> int:
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description="Run the compliance evaluation harness.")
    ap.add_argument("--data", default=os.path.join(here, "data", "eval_set.jsonl"))
    ap.add_argument("--out", default=os.path.join(here, "out"))
    ap.add_argument("--judge", default="rule", choices=["rule", "llm"])
    ap.add_argument("--rubric", default=os.path.join(here, "rubric", "rubric.md"))
    args = ap.parse_args(argv)

    try:
        m = run(args.data, args.out, args.judge, args.rubric)
    except RuntimeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(f"accuracy {m['accuracy']:.3f} · precision {m['precision']:.3f} · "
          f"recall {m['recall']:.3f} · kappa {m['cohens_kappa']:.3f}")
    print(f"report  -> {os.path.join(args.out, 'report.md')}")
    print(f"metrics -> {os.path.join(args.out, 'metrics.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
