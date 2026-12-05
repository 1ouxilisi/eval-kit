# eval-kit — a reproducible evaluation harness for Chinese livestream-compliance judging

![eval](https://github.com/1ouxilisi/eval-kit/actions/workflows/eval.yml/badge.svg)

One command, one report: `docker compose up --build`.

**Why the baseline is 0.850 and not 1.000:** https://dev.to/1ouxilisi/i-could-have-shipped-a-100-eval-score-i-shipped-085-instead-j5a

中文版（为什么我退回了 0.85）：https://juejin.cn/post/7715389914183827475

Current baseline: **accuracy 0.850 · precision 1.000 · recall 0.824 · κ 0.583**
on the 20-item public slice. All three misses are adversarial items.

This is a working evaluation harness, not a notebook. It takes a labelled dataset,
runs a judge over it, and emits a report with per-category metrics, a disagreement
log and a metrics JSON that a reviewer can diff across runs.

## Why this exists

Most "AI evaluation" portfolios show a prompt and a screenshot. A reviewer cannot
tell whether the numbers are real, whether the judge is stable, or whether the set
leaks into the prompt. This harness is built around the three questions a technical
interviewer actually asks:

1. **Can you run it?** — `docker compose up --build`, no manual steps, no API key
   required. A deterministic rule baseline runs by default so the pipeline is
   reproducible offline.
2. **Do you know what the numbers mean?** — per-category precision/recall, not just
   one accuracy figure. A single high-severity miss on a 20-item set is a 5-point
   accuracy swing; the report shows it explicitly.
3. **Can you separate the judge from the data?** — the dataset holds labels; the
   judge never sees `label`, `risk_type`, `clause`, `rewrite` or `note`. Only
   `text` goes in. This is enforced in code (`runner/judge.py::strip_for_judge`),
   not by convention.

## Quick start

```bash
docker compose up --build
# -> out/report.md, out/metrics.json, out/disagreements.jsonl
```

Local run without Docker (Python 3.9+, standard library only):

```bash
python3 -m runner.main --data data/eval_set.jsonl --out out
```

| metric | value |
|---|---|
| accuracy | 0.850 |
| precision | 1.000 |
| recall | 0.824 |
| F1 | 0.903 |
| Cohen's κ | 0.583 |
| missed violations | 3 (all adversarial) |

## Verify the harness itself

```bash
make test    # 20 checks: metric invariants, label isolation, rule guard rails
make run     # regenerate out/report.md
make docker  # the exact command a reviewer runs
```

`runner/selftest.py` is not decoration. It checks the two ways an eval harness
usually lies:

- **a judge that can see the label** — `strip_for_judge()` raises if the judged
  text contains a labelled field, so a leak fails loudly instead of inflating
  the score;
- **rules that quietly widen until they match everything** — the guard rail
  asserts that "第一次使用" stays clean while "全网最低价" fires.

CI runs the self-test on Python 3.11 / 3.13 and then gates on the floor
(`runner/gate.py --min-accuracy 0.85 --min-kappa 0.55`). A change that makes the
baseline worse breaks the build rather than shipping.

## Layout

```
eval-kit/
├── data/eval_set.jsonl      # 20 labelled Chinese livestream scripts
├── rubric/rubric.md         # 8 risk categories, clause mapping, decision rules
├── runner/
│   ├── judge.py             # rule baseline + optional LLM judge, field isolation
│   ├── metrics.py           # confusion matrix, P/R/F1, per-category, Cohen's kappa
│   └── main.py              # CLI: load -> judge -> score -> report
└── out/                     # generated: report.md, metrics.json, disagreements.jsonl
```

## Judge modes

- `--judge rule` (default): keyword/pattern baseline over the 8 categories. Fully
  deterministic, no network, no key. Establishes a floor.
- `--judge llm`: calls an OpenAI-compatible endpoint (`OPENAI_BASE_URL`,
  `OPENAI_API_KEY`, `MODEL`). The prompt is built from `rubric/rubric.md` only.

The point of shipping both is the gap between them. A rule baseline that beats a
general model on this narrow task is a result worth reporting; a rule baseline that
loses tells you where the model is actually adding value.

## Dataset

20 items, 8 risk categories, 3 adversarial items (`is_adversarial=1`) written to
defeat keyword matching — e.g. compliant text that *sounds* promotional, and
violations expressed without any banned word. Field-level schema is documented in
`rubric/rubric.md`.

Labels are human-assigned with a second reviewer on high-severity items; the
agreement figure is reported in `out/report.md` as a provenance note, not as a
metric of the judge.

## What the report contains

- headline accuracy / precision / recall / F1 / Cohen's kappa
- per-category breakdown with support counts
- severity-weighted miss count (a missed 高-severity item is weighted 3x)
- disagreement log with the judge's matched evidence, so every error is traceable
  to a token

## Available for contract work

I take on evaluation design engagements: rubric authoring, labelled-set construction,
harness engineering, and the reproducibility work that makes a score defensible.

- Remote, UTC+8, 35 hours/week available
- Independent contractor — can invoice and receive payment by Payoneer or bank
  transfer; no US entity needed on either side
- Contact: 1401360873@qq.com · [github.com/1ouxilisi](https://github.com/1ouxilisi)

If you are about to build an eval set and the first question is "what counts as
correct", that is the conversation I want.

## Licence

Data: CC BY-NC 4.0. Code: MIT.
