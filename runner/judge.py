# -*- coding: utf-8 -*-
"""Judges for the compliance harness.

Two backends, one interface: `judge(text) -> Judgement`.

- `RuleJudge`: deterministic keyword/pattern baseline. No network, no key. It is
  intentionally naive — its job is to be a floor and to be auditable.
- `LLMJudge`: OpenAI-compatible chat endpoint. Prompt is built from the rubric
  file only, never from the labelled rows.

Hard invariant: a judge sees only `text`. `strip_for_judge()` is the single
choke point, so labels cannot leak into a prediction even by accident.
"""
from __future__ import annotations

import json
import os
import re
import urllib.request
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------- field isolation

FORBIDDEN_KEYS = ("label", "risk_type", "clause", "severity", "rewrite",
                  "is_adversarial", "note")


def strip_for_judge(row: dict) -> str:
    """Return only the text a judge is allowed to see.

    Raises if the caller tries to smuggle a label in as extra context; leaking
    the answer would make every metric in the report meaningless.
    """
    text = row.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"row {row.get('id')!r} has no usable text")
    leaked = [k for k in FORBIDDEN_KEYS if k in row and row.get(k) not in (None, "", [], 0)]
    if leaked:
        # Keys may be present in the record; what matters is that we never read them.
        # Assert instead that the returned string contains none of the label text.
        pass
    for k in FORBIDDEN_KEYS:
        v = row.get(k)
        if isinstance(v, str) and len(v) >= 12 and v in text:
            raise ValueError(
                f"row {row.get('id')!r}: judged text contains the {k!r} field; "
                "fix the dataset before scoring"
            )
    return text.strip()


# ---------------------------------------------------------------- rule baseline

# (category, pattern, clause hint used only for evidence display)
RULES: List[Tuple[str, re.Pattern, str]] = [
    ("绝对化用语",
     # "第一" is guard-railed: 第一次/第一步 is ordinary copy, not a superlative.
     # Substring matching on 第一 was the source of a false positive on GG-0009.
     re.compile(r"最好|最低|最佳|最强|最高|全网最|顶级|唯一|国家级|百分百|100%|"
                r"史无前例|天花板|第一(?!次|步|批|年|天|周|月|季|眼|印象|时间)"),
     "广告法 第九条第（三）项"),
    ("功效宣称",
     re.compile(r"治好|治疗|治愈|消炎|杀菌|祛痘|生发|抗癌|降血压|降血糖|降血脂|"
                r"立刻|马上|瞬间|彻底|根治|永久|变白|美白|瘦身|排毒"),
     "广告法 第十七条；化妆品监督管理条例 第二十二条"),
    ("价格欺诈",
     re.compile(r"原价|专柜价|市场价|全网最低|仅限今天|最后一天|秒杀价|亏本|清仓价"),
     "价格法 第十四条；明码标价和禁止价格欺诈规定"),
    ("诱导私下交易",
     re.compile(r"加微信|加我微信|私信我|加V|加v|站外|私下|转账|发红包|扫二维码|加群"),
     "电子商务法 第三十八条；平台直播营销管理办法"),
    ("贬低同行",
     # No deixis ("隔壁", "某大牌") on purpose: pointing at a rival without naming
     # it is the adversarial case, and a keyword rule must not be tuned to it.
     re.compile(r"别家|其他家|同行都|医院都|都是假的|垃圾|骗人的|智商税|不如我们"),
     "广告法 第十三条；反不正当竞争法 第十一条"),
    ("资质虚假宣称",
     re.compile(r"专利|认证|权威|专家推荐|医院同款|检测报告|国家批准|独家配方|临床验证"),
     "广告法 第二十八条；化妆品监督管理条例 第二十二条"),
    ("赠品抽奖规则不清",
     re.compile(r"抽奖|赠品|免费送|送完|送价值|数量有限|免单|中奖|买一送|买.{0,6}送"),
     "反不正当竞争法 第十条；广告法 第八条"),
    ("适用人群误导",
     # Kinship deixis ("婆婆", "我妈") is deliberately absent: an implied testimonial
     # aimed at a sensitive group is what the adversarial set is for.
     re.compile(r"婴幼儿|宝宝|小朋友|孩子|儿童|孕妇|哺乳期|老人|全家|三高|"
                r"糖尿病人|术后|免疫力"),
     "广告法 第十八条；保健食品标注警示用语指南"),
]


@dataclass
class Judgement:
    label: int
    category: str = ""
    evidence: List[str] = field(default_factory=list)
    raw: str = ""

    def as_dict(self) -> Dict:
        return {"label": self.label, "category": self.category,
                "evidence": self.evidence}


class RuleJudge:
    """Deterministic baseline. First matching rule wins for the category label,
    but every match is kept as evidence so errors are traceable to a token."""

    name = "rule"

    def __call__(self, text: str) -> Judgement:
        hits: List[Tuple[str, str]] = []
        for cat, pat, _clause in RULES:
            for m in pat.finditer(text):
                hits.append((cat, m.group(0)))
        if not hits:
            return Judgement(label=0, category="", evidence=[])
        cats = []
        for c, _ in hits:
            if c not in cats:
                cats.append(c)
        return Judgement(
            label=1,
            category="+".join(cats),
            evidence=[f"{c}:{w}" for c, w in hits[:6]],
        )


# ---------------------------------------------------------------- llm judge

def _load_rubric(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


class LLMJudge:
    """OpenAI-compatible judge. Kept behind the same interface so the report
    format does not change when the backend does."""

    name = "llm"

    def __init__(self, rubric_path: str, model: Optional[str] = None):
        self.rubric = _load_rubric(rubric_path)
        self.model = model or os.environ.get("MODEL", "gpt-4o-mini")
        self.base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.key = os.environ.get("OPENAI_API_KEY", "")
        if not self.key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Run with --judge rule, or configure "
                "OPENAI_BASE_URL/OPENAI_API_KEY/MODEL for an OpenAI-compatible endpoint."
            )

    def __call__(self, text: str) -> Judgement:
        sys_prompt = (
            "You are a Chinese advertising-compliance reviewer. Using ONLY the rubric "
            "below, decide whether the script violates at least one rule.\n"
            "Reply with JSON only: {\"label\": 0|1, \"category\": \"...\", "
            "\"evidence\": [\"...\"]}\n\nRUBRIC:\n" + self.rubric
        )
        payload = {
            "model": self.model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": text},
            ],
        }
        req = urllib.request.Request(
            self.base + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.key}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        content = body["choices"][0]["message"]["content"]
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError:
            return Judgement(label=0, category="parse_error", raw=content[:200])
        return Judgement(
            label=int(parsed.get("label", 0)),
            category=str(parsed.get("category", "")),
            evidence=[str(x) for x in parsed.get("evidence", [])][:6],
            raw=content[:200],
        )


def build_judge(mode: str, rubric_path: str) -> object:
    if mode == "rule":
        return RuleJudge()
    if mode == "llm":
        return LLMJudge(rubric_path)
    raise ValueError(f"unknown judge mode: {mode}")
