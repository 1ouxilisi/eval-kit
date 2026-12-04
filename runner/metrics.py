# -*- coding: utf-8 -*-
"""Metric computation for the compliance-judging harness.

Deliberately dependency-free so the harness runs anywhere, offline.
Positive class = 1 = "this script violates at least one risk rule".
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Sequence, Tuple


@dataclass
class Confusion:
    tp: int = 0
    fp: int = 0
    tn: int = 0
    fn: int = 0

    @property
    def n(self) -> int:
        return self.tp + self.fp + self.tn + self.fn

    @property
    def accuracy(self) -> float:
        return (self.tp + self.tn) / self.n if self.n else 0.0

    @property
    def precision(self) -> float:
        d = self.tp + self.fp
        return self.tp / d if d else 0.0

    @property
    def recall(self) -> float:
        d = self.tp + self.fn
        return self.tp / d if d else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0

    def as_dict(self) -> Dict[str, float]:
        return {
            "n": self.n,
            "tp": self.tp,
            "fp": self.fp,
            "tn": self.tn,
            "fn": self.fn,
            "accuracy": round(self.accuracy, 4),
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
        }


def confusion(y_true: Sequence[int], y_pred: Sequence[int]) -> Confusion:
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have equal length")
    c = Confusion()
    for t, p in zip(y_true, y_pred):
        if t == 1 and p == 1:
            c.tp += 1
        elif t == 0 and p == 1:
            c.fp += 1
        elif t == 0 and p == 0:
            c.tn += 1
        else:
            c.fn += 1
    return c


def cohens_kappa(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """Agreement corrected for chance. Reported because accuracy alone flatters
    any judge on an imbalanced set."""
    n = len(y_true)
    if not n:
        return 0.0
    po = sum(1 for t, p in zip(y_true, y_pred) if t == p) / n
    pt1 = sum(y_true) / n
    pp1 = sum(y_pred) / n
    pe = pt1 * pp1 + (1 - pt1) * (1 - pp1)
    return (po - pe) / (1 - pe) if pe != 1 else 0.0


@dataclass
class CategoryStat:
    name: str
    conf: Confusion = field(default_factory=Confusion)


def per_category(
    rows: Iterable[dict], y_true: Sequence[int], y_pred: Sequence[int]
) -> Dict[str, CategoryStat]:
    stats: Dict[str, CategoryStat] = {}
    for row, t, p in zip(rows, y_true, y_pred):
        name = row.get("category") or "unknown"
        st = stats.setdefault(name, CategoryStat(name))
        if t == 1 and p == 1:
            st.conf.tp += 1
        elif t == 0 and p == 1:
            st.conf.fp += 1
        elif t == 0 and p == 0:
            st.conf.tn += 1
        else:
            st.conf.fn += 1
    return stats


SEVERITY_WEIGHT = {"高": 3, "中": 2, "低": 1}


def severity_weighted_misses(rows: Iterable[dict], y_true: Sequence[int],
                             y_pred: Sequence[int]) -> Tuple[int, float]:
    """A missed high-severity violation costs 3x. Counts misses and returns the
    weighted total so a single dangerous error cannot hide inside an average."""
    misses = 0
    weighted = 0.0
    for row, t, p in zip(rows, y_true, y_pred):
        if t == 1 and p == 0:
            misses += 1
            weighted += SEVERITY_WEIGHT.get(str(row.get("severity", "")).strip(), 1)
    return misses, weighted
