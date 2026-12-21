"""Scoring for the document search test set: retrieval, answers, citations and intervals.

Copied unchanged from Invor's services/ai/evals/run_documents_gold.py.
"""

from __future__ import annotations

import math
import re
import statistics
from typing import Any

from .pipeline import TOP_K

KS = (1, 3, TOP_K)

_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")

Page = tuple[str, int]


def normal(text: str) -> str:
    """Lower case, Western digits, no thousands separators, single spaces."""
    text = text.translate(_DIGITS).lower().replace("٬", ",")
    return " ".join(re.sub(r"(?<=\d),(?=\d{3})", "", text).split())


def says(answer: str, expect: list[list[str]]) -> bool:
    """Every group has at least one of its alternatives in the answer, as a whole number or word."""
    text = normal(answer)
    return all(
        any(re.search(rf"(?<![\w.]){re.escape(normal(a))}(?!\w|\.\d)", text) for a in group)
        for group in expect
    )


def recall(ranked: list[Page], gold: list[Page], k: int) -> float:
    return len(set(ranked[:k]) & set(gold)) / len(gold)


def reciprocal_rank(ranked: list[Page], gold: list[Page]) -> float:
    return next((1 / i for i, p in enumerate(ranked, start=1) if p in gold), 0.0)


def wilson(right: int, total: int) -> tuple[float, float]:
    """95% interval for a share. With this few questions it is wide, so it is always shown."""
    if not total:
        return 0.0, 0.0
    z, p = 1.96, right / total
    mid = p + z * z / (2 * total)
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    return max(0.0, (mid - half) / (1 + z * z / total)), min(1.0, (mid + half) / (1 + z * z / total))


def percentile(values: list[float], q: float) -> float:
    """Nearest rank, so it is always a time that was really measured."""
    return sorted(values)[max(0, math.ceil(q * len(values)) - 1)]


def pages(items: list[Any]) -> list[Page]:
    return [(d, p) for d, p in items]


def score_answer(case: dict[str, Any], out: dict[str, Any]) -> dict[str, Any]:
    cited = [(c["document_id"], c["page"]) for c in out["citations"]]
    if case["type"] == "unanswerable":
        return {"refused": not out["found"], "cited": cited}
    gold = pages(case["gold"])
    allowed = set(gold) | set(pages(case.get("also_ok", [])))
    correct = out["found"] and says(out["answer"], case["expect"])
    all_cited = set(gold) <= set(cited)
    return {
        "correct": correct,
        "cited_gold": all_cited,
        "correct_and_cited": correct and all_cited,
        "cited": cited,
        "cited_supporting": sum(c in allowed for c in cited),
    }


def tfidf_ranking(texts: list[str], question: str) -> list[int]:
    """Plain keyword search, as something to compare the embeddings with."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    vec = TfidfVectorizer(sublinear_tf=True)
    scores = (vec.fit_transform(texts) @ vec.transform([question]).T).toarray().ravel()
    # A question that shares no word with any chunk finds nothing, rather than the first chunks.
    return [i for i in sorted(range(len(texts)), key=lambda i: -scores[i]) if scores[i] > 0]


def retrieval_summary(rows: list[dict[str, Any]], key: str) -> dict[str, float]:
    out = {f"recall@{k}": statistics.mean(recall(r[key], r["gold"], k) for r in rows) for k in KS}
    return out | {"mrr": statistics.mean(reciprocal_rank(r[key], r["gold"]) for r in rows)}


def share(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    right = sum(bool(r["score"][key]) for r in rows)
    low, high = wilson(right, len(rows))
    return {"right": right, "total": len(rows), "rate": right / len(rows), "ci95": [low, high]}


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b)) / (math.hypot(*a) * math.hypot(*b))
