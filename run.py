"""Measures Invor's document search on the 48-question test set and saves every answer,
so the figures can be checked by hand.

    uv run python run.py --retrieval   # embeddings only, no model calls
    uv run python run.py               # full run, 48 model calls
    uv run python run.py --with-names  # experiment: the document's name in each chunk's embedding

Needs a Cloudflare account (the free plan is enough): WORKERS_AI_TOKEN and WORKERS_AI_ACCOUNT_ID.
A full run uses about 2,000 of the free plan's 10,000 daily neurons.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from evalkit import pipeline
from evalkit.cloudflare import DAILY_LIMIT, EMBEDDING_MODEL, ModelError, WorkersAI
from evalkit.score import Page, cosine, pages, percentile, retrieval_summary, score_answer, share, tfidf_ranking

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

# Cloudflare Workers AI list prices in USD per million tokens (input, output), checked 2026-12-20:
# https://developers.cloudflare.com/workers-ai/platform/pricing/
PRICES = {"@cf/openai/gpt-oss-120b": (0.35, 0.75)}
USD_PER_NEURON = 0.011 / 1000


def load_env() -> None:
    """Reads KEY=value lines from .env, if there is one, without overriding the environment."""
    env = HERE / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            key, sep, value = line.strip().partition("=")
            if sep and not key.startswith("#"):
                os.environ.setdefault(key.strip(), value.strip().strip('"'))


async def main() -> int:
    args = argparse.ArgumentParser()
    args.add_argument("--retrieval", action="store_true", help="embeddings only")
    args.add_argument("--with-names", action="store_true",
                      help="experiment: embed each chunk with its document's name (the app doesn't yet)")
    options = args.parse_args()
    only_retrieval = options.retrieval

    data = json.loads((HERE / "data" / "documents_gold.json").read_text(encoding="utf-8"))
    token, account = os.environ.get("WORKERS_AI_TOKEN"), os.environ.get("WORKERS_AI_ACCOUNT_ID")
    if not (token and account):
        print("Set WORKERS_AI_TOKEN and WORKERS_AI_ACCOUNT_ID (see .env.example)")
        return 2
    embedder = llm = WorkersAI(token, account)

    index = [
        {"document_id": d["id"], "document_name": d["name"], "page": c.page, "content": c.content}
        for d in data["documents"]
        for c in pipeline.chunk_pages(d["pages"])
    ]
    texts = [i["content"] for i in index]
    if options.with_names:
        texts = [f"{Path(i['document_name']).stem}\n{i['content']}" for i in index]
    vectors = await embedder.embed(texts, "RETRIEVAL_DOCUMENT")

    rows: list[dict[str, Any]] = []
    for case in data["questions"]:
        started = time.perf_counter()
        query = (await embedder.embed([case["q"]], "RETRIEVAL_QUERY"))[0]
        embed_s = time.perf_counter() - started
        order = sorted(range(len(index)), key=lambda i: cosine(query, vectors[i]), reverse=True)

        def top(ids: list[int]) -> list[Page]:
            return [(index[i]["document_id"], index[i]["page"]) for i in ids[: pipeline.TOP_K]]

        row: dict[str, Any] = {
            "id": case["id"], "type": case["type"], "q": case["q"],
            "gold": pages(case.get("gold", [])),
            "retrieved": top(order), "retrieved_tfidf": top(tfidf_ranking(texts, case["q"])),
            "embed_s": round(embed_s, 3),
        }
        rows.append(row)
        if only_retrieval:
            continue

        matches = [index[i] for i in order[: pipeline.TOP_K]]
        started = time.perf_counter()
        try:
            raw, usage = await llm.generate(
                system=pipeline.SYSTEM,
                prompt=pipeline.build_prompt(case["q"], matches),
                schema=pipeline.Answer,
            )
            out = pipeline.finish(raw, matches)
            row |= {"model": usage.model, "input_tokens": usage.input_tokens,
                    "output_tokens": usage.output_tokens, "raw_found": raw.found}
        except ModelError as e:
            if str(e) == DAILY_LIMIT:
                print(f"Stopped at {case['id']}: {e}. Nothing was saved.")
                return 2
            # The user would see an error, so it counts as a miss in every total.
            out = {"found": False, "answer": "", "citations": []}
            row["error"] = str(e)
        row["answer_s"] = round(time.perf_counter() - started, 3)
        row |= {"found": out["found"], "answer": out["answer"], "score": score_answer(case, out)}
        if "error" in row:
            row["score"] = {k: False if isinstance(v, bool) else v for k, v in row["score"].items()}
        verdict = row["score"].get("correct_and_cited", row["score"].get("refused"))
        print(f"{'pass' if verdict else 'FAIL'} {case['id']}  {case['q']}  ->  {out['answer'][:110]}")

    answerable = [r for r in rows if r["type"] != "unanswerable"]
    kinds = list(dict.fromkeys(r["type"] for r in answerable))
    summary: dict[str, Any] = {
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "documents": len(data["documents"]), "chunks": len(index),
        "questions": len(rows), "answerable": len(answerable),
        "embedding_model": EMBEDDING_MODEL, "top_k": pipeline.TOP_K,
        "names_in_index": options.with_names,
        "retrieval": {
            "embeddings": retrieval_summary(answerable, "retrieved"),
            "tfidf": retrieval_summary(answerable, "retrieved_tfidf"),
            "by_type": {
                t: {m: retrieval_summary([r for r in answerable if r["type"] == t], m)
                    for m in ("retrieved", "retrieved_tfidf")} for t in kinds
            },
        },
    }

    if not only_retrieval:
        cited = sum(len(r["score"]["cited"]) for r in answerable)
        summary["answers"] = {k: share(answerable, k) for k in ("correct", "cited_gold", "correct_and_cited")}
        summary["answers"]["refused_unanswerable"] = share([r for r in rows if r["type"] == "unanswerable"], "refused")
        summary["answers"]["wrongly_refused"] = sum(not r["found"] for r in answerable)
        summary["answers"]["citation_precision"] = {
            "right": sum(r["score"]["cited_supporting"] for r in answerable), "total": cited,
        }
        summary["answers"]["by_type"] = {
            t: share([r for r in answerable if r["type"] == t], "correct_and_cited") for t in kinds
        }
        done = [r for r in rows if "error" not in r]
        total_s = [r["embed_s"] + r["answer_s"] for r in done]
        tokens_in = statistics.mean(r["input_tokens"] for r in done)
        tokens_out = statistics.mean(r["output_tokens"] for r in done)
        summary["errors"] = len(rows) - len(done)
        summary["latency_s"] = {"p50": percentile(total_s, 0.5), "p95": percentile(total_s, 0.95), "max": max(total_s)}
        models = {m: sum(r["model"] == m for r in done) for m in {r["model"] for r in done}}
        summary["models"] = models
        summary["tokens_per_question"] = {"input": round(tokens_in), "output": round(tokens_out)}
        if set(models) <= set(PRICES):
            costs = [
                (r["input_tokens"] * PRICES[r["model"]][0] + r["output_tokens"] * PRICES[r["model"]][1]) / 1e6
                for r in done
            ]
            summary["usd_per_question"] = statistics.mean(costs)
            summary["neurons_per_question"] = statistics.mean(costs) / USD_PER_NEURON
        RESULTS.mkdir(exist_ok=True)
        path = RESULTS / ("documents_gold_with_names.json" if options.with_names else "documents_gold.json")
        path.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"\nSaved {path.relative_to(HERE)}")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    load_env()
    raise SystemExit(asyncio.run(main()))
