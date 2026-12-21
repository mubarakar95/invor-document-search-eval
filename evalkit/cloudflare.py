"""Cloudflare Workers AI, called the way Invor's AI service calls it in production.

Embeddings: EmbeddingGemma 2 through Cloudflare's own endpoint, with the model's task labels.
Answers: gpt-oss-120b through the OpenAI-style chat endpoint, with the schema in the prompt,
a JSON-object reply, reasoning effort "low", and the reply checked against the schema.
(Production falls back to gpt-oss-20b when 120b fails; here a failure counts as a miss.)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Literal, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from .pipeline import EMBED_DIM

EMBEDDING_MODEL = "@cf/google/embeddinggemma-2"
ANSWER_MODEL = "@cf/openai/gpt-oss-120b"
BATCH = 100
DAILY_LIMIT = "Cloudflare's daily free allowance is used up; it resets at 00:00 UTC"

Purpose = Literal["RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"]
T = TypeVar("T", bound=BaseModel)

# gpt-oss likes narrow no-break spaces and no-break hyphens, which some fonts lack.
_PLAIN = str.maketrans({"\u202f": " ", "\u00a0": " ", "\u2011": "-"})


class ModelError(Exception):
    pass


@dataclass
class Usage:
    model: str
    input_tokens: int
    output_tokens: int


def _json_object(text: str) -> str:
    """The JSON object in a model's reply, without code fences or chatter around it."""
    text = text.translate(_PLAIN).strip()
    start, end = text.find("{"), text.rfind("}")
    return text[start : end + 1] if 0 <= start < end else text


class WorkersAI:
    def __init__(self, token: str, account_id: str):
        base = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai"
        self._embed_url = f"{base}/run/{EMBEDDING_MODEL}"
        self._chat_url = f"{base}/v1/chat/completions"
        self._client = httpx.AsyncClient(timeout=30, headers={"Authorization": f"Bearer {token}"})

    async def embed(self, texts: list[str], purpose: Purpose) -> list[list[float]]:
        # The model is trained with these labels in front of questions and passages.
        label = "task: search result | query: " if purpose == "RETRIEVAL_QUERY" else "title: none | text: "
        out: list[list[float]] = []
        for i in range(0, len(texts), BATCH):
            batch = [label + t for t in texts[i : i + BATCH]]
            r = await self._client.post(self._embed_url, json={"input": batch, "dimensions": EMBED_DIM})
            if r.status_code != 200:
                raise ModelError(DAILY_LIMIT if "neurons" in r.text.lower() else f"Embedding error {r.status_code}")
            rows = (r.json().get("result") or {}).get("data") or []
            out.extend(d["embedding"] for d in sorted(rows, key=lambda d: d["index"]))
        if len(out) != len(texts) or any(len(v) != EMBED_DIM for v in out):
            raise ModelError("The embedding service returned an incomplete result")
        return out

    async def generate(self, *, system: str, prompt: str, schema: type[T]) -> tuple[T, Usage]:
        rules = (
            "\n\nReply with one JSON object and nothing else, matching this JSON schema:\n"
            + json.dumps(schema.model_json_schema())
        )
        body = {
            "model": ANSWER_MODEL,
            "messages": [{"role": "system", "content": system + rules}, {"role": "user", "content": prompt}],
            "response_format": {"type": "json_object"},
            "max_tokens": 4000,
            "reasoning_effort": "low",
        }
        try:
            r = await self._client.post(self._chat_url, json=body)
        except httpx.HTTPError as e:
            raise ModelError("Couldn't reach the model server") from e
        if r.status_code != 200:
            raise ModelError(DAILY_LIMIT if "neurons" in r.text.lower() else f"Model server error {r.status_code}")
        data = r.json()
        u = data.get("usage") or {}
        usage = Usage(data.get("model") or ANSWER_MODEL, u.get("prompt_tokens", 0), u.get("completion_tokens", 0))
        choice = (data.get("choices") or [None])[0]
        content = ((choice or {}).get("message") or {}).get("content") or ""
        if not content.strip():
            raise ModelError("The model server returned no answer")
        if choice.get("finish_reason") == "length":
            raise ModelError("The model's answer was cut off")
        try:
            return schema.model_validate_json(_json_object(content)), usage
        except ValidationError as e:
            raise ModelError("The model's answer didn't match the expected format") from e
