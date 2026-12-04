import json

import numpy as np
import ollama
from django.conf import settings
from sentence_transformers import SentenceTransformer

EMBED_MODEL = "BAAI/bge-base-en-v1.5"
LLM_MODEL = "llama3.1:8b"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
NOT_FOUND = "I couldn't find this in the terms. Please contact customer support."
MIN_SCORE = 0.55

SYSTEM = f"""You help customers understand their bank's terms and conditions.
Rules:
- Answer ONLY from the clauses provided. Never use outside knowledge.
- Copy exact numbers, fees, dates and time limits as written. Never calculate or guess them.
- Cite the clause number for every statement, like (Clause 4.2).
- Use simple, plain language a non-expert can follow.
- If the clauses do not answer the question, reply exactly: "{NOT_FOUND}"
- Do not give legal advice."""

_state = {}


def _load():
    if not _state:
        base = settings.BASE_DIR
        _state["vectors"] = np.load(base / "vectors.npy")
        with open(base / "clauses.json", encoding="utf-8") as f:
            _state["records"] = json.load(f)
        _state["embedder"] = SentenceTransformer(EMBED_MODEL)
    return _state


def retrieve(question, k=4):
    s = _load()
    q = s["embedder"].encode([QUERY_PREFIX + question], normalize_embeddings=True)[0]
    scores = s["vectors"] @ q
    top = np.argsort(scores)[::-1][:k]
    return [(s["records"][i], float(scores[i])) for i in top if scores[i] >= MIN_SCORE]


def ask(question):
    hits = retrieve(question)
    if not hits:
        return NOT_FOUND, []
    context = "\n\n".join(
        f"[Clause {r['clause']} | {r['doc']} v{r['version']}]\n{r['text']}"
        for r, _ in hits
    )
    resp = ollama.chat(
        model=LLM_MODEL,
        options={"temperature": 0, "num_ctx": 4096},
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Clauses:\n{context}\n\nQuestion: {question}"},
        ],
    )
    return resp["message"]["content"], hits