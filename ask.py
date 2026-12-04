import json

import numpy as np
import ollama
from sentence_transformers import SentenceTransformer

EMBED_MODEL = "BAAI/bge-base-en-v1.5"
LLM_MODEL = "llama3.1:8b"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
NOT_FOUND = "I couldn't find this in the terms. Please contact customer support."

vectors = np.load("vectors.npy")
with open("clauses.json", encoding="utf-8") as f:
    records = json.load(f)
embedder = SentenceTransformer(EMBED_MODEL)

SYSTEM = f"""You help customers understand their bank's terms and conditions.
Rules:
- Answer ONLY from the clauses provided. Never use outside knowledge.
- Copy exact numbers, fees, dates and time limits as written. Never calculate or guess them.
- Cite the clause number for every statement, like (Clause 4.2).
- Use simple, plain language a non-expert can follow.
- If the clauses do not answer the question, reply exactly: "{NOT_FOUND}"
- Do not give legal advice."""


def retrieve(question, k=4, min_score=0.45):
    q = embedder.encode([QUERY_PREFIX + question], normalize_embeddings=True)[0]
    scores = vectors @ q
    top = np.argsort(scores)[::-1][:k]
    return [(records[i], float(scores[i])) for i in top if scores[i] >= min_score]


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


if __name__ == "__main__":
    while True:
        q = input("\nQuestion (or 'quit'): ").strip()
        if q.lower() == "quit":
            break
        answer, hits = ask(q)
        print("\n" + answer)
        print("\nRetrieved:", ", ".join(f"Clause {r['clause']} ({s:.2f})" for r, s in hits))