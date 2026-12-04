import json, re
from pathlib import Path

import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

DOC_NAME = "Sunrise Bank Savings Account Terms"
VERSION = "2026-01"
EMBED_MODEL = "BAAI/bge-base-en-v1.5"


def read_pdf(path):
    reader = PdfReader(path)
    return "\n".join(p.extract_text() or "" for p in reader.pages)


def split_by_clause(text):
    parts = re.split(r"\n(?=\d+(?:\.\d+)*\.?\s+[A-Z])", text)
    clauses = []
    for part in parts:
        part = part.strip()
        if len(part.split()) < 8:
            continue
        m = re.match(r"(\d+(?:\.\d+)*)", part)
        clauses.append({"clause": m.group(1) if m else "n/a", "text": part})
    return clauses


def split_by_words(text, size=250, overlap=40):
    words = text.split()
    step = size - overlap
    chunks = []
    for i in range(0, len(words), step):
        piece = words[i:i + size]
        if piece:
            chunks.append(" ".join(piece))
        if i + size >= len(words):
            break
    return [{"clause": f"chunk-{n + 1}", "text": t} for n, t in enumerate(chunks)]


def main():
    records = []
    pdfs = list(Path("docs").glob("*.pdf"))
    if not pdfs:
        print("No PDF found in the docs folder.")
        return

    for pdf in pdfs:
        text = read_pdf(pdf)
        if not text.strip():
            print(f"{pdf.name}: no text found (probably a scanned PDF). Skipping.")
            continue

        clauses = split_by_clause(text)
        if len(clauses) < 3:
            print(f"{pdf.name}: no numbered clauses found, using word chunks instead.")
            clauses = split_by_words(text)

        for c in clauses:
            records.append({
                "doc": DOC_NAME,
                "version": VERSION,
                "source_file": pdf.name,
                "clause": c["clause"],
                "text": c["text"],
            })

    if not records:
        print("Nothing to embed.")
        return

    print(f"{len(records)} pieces found")

    model = SentenceTransformer(EMBED_MODEL)
    vectors = model.encode(
        [r["text"] for r in records],
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    np.save("vectors.npy", vectors)
    with open("clauses.json", "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False)
    print("Saved vectors.npy and clauses.json")


if __name__ == "__main__":
    main()