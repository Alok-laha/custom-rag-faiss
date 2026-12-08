
from pypdf import PdfReader

from chunking.strategies import (
    chunk_text,
    recursive_chunking,
    sentence_chunking,
    semantic_chunking,
    parent_child_chunking
)
from ingestion import generate_embedding

pdf = PdfReader("documents/appointment.pdf")

pages = []

for page_number, page in enumerate(pdf.pages, start=1):
    text = page.extract_text() or ""
    pages.append({
        "page": page_number,
        "text": text
    })

# Use the same PDF text for each experiment.
for page in pages:
    text = page["text"]

    strategies = {
        "fixed": chunk_text(text, chunk_size=1000, overlap=0),
        "recursive": recursive_chunking(text),
        "sentence": sentence_chunking(text),
        "semantic": semantic_chunking(
            text,
            generate_embedding
        )
    }

    for strategy_name, chunks in strategies.items():
        print("\n", "=" * 70)
        print("Strategy:", strategy_name)
        print("Page:", page["page"])
        print("Total chunks:", len(chunks))

        for chunk_id, chunk in enumerate(chunks):
            print(f"\nChunk {chunk_id}")
            print(chunk)

    parent_chunks = parent_child_chunking(text)

    print("\nParent-child chunks:", len(parent_chunks))
