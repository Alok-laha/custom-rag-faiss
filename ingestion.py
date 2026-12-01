
# ingestion.py

import boto3
import json
import numpy as np
import faiss

from pypdf import PdfReader

REGION = "ap-south-1"

bedrock = boto3.client(
    "bedrock-runtime",
    region_name=REGION
)

EMBEDDING_MODEL = "amazon.titan-embed-text-v2:0"


def extract_text(pdf_path):
    reader = PdfReader(pdf_path)

    pages = []

    for page_number, page in enumerate(reader.pages):
        text = page.extract_text() or ""

        if text.strip():
            pages.append({
                "page": page_number + 1,
                "text": text
            })

    return pages


def chunk_text(text, chunk_size=1000, overlap=150):
    chunks = []

    start = 0

    while start < len(text):
        end = start + chunk_size

        chunks.append(text[start:end])

        start += chunk_size - overlap

    return chunks


def generate_embedding(text):
    response = bedrock.invoke_model(
        modelId=EMBEDDING_MODEL,
        body=json.dumps({
            "inputText": text,
            "dimensions": 1024,
            "normalize": True
        })
    )

    result = json.loads(
        response["body"].read()
    )

    return result["embedding"]


def ingest_document(pdf_path):
    pages = extract_text(pdf_path)

    documents = []

    for page in pages:
        chunks = chunk_text(page["text"])

        for chunk in chunks:
            documents.append({
                "text": chunk,
                "page": page["page"]
            })

    embeddings = []

    for document in documents:
        vector = generate_embedding(
            document["text"]
        )

        embeddings.append(vector)

    embeddings = np.array(
        embeddings,
        dtype="float32"
    )

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    faiss.write_index(index, "vectors.index")

    np.save(
        "documents.npy",
        np.array(documents, dtype=object)
    )

    print(f"Ingested {len(documents)} chunks")


if __name__ == "__main__":
    ingest_document(
        "documents/retainer.pdf"
    )
