
# retrieval.py

import boto3
import json
import numpy as np
import faiss

from ingestion import generate_embedding

index = faiss.read_index("vectors.index")

documents = np.load(
    "documents.npy",
    allow_pickle=True
)


def retrieve_documents(question, top_k=3):

    query_vector = generate_embedding(question)

    query_vector = np.array(
        [query_vector],
        dtype="float32"
    )

    scores, indices = index.search(
        query_vector,
        top_k
    )

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        results.append({
            "text": documents[idx]["text"],
            "page": documents[idx]["page"],
            "score": float(score)
        })

    return results


if __name__ == "__main__":

    question = "For how many months was the retainership agreement made?"

    results = retrieve_documents(question)

    for result in results:
        print("\nScore:", result["score"])
        print("Page:", result["page"])
        print("Content:", result["text"])
