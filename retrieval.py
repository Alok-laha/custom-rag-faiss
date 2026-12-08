
# retrieval.py

import boto3
import json
import numpy as np
import faiss

from ingestion import generate_embedding
from reranker import rerank_documents

index = faiss.read_index("vectors.index")

documents = np.load(
    "documents.npy",
    allow_pickle=True
)


def retrieve_documents(question, top_k=10):

    query_vector = generate_embedding(question)

    query_vector = np.array(
        [query_vector],
        dtype="float32"
    )

    scores, indices = index.search(
        query_vector,
        top_k
    )

    for rank, (idx, score) in enumerate(
        zip(indices[0], scores[0]), start=1
    ):
        if idx == -1:
            continue

        doc = documents[idx]

        print("\n" + "=" * 70)
        print(f"Rank: {rank}")
        print(f"Chunk ID: {idx}")
        print(f"Score: {score:.4f}")
        print(f"Page: {doc['page']}")
        print(f"Content:\n{doc['text']}")

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        doc = documents[int(idx)]

        results.append({
            "text": doc["text"],
            "page": int(doc["page"]),
            "faiss_score": float(score),
            "faiss_index": int(idx),
            "rank": int(np.where(indices[0] == idx)[0][0]) + 1
        })

    # Rerank the 10 candidates and retain the best 3
    final_documents = rerank_documents(
        query=question,
        documents=results,
        top_n=3
    )

    print("Final reranked results:")

    for doc in final_documents:
        rerank_score = (
            f"{doc['rerank_score']:.4f}"
            if doc["rerank_score"] is not None
            else "unavailable"
        )
        print(
            f"Page: {doc['page']} | "
            f"FAISS Rank: {doc['rank']} | "
            f"FAISS: {doc['faiss_score']:.4f} | "
            f"Rerank: {rerank_score}"
        )

    return final_documents


if __name__ == "__main__":

    question = "How much alok was earning?"

    retrieve_documents(question)
