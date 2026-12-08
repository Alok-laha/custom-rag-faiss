
import boto3
import os
import warnings
from botocore.exceptions import ClientError

AWS_REGION = os.getenv("RERANKER_AWS_REGION", "ap-northeast-1")

RERANKER_MODEL_ARN = (
    f"arn:aws:bedrock:{AWS_REGION}::foundation-model/"
    "cohere.rerank-v3-5:0"
)

client = boto3.client(
    "bedrock-agent-runtime",
    region_name=AWS_REGION
)


def rerank_documents(query, documents, top_n=3):

    if not documents:
        return []

    sources = [
        {
            "type": "INLINE",
            "inlineDocumentSource": {
                "type": "TEXT",
                "textDocument": {
                    "text": document["text"]
                }
            }
        }
        for document in documents
    ]

    try:
        response = client.rerank(
            queries=[
                {
                    "type": "TEXT",
                    "textQuery": {
                        "text": query
                    }
                }
            ],
            sources=sources,
            rerankingConfiguration={
                "type": "BEDROCK_RERANKING_MODEL",
                "bedrockRerankingConfiguration": {
                    "modelConfiguration": {
                        "modelArn": RERANKER_MODEL_ARN
                    },
                    "numberOfResults": min(top_n, len(documents))
                },
            }
        )
    except ClientError as error:
        error_code = error.response.get("Error", {}).get("Code")
        error_message = error.response.get("Error", {}).get("Message", "")
        if (
            error_code != "ValidationException"
            or "currently being verified" not in error_message
        ):
            raise

        warnings.warn(
            "Bedrock account verification is pending; returning the top "
            "FAISS results without reranking.",
            RuntimeWarning,
            stacklevel=2,
        )
        return [
            {**document, "rerank_score": None}
            for document in documents[:top_n]
        ]

    reranked_documents = []

    for result in response["results"]:
        # Map reranker result back to the original document
        original_document = documents[result["index"]]

        reranked_documents.append({
            **original_document,
            "rerank_score": result["relevanceScore"]
        })

    return reranked_documents
