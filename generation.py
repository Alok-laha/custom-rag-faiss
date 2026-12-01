
# generation.py

import boto3
import os

from retrieval import retrieve_documents

bedrock = boto3.client(
    "bedrock-runtime",
    region_name="ap-south-1"
)

# Set this to a chat model ID enabled in your Bedrock account.
MODEL_ID = os.environ["BEDROCK_CHAT_MODEL_ID"]


def ask_question(question):

    documents = retrieve_documents(
        question,
        top_k=3
    )

    context = "\n\n".join([
        f"[Source: Page {doc['page']}]\n{doc['text']}"
        for doc in documents
    ])

    prompt = f"""
    Answer the question using only the
    information provided in the context.

    If the answer is not available in the
    context, say you don't have enough information.

    Context:
    {context}

    Question:
    {question}
    """

    response = bedrock.converse(
        modelId=MODEL_ID,
        messages=[
            {
                "role": "user",
                "content": [
                    {"text": prompt}
                ]
            }
        ],
        inferenceConfig={
            "temperature": 0
        }
    )

    answer = response["output"]["message"]["content"][0]["text"]

    return {
        "answer": answer,
        "sources": [
            {
                "page": doc["page"],
                "score": doc["score"]
            }
            for doc in documents
        ]
    }


if __name__ == "__main__":

    result = ask_question(
        "For how many months was the retainership agreement made?"
    )

    print(result["answer"])
    print("Sources:", result["sources"])
