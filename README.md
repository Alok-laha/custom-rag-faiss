# Custom RAG

A simple PDF question-answering application. It extracts text from a PDF, creates embeddings with Amazon Bedrock, retrieves relevant passages with FAISS, and generates answers with a Bedrock chat model.

## Prerequisites

- Python 3
- An AWS account with credentials configured on your machine
- Access enabled for the Amazon Titan Text Embeddings V2 model and a chat model that supports the Bedrock Converse API in `ap-south-1`

The AWS identity you use must be allowed to invoke the selected Bedrock models. The application uses the `ap-south-1` AWS region.

## Setup

Clone the repository and enter its folder:

```bash
git clone <repository-url>
cd custom-rag
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

macOS / Linux:

```bash
source .venv/bin/activate
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install the Python dependencies:

```bash
python -m pip install -r requirements.txt
```

Configure AWS credentials with `aws configure` or another method supported by the AWS SDK for Python (Boto3). Do not commit AWS access keys to the repository.

The input PDF should be at `documents/retainer.pdf`. Run the following commands from the repository root. If you wish to upload a file with different name then please update the file name in the code files as well.

## Run

```bash
# 1. Ingest your PDF
python ingestion.py

# 2. Test retrieval
python retrieval.py

# 3. Test complete RAG
export BEDROCK_CHAT_MODEL_ID="your-enabled-model-id"
global.amazon.nova-2-lite-v1:0
python generation.py
```

On Windows PowerShell, set the chat model ID with:

```powershell
$env:BEDROCK_CHAT_MODEL_ID = "your-enabled-model-id"
python generation.py
```

Ingestion creates `vectors.index` and `documents.npy` in the repository root. Run ingestion again whenever the source PDF changes.