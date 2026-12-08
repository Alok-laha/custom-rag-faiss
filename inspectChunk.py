
import numpy as np

documents = np.load("documents.npy", allow_pickle=True)

print(f"Total chunks: {len(documents)}")

for i, doc in enumerate(documents):
    print(f"\n{'=' * 50}")
    print(f"Chunk ID: {i}")
    print(f"Page Number: {doc['page']}")
    print(f"Text:\n{doc['text']}")
