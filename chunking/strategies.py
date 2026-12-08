import nltk
import numpy as np

nltk.download("punkt")
nltk.download("punkt_tab")

# Fixed size chunking strategy. It will create chunks of a fixed size with a specified overlap.
def chunk_text(text, chunk_size=1000, overlap=150):
    chunks = []

    start = 0

    while start < len(text):
        end = start + chunk_size

        chunks.append(text[start:end])

        start += chunk_size - overlap

    return chunks


# On every separator it will create a new chunk. If the chunk is too large, it will recursively split it using the next separator in the list.
def recursive_chunking(
    text,
    chunk_size=1000,
    overlap=150
):
    separators = [". "]

    def split_text(text, separators):
        if len(text) <= chunk_size:
            return [text]

        if not separators:
            return [
                text[i:i + chunk_size]
                for i in range(0, len(text), chunk_size)
            ]

        separator = separators[0]
        remaining = separators[1:]

        if separator:
            parts = text.split(separator)
        else:
            parts = list(text)

        chunks = []
        current = ""

        for part in parts:
            candidate = (
                current + separator + part
                if current else part
            )

            if len(candidate) <= chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current)

                if len(part) > chunk_size:
                    chunks.extend(
                        split_text(part, remaining)
                    )
                    current = ""
                else:
                    current = part

        if current:
            chunks.append(current)

        return chunks

    raw_chunks = split_text(text, separators)

    # Add overlap between the resulting chunks.
    final_chunks = []

    for i, chunk in enumerate(raw_chunks):
        if i > 0 and overlap > 0:
            previous = raw_chunks[i - 1]
            prefix = previous[-overlap:]
            chunk = prefix + chunk

        final_chunks.append(chunk)

    return final_chunks


# Sentence-based chunking strategy. It will create chunks based on sentences, ensuring that each chunk contains complete sentences and respects the specified chunk size and overlap.
def sentence_chunking(
    text,
    chunk_size=1000,
    overlap_sentences=1
):
    sentences = nltk.sent_tokenize(text)

    chunks = []
    current_sentences = []
    current_length = 0

    for sentence in sentences:
        sentence_length = len(sentence)

        if (
            current_length + sentence_length > chunk_size
            and current_sentences
        ):
            chunks.append(" ".join(current_sentences))

            current_sentences = current_sentences[
                -overlap_sentences:
            ] if overlap_sentences else []

            current_length = sum(
                len(s) for s in current_sentences
            )

        current_sentences.append(sentence)
        current_length += sentence_length

    if current_sentences:
        chunks.append(" ".join(current_sentences))

    return chunks


# Semantic chunking strategy. It will create chunks based on semantic similarity between sentences, ensuring that each chunk contains semantically related sentences and respects the specified chunk size and overlap. It uses embeddings of each sentence to calculate the similarity between sentences and create chunks accordingly. The similarity threshold can be adjusted to control how similar sentences need to be to be included in the same chunk.
def semantic_chunking(
    text,
    generate_embedding,
    similarity_threshold=0.65,
    max_chunk_size=1500
):
    sentences = nltk.sent_tokenize(text)

    if not sentences:
        return []

    sentence_vectors = [
        np.array(generate_embedding(sentence), dtype=np.float32)
        for sentence in sentences
    ]

    chunks = []
    current_chunk = [sentences[0]]

    for i in range(1, len(sentences)):
        previous_vector = sentence_vectors[i - 1]
        current_vector = sentence_vectors[i]

        similarity = np.dot(
            previous_vector, current_vector
        ) / (
            np.linalg.norm(previous_vector)
            * np.linalg.norm(current_vector)
        )

        candidate = " ".join(
            current_chunk + [sentences[i]]
        )

        semantic_boundary = (
            similarity < similarity_threshold
        )

        size_boundary = len(candidate) > max_chunk_size

        if semantic_boundary or size_boundary:
            chunks.append(" ".join(current_chunk))
            current_chunk = [sentences[i]]
        else:
            current_chunk.append(sentences[i])

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks


def parent_child_chunking(
    text,
    parent_size=2000,
    child_size=500
):
    parents = chunk_text(
        text,
        chunk_size=parent_size,
        overlap=0
    )

    parent_child_records = []

    for parent_id, parent_text in enumerate(parents):
        children = chunk_text(
            parent_text,
            chunk_size=child_size,
            overlap=100
        )

        for child_id, child_text in enumerate(children):
            parent_child_records.append({
                "parent_id": parent_id,
                "child_id": child_id,
                "child_text": child_text,
                "parent_text": parent_text
            })

    return parent_child_records
