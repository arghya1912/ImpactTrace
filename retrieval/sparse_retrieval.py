import math
import re
from collections import Counter


def tokenize(text):
    terms = re.findall(
        r"[a-z0-9]+(?:[_.-][a-z0-9]+)*",
        text.casefold()
    )

    tokens = []

    for term in terms:
        tokens.append(term)

        parts = re.split(r"[_.-]", term)

        if len(parts) > 1:
            tokens.extend(parts)

    return tokens


def build_bm25_index(texts, k1=1.2, b=0.75):
    documents = [
        Counter(tokenize(text))
        for text in texts
    ]

    total_documents = len(documents)

    if total_documents == 0:
        raise ValueError("Cannot index an empty corpus")

    document_lengths = [
        sum(document.values())
        for document in documents
    ]

    average_length = (
        sum(document_lengths) / total_documents
    )

    if average_length == 0:
        raise ValueError("Corpus contains no tokens")

    document_frequency = Counter(
        term
        for document in documents
        for term in document
    )

    vocabulary = {
        term: index
        for index, term in enumerate(
            sorted(document_frequency)
        )
    }

    idf = {
        term: math.log(
            1 + (
                total_documents - frequency + 0.5
            ) / (
                frequency + 0.5
            )
        )
        for term, frequency
        in document_frequency.items()
    }

    sparse_vectors = []

    for document, length in zip(
        documents, document_lengths
    ):
        vector = {}

        normalization = k1 * (
            1 - b + b * length / average_length
        )

        for term, frequency in document.items():
            weight = idf[term] * (
                frequency * (k1 + 1)
            ) / (
                frequency + normalization
            )

            vector[vocabulary[term]] = float(weight)

        sparse_vectors.append(vector)

    return vocabulary, sparse_vectors


def encode_sparse_query(query, vocabulary):
    return {
        vocabulary[term]: 1.0
        for term in set(tokenize(query))
        if term in vocabulary
    }


def search_sparse_local(
    query,
    records,
    vocabulary,
    sparse_vectors,
    top_k=5
):
    query_vector = encode_sparse_query(
        query,
        vocabulary
    )

    scores = []

    for vector in sparse_vectors:
        score = sum(
            vector.get(index, 0.0) * weight
            for index, weight in query_vector.items()
        )

        scores.append(score)

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda index: scores[index],
        reverse=True
    )

    return [
        {
            **records[index],
            "score": scores[index]
        }
        for index in ranked_indices[:top_k]
        if scores[index] > 0
    ]