import numpy as np

from embeddings.embedding_model import encode_bge_query


def search_dense_local(
    query,
    model,
    records,
    dense_vectors,
    top_k=5
):

    query_vector = encode_bge_query(query, model)

    return rank_dense_vectors(
        query_vector,
        records,
        dense_vectors,
        top_k
    )


def rank_dense_vectors(
    query_vector,
    records,
    dense_vectors,
    top_k=5
):

    scores = dense_vectors @ query_vector

    ranked_indices = np.argsort(
        -scores,
        kind="stable"
    )[:top_k]

    return [
        {
            **records[index],
            "score": float(scores[index])
        }
        for index in ranked_indices
    ]