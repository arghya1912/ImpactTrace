import math

from sentence_transformers import CrossEncoder


RERANKER_MODEL = (
    "cross-encoder/ms-marco-MiniLM-L6-v2"
)


def load_reranker():
    return CrossEncoder(
        RERANKER_MODEL,
        device="cpu",
        max_length=512,
        trust_remote_code=False
    )


def rerank_documents(
    model,
    query,
    candidates,
    top_k=5
):
    if not candidates:
        return []

    pairs = [
        (query, document["embedding_text"])
        for document in candidates
    ]

    scores = model.predict(
        pairs,
        batch_size=8,
        show_progress_bar=False
    )

    if len(scores) != len(candidates):
        raise ValueError("Reranking score count mismatch")

    ranked_documents = []

    for document, score in zip(candidates, scores):
        score = float(score)

        if not math.isfinite(score):
            raise ValueError("Invalid reranking score")

        ranked_documents.append({
            **document,
            "dense_score": document["score"],
            "rerank_score": score,
            "score": score
        })

    ranked_documents.sort(
        key=lambda document: document["rerank_score"],
        reverse=True
    )

    return ranked_documents[:top_k]