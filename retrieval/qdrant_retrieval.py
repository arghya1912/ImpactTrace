import json

import numpy as np
from qdrant_client import models
from observability.tracing import observe


from vector_store.qdrant_db import (
    COLLECTION_NAME,
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME,
    DENSE_VECTOR_SIZE
)

from vector_store.qdrant_ingestion import (
    MANIFEST_PATH,
    calculate_fingerprint,
    to_qdrant_sparse
)

from retrieval.sparse_retrieval import (
    encode_sparse_query
)

from retrieval.hybrid_retrieval import (
    reciprocal_rank_fusion
)

from retrieval.evidence_quality import (
    is_low_information
)


def load_index_manifest():
    manifest = json.loads(
        MANIFEST_PATH.read_text(encoding="utf-8")
    )

    fingerprint = manifest.pop("index_fingerprint")

    if calculate_fingerprint(manifest) != fingerprint:
        raise ValueError("Invalid index manifest fingerprint")

    manifest["index_fingerprint"] = fingerprint

    return manifest


def build_index_filter(manifest, service_ids=None):
    conditions = [
        models.FieldCondition(
            key="index_fingerprint",
            match=models.MatchValue(
                value=manifest["index_fingerprint"]
            )
        )
    ]

    if service_ids is not None:
        if not service_ids:
            raise ValueError("Service scope cannot be empty")

        conditions.append(
            models.FieldCondition(
                key="service_id",
                match=models.MatchAny(
                    any=sorted(set(service_ids))
                )
            )
        )

    return models.Filter(must=conditions)


def format_results(points):
    return [
        {
            **(point.payload or {}),
            "chunk_id": str(point.id),
            "score": float(point.score)
        }
        for point in points
    ]


@observe(
    "qdrant_dense_retrieval",
    input_fields=("service_ids", "top_k"),
    capture_outputs=True
)
def search_qdrant_dense(
    client,
    query_vector,
    manifest,
    top_k=5,
    service_ids=None
):
    vector = np.asarray(
        query_vector,
        dtype=np.float32
    ).reshape(-1)

    if vector.size != DENSE_VECTOR_SIZE:
        raise ValueError("Invalid query vector dimensions")

    response = client.query_points(
        collection_name=COLLECTION_NAME,
        query=vector.tolist(),
        using=DENSE_VECTOR_NAME,
        query_filter=build_index_filter(
            manifest,
            service_ids
        ),
        search_params=models.SearchParams(exact=True),
        limit=top_k,
        with_payload=True,
        with_vectors=False
    )

    return format_results(response.points)


def search_qdrant_sparse(
    client,
    query,
    manifest,
    top_k=5,
    service_ids=None
):
    vocabulary = manifest["bm25"]["vocabulary"]

    query_vector = encode_sparse_query(
        query,
        vocabulary
    )

    if not query_vector:
        return []

    response = client.query_points(
        collection_name=COLLECTION_NAME,
        query=to_qdrant_sparse(query_vector),
        using=SPARSE_VECTOR_NAME,
        query_filter=build_index_filter(
            manifest,
            service_ids
        ),
        limit=top_k,
        with_payload=True,
        with_vectors=False
    )

    return [
        result
        for result in format_results(response.points)
        if result["score"] > 0
    ]


def search_qdrant_hybrid(
    client,
    query,
    query_vector,
    manifest,
    top_k=5,
    candidate_k=20,
    service_ids=None
):
    dense_results = search_qdrant_dense(
        client,
        query_vector,
        manifest,
        top_k=candidate_k,
        service_ids=service_ids
    )

    sparse_results = search_qdrant_sparse(
        client,
        query,
        manifest,
        top_k=candidate_k,
        service_ids=service_ids
    )

    return reciprocal_rank_fusion(
        dense_results,
        sparse_results,
        top_k=top_k
    )


@observe(
    "qdrant_service_aware_retrieval",
    input_fields=("service_ids", "top_k"),
    capture_outputs=True
)
def search_qdrant_dense_service_aware(
    client,
    query_vector,
    manifest,
    service_ids,
    top_k=5
):
    if top_k < 1:
        raise ValueError("top_k must be positive")

    service_ids = list(dict.fromkeys(service_ids))

    if not service_ids:
        raise ValueError("Service scope cannot be empty")

    vector = np.asarray(
        query_vector,
        dtype=np.float32
    ).reshape(-1)

    if vector.size != DENSE_VECTOR_SIZE:
        raise ValueError("Invalid query vector dimensions")

    def build_request(scope, limit):
        return models.QueryRequest(
            query=vector.tolist(),
            using=DENSE_VECTOR_NAME,
            filter=build_index_filter(manifest, scope),
            params=models.SearchParams(exact=True),
            limit=limit,
            with_payload=True,
            with_vector=False
        )

    # Over-fetch candidates
    requests = [
        build_request(service_ids, top_k * 3)
    ]

    for service_id in service_ids[:top_k]:
        requests.append(
            build_request([service_id], 3)
        )

    responses = client.query_batch_points(
        collection_name=COLLECTION_NAME,
        requests=requests
    )

    global_candidates = format_results(
        responses[0].points
    )

    service_candidates = [
        format_results(response.points)
        for response in responses[1:]
    ]

    def select_documents(filter_quality):
        selected = {}

        # Reserve one usable document per service
        for candidates in service_candidates:
            for document in candidates:
                if (
                    filter_quality
                    and is_low_information(document)
                ):
                    continue

                selected[document["chunk_id"]] = {
                    **document,
                    "selection_reason": "service_coverage"
                }

                break

        # Fill remaining slots using global relevance
        for document in global_candidates:
            if len(selected) >= top_k:
                break

            if (
                filter_quality
                and is_low_information(document)
            ):
                continue

            chunk_id = document["chunk_id"]

            if chunk_id not in selected:
                selected[chunk_id] = {
                    **document,
                    "selection_reason": "global_relevance"
                }

        return sorted(
            selected.values(),
            key=lambda document: document["score"],
            reverse=True
        )

    return {
        "baseline": global_candidates[:top_k],
        "coverage_only": select_documents(False),
        "balanced": select_documents(True)
    }