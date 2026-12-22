from graph.graph_retrieval import (
    get_rpc_callers,
    get_kafka_topic_participants
)

from embeddings.gemini_embedding import (
    encode_gemini_query
)

from retrieval.qdrant_retrieval import (
    search_qdrant_dense_service_aware
)


def retrieve_relationship_context(
    graph_driver,
    qdrant_client,
    gemini_client,
    index_manifest,
    repo_id,
    query,
    relationship_type,
    entity_name,
    deployment_manifest=None,
    top_k=5
):
    if relationship_type == "rpc":

        graph_result = get_rpc_callers(
            graph_driver,
            repo_id,
            entity_name
        )

        participants = graph_result["callers"]

    elif relationship_type == "kafka":

        if not deployment_manifest:
            raise ValueError(
                "Kafka retrieval requires a manifest"
            )

        graph_result = get_kafka_topic_participants(
            graph_driver,
            repo_id,
            entity_name,
            deployment_manifest
        )

        participants = (
            graph_result["producers"]
            + graph_result["consumers"]
        )

    else:
        raise ValueError(
            f"Unsupported relationship type: "
            f"{relationship_type}"
        )

    if not graph_result["found"]:
        raise ValueError(
            f"Graph entity not found: {entity_name}"
        )

    service_ids = list(dict.fromkeys(
        participant["service_id"]
        for participant in participants
    ))

    if not service_ids:
        raise ValueError(
            "No service participants discovered"
        )

    query_vector = encode_gemini_query(
        gemini_client,
        query
    )

    retrieval_results = search_qdrant_dense_service_aware(
        client=qdrant_client,
        query_vector=query_vector,
        manifest=index_manifest,
        service_ids=service_ids,
        top_k=top_k
    )

    return {
        "query": query,
        "relationship_type": relationship_type,
        "entity_name": entity_name,
        "graph_evidence": graph_result,
        "scope_service_ids": service_ids,
        "document_evidence":
            retrieval_results["balanced"]
    }