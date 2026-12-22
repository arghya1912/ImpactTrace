from graph.graph_retrieval import (
    get_affected_services
)

from embeddings.gemini_embedding import (
    encode_gemini_query
)

from retrieval.qdrant_retrieval import (
    search_qdrant_dense_service_aware
)


def retrieve_change_context(
    graph_driver,
    qdrant_client,
    gemini_client,
    index_manifest,
    repo_id,
    service_name,
    deployment_manifest,
    query,
    max_hops=2,
    top_k=5,
    additional_manifests=None
):
    # Step 1: Retrieve structural evidence
    graph_result = get_affected_services(
        driver=graph_driver,
        repo_id=repo_id,
        service_name=service_name,
        manifest=deployment_manifest,
        max_hops=max_hops,
        additional_manifests=additional_manifests
    )

    if not graph_result["found"]:
        raise ValueError(
            f"Service not found in graph: {service_name}"
        )


    # Step 2: Construct dynamic document scope
    affected_services = sorted(
        graph_result["affected_services"],
        key=lambda service: (
            service["hops"],
            service["service"]
        )
    )

    service_ids = list(dict.fromkeys([
        graph_result["target_service_id"],
        *[
            service["service_id"]
            for service in affected_services
        ]
    ]))


    # Step 3: Generate query embedding
    query_vector = encode_gemini_query(
        gemini_client,
        query
    )

    # Step 4: Retrieve scoped document evidence
    retrieval_results = search_qdrant_dense_service_aware(
        client=qdrant_client,
        query_vector=query_vector,
        manifest=index_manifest,
        service_ids=service_ids,
        top_k=top_k
    )

    documents = retrieval_results["balanced"]

    # Step 5: Track document evidence coverage
    retrieved_service_ids = {
        document.get("service_id")
        for document in documents
        if document.get("service_id")
    }

    return {
        "query": query,
        "target_service": service_name,
        "graph_evidence": graph_result,
        "scope_service_ids": service_ids,
        "document_evidence": documents,
        "services_without_retrieved_documents": sorted(
            set(service_ids) - retrieved_service_ids
        ),
        "baseline_document_evidence": retrieval_results["baseline"],
        "coverage_only_document_evidence": retrieval_results["coverage_only"],
        "document_evidence":
            retrieval_results["balanced"],
    }