def build_evidence_catalog(result):
    evidence = []

    def add_graph_evidence(data):
        graph_count = sum(
            item["kind"] == "graph"
            for item in evidence
        )

        evidence.append({
            "id": f"G{graph_count + 1}",
            "kind": "graph",
            "data": data
        })

    graph = result.get("graph_evidence")

    if graph:
        # Service impact relationships
        if "affected_services" in graph:

            for service in graph["affected_services"]:
                add_graph_evidence({
                    "relationship": "CONFIGURED_ENDPOINT",
                    "target": graph["target"],
                    **service
                })

            if not graph["affected_services"]:
                add_graph_evidence(graph)

        # RPC definition and caller evidence
        elif "rpc_method" in graph:

            add_graph_evidence({
                "rpc_method": graph["rpc_method"],
                "definition_evidence":
                    graph["definition_evidence"]
            })

            for caller in graph["callers"]:
                add_graph_evidence({
                    "relationship": "RPC_CALL_CANDIDATE",
                    "rpc_method": graph["rpc_method"],
                    **caller
                })

        # Kafka producer and consumer evidence
        elif "topic" in graph:

            for producer in graph["producers"]:
                add_graph_evidence({
                    "relationship": "PUBLISHES_TO_CANDIDATE",
                    "topic": graph["topic"],
                    **producer
                })

            for consumer in graph["consumers"]:
                add_graph_evidence({
                    "relationship": "CONSUMES_FROM_CANDIDATE",
                    "topic": graph["topic"],
                    **consumer
                })

    # Document evidence
    for index, document in enumerate(
        result["document_evidence"],
        start=1
    ):
        evidence.append({
            "id": f"D{index}",
            "kind": "document",
            "chunk_id": document["chunk_id"],
            "source_url": document.get("source_url"),
            "content": document["embedding_text"]
        })

    return evidence