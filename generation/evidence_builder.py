import json


def build_evidence_catalog(result):

    evidence = []
    seen_graph = set()
    seen_documents = set()

    def add_graph_evidence(data):

        fingerprint = json.dumps(
            data,
            sort_keys=True
        )

        if fingerprint in seen_graph:
            return

        seen_graph.add(fingerprint)

        evidence.append({
            "id": f"G{len(seen_graph)}",
            "kind": "graph",
            "data": data
        })

    graphs = result.get("graph_evidence") or []

    # Backward compatibility with single retrieval results
    if isinstance(graphs, dict):
        graphs = [graphs]

    for graph in graphs:

        if not graph or graph.get("found") is False:
            continue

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

            if graph.get("definition_evidence"):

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
    for document in result.get("document_evidence", []):

        chunk_id = document["chunk_id"]

        if chunk_id in seen_documents:
            continue

        seen_documents.add(chunk_id)

        evidence.append({
            "id": f"D{len(seen_documents)}",
            "kind": "document",
            "chunk_id": chunk_id,
            "source_url": document.get("source_url"),
            "content": document["embedding_text"]
        })

    return evidence