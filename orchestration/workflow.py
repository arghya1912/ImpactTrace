from typing import TypedDict

from langgraph.graph import StateGraph, START, END

from orchestration.query_router import route_question

from graph.graph_retrieval import get_affected_services

from embeddings.gemini_embedding import (
    encode_gemini_query
)

from retrieval.qdrant_retrieval import (
    search_qdrant_dense
)

from retrieval.evidence_quality import (
    is_low_information
)

from retrieval.graph_enhanced_retrieval import (
    retrieve_change_context
)

from retrieval.relationship_retrieval import (
    retrieve_relationship_context
)

from generation.answer_generator import (
    generate_grounded_answer
)


class ImpactTraceState(TypedDict, total=False):
    question: str
    decision: dict
    retrieval_result: dict
    result: dict


def build_workflow(
    graph_driver,
    qdrant_client,
    gemini_client,
    registry,
    index_manifest,
    repo_id
):
    base_manifest = "compose.yaml"
    additional_manifests = ["compose.full.yaml"]

    def route_node(state):
        print("[LangGraph] Routing question...")

        decision = route_question(
            gemini_client,
            state["question"],
            registry
        )

        print("[LangGraph] Selected route:", decision.route)

        return {
            "decision": decision.model_dump()
        }

    def documents_node(state):
        print("[LangGraph] Searching Qdrant...")

        query_vector = encode_gemini_query(
            gemini_client,
            state["question"]
        )

        candidates = search_qdrant_dense(
            client=qdrant_client,
            query_vector=query_vector,
            manifest=index_manifest,
            top_k=15
        )

        documents = [
            document
            for document in candidates
            if not is_low_information(document)
        ][:5]

        return {
            "retrieval_result": {
                "query": state["question"],
                "document_evidence": documents
            }
        }

    def dependencies_node(state):
        print("[LangGraph] Traversing Neo4j...")

        decision = state["decision"]

        graph = get_affected_services(
            driver=graph_driver,
            repo_id=repo_id,
            service_name=decision["entity"],
            manifest=base_manifest,
            max_hops=decision["max_hops"],
            additional_manifests=additional_manifests
        )

        return {
            "retrieval_result": {
                "query": state["question"],
                "graph_evidence": graph,
                "document_evidence": []
            }
        }

    def impact_node(state):
        print("[LangGraph] Performing impact retrieval...")

        decision = state["decision"]

        result = retrieve_change_context(
            graph_driver=graph_driver,
            qdrant_client=qdrant_client,
            gemini_client=gemini_client,
            index_manifest=index_manifest,
            repo_id=repo_id,
            service_name=decision["entity"],
            deployment_manifest=base_manifest,
            additional_manifests=additional_manifests,
            query=state["question"],
            max_hops=decision["max_hops"],
            top_k=5
        )

        return {
            "retrieval_result": result
        }

    def relationships_node(state):
        decision = state["decision"]

        print(
            "[LangGraph] Retrieving relationship:",
            decision["route"]
        )

        result = retrieve_relationship_context(
            graph_driver=graph_driver,
            qdrant_client=qdrant_client,
            gemini_client=gemini_client,
            index_manifest=index_manifest,
            repo_id=repo_id,
            query=state["question"],
            relationship_type=decision["route"],
            entity_name=decision["entity"],
            deployment_manifest=(
                decision["manifest"] or None
            ),
            top_k=5
        )

        return {
            "retrieval_result": result
        }

    def answer_node(state):
        print("[LangGraph] Generating grounded answer...")

        retrieval_result = state["retrieval_result"]

        if (
            not retrieval_result.get("graph_evidence")
            and not retrieval_result.get("document_evidence")
        ):
            return {
                "result": {
                    "answer": {
                        "claims": [],
                        "limitations": [
                            "No relevant evidence was found."
                        ]
                    },
                    "evidence": []
                }
            }

        return {
            "result": generate_grounded_answer(
                gemini_client,
                retrieval_result
            )
        }

    def clarify_node(state):
        print("[LangGraph] Clarification required")

        clarification = (
            state["decision"]["clarification"]
            or "Could you clarify your question?"
        )

        return {
            "result": {
                "answer": {
                    "claims": [],
                    "limitations": [clarification]
                },
                "evidence": []
            }
        }

    builder = StateGraph(ImpactTraceState)

    builder.add_node("route", route_node)
    builder.add_node("retrieve_documents", documents_node)
    builder.add_node("retrieve_dependencies", dependencies_node)
    builder.add_node("retrieve_impact", impact_node)
    builder.add_node("retrieve_relationships", relationships_node)
    builder.add_node("generate_answer", answer_node)
    builder.add_node("clarify", clarify_node)

    builder.add_edge(START, "route")

    builder.add_conditional_edges(
        "route",
        lambda state: state["decision"]["route"],
        {
            "documents": "retrieve_documents",
            "dependencies": "retrieve_dependencies",
            "impact": "retrieve_impact",
            "rpc": "retrieve_relationships",
            "kafka": "retrieve_relationships",
            "clarify": "clarify"
        }
    )

    retrieval_nodes = [
        "retrieve_documents",
        "retrieve_dependencies",
        "retrieve_impact",
        "retrieve_relationships"
    ]

    for node in retrieval_nodes:
        builder.add_edge(node, "generate_answer")

    builder.add_edge("generate_answer", END)
    builder.add_edge("clarify", END)

    return builder.compile()