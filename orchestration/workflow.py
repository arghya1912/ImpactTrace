from langgraph.graph import (
    StateGraph,
    MessagesState,
    START,
    END
)

from langchain_core.messages import (
    HumanMessage,
    AIMessage
)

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

from agent_tools.retrieval_tools import (
    ImpactTraceToolbox
)

from agent_tools.tool_planner import (
    plan_tool_calls
)

from generation.evidence_builder import (
    build_evidence_catalog
)

class ImpactTraceState(MessagesState, total=False):
    question: str
    resolved_question: str
    decision: dict
    retrieval_result: dict
    result: dict

def build_workflow(
    graph_driver,
    qdrant_client,
    gemini_client,
    registry,
    index_manifest,
    repo_id,
    checkpointer=None
):
    base_manifest = "compose.yaml"
    additional_manifests = ["compose.full.yaml"]

    def route_node(state):

        print("[LangGraph] Routing question...")

        recent_messages = state.get("messages", [])[-6:]

        conversation_history = [
            {
                "role": (
                    "user"
                    if message.type == "human"
                    else "assistant"
                ),
                "content": message.content
            }
            for message in recent_messages
            if message.type in ("human", "ai")
        ]

        decision = route_question(
            gemini_client,
            state["question"],
            registry,
            conversation_history=conversation_history
        )

        resolved_question = (
            decision.standalone_question.strip()
            or state["question"]
        )

        print("[LangGraph] Selected route:", decision.route)
        print("[LangGraph] Resolved question:", resolved_question)

        return {
            "decision": decision.model_dump(),
            "resolved_question": resolved_question,

            # Clear transient state from the previous turn.
            "retrieval_result": {},
            "result": {}
        }

    def documents_node(state):
        print("[LangGraph] Searching Qdrant...")

        query_vector = encode_gemini_query(
            gemini_client,
            state["resolved_question"]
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
                "query": state["resolved_question"],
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
                "query": state["resolved_question"],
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
            query=state["resolved_question"],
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
            query=state["resolved_question"],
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

    def tools_node(state):

        print("[LangGraph] Planning tool calls...")

        question = state["resolved_question"]

        plan = plan_tool_calls(
            gemini_client,
            question,
            registry
        )

        toolbox = ImpactTraceToolbox(
            graph_driver=graph_driver,
            registry=registry,
            repo_id=repo_id,
            qdrant_client=qdrant_client,
            gemini_client=gemini_client,
            index_manifest=index_manifest
        )

        graph_results = []
        documents = []

        for call in plan:

            name = call["name"]
            arguments = call["arguments"]

            print("[LangGraph] Executing tool:", name)

            execution = toolbox.execute(
                name,
                arguments
            )

            result = execution["result"]

            if name == "search_documentation":

                documents.extend(result)

            else:

                graph_results.append(result)

        return {
            "retrieval_result": {
                "query": question,
                "tool_plan": plan,
                "graph_evidence": graph_results,
                "document_evidence": documents
            }
        }
    
    def answer_node(state):
        print("[LangGraph] Generating grounded answer...")

        retrieval_result = state["retrieval_result"]

        if not build_evidence_catalog(retrieval_result):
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

    def record_turn_node(state):

        result = state["result"]
        answer_data = result["answer"]

        parts = [
            claim["text"]
            for claim in answer_data["claims"]
        ]

        parts.extend(answer_data["limitations"])

        answer_text = "\n".join(parts)

        return {
            "messages": [
                HumanMessage(
                    content=state["question"]
                ),
                AIMessage(
                    content=answer_text
                )
            ]
        }

    builder = StateGraph(ImpactTraceState)

    builder.add_node("route", route_node)
    builder.add_node("retrieve_documents", documents_node)
    builder.add_node("retrieve_dependencies", dependencies_node)
    builder.add_node("retrieve_impact", impact_node)
    builder.add_node("retrieve_relationships", relationships_node)
    builder.add_node("generate_answer", answer_node)
    builder.add_node("clarify", clarify_node)
    builder.add_node("record_turn", record_turn_node)
    builder.add_node("retrieve_tools",tools_node)

    builder.add_edge("generate_answer", "record_turn")
    builder.add_edge("clarify", "record_turn")
    builder.add_edge("record_turn", END)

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
            "tools": "retrieve_tools",
            "clarify": "clarify"
        }
    )

    retrieval_nodes = [
        "retrieve_documents",
        "retrieve_dependencies",
        "retrieve_impact",
        "retrieve_relationships",
        "retrieve_tools"
    ]

    for node in retrieval_nodes:
        builder.add_edge(node, "generate_answer")

    builder.add_edge("generate_answer", END)
    builder.add_edge("clarify", END)

    return builder.compile(
        checkpointer=checkpointer
    )