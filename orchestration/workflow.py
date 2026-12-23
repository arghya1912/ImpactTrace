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

from mcp_server.client import retrieve_via_mcp

from mcp_server.authorization import (
    get_allowed_tools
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
    checkpointer=None,
    role="guest"
):
    base_manifest = "compose.yaml"
    additional_manifests = ["compose.full.yaml"]
    allowed_tools = get_allowed_tools(role)

    route_permissions = {
        "documents": {
            "search_documentation"
        },
        "dependencies": {
            "analyze_service_impact"
        },
        "impact": {
            "analyze_service_impact",
            "search_documentation"
        },
        "rpc": {
            "find_rpc_callers",
            "search_documentation"
        },
        "kafka": {
            "find_kafka_participants",
            "search_documentation"
        },
        "tools": set(),
        "clarify": set()
    }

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

        required_tools = route_permissions[decision.route]

        if not required_tools.issubset(allowed_tools):

            decision = decision.model_copy(
                update={
                    "route": "clarify",
                    "entity": "",
                    "manifest": "",
                    "clarification": (
                        f"The role '{role}' is not "
                        "authorized to perform the "
                        "requested retrieval operation."
                    )
                }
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

        print("[LangGraph] Retrieving through MCP...")

        result = retrieve_via_mcp(
            gemini_client=gemini_client,
            question=state["resolved_question"],
            registry=registry,
            role=role
        )

        return {
            "retrieval_result": result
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