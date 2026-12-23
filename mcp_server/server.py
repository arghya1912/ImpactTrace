import sys
from pathlib import Path
from typing import Annotated, Any
from contextlib import ExitStack, redirect_stdout
import os

from mcp_server.authorization import (
    get_allowed_tools,
    execute_authorized
)

from pydantic import Field
from mcp.server import MCPServer


def build_server(toolbox, role):

    server = MCPServer("ImpactTrace")

    allowed_tools = get_allowed_tools(role)

    def register_tool(function):

        if function.__name__ in allowed_tools:

            server.tool()(function)

        return function

    def execute(name, arguments):

        return execute_authorized(
            toolbox,
            role,
            name,
            arguments
        )

    @register_tool
    def analyze_service_impact(
        service_name: str,
        max_hops: Annotated[
            int, Field(ge=1, le=3)
        ] = 2
    ) -> dict[str, Any]:
        """
        Find direct and indirect service dependencies
        that could be affected by a service change.

        Returns static dependency paths and their
        associated source evidence.
        """

        return execute(
            "analyze_service_impact",
            {
                "service_name": service_name,
                "max_hops": max_hops
            }
        )

    @register_tool
    def find_rpc_callers(
        qualified_name: str
    ) -> dict[str, Any]:
        """
        Find candidate service callers of a fully
        qualified RPC method and its definition.
        """

        return execute(
            "find_rpc_callers",
            {
                "qualified_name": qualified_name
            }
        )

    @register_tool
    def find_kafka_participants(
        topic_name: str,
        manifest: str
    ) -> dict[str, Any]:
        """
        Find candidate producers and consumers of
        a Kafka topic within a deployment manifest.
        """

        return execute(
            "find_kafka_participants",
            {
                "topic_name": topic_name,
                "manifest": manifest
            }
        )

    @register_tool
    def search_documentation(
        query: str,
        service_name: str = "",
        top_k: Annotated[
            int, Field(ge=1, le=5)
        ] = 5
    ) -> dict[str, Any]:
        """
        Retrieve relevant documentation chunks
        using semantic vector search.

        Optionally restrict retrieval to a service.
        """

        return execute(
            "search_documentation",
            {
                "query": query,
                "service_name": service_name,
                "top_k": top_k
            }
        )

    return server


def main():

    with ExitStack() as resources:

        # Keep initialization logs out of MCP stdout
        with redirect_stdout(sys.stderr):

            from dotenv import load_dotenv

            from graph.graph_db import get_driver
            from graph.graph_ingestion import get_commit

            from embeddings.gemini_embedding import (
                get_gemini_client
            )

            from vector_store.qdrant_db import (
                get_qdrant_client
            )

            from retrieval.qdrant_retrieval import (
                load_index_manifest
            )

            from orchestration.entity_registry import (
                load_entity_registry
            )

            from agent_tools.retrieval_tools import (
                ImpactTraceToolbox
            )

            load_dotenv(Path(".env"))

            role = os.getenv(
                "IMPACTTRACE_MCP_ROLE",
                "guest"
            )

            get_allowed_tools(role)

            print("[MCP] Active role:", role)

            commit = get_commit(
                Path("data/repositories/opentelemetry-demo")
            )

            repo_id = (
                "astronomy-shop/"
                "open-telemetry/opentelemetry-demo"
                f"@{commit}"
            )

            driver = resources.enter_context(
                get_driver()
            )

            qdrant_client = get_qdrant_client()
            resources.callback(qdrant_client.close)

            gemini_client = get_gemini_client()
            resources.callback(gemini_client.close)

            registry = load_entity_registry(
                driver,
                repo_id
            )

            toolbox = ImpactTraceToolbox(
                graph_driver=driver,
                registry=registry,
                repo_id=repo_id,
                qdrant_client=qdrant_client,
                gemini_client=gemini_client,
                index_manifest=load_index_manifest()
            )

            server = build_server(toolbox, role)

        server.run(transport="stdio")


if __name__ == "__main__":
    main()