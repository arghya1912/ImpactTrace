import asyncio
import sys

from mcp import Client, StdioServerParameters

from agent_tools.tool_planner import (
    plan_tool_calls
)

from observability.tracing import observe


async def retrieve_async(
    gemini_client,
    question,
    registry,
    role
):

    server_params = StdioServerParameters(
        command=sys.executable,
        args=[
            "-u",
            "-m",
            "mcp_server.server"
        ],
        env={
            "IMPACTTRACE_MCP_ROLE": role
        }
    )

    async with Client(server_params) as client:

        print("[MCP] Discovering tools...")

        response = await client.list_tools()

        mcp_tools = response.tools

        available_names = {
            tool.name
            for tool in mcp_tools
        }

        print(
            "[MCP] Available tools:",
            sorted(available_names)
        )

        # Avoid blocking the MCP event loop
        # during the synchronous Gemini request
        plan = await asyncio.to_thread(
            plan_tool_calls,
            gemini_client,
            question,
            registry,
            mcp_tools
        )

        graph_results = []
        documents = []

        for call in plan:

            name = call["name"]
            arguments = call["arguments"]

            if name not in available_names:
                raise PermissionError(
                    f"Tool not available: {name}"
                )

            print("[MCP] Invoking tool:", name)

            response = await client.call_tool(
                name,
                arguments
            )

            if response.is_error:
                raise RuntimeError(
                    f"MCP tool failed: {name}"
                )

            execution = response.structured_content

            if (
                execution is None
                or "result" not in execution
            ):
                raise ValueError(
                    "Missing structured MCP result"
                )

            result = execution["result"]

            if name == "search_documentation":

                documents.extend(result)

            else:

                graph_results.append(result)

        return {
            "query": question,
            "tool_plan": plan,
            "graph_evidence": graph_results,
            "document_evidence": documents
        }


@observe(
    "mcp_retrieval",
    input_fields=("question", "role"),
    capture_outputs=True
)
def retrieve_via_mcp(
    gemini_client,
    question,
    registry,
    role
):

    return asyncio.run(
        retrieve_async(
            gemini_client,
            question,
            registry,
            role
        )
    )