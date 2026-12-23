import asyncio
import sys

from unittest.mock import Mock
from mcp import Client, StdioServerParameters

from mcp_server.authorization import (
    execute_authorized
)


def validate_execution_guard():

    toolbox = Mock()

    try:

        execute_authorized(
            toolbox,
            role="guest",
            name="analyze_service_impact",
            arguments={
                "service_name": "payment",
                "max_hops": 2
            }
        )

    except PermissionError:

        toolbox.execute.assert_not_called()

        print(
            "Execution guard validation passed"
        )

    else:

        raise AssertionError(
            "Unauthorized execution was allowed"
        )


async def validate_role(
    role,
    expected_tools,
    forbidden_call=None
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

        response = await client.list_tools()

        discovered_tools = {
            tool.name
            for tool in response.tools
        }

        print(f"\nRole: {role}")

        print("Discovered tools:")

        for name in sorted(discovered_tools):
            print("-", name)

        assert discovered_tools == expected_tools

        if forbidden_call:

            name, arguments = forbidden_call

            print("Attempting restricted tool:", name)

            result = await client.call_tool(
                name,
                arguments
            )

            assert result.is_error

            print("Unauthorized invocation rejected")

        print("Role validation passed")


async def main():

    validate_execution_guard()

    await validate_role(
        "developer",
        {
            "analyze_service_impact",
            "find_rpc_callers",
            "find_kafka_participants",
            "search_documentation"
        }
    )

    await validate_role(
        "support",
        {
            "analyze_service_impact",
            "search_documentation"
        },
        forbidden_call=(
            "find_rpc_callers",
            {
                "qualified_name":
                    "oteldemo.PaymentService.Charge"
            }
        )
    )

    await validate_role(
        "guest",
        {
            "search_documentation"
        },
        forbidden_call=(
            "analyze_service_impact",
            {
                "service_name": "payment",
                "max_hops": 2
            }
        )
    )

    print("\nMCP authorization validation passed")


if __name__ == "__main__":
    asyncio.run(main())