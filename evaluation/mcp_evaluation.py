import asyncio
import sys

from mcp import Client, StdioServerParameters


async def execute_tool(client, name, arguments):

    response = await client.call_tool(
        name,
        arguments
    )

    if response.is_error:
        raise RuntimeError(
            f"Tool failed: {response.content}"
        )

    if response.structured_content is None:
        raise ValueError("Missing structured tool result")

    return response.structured_content["result"]


async def main():

    server_params = StdioServerParameters(
        command=sys.executable,
        args=[
            "-u",
            "-m",
            "mcp_server.server"
        ],
        env={
            "IMPACTTRACE_MCP_ROLE": "developer"
        }
    )

    print("Connecting to ImpactTrace MCP server...")

    async with Client(server_params) as client:

        response = await client.list_tools()

        names = {
            tool.name
            for tool in response.tools
        }

        print("\nDiscovered MCP tools:")

        for name in sorted(names):
            print("-", name)

        assert names == {
            "analyze_service_impact",
            "find_rpc_callers",
            "find_kafka_participants",
            "search_documentation"
        }

        impact = await execute_tool(
            client,
            "analyze_service_impact",
            {
                "service_name": "payment",
                "max_hops": 2
            }
        )

        affected = {
            service["service"]
            for service in impact["affected_services"]
        }

        print("\nAffected services:", affected)

        assert affected == {"checkout", "frontend"}

        rpc = await execute_tool(
            client,
            "find_rpc_callers",
            {
                "qualified_name":
                    "oteldemo.PaymentService.Charge"
            }
        )

        callers = {
            caller["service"]
            for caller in rpc["callers"]
        }

        print("RPC callers:", callers)

        assert callers == {"checkout"}

        kafka = await execute_tool(
            client,
            "find_kafka_participants",
            {
                "topic_name": "orders",
                "manifest": "compose.full.yaml"
            }
        )

        producers = {
            producer["service"]
            for producer in kafka["producers"]
        }

        consumers = {
            consumer["service"]
            for consumer in kafka["consumers"]
        }

        print("Kafka producers:", producers)
        print("Kafka consumers:", consumers)

        assert producers == {"checkout"}

        assert consumers == {
            "accounting",
            "fraud-detection"
        }

        invalid = await client.call_tool(
            "analyze_service_impact",
            {
                "service_name": "payment",
                "max_hops": 99
            }
        )

        assert invalid.is_error

        print("Invalid tool arguments rejected")

    print("\nMCP graph tool validation passed")


if __name__ == "__main__":
    asyncio.run(main())