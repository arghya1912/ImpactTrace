from pathlib import Path

from graph.graph_db import get_driver
from graph.graph_ingestion import get_commit

from orchestration.entity_registry import (
    load_entity_registry
)

from agent_tools.retrieval_tools import (
    ImpactTraceToolbox,
    get_gemini_tools
)


def main():

    commit = get_commit(
        Path("data/repositories/opentelemetry-demo")
    )

    repo_id = (
        "astronomy-shop/"
        f"open-telemetry/opentelemetry-demo@{commit}"
    )

    with get_driver() as driver:

        registry = load_entity_registry(
            driver,
            repo_id
        )

        toolbox = ImpactTraceToolbox(
            graph_driver=driver,
            registry=registry,
            repo_id=repo_id
        )

        tools = get_gemini_tools()

        print("\nRegistered tools:")

        for declaration in tools[0].function_declarations:

            print("-", declaration.name)

        impact = toolbox.execute(
            "analyze_service_impact",
            {
                "service_name": "payment",
                "max_hops": 2
            }
        )

        affected = {
            item["service"]
            for item in impact["result"]["affected_services"]
        }

        print("\nAffected services:", affected)

        assert affected == {
            "checkout",
            "frontend"
        }

        rpc = toolbox.execute(
            "find_rpc_callers",
            {
                "qualified_name":
                    "oteldemo.PaymentService.Charge"
            }
        )

        callers = {
            item["service"]
            for item in rpc["result"]["callers"]
        }

        print("RPC callers:", callers)

        assert callers == {"checkout"}

        kafka = toolbox.execute(
            "find_kafka_participants",
            {
                "topic_name": "orders",
                "manifest": "compose.full.yaml"
            }
        )

        producers = {
            item["service"]
            for item in kafka["result"]["producers"]
        }

        consumers = {
            item["service"]
            for item in kafka["result"]["consumers"]
        }

        print("Kafka producers:", producers)
        print("Kafka consumers:", consumers)

        assert producers == {"checkout"}

        assert consumers == {
            "accounting",
            "fraud-detection"
        }

        # Invalid traversal depth

        try:

            toolbox.execute(
                "analyze_service_impact",
                {
                    "service_name": "payment",
                    "max_hops": 99
                }
            )

        except ValueError:

            print("Invalid tool arguments rejected")

        else:

            raise AssertionError(
                "Invalid arguments were accepted"
            )

        # Unregistered tool

        try:

            toolbox.execute(
                "execute_raw_cypher",
                {}
            )

        except ValueError:

            print("Unknown tool rejected")

        else:

            raise AssertionError(
                "Unknown tool was executed"
            )

        print("\nTool execution validation passed")


if __name__ == "__main__":
    main()