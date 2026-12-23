import json

from pathlib import Path

from graph.graph_db import get_driver
from graph.graph_ingestion import get_commit

from embeddings.gemini_embedding import (
    get_gemini_client
)

from orchestration.entity_registry import (
    load_entity_registry
)

from agent_tools.retrieval_tools import (
    ImpactTraceToolbox
)

from agent_tools.tool_planner import (
    plan_tool_calls
)


QUESTION = (
    "Which services could be affected within "
    "two dependency hops if the payment API "
    "changes, and who calls the "
    "oteldemo.PaymentService.Charge RPC method?"
)


def main():

    commit = get_commit(
        Path("data/repositories/opentelemetry-demo")
    )

    repo_id = (
        "astronomy-shop/"
        f"open-telemetry/opentelemetry-demo@{commit}"
    )

    client = get_gemini_client()

    try:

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

            print("Question:", QUESTION)

            print(
                "\nRequesting LLM tool plan...",
                flush=True
            )

            plan = plan_tool_calls(
                client,
                QUESTION,
                registry
            )

            print("\nSelected tool plan:")
            print(json.dumps(plan, indent=2))

            expected_tools = {
                "analyze_service_impact",
                "find_rpc_callers"
            }

            actual_tools = {
                item["name"]
                for item in plan
            }

            assert actual_tools == expected_tools

            results = []

            for item in plan:

                print(
                    "\nExecuting:",
                    item["name"]
                )

                result = toolbox.execute(
                    item["name"],
                    item["arguments"]
                )

                results.append(result)

            for result in results:

                print(
                    "\nTool:",
                    result["tool"]
                )

                print(
                    json.dumps(
                        result["result"],
                        indent=2
                    )
                )

                if result["tool"] == "analyze_service_impact":

                    affected = {
                        item["service"]
                        for item in result["result"][
                            "affected_services"
                        ]
                    }

                    assert affected == {
                        "checkout",
                        "frontend"
                    }

                elif result["tool"] == "find_rpc_callers":

                    callers = {
                        item["service"]
                        for item in result["result"][
                            "callers"
                        ]
                    }

                    assert callers == {"checkout"}

            print("\nLLM tool calling validation passed")

    finally:

        client.close()


if __name__ == "__main__":
    main()