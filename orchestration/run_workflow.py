import sys
import json
import argparse
import os
from uuid import uuid4

from memory.checkpoint_db import open_checkpointer
from dotenv import load_dotenv
load_dotenv()

from pathlib import Path
from time import perf_counter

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

from orchestration.workflow import (
    build_workflow
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "question",
        nargs="+"
    )

    parser.add_argument(
        "--thread-id",
        default=None
    )

    args = parser.parse_args()

    question = " ".join(args.question)

    thread_id = (
        args.thread_id
        or str(uuid4())
    )

    print("Conversation thread:", thread_id)

    commit = get_commit(
        Path("data/repositories/opentelemetry-demo")
    )

    repo_id = (
        f"astronomy-shop/"
        f"open-telemetry/opentelemetry-demo@{commit}"
    )

    manifest = load_index_manifest()

    gemini_client = get_gemini_client()
    qdrant_client = get_qdrant_client()

    try:
        with (
            get_driver() as driver,
            open_checkpointer() as checkpointer
        ):

            registry = load_entity_registry(
                driver,
                repo_id
            )

            role = os.getenv(
                "IMPACTTRACE_MCP_ROLE",
                "guest"
            )

            print("Active role:", role)

            workflow = build_workflow(
                graph_driver=driver,
                qdrant_client=qdrant_client,
                gemini_client=gemini_client,
                registry=registry,
                index_manifest=manifest,
                repo_id=repo_id,
                checkpointer=checkpointer,
                role=role
            )

            start = perf_counter()

            state = workflow.invoke(
                {
                    "question": question,
                    "resolved_question": question,
                    "decision": {},
                    "retrieval_result": {},
                    "result": {}
                },
                config={
                    "configurable": {
                        "thread_id": f"{role}:{thread_id}"
                    },
                    "run_name": "ImpactTrace",
                    "tags": [
                        "impacttrace",
                        "development"
                    ]
                }
            )

            elapsed = perf_counter() - start

            print("\nSelected route:")
            print(json.dumps(state["decision"], indent=2))

            print("\nAnswer:")

            result = state["result"]

            for claim in result["answer"]["claims"]:

                citations = " ".join(
                    f"[{reference}]"
                    for reference in claim["evidence_ids"]
                )

                print(f"- {claim['text']} {citations}")

            for limitation in result["answer"]["limitations"]:
                print("-", limitation)

            print("\nEvidence:")

            for item in result["evidence"]:

                if item["kind"] == "document":
                    print(item["id"], item["source_url"])

                else:
                    print(
                        item["id"],
                        json.dumps(item["data"])
                    )

            print(
                "\nTotal workflow latency:",
                round(elapsed, 3),
                "seconds"
            )

            print("\nConversation history:")

            for message in state["messages"]:

                print(
                    f"{message.type}: {message.content}"
                )

            print(
                "\nStored messages:",
                len(state["messages"])
            )

    finally:
        qdrant_client.close()


if __name__ == "__main__":
    main()