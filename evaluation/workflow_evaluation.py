import argparse
import json
import time

from pathlib import Path
from datetime import datetime
from time import perf_counter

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

from orchestration.workflow import (
    build_workflow
)

from evaluation.workflow_cases import CASES


def matches(actual, expected):

    if isinstance(expected, dict):

        return (
            isinstance(actual, dict)
            and all(
                key in actual
                and matches(actual[key], value)
                for key, value in expected.items()
            )
        )

    return actual == expected


def coverage(evidence, references):

    if not references:
        return None

    matched = sum(
        any(
            matches(item, reference)
            for item in evidence
        )
        for reference in references
    )

    return matched / len(references)


def evaluate_case(workflow, case):

    start = perf_counter()

    state = workflow.invoke(
        {
            "question": case["question"],
            "messages": []
        },
        config={
            "run_name": "ImpactTrace-Evaluation",
            "tags": ["evaluation"],
            "metadata": {
                "case_id": case["id"]
            }
        }
    )

    latency = perf_counter() - start

    decision = state["decision"]
    result = state["result"]

    evidence = result["evidence"]
    claims = result["answer"]["claims"]
    limitations = result["answer"]["limitations"]

    evidence_ids = {
        item["id"]
        for item in evidence
    }

    cited_ids = {
        citation
        for claim in claims
        for citation in claim["evidence_ids"]
    }

    cited_evidence = [
        item
        for item in evidence
        if item["id"] in cited_ids
    ]

    should_abstain = case.get("abstain", False)

    if should_abstain:

        citation_integrity = (
            not claims
            and not evidence
            and bool(limitations)
        )

    else:

        citation_integrity = (
            bool(claims)
            and all(
                claim["text"].strip()
                and claim["evidence_ids"]
                and set(claim["evidence_ids"]).issubset(
                    evidence_ids
                )
                for claim in claims
            )
        )

    plan = state.get(
        "retrieval_result", {}
    ).get("tool_plan", [])

    selected_tools = {
        call["name"]
        for call in plan
    }

    report = {
        "case_id": case["id"],
        "route_correct": (
            decision["route"] == case["route"]
        ),
        "routing_arguments_correct": (
            matches(decision, case["decision"])
            if "decision" in case
            else None
        ),
        "evidence_coverage": coverage(
            evidence,
            case["references"]
        ),
        "citation_coverage": coverage(
            cited_evidence,
            case["references"]
        ),
        "citation_integrity": citation_integrity,
        "tool_selection_correct": (
            selected_tools == set(case["tools"])
            if "tools" in case
            else None
        ),
        "abstention_correct": (
            decision["route"] == "clarify"
            and not claims
            and not evidence
            and bool(limitations)
            if should_abstain
            else None
        ),
        "latency_seconds": round(latency, 3),
        "decision": decision,
        "tool_plan": plan,
        "result": result
    }

    return report


def summarize(results):

    completed = [
        result
        for result in results
        if "error" not in result
    ]

    summary = {
        "attempted": len(results),
        "completed": len(completed),
        "failed": len(results) - len(completed)
    }

    metrics = [
        "route_correct",
        "routing_arguments_correct",
        "evidence_coverage",
        "citation_coverage",
        "citation_integrity",
        "tool_selection_correct",
        "abstention_correct",
        "latency_seconds"
    ]

    for metric in metrics:

        values = [
            result[metric]
            for result in completed
            if result.get(metric) is not None
        ]

        summary[metric] = {
            "mean": (
                round(sum(values) / len(values), 4)
                if values else None
            ),
            "evaluated_cases": len(values)
        }

    return summary


def main():

    load_dotenv(Path(".env"))

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--case",
        action="append",
        choices=[case["id"] for case in CASES]
    )

    parser.add_argument(
        "--delay",
        type=float,
        default=8
    )

    args = parser.parse_args()

    cases = [
        case
        for case in CASES
        if not args.case or case["id"] in args.case
    ]

    commit = get_commit(
        Path("data/repositories/opentelemetry-demo")
    )

    repo_id = (
        "astronomy-shop/"
        "open-telemetry/opentelemetry-demo"
        f"@{commit}"
    )

    gemini_client = get_gemini_client()
    qdrant_client = get_qdrant_client()

    results = []

    report_dir = Path("data/evaluation")
    report_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime(
        "%Y%m%d-%H%M%S"
    )

    report_path = (
        report_dir / f"workflow-{timestamp}.json"
    )

    try:

        with get_driver() as driver:

            registry = load_entity_registry(
                driver,
                repo_id
            )

            manifest = load_index_manifest()

            workflows = {}

            for index, case in enumerate(cases):

                role = case.get("role", "developer")

                if role not in workflows:

                    workflows[role] = build_workflow(
                        graph_driver=driver,
                        qdrant_client=qdrant_client,
                        gemini_client=gemini_client,
                        registry=registry,
                        index_manifest=manifest,
                        repo_id=repo_id,
                        checkpointer=None,
                        role=role
                    )

                print(f"\nEvaluating: {case['id']}")
                print("Question:", case["question"])

                case_started = perf_counter()
                try:

                    report = evaluate_case(
                        workflows[role],
                        case
                    )

                except Exception as error:

                    report = {
                        "case_id": case["id"],
                        "error_type": type(error).__name__,
                        "error": str(error),
                        "latency_seconds": round(
                            perf_counter() - case_started,
                            3
                        )
                    }

                results.append(report)

                compact_report = {
                    key: value
                    for key, value in report.items()
                    if key not in (
                        "result",
                        "decision",
                        "tool_plan"
                    )
                }

                print(json.dumps(
                    compact_report,
                    indent=2
                ))

                report_path.write_text(
                    json.dumps(
                        {
                            "summary": summarize(results),
                            "cases": results
                        },
                        indent=2,
                        ensure_ascii=False
                    ),
                    encoding="utf-8"
                )

                if index < len(cases) - 1:

                    time.sleep(args.delay)

    finally:

        qdrant_client.close()
        gemini_client.close()

    print("\nEvaluation summary:")
    print(json.dumps(
        summarize(results),
        indent=2
    ))

    print("\nReport saved:", report_path)


if __name__ == "__main__":
    main()