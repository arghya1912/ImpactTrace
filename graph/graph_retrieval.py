import json
from observability.tracing import observe


def get_direct_dependents(
    driver,
    repo_id: str,
    service_name: str,
    manifest: str
) -> dict:

    service_id = f"{repo_id}::service::{service_name}"

    records, _, _ = driver.execute_query("""
        MATCH (target:Service {id: $service_id})

        OPTIONAL MATCH
            (dependent:Service)
            -[r:CONFIGURED_ENDPOINT]->(target)

        WHERE r.manifest = $manifest

        RETURN dependent.name AS service,
               r.evidence AS evidence

        ORDER BY service
    """, parameters_={
        "service_id": service_id,
        "manifest": manifest
    })

    return {
        "target": service_name,
        "found": bool(records),
        "manifest": manifest,
        "direct_dependents": [
            {
                "service": row["service"],
                "evidence": [
                    json.loads(item)
                    for item in (row["evidence"] or [])
                ]
            }
            for row in records
            if row["service"] is not None
        ]
    }


@observe(
    "neo4j_impact_traversal",
    input_fields=(
        "repo_id",
        "service_name",
        "manifest",
        "max_hops",
        "additional_manifests"
    ),
    capture_outputs=True
)
def get_affected_services(
    driver,
    repo_id: str,
    service_name: str,
    manifest: str,
    max_hops: int = 3,
    additional_manifests: list[str] | None = None
) -> dict:

    if not 1 <= max_hops <= 3:
        raise ValueError("max_hops must be between 1 and 3")

    active_manifests = list(dict.fromkeys([
        manifest,
        *(additional_manifests or [])
    ]))

    service_id = f"{repo_id}::service::{service_name}"

    records, _, _ = driver.execute_query("""
        MATCH (target:Service {id: $service_id})

        OPTIONAL MATCH p =
            (dependent:Service)
            -[:CONFIGURED_ENDPOINT*1..3]->(target)

        WHERE length(p) <= $max_hops

          AND all(r IN relationships(p)
                  WHERE r.manifest IN $active_manifests)

          AND all(n IN nodes(p)
                  WHERE n.id STARTS WITH $service_prefix)

          AND all(n IN nodes(p)
                  WHERE single(m IN nodes(p) WHERE m = n))

        WITH dependent, p
        ORDER BY length(p)

        WITH dependent, head(collect(p)) AS shortest_path

        RETURN dependent.name AS service,
               dependent.id AS service_id,
               length(shortest_path) AS hops,
               [n IN nodes(shortest_path) | n.name] AS path,
               [r IN relationships(shortest_path) |
                    r.evidence] AS evidence_by_hop

        ORDER BY hops, service
    """, parameters_={
        "service_id": service_id,
        "active_manifests": active_manifests,
        "max_hops": max_hops,
        "service_prefix": f"{repo_id}::service::"
    })

    affected = []

    for row in records:

        if row["service"] is None:
            continue

        path = row["path"]

        affected.append({
            "service": row["service"],
            "hops": row["hops"],
            "impact_type": (
                "direct" if row["hops"] == 1 else "indirect"
            ),
            "path": path,
            "service_id": row["service_id"],
            "edge_evidence": [
                {
                    "source": path[i],
                    "target": path[i + 1],
                    "evidence": [
                        json.loads(item)
                        for item in (items or [])
                    ]
                }
                for i, items in enumerate(row["evidence_by_hop"])
            ]
        })

    return {
        "target": service_name,
        "found": bool(records),
        "manifest": manifest,
        "max_hops": max_hops,
        "affected_services": affected,
        "target_service_id": service_id,
        "active_manifests": active_manifests
    }


@observe(
    "neo4j_rpc_retrieval",
    input_fields=("repo_id", "qualified_name"),
    capture_outputs=True
)
def get_rpc_callers(
    driver,
    repo_id: str,
    qualified_name: str
) -> dict:

    method_id = f"{repo_id}::rpc-method::{qualified_name}"

    records, _, _ = driver.execute_query("""
        MATCH (m:RPCMethod {id: $method_id})

        OPTIONAL MATCH
            (s:Service)-[r:RPC_CALL_CANDIDATE]->(m)

        WHERE s.id STARTS WITH $service_prefix

        RETURN s.name AS service,
               s.id AS service_id,
               r.evidence AS evidence,
               m.evidence AS definition_evidence
    """, parameters_={
            "method_id": method_id,
            "service_prefix": f"{repo_id}::service::"
        })

    return {
        "rpc_method": qualified_name,
        "found": bool(records),
        "definition_evidence": (
            json.loads(records[0]["definition_evidence"])
            if records and records[0]["definition_evidence"]
            else None
        ),
        "callers": [
            {
                "service": row["service"],
                "evidence": [
                    json.loads(item)
                    for item in (row["evidence"] or [])
                ],
                "service_id": row["service_id"]
            }
            for row in records
            if row["service"] is not None
        ]
    }


@observe(
    "neo4j_kafka_retrieval",
    input_fields=("repo_id", "topic_name", "manifest"),
    capture_outputs=True
)
def get_kafka_topic_participants(
    driver,
    repo_id: str,
    topic_name: str,
    manifest: str
) -> dict:

    topic_id = (
        f"{repo_id}::kafka-topic::{manifest}::{topic_name}"
    )

    records, _, _ = driver.execute_query("""
        MATCH (t:KafkaTopic {id: $topic_id})

        OPTIONAL MATCH
            (s:Service)
            -[r:PUBLISHES_TO_CANDIDATE|CONSUMES_FROM_CANDIDATE]->
            (t)

        WHERE s.id STARTS WITH $service_prefix

        RETURN s.name AS service,
            s.id AS service_id,
            type(r) AS relationship,
            r.evidence AS evidence
    """, parameters_={
            "topic_id": topic_id,
            "service_prefix": f"{repo_id}::service::"
        })

    producers = []
    consumers = []

    for row in records:

        if row["service"] is None:
            continue

        item = {
            "service": row["service"],
            "evidence": [
                json.loads(entry)
                for entry in (row["evidence"] or [])
            ],
            "service_id": row["service_id"],
        }

        if row["relationship"] == "PUBLISHES_TO_CANDIDATE":
            producers.append(item)

        elif row["relationship"] == "CONSUMES_FROM_CANDIDATE":
            consumers.append(item)

    return {
        "topic": topic_name,
        "manifest": manifest,
        "found": bool(records),
        "producers": producers,
        "consumers": consumers
    }


if __name__ == "__main__":

    from pathlib import Path
    from graph.graph_db import get_driver
    from graph.graph_ingestion import get_commit

    repo_path = Path("data/repositories/opentelemetry-demo")

    commit = get_commit(repo_path)

    repo_id = (
        f"astronomy-shop/open-telemetry/opentelemetry-demo@{commit}"
    )

    with get_driver() as driver:

        rpc_result = get_rpc_callers(
            driver,
            repo_id,
            "oteldemo.PaymentService.Charge"
        )

        kafka_result = get_kafka_topic_participants(
            driver,
            repo_id,
            "orders",
            "compose.full.yaml"
        )

        print(json.dumps(rpc_result, indent=2))
        print(json.dumps(kafka_result, indent=2))