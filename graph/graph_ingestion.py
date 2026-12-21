import json
import subprocess
from pathlib import Path

from graph.graph_db import get_driver
from graph.service_discovery import discover_services
from graph.proto_discovery import extract_proto_apis
from graph.go_rpc_discovery import extract_go_rpc_references
from graph.kafka_discovery import extract_kafka_role_candidates


def create_constraints(driver):

    labels = [
        "Workspace",
        "Repository",
        "Service",
        "RPCContract",
        "RPCMethod",
        "KafkaTopic"
    ]

    for label in labels:
        driver.execute_query(f"""
            CREATE CONSTRAINT {label.lower()}_id IF NOT EXISTS
            FOR (n:{label})
            REQUIRE n.id IS UNIQUE
        """)


def get_commit(repo_path: Path) -> str:

    return subprocess.check_output(
        ["git", "-C", str(repo_path), "rev-parse", "HEAD"],
        text=True
    ).strip()


def ingest_services(
    driver,
    repo_path: Path,
    workspace_id: str,
    repo_name: str,
    manifests: list
):

    commit = get_commit(repo_path)

    repo_id = f"{workspace_id}/{repo_name}@{commit}"

    service_map = {}

    for manifest in manifests:

        result = discover_services(repo_path, manifest)

        for service in result["services"]:

            name = service["name"]

            row = service_map.setdefault(name, {
                "id": f"{repo_id}::service::{name}",
                "name": name,
                "manifests": [],
                "declarations": []
            })

            row["manifests"].append(manifest)

            row["declarations"].append(json.dumps({
                "file": manifest,
                "field": f"services.{name}",
                "dockerfile": service.get("dockerfile"),
                "source_dir_candidate":
                    service.get("source_dir_candidate")
            }))

    records, _, _ = driver.execute_query("""
        MERGE (w:Workspace {id: $workspace_id})

        MERGE (r:Repository {id: $repo_id})
        SET r.name = $repo_name,
            r.commit = $commit

        MERGE (w)-[:CONTAINS]->(r)

        WITH r

        UNWIND $services AS row

        MERGE (s:Service {id: row.id})
        SET s.name = row.name,
            s.manifests = row.manifests,
            s.declarations = row.declarations

        MERGE (r)-[:CONTAINS]->(s)

        RETURN count(s) AS services
    """, parameters_={
        "workspace_id": workspace_id,
        "repo_id": repo_id,
        "repo_name": repo_name,
        "commit": commit,
        "services": list(service_map.values())
    })

    print("Services ingested:", records[0]["services"])


def ingest_service_relationships(
    driver,
    repo_path: Path,
    workspace_id: str,
    repo_name: str,
    manifests: list
):

    commit = get_commit(repo_path)
    repo_id = f"{workspace_id}/{repo_name}@{commit}"

    relationship_types = {
        "STARTUP_DEPENDS_ON": "startup_dependencies",
        "CONFIGURED_ENDPOINT": "communication_dependencies"
    }

    results = {
        manifest: discover_services(repo_path, manifest)
        for manifest in manifests
    }

    for relationship, result_key in relationship_types.items():

        grouped = {}

        for manifest, result in results.items():

            for edge in result[result_key]:

                key = (edge["source"], edge["target"], manifest)

                row = grouped.setdefault(key, {
                    "source_id":
                        f"{repo_id}::service::{edge['source']}",
                    "target_id":
                        f"{repo_id}::service::{edge['target']}",
                    "manifest": manifest,
                    "condition": edge.get("condition"),
                    "evidence": []
                })

                row["evidence"].append(
                    json.dumps(edge["evidence"])
                )

        records, _, _ = driver.execute_query(f"""
            UNWIND $rows AS row

            MATCH (s:Service {{id: row.source_id}})
            MATCH (t:Service {{id: row.target_id}})

            MERGE (s)-[r:{relationship}
                {{manifest: row.manifest}}]->(t)

            SET r.evidence = row.evidence,
                r.condition = row.condition

            RETURN count(r) AS total
        """, parameters_={
            "rows": list(grouped.values())
        })

        print(
            relationship,
            "ingested:", records[0]["total"],
            "expected:", len(grouped)
        )


def ingest_rpc_nodes(driver, repo_id: str, apis: list):

    rows = []

    for api in apis:

        contract = ".".join(filter(None, [
            api["package"],
            api["proto_service"]
        ]))

        method = f"{contract}.{api['method']}"

        rows.append({
            "contract_id": f"{repo_id}::rpc-contract::{contract}",
            "contract_name": contract,
            "method_id": f"{repo_id}::rpc-method::{method}",
            "method_name": api["method"],
            "qualified_name": method,
            "request_type": api["request_type"],
            "response_type": api["response_type"],
            "protocol": api["protocol"],
            "evidence": json.dumps(api["evidence"])
        })

    records, _, _ = driver.execute_query("""
        MATCH (r:Repository {id: $repo_id})

        UNWIND $rows AS row

        MERGE (c:RPCContract {id: row.contract_id})
        SET c.name = row.contract_name

        MERGE (m:RPCMethod {id: row.method_id})
        SET m.name = row.method_name,
            m.qualified_name = row.qualified_name,
            m.request_type = row.request_type,
            m.response_type = row.response_type,
            m.protocol = row.protocol,
            m.evidence = row.evidence

        MERGE (r)-[:CONTAINS]->(c)
        MERGE (c)-[:HAS_METHOD]->(m)

        RETURN count(DISTINCT c) AS contracts,
               count(DISTINCT m) AS methods
    """, parameters_={
        "repo_id": repo_id,
        "rows": rows
    })

    print("RPC contracts:", records[0]["contracts"])
    print("RPC methods:", records[0]["methods"])


def ingest_rpc_references(driver, repo_id: str, references: list):

    relationship_targets = {
        "REGISTERS_RPC_SERVICE": ("RPCContract", "rpc-contract"),
        "USES_RPC_CONTRACT": ("RPCContract", "rpc-contract"),
        "RPC_CALL_CANDIDATE": ("RPCMethod", "rpc-method")
    }

    for relationship, (label, suffix) in relationship_targets.items():

        grouped = {}

        for ref in references:

            if ref["relationship"] != relationship:
                continue

            key = (ref["source"], ref["target"])

            row = grouped.setdefault(key, {
                "source_id":
                    f"{repo_id}::service::{ref['source']}",
                "target_id":
                    f"{repo_id}::{suffix}::{ref['target']}",
                "evidence": []
            })

            row["evidence"].append(
                json.dumps(ref["evidence"])
            )

        records, _, _ = driver.execute_query(f"""
            UNWIND $rows AS row

            MATCH (s:Service {{id: row.source_id}})
            MATCH (t:{label} {{id: row.target_id}})

            MERGE (s)-[r:{relationship}]->(t)
            SET r.evidence = row.evidence

            RETURN count(r) AS total
        """, parameters_={
            "rows": list(grouped.values())
        })

        print(
            relationship,
            "ingested:", records[0]["total"],
            "expected:", len(grouped)
        )


def ingest_rpc_graph(
    driver,
    repo_path: Path,
    workspace_id: str,
    repo_name: str,
    manifests: list,
    proto_files: list
):

    commit = get_commit(repo_path)
    repo_id = f"{workspace_id}/{repo_name}@{commit}"

    apis = []

    for proto_file in proto_files:
        apis.extend(extract_proto_apis(repo_path, proto_file))

    services = {}

    for manifest in manifests:

        result = discover_services(repo_path, manifest)

        for service in result["services"]:

            if service.get("source_dir_candidate"):
                services[service["name"]] = service

    references = extract_go_rpc_references(
        repo_path,
        list(services.values()),
        apis
    )

    ingest_rpc_nodes(driver, repo_id, apis)
    ingest_rpc_references(driver, repo_id, references)


    
def ingest_kafka_graph(
    driver,
    repo_path: Path,
    workspace_id: str,
    repo_name: str,
    manifests: list
):

    commit = get_commit(repo_path)
    repo_id = f"{workspace_id}/{repo_name}@{commit}"

    results = {
        manifest: discover_services(repo_path, manifest)
        for manifest in manifests
    }

    services = [
        service
        for result in results.values()
        for service in result["services"]
    ]

    topics = {}
    edges = {}

    for manifest, result in results.items():

        refs = result["kafka_topic_references"]

        roles = extract_kafka_role_candidates(
            repo_path, services, refs
        )

        for ref in refs + roles:

            topic = ref["target"]
            source = ref["source"]
            relationship = ref["relationship"]

            topic_id = (
                f"{repo_id}::kafka-topic::{manifest}::{topic}"
            )

            topics[topic_id] = {
                "id": topic_id,
                "name": topic,
                "manifest": manifest
            }

            key = (source, topic_id, relationship)

            row = edges.setdefault(key, {
                "source_id": f"{repo_id}::service::{source}",
                "target_id": topic_id,
                "relationship": relationship,
                "evidence": []
            })

            row["evidence"].append(json.dumps({
                "config": ref.get("config_evidence", ref.get("evidence")),
                "source": ref.get("source_evidence")
            }))

    # Ingest topic nodes
    records, _, _ = driver.execute_query("""
        MATCH (r:Repository {id: $repo_id})

        UNWIND $topics AS row

        MERGE (t:KafkaTopic {id: row.id})
        SET t.name = row.name,
            t.manifest = row.manifest

        MERGE (r)-[:CONTAINS]->(t)

        RETURN count(t) AS total
    """, parameters_={
        "repo_id": repo_id,
        "topics": list(topics.values())
    })

    print("Kafka topics:", records[0]["total"])

    # Ingest relationships
    relationship_types = [
        "CONFIGURES_KAFKA_TOPIC",
        "PUBLISHES_TO_CANDIDATE",
        "CONSUMES_FROM_CANDIDATE"
    ]

    for relationship in relationship_types:

        rows = [
            row for row in edges.values()
            if row["relationship"] == relationship
        ]

        records, _, _ = driver.execute_query(f"""
            UNWIND $rows AS row

            MATCH (s:Service {{id: row.source_id}})
            MATCH (t:KafkaTopic {{id: row.target_id}})

            MERGE (s)-[r:{relationship}]->(t)

            SET r.evidence = row.evidence

            RETURN count(r) AS total
        """, parameters_={"rows": rows})

        print(
            relationship,
            "ingested:", records[0]["total"],
            "expected:", len(rows)
        )

if __name__ == "__main__":

    config = {
        "repo_path": Path("data/repositories/opentelemetry-demo"),
        "workspace_id": "astronomy-shop",
        "repo_name": "open-telemetry/opentelemetry-demo",
        "manifests": ["compose.yaml", "compose.full.yaml"]
    }

    with get_driver() as driver:

        create_constraints(driver)

        ingest_services(driver, **config)

        ingest_service_relationships(driver, **config)

        ingest_rpc_graph(
            driver,
            **config,
            proto_files=["pb/demo.proto"]
        )

        ingest_kafka_graph(driver, **config)