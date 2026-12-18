from pathlib import Path
from service_discovery import discover_services
import json
from pathlib import Path
from proto_discovery import extract_proto_apis
from go_rpc_discovery import extract_go_rpc_references
from kafka_discovery import extract_kafka_role_candidates

result = discover_services(
    repo_path=Path("data/repositories/opentelemetry-demo"),
    compose_file="compose.yaml"
)

apis = extract_proto_apis(
    Path("data/repositories/opentelemetry-demo"),
    "pb/demo.proto"
)


rpc_references = extract_go_rpc_references(
    Path("data/repositories/opentelemetry-demo"),
    result["services"],
    apis
)

method_calls = [
    ref for ref in rpc_references
    if ref["relationship"] == "RPC_CALL_CANDIDATE"
]

repo_path = Path("data/repositories/opentelemetry-demo")

base = discover_services(repo_path, "compose.yaml")
full = discover_services(repo_path, "compose.full.yaml")

kafka_relationships = extract_kafka_role_candidates(
    repo_path,
    base["services"] + full["services"],
    full["kafka_topic_references"]
)

print("Kafka role candidates:", len(kafka_relationships))
print(json.dumps(kafka_relationships, indent=2))

# for manifest in ["compose.yaml", "compose.full.yaml"]:

#     result = discover_services(
#         Path("data/repositories/opentelemetry-demo"),
#         manifest
#     )

#     print("\nManifest:", manifest)

#     print(json.dumps(
#         result["kafka_topic_references"],
#         indent=2
#     ))



# print("Total RPC method call candidates:", len(method_calls))
# print(json.dumps(method_calls, indent=2))

# print("Total RPC definitions:", len(apis))
# print(json.dumps(apis, indent=2))

# for service in result["services"]:
#     print(
#         service["name"],
#         "->",
#         service["source_dir_candidate"]
#     )

# print("Total services:", len(result["services"]))

# print("Total startup dependencies:",
#       len(result["startup_dependencies"]))

# print("Total communication dependencies:",
#       len(result["communication_dependencies"]))

# print(json.dumps(
#     result["communication_dependencies"],
#     indent=2
# ))