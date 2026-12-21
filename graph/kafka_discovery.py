from pathlib import Path
from collections import Counter
import re
from graph.config_resolver import resolve_value


def extract_kafka_topic_references(
    config: dict,
    env: dict,
    compose_file: str
) -> list:

    references = []

    for source, service in config.get("services", {}).items():

        environment = service.get("environment") or {}

        if isinstance(environment, list):
            normalized = {}

            for entry in environment:
                key, separator, value = entry.partition("=")
                normalized[key] = value if separator else None

            environment = normalized

        for key, value in environment.items():

            if not (
                key.startswith("KAFKA_")
                and key.endswith("_TOPIC")
            ):
                continue

            uses_dotenv = (
                value is None
                or isinstance(value, str) and "$" in value
            )

            if value is None:
                value = env.get(key)

            topic = resolve_value(value, env)

            if not topic or not re.fullmatch(r"[A-Za-z0-9._-]+", topic):
                continue

            references.append({
                "source": source,
                "target": topic,
                "relationship": "CONFIGURES_KAFKA_TOPIC",
                "evidence": {
                    "file": compose_file,
                    "field": f"services.{source}.environment",
                    "variable": key,
                    "env_file": ".env" if uses_dotenv else None
                }
            })

    return references



def extract_kafka_role_candidates(
    repo_path: Path,
    services: list,
    topic_references: list
) -> list:

    repo_path = repo_path.resolve()

    service_dirs = {
        service["name"]: service["source_dir_candidate"]
        for service in services
        if service.get("source_dir_candidate")
    }

    topic_counts = Counter(
        ref["source"] for ref in topic_references
    )

    relationships = []

    for ref in topic_references:

        source = ref["source"]
        topic = ref["target"]
        variable = ref["evidence"]["variable"]

        # Avoid ambiguous topic-to-role associations
        if topic_counts[source] != 1:
            continue

        source_dir = service_dirs.get(source)

        if not source_dir or source_dir == ".":
            continue

        directory = (repo_path / source_dir).resolve()

        if not directory.is_relative_to(repo_path):
            continue

        patterns = {
            "topic_read": (
                r'(?:os\.Getenv|Environment\.GetEnvironmentVariable'
                r'|System\.getenv)\s*\(\s*"'
                + re.escape(variable) + r'"\s*\)'
            ),
            "producer_message": r"\bsarama\.ProducerMessage\s*\{",
            "producer_send": r"\.Input\(\)\s*<-",
            "consumer_client": r"\b(?:ConsumerBuilder|KafkaConsumer)\s*[<(]",
            "consumer_subscribe": r"\.[Ss]ubscribe\s*\(",
            "consumer_receive": r"\.(?:Consume|poll)\s*\("
        }

        evidence = {}

        for file in sorted(directory.rglob("*")):

            if file.suffix not in {".go", ".cs", ".kt", ".java"}:
                continue

            if file.name.endswith(("_test.go", ".pb.go")):
                continue

            if not file.is_file():
                continue

            if not file.resolve().is_relative_to(repo_path):
                continue

            content = file.read_text(
                encoding="utf-8", errors="replace"
            )

            for line_no, line in enumerate(
                content.splitlines(), start=1
            ):
                for kind, pattern in patterns.items():

                    if kind not in evidence and re.search(pattern, line):

                        evidence[kind] = {
                            "file": str(file.relative_to(repo_path)),
                            "line": line_no
                        }

        role_patterns = {
            "PUBLISHES_TO_CANDIDATE": {
                "topic_read",
                "producer_message",
                "producer_send"
            },
            "CONSUMES_FROM_CANDIDATE": {
                "topic_read",
                "consumer_client",
                "consumer_subscribe",
                "consumer_receive"
            }
        }

        for relationship, required in role_patterns.items():

            if required.issubset(evidence):

                relationships.append({
                    "source": source,
                    "target": topic,
                    "relationship": relationship,
                    "config_evidence": ref["evidence"],
                    "source_evidence": {
                        key: evidence[key]
                        for key in sorted(required)
                    }
                })

    return relationships