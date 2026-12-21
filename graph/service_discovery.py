from pathlib import Path
import yaml
from graph.config_resolver import load_env
from graph.dependency_discovery import extract_communication_dependencies
from graph.source_discovery import locate_service_source
from graph.kafka_discovery import extract_kafka_topic_references

def discover_services(repo_path: Path, compose_file: str) -> dict:

    repo_path = Path(repo_path).resolve()
    compose_path = (repo_path / compose_file).resolve()

    if not compose_path.is_relative_to(repo_path):
        raise ValueError("Compose manifest must be inside the repository.")

    if not compose_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {compose_path}")

    with compose_path.open("r", encoding="utf-8") as file:
        try:
            config = yaml.safe_load(file)
        except yaml.YAMLError:
            raise ValueError("Invalid YAML in Compose manifest.") from None

    if config is None:
        config = {}

    if not isinstance(config, dict):
        raise ValueError("Compose manifest must be a mapping.")

    services = config.get("services", {})

    if not isinstance(services, dict):
        raise ValueError("'services' must be a mapping.")

    discovered = []
    env = load_env(repo_path)

    for name, service in services.items():

        if not isinstance(service, dict):
            raise ValueError(f"Invalid configuration for service: {name}")

        # Extract build context
        build = service.get("build")

        if isinstance(build, str):
            build_context = build
        elif isinstance(build, dict):
            build_context = build.get("context")
        else:
            build_context = None

        # Extract environment variable names
        environment = service.get("environment") or {}

        if isinstance(environment, dict):
            environment_keys = list(environment.keys())
        elif isinstance(environment, list):
            environment_keys = [
                entry.split("=", 1)[0]
                for entry in environment
                if isinstance(entry, str)
            ]
        else:
            raise ValueError(f"Invalid environment for service: {name}")

        discovered.append({
            "name": name,
            "build_context": build_context,
            "image": service.get("image"),
            "environment_keys": list(dict.fromkeys(environment_keys)),
            **locate_service_source(
                repo_path, compose_path, build, env
            )
        })


    return {
        "services": discovered,
        "startup_dependencies": extract_startup_dependencies(
            config, compose_file
        ),
        "communication_dependencies": extract_communication_dependencies(
            config, env, compose_file
        ),
        "kafka_topic_references": extract_kafka_topic_references(
            config, env, compose_file
        )
    }



def extract_startup_dependencies(config: dict, compose_file: str) -> list:
    dependencies = []

    for source, service in config.get("services", {}).items():

        depends_on = service.get("depends_on") or {}

        # Handle short syntax
        if isinstance(depends_on, list):
            depends_on = {
                target: {"condition": "service_started"}
                for target in depends_on
            }

        # Handle long syntax
        for target, properties in depends_on.items():
            dependencies.append({
                "source": source,
                "target": target,
                "relationship": "STARTUP_DEPENDS_ON",
                "condition": properties.get("condition"),
                "evidence": {
                    "file": compose_file,
                    "field": f"services.{source}.depends_on"
                }
            })

    return dependencies