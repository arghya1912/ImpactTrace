from urllib.parse import urlsplit
from graph.config_resolver import resolve_value


def extract_hostname(value):
    if not value or "$" in value:
        return None

    try:
        if "://" not in value:
            value = "//" + value

        return urlsplit(value).hostname

    except ValueError:
        return None


def extract_communication_dependencies(
    config: dict,
    env: dict,
    compose_file: str
) -> list:

    services = config.get("services", {})
    service_names = set(services.keys())
    dependencies = []

    endpoint_suffixes = (
        "_ADDR", "_ADDRESS", "_HOST",
        "_URL", "_URI", "_ENDPOINT",
        "_BROKER", "_BROKERS"
    )

    for source, service in services.items():

        environment = service.get("environment") or {}

        # Normalize list-format environment to dictionary
        if isinstance(environment, list):
            normalized = {}

            for entry in environment:
                key, separator, value = entry.partition("=")
                normalized[key] = value if separator else None

            environment = normalized

        for key, value in environment.items():

            if not key.endswith(endpoint_suffixes):
                continue

            uses_dotenv = (
                value is None
                or isinstance(value, str) and "$" in value
            )

            # Bare environment variable: resolve from .env
            if value is None:
                value = env.get(key)

            resolved = resolve_value(value, env)
            target = extract_hostname(resolved)

            if target not in service_names or target == source:
                continue

            dependencies.append({
                "source": source,
                "target": target,
                "relationship": "CONFIGURED_ENDPOINT",
                "evidence": {
                    "file": compose_file,
                    "field": f"services.{source}.environment",
                    "variable": key,
                    "env_file": ".env" if uses_dotenv else None
                }
            })

    return dependencies