from pathlib import Path
from graph.config_resolver import resolve_value


def locate_service_source(
    repo_path: Path,
    compose_path: Path,
    build,
    env: dict
) -> dict:

    empty = {
        "dockerfile": None,
        "source_dir_candidate": None
    }

    if isinstance(build, str):
        context = build
        dockerfile = "Dockerfile"

    elif isinstance(build, dict):
        if "dockerfile_inline" in build:
            return empty

        context = build.get("context", ".")
        dockerfile = build.get("dockerfile", "Dockerfile")

    else:
        return empty

    context = resolve_value(context, env)
    dockerfile = resolve_value(dockerfile, env)

    if not context or not dockerfile:
        return empty

    if "$" in context or "$" in dockerfile:
        return empty

    context_path = (compose_path.parent / context).resolve()
    dockerfile_path = (context_path / dockerfile).resolve()

    if not context_path.is_relative_to(repo_path):
        return empty

    if not dockerfile_path.is_relative_to(repo_path):
        return empty

    if not dockerfile_path.is_file():
        return empty

    return {
        "dockerfile": str(dockerfile_path.relative_to(repo_path)),
        "source_dir_candidate": str(
            dockerfile_path.parent.relative_to(repo_path)
        )
    }