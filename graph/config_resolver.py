import re
from pathlib import Path
from dotenv import dotenv_values


def load_env(repo_path: Path, env_file: str = ".env") -> dict:
    return dict(
        dotenv_values(
            repo_path / env_file,
            interpolate=False
        )
    )


def resolve_value(value, env, visited=None):

    if not isinstance(value, str):
        return None

    if visited is None:
        visited = set()

    def replace(match):
        key = match.group(1)

        if key in visited or key not in env:
            return match.group(0)

        resolved = resolve_value(
            env[key],
            env,
            visited | {key}
        )

        return resolved if resolved is not None else match.group(0)

    return re.sub(
        r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}",
        replace,
        value
    )