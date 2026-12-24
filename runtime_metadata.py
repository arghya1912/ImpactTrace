import json
import re

from pathlib import Path


METADATA_PATH = (
    Path(__file__).resolve().parent
    / "vector_store"
    / "artifacts"
    / "runtime_metadata.json"
)


def load_repo_id(index_manifest):

    metadata = json.loads(
        METADATA_PATH.read_text(
            encoding="utf-8"
        )
    )

    if (
        metadata["index_fingerprint"]
        != index_manifest["index_fingerprint"]
    ):
        raise ValueError(
            "Runtime metadata and index manifest mismatch"
        )

    repo_id = metadata["repo_id"]

    if not re.fullmatch(
        r"astronomy-shop/open-telemetry/"
        r"opentelemetry-demo@[0-9a-f]{40}",
        repo_id
    ):
        raise ValueError(
            "Invalid repository identity"
        )

    return repo_id