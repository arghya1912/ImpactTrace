import subprocess
from pathlib import Path


def load_documents(
    repo_path: Path,
    repo_name: str,
    documents: list
) -> list:

    commit = subprocess.check_output(
        ["git", "-C", str(repo_path), "rev-parse", "HEAD"],
        text=True
    ).strip()

    loaded_documents = []

    for document in documents:
        file_path = document["path"]

        content = subprocess.check_output(
            [
                "git", "-C", str(repo_path),
                "show", f"{commit}:{file_path}"
            ],
            text=True
        )

        if not content.strip():
            continue

        loaded_documents.append({
            "repository": repo_name,
            "commit": commit,
            "file_path": file_path,
            "format": document["format"],
            "content": content
        })

    return loaded_documents