import subprocess
from pathlib import Path


def discover_documents(repo_path: Path, paths: list | None = None) -> list:

    supported_extensions = {
        ".md", ".mdx", ".rst", ".html", ".adoc"
    }

    command = [
        "git",
        "-C", str(repo_path),
        "ls-tree", "-r",
        "--name-only", "-z",
        "HEAD"
    ]

    if paths:
        command.extend(["--", *paths])

    output = subprocess.check_output(command)

    files = output.decode("utf-8").split("\0")

    documents = []

    for file in files:

        extension = Path(file).suffix.lower()

        if extension not in supported_extensions:
            continue

        documents.append({
            "path": file,
            "format": extension.lstrip(".")
        })

    return documents