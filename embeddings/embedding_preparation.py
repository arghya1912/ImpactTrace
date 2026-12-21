import re
import json
from collections import Counter
from uuid import uuid5, NAMESPACE_URL
from urllib.parse import quote

def build_embedding_text(chunk: dict) -> str:

    service = (
        chunk["service_name"]
        or "Workspace-level documentation"
    )

    headings = []

    for heading in chunk["heading_path"]:

        # Remove embedded image tags, such as README logos
        cleaned = re.sub(
            r"<img\b[^>]*>",
            "",
            heading,
            flags=re.IGNORECASE
        ).strip()

        if cleaned:
            headings.append(cleaned)

    section = " > ".join(headings) or "Introduction"

    return (
        f"Service: {service}\n"
        f"Section: {section}\n\n"
        f"{chunk['content']}"
    )


def prepare_embedding_inputs(chunks: list) -> list:

    return [
        {
            **chunk,
            "embedding_text": build_embedding_text(chunk)
        }
        for chunk in chunks
    ]


def build_source_url(chunk: dict) -> str:

    file_path = quote(chunk["file_path"], safe="/")

    return (
        f"https://github.com/{chunk['repository']}"
        f"/blob/{chunk['commit']}/{file_path}"
        f"#L{chunk['start_line']}-L{chunk['end_line']}"
    )


def prepare_index_records(
    chunks: list,
    workspace_id: str,
    graph_repo_id: str
) -> list:

    records = []
    document_counters = Counter()

    for chunk in chunks:

        document_key = (
            chunk["repository"],
            chunk["commit"],
            chunk["file_path"]
        )

        document_counters[document_key] += 1
        chunk_index = document_counters[document_key]

        identity = json.dumps([
            workspace_id,
            graph_repo_id,
            chunk["repository"],
            chunk["commit"],
            chunk["file_path"],
            chunk["start_line"],
            chunk["end_line"],
            chunk_index,
            chunk["content"]
        ])

        chunk_id = str(uuid5(NAMESPACE_URL, identity))

        records.append({
            **chunk,
            "chunk_id": chunk_id,
            "chunk_index": chunk_index,
            "workspace_id": workspace_id,
            "graph_repo_id": graph_repo_id,
            "source_url": build_source_url(chunk)
        })

    return records