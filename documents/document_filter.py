def classify_scope(chunk: dict) -> str:

    if chunk["service_id"]:
        return "service"

    if chunk["service_candidate"]:
        return "unmatched_service"

    return "workspace"


def filter_chunks_by_scope(chunks: list) -> tuple:

    retained = []
    excluded = []

    for chunk in chunks:

        scope = classify_scope(chunk)

        classified = {
            **chunk,
            "scope": scope
        }

        if scope == "unmatched_service":
            excluded.append({
                **classified,
                "exclusion_reason": "service_not_in_graph_registry"
            })

        else:
            retained.append(classified)

    return retained, excluded


def get_content_exclusion_reason(chunk: dict) -> str | None:

    repository = chunk["repository"]
    file_path = chunk["file_path"]

    headings = {
        heading.strip().casefold()
        for heading in chunk["heading_path"]
    }

    # Project contribution and acknowledgement sections
    if (
        repository == "open-telemetry/opentelemetry-demo"
        and file_path == "README.md"
        and "contributing" in headings
    ):
        return "contribution_boilerplate"

    # Screenshot gallery in the documentation repository
    if (
        repository == "open-telemetry/opentelemetry.io"
        and file_path == "content/en/docs/demo/screenshots/index.md"
    ):
        return "screenshot_gallery"

    return None


def filter_chunks_by_content(chunks: list) -> tuple:

    retained = []
    excluded = []

    for chunk in chunks:

        reason = get_content_exclusion_reason(chunk)

        if reason:
            excluded.append({
                **chunk,
                "exclusion_reason": reason
            })
        else:
            retained.append(chunk)

    return retained, excluded