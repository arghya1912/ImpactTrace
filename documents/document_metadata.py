from pathlib import PurePosixPath


def get_service_registry(driver, repo_id: str) -> dict:

    query = """
    MATCH (r:Repository {id: $repo_id})
          -[:CONTAINS]->(s:Service)
    RETURN s.name AS name, s.id AS id
    """

    with driver.session() as session:
        result = session.run(query, repo_id=repo_id)

        return {
            record["name"]: record["id"]
            for record in result
        }



def enrich_documents(
    documents: list,
    service_registry: dict
) -> list:

    enriched = []

    for document in documents:

        path = PurePosixPath(document["file_path"])
        parts = path.parts
        service_candidate = None

        if document["repository"] == "open-telemetry/opentelemetry-demo":

            if len(parts) >= 3 and parts[0] == "src":
                service_candidate = parts[1]

        elif document["repository"] == "open-telemetry/opentelemetry.io":

            if parts[:5] == (
                "content", "en", "docs", "demo", "services"
            ):
                if len(parts) == 6:
                    if path.stem not in {"_index", "index"}:
                        service_candidate = path.stem

                elif len(parts) > 6:
                    service_candidate = parts[5]

        service_id = service_registry.get(service_candidate)

        enriched.append({
            **document,
            "service_candidate": service_candidate,
            "service_name": service_candidate if service_id else None,
            "service_id": service_id
        })

    return enriched