import re

from observability.tracing import observe


def build_decision(
    route,
    entity="",
    manifest="",
    max_hops=2,
    clarification=""
):

    return {
        "route": route,
        "entity": entity,
        "manifest": manifest,
        "max_hops": max_hops,
        "clarification": clarification
    }


@observe(
    "local_query_routing",
    input_fields=("question",),
    capture_outputs=True
)
def try_local_route(question, registry):

    query = " ".join(
        question.strip().rstrip("?").split()
    )

    services = {
        name.casefold(): name
        for name in registry["services"]
    }

    # Direct or general dependency questions

    match = re.fullmatch(
        r"(?:which services|what) "
        r"(?:(directly) )?"
        r"depends? on "
        r"(?:the )?"
        r"([\w-]+)"
        r"( service)?",
        query,
        flags=re.IGNORECASE
    )

    if match:

        name = match.group(2)
        service = services.get(name.casefold())

        if service:

            return build_decision(
                route="dependencies",
                entity=service,
                max_hops=1 if match.group(1) else 2
            )

        if (
            name.casefold().endswith("-service")
            or match.group(3)
        ):

            return build_decision(
                route="clarify",
                clarification=(
                    f"The service '{name}' is not in "
                    "the indexed service registry. "
                    "Please specify a valid service."
                )
            )

    # Explicit API change impact questions

    match = re.fullmatch(
        r"what could be affected if "
        r"(?:the )?([\w-]+)"
        r"(?: service)? API changes",
        query,
        flags=re.IGNORECASE
    )

    if match:

        name = match.group(1)
        service = services.get(name.casefold())

        if service:

            return build_decision(
                route="impact",
                entity=service,
                max_hops=2
            )

    # No confident match:
    # allow the LLM router to handle the question.

    return None