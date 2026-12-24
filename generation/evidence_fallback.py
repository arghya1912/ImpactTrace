def build_evidence_only_answer(evidence, reason):

    claims = []

    for item in evidence:

        if item["kind"] != "graph":
            continue

        data = item["data"]
        relationship = data.get("relationship")
        service = data.get("service")

        text = None

        if relationship == "CONFIGURED_ENDPOINT":

            path = data.get("path")

            if (
                isinstance(path, list)
                and len(path) >= 2
                and all(
                    isinstance(node, str) and node
                    for node in path
                )
            ):

                hops = len(path) - 1

                impact_type = (
                    "direct" if hops == 1 else "indirect"
                )

                text = (
                    f"Configured {impact_type} dependency "
                    f"path ({hops} hop(s)): "
                    f"{' -> '.join(path)}."
                )

        elif relationship == "RPC_CALL_CANDIDATE":

            method = data.get("rpc_method")

            if service and method:

                text = (
                    f"Static analysis identifies {service} "
                    f"as a candidate caller of {method}."
                )

        elif relationship == "PUBLISHES_TO_CANDIDATE":

            topic = data.get("topic")

            if service and topic:

                text = (
                    f"Static analysis identifies {service} "
                    f"as a candidate producer for "
                    f"Kafka topic '{topic}'."
                )

        elif relationship == "CONSUMES_FROM_CANDIDATE":

            topic = data.get("topic")

            if service and topic:

                text = (
                    f"Static analysis identifies {service} "
                    f"as a candidate consumer of "
                    f"Kafka topic '{topic}'."
                )

        if text:

            claims.append({
                "text": text,
                "evidence_ids": [item["id"]]
            })

    limitations = [
        (
            f"Evidence-only response: {reason} "
            "No LLM synthesis was performed."
        )
    ]

    if any(item["kind"] == "graph" for item in evidence):

        limitations.append(
            "Configured dependencies and candidate "
            "relationships do not establish actual "
            "runtime behavior."
        )

    if any(item["kind"] == "document" for item in evidence):

        limitations.append(
            "Retrieved documentation is available "
            "in the evidence section and has not "
            "been synthesized into an answer."
        )

    if not claims:

        limitations.append(
            "No supported graph relationship summary "
            "could be constructed. Inspect the "
            "retrieved evidence directly."
        )

    return {
        "claims": claims,
        "limitations": limitations
    }