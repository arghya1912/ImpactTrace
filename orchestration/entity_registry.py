def load_entity_registry(driver, repo_id):
    registry = {
        "services": [],
        "rpc_methods": [],
        "kafka_topics": []
    }

    configurations = [
        (
            "Service",
            f"{repo_id}::service::",
            "services"
        ),
        (
            "RPCMethod",
            f"{repo_id}::rpc-method::",
            "rpc_methods"
        ),
        (
            "KafkaTopic",
            f"{repo_id}::kafka-topic::",
            "kafka_topics"
        )
    ]

    for label, prefix, key in configurations:

        records, _, _ = driver.execute_query(
            f"""
            MATCH (n:{label})
            WHERE n.id STARTS WITH $prefix
            RETURN n.id AS id
            ORDER BY n.id
            """,
            parameters_={"prefix": prefix}
        )

        for record in records:

            name = record["id"][len(prefix):]

            if key == "kafka_topics":
                manifest, topic = name.split("::", 1)

                registry[key].append({
                    "topic": topic,
                    "manifest": manifest
                })

            else:
                registry[key].append(name)

    return registry