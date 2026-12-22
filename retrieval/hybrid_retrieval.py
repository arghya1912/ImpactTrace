def reciprocal_rank_fusion(
    dense_results,
    sparse_results,
    top_k=5,
    rank_constant=60
):
    fused = {}

    rankings = [
        ("dense", dense_results),
        ("sparse", sparse_results)
    ]

    for retrieval_type, results in rankings:
        for rank, record in enumerate(
            results,
            start=1
        ):
            chunk_id = record["chunk_id"]

            if chunk_id not in fused:
                fused[chunk_id] = {
                    **record,
                    "rrf_score": 0.0,
                    "dense_rank": None,
                    "sparse_rank": None,
                    "dense_score": None,
                    "sparse_score": None
                }

            fused[chunk_id]["rrf_score"] += (
                1 / (rank_constant + rank)
            )

            fused[chunk_id][
                f"{retrieval_type}_rank"
            ] = rank

            fused[chunk_id][
                f"{retrieval_type}_score"
            ] = record["score"]

    ranked = sorted(
        fused.values(),
        key=lambda record: record["rrf_score"],
        reverse=True
    )

    return [
        {
            **record,
            "score": record["rrf_score"]
        }
        for record in ranked[:top_k]
    ]