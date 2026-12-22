import argparse
from pathlib import Path
from collections import defaultdict
from embeddings.gemini_embedding import encode_gemini_query
from retrieval.dense_retrieval import rank_dense_vectors
from evaluation.retrieval_evaluation import evaluate_retrieval

WORKSPACE_ID = "astronomy-shop"
REPO_NAME = "open-telemetry/opentelemetry-demo"
MODEL_NAME = "BAAI/bge-small-en-v1.5"


def build_corpus():

    print("[1/4] Loading pipeline modules...", flush=True)

    from graph.graph_db import get_driver
    from graph.graph_ingestion import get_commit
    from documents.document_discovery import discover_documents
    from documents.document_loader import load_documents
    from documents.document_metadata import (
        get_service_registry,
        enrich_documents
    )
    from documents.document_chunker import (
        split_markdown_sections,
        split_section,
        split_oversized_chunk
    )
    from documents.document_filter import (
        filter_chunks_by_scope,
        filter_chunks_by_content
    )

    root = Path(__file__).resolve().parent

    demo_path = root / "data/repositories/opentelemetry-demo"
    docs_path = root / "data/repositories/opentelemetry.io"

    repo_id = f"{WORKSPACE_ID}/{REPO_NAME}@{get_commit(demo_path)}"

    print("[2/4] Connecting to Neo4j...", flush=True)

    with get_driver() as driver:
        registry = get_service_registry(driver, repo_id)

    if not registry:
        raise ValueError("No services found in graph")

    print("Graph services:", len(registry))

    print("[3/4] Loading documents...", flush=True)

    demo_docs = load_documents(
        demo_path,
        REPO_NAME,
        discover_documents(
            demo_path,
            paths=["README.md", "src", "telemetry-schema"]
        )
    )

    website_docs = load_documents(
        docs_path,
        "open-telemetry/opentelemetry.io",
        discover_documents(
            docs_path,
            paths=["content/en/docs/demo"]
        )
    )

    documents = enrich_documents(
        demo_docs + website_docs,
        registry
    )

    print("Loaded documents:", len(documents))

    print("[4/4] Chunking and filtering...", flush=True)

    chunks = []

    for document in documents:

        if document["format"] != "md":
            continue

        for section in split_markdown_sections(document):

            for chunk in split_section(section, max_tokens=400):

                chunks.extend(
                    split_oversized_chunk(chunk, max_tokens=400)
                )

    assert all(c["token_count"] <= 400 for c in chunks)

    retained, scope_excluded = filter_chunks_by_scope(chunks)

    indexable, content_excluded = filter_chunks_by_content(retained)

    assert (
        len(indexable)
        + len(scope_excluded)
        + len(content_excluded)
        == len(chunks)
    )

    print("Candidate chunks:", len(chunks))
    print("Indexable chunks:", len(indexable))

    return indexable, repo_id


def content_by_document(chunks):

    grouped = defaultdict(list)

    for chunk in chunks:
        key = (
            chunk["repository"],
            chunk["commit"],
            chunk["file_path"]
        )

        grouped[key].append(chunk["content"])

    return {
        key: "".join(contents)
        for key, contents in grouped.items()
    }


def prepare_records(indexable, repo_id):

    from embeddings.embedding_model import fit_chunks_to_model
    from embeddings.embedding_preparation import prepare_index_records

    print("\nValidating model-specific token budget...")

    prepared = fit_chunks_to_model(
        indexable,
        model_name=MODEL_NAME,
        max_tokens=512
    )

    assert all(
        c["model_token_count"] <= 512
        for c in prepared
    )

    assert (
        content_by_document(prepared)
        == content_by_document(indexable)
    )

    records = prepare_index_records(
        prepared,
        workspace_id=WORKSPACE_ID,
        graph_repo_id=repo_id
    )

    ids = [record["chunk_id"] for record in records]

    assert len(ids) == len(set(ids))

    repeated = prepare_index_records(
        prepared,
        workspace_id=WORKSPACE_ID,
        graph_repo_id=repo_id
    )

    assert ids == [r["chunk_id"] for r in repeated]

    print("Final index records:", len(records))

    return records


def run_dense_test(records):

    import numpy as np

    from embeddings.embedding_model import (
        load_dense_model,
        generate_dense_embeddings
    )

    from retrieval.dense_retrieval import search_dense_local

    print("\nLoading dense embedding model...")

    model = load_dense_model()
    vectors = generate_dense_embeddings(records, model)

    assert vectors.shape == (len(records), 384)
    assert np.isfinite(vectors).all()

    assert np.allclose(
        np.linalg.norm(vectors, axis=1),
        1.0,
        atol=1e-5
    )

    print("Embedding shape:", vectors.shape)

    queries = [
        "How does checkout publish orders to Kafka?",
        "How does the application process customer payments?"
    ]

    for query in queries:

        print("\nQuery:", query)

        results = search_dense_local(
            query, model, records, vectors, top_k=5
        )

        for rank, result in enumerate(results, start=1):
            print(
                rank,
                round(result["score"], 4),
                result["service_name"],
                result["heading_path"]
            )
            print(result["content"][:250])

def run_dense_evaluation(records, model_name):

    from time import perf_counter

    from embeddings.embedding_model import (
        load_dense_model,
        generate_dense_embeddings
    )

    from retrieval.dense_retrieval import search_dense_local

    from evaluation.retrieval_evaluation import (
        evaluate_retrieval
    )

    print("\nEvaluating model:", model_name)

    model = load_dense_model(model_name)

    start = perf_counter()

    vectors = generate_dense_embeddings(records, model)

    print(
        "Document embedding time:",
        round(perf_counter() - start, 2),
        "seconds"
    )

    def search(query, top_k):

        return search_dense_local(
            query,
            model,
            records,
            vectors,
            top_k=top_k
        )

    evaluate_retrieval(
        records,
        search,
        top_k=5
    )

def run_gemini_test(records):

    import numpy as np
    from time import perf_counter

    from embeddings.gemini_embedding import (
        get_gemini_client,
        generate_gemini_embeddings
    )

    client = get_gemini_client()

    start = perf_counter()

    vectors = generate_gemini_embeddings(
        records,
        client
    )

    elapsed = perf_counter() - start

    print("\nGemini corpus embedding results:")
    print("Shape:", vectors.shape)
    print("Elapsed time:", round(elapsed, 2), "seconds")

    assert vectors.shape == (len(records), 768)

    assert np.allclose(
        np.linalg.norm(vectors, axis=1),
        1.0,
        atol=1e-5
    )

    print("Gemini corpus embedding validation passed")
    def search(query, top_k):

        query_vector = encode_gemini_query(client, query)

        return rank_dense_vectors(
            query_vector,
            records,
            vectors,
            top_k
        )

    evaluate_retrieval(
        records,
        search,
        top_k=5
    )


def run_sparse_test(records):
    from retrieval.sparse_retrieval import (
        build_bm25_index,
        search_sparse_local
    )

    from evaluation.retrieval_evaluation import (
        evaluate_retrieval
    )

    texts = [
        record["embedding_text"]
        for record in records
    ]

    vocabulary, sparse_vectors = build_bm25_index(
        texts
    )

    assert len(sparse_vectors) == len(records)

    print("\nSparse indexing results:")
    print("Index records:", len(records))
    print("Vocabulary size:", len(vocabulary))

    print(
        "Average non-zero dimensions:",
        round(
            sum(len(v) for v in sparse_vectors)
            / len(sparse_vectors),
            2
        )
    )

    def search(query, top_k=5):
        return search_sparse_local(
            query,
            records,
            vocabulary,
            sparse_vectors,
            top_k
        )

    print("\nExact identifier search:")

    for rank, result in enumerate(
        search("KAFKA_ADDR"),
        start=1
    ):
        print("\nRank:", rank)
        print("Score:", round(result["score"], 4))
        print("Content:", result["embedding_text"][:300])

    print("\nEvaluating BM25 retrieval...")

    evaluate_retrieval(
        records,
        search,
        top_k=5
    )


def run_hybrid_test(records):
    from embeddings.gemini_embedding import (
        get_gemini_client,
        generate_gemini_embeddings,
        encode_gemini_query
    )

    from retrieval.dense_retrieval import (
        rank_dense_vectors
    )

    from retrieval.sparse_retrieval import (
        build_bm25_index,
        search_sparse_local
    )

    from retrieval.hybrid_retrieval import (
        reciprocal_rank_fusion
    )

    from evaluation.retrieval_evaluation import (
        evaluate_retrieval
    )

    client = get_gemini_client()

    print("\nLoading dense embeddings...")

    dense_vectors = generate_gemini_embeddings(
        records,
        client
    )

    print("\nBuilding sparse index...")

    vocabulary, sparse_vectors = build_bm25_index(
        [
            record["embedding_text"]
            for record in records
        ]
    )

    candidate_k = 20

    def search(query, top_k=5):
        query_vector = encode_gemini_query(
            client,
            query
        )

        dense_results = rank_dense_vectors(
            query_vector,
            records,
            dense_vectors,
            top_k=candidate_k
        )

        sparse_results = search_sparse_local(
            query,
            records,
            vocabulary,
            sparse_vectors,
            top_k=candidate_k
        )

        return reciprocal_rank_fusion(
            dense_results,
            sparse_results,
            top_k=top_k
        )

    print("\nHybrid retrieval sample:")

    results = search("KAFKA_ADDR")

    for rank, result in enumerate(results, start=1):
        print("\nRank:", rank)
        print("RRF score:", round(result["score"], 6))
        print("Dense rank:", result["dense_rank"])
        print("Sparse rank:", result["sparse_rank"])
        print("Content:", result["embedding_text"][:300])

    print("\nEvaluating hybrid retrieval...")

    evaluate_retrieval(
        records,
        search,
        top_k=5
    )


def run_qdrant_ingestion_test(records):
    from embeddings.gemini_embedding import (
        get_gemini_client,
        generate_gemini_embeddings
    )

    from retrieval.sparse_retrieval import (
        build_bm25_index
    )

    from vector_store.qdrant_db import (
        get_qdrant_client,
        ensure_collection
    )

    from vector_store.qdrant_ingestion import (
        ingest_vectors
    )

    print("\nLoading cached Gemini embeddings...")

    gemini_client = get_gemini_client()

    dense_vectors = generate_gemini_embeddings(
        records,
        gemini_client
    )

    print("\nBuilding BM25 sparse vectors...")

    vocabulary, sparse_vectors = build_bm25_index(
        [
            record["embedding_text"]
            for record in records
        ]
    )

    print("\nConnecting to Qdrant...")

    client = get_qdrant_client()

    try:
        ensure_collection(client)

        ingest_vectors(
            client,
            records,
            dense_vectors,
            sparse_vectors,
            vocabulary
        )

    finally:
        client.close()

def run_qdrant_retrieval_test(records):
    from embeddings.gemini_embedding import (
        get_gemini_client,
        encode_gemini_query
    )

    from vector_store.qdrant_db import (
        get_qdrant_client
    )

    from vector_store.qdrant_ingestion import (
        calculate_fingerprint
    )

    from retrieval.qdrant_retrieval import (
        load_index_manifest,
        search_qdrant_dense,
        search_qdrant_sparse,
        search_qdrant_hybrid
    )

    from evaluation.retrieval_evaluation import (
        evaluate_retrieval
    )

    manifest = load_index_manifest()

    corpus_fingerprint = calculate_fingerprint(
        sorted(
            records,
            key=lambda record: record["chunk_id"]
        )
    )

    if (
        corpus_fingerprint
        != manifest["corpus_fingerprint"]
    ):
        raise ValueError(
            "Evaluation corpus does not match indexed corpus"
        )

    print("Index manifest validation passed")

    client = get_qdrant_client()
    gemini_client = get_gemini_client()

    def dense_search(query, top_k=5):
        query_vector = encode_gemini_query(
            gemini_client,
            query
        )

        return search_qdrant_dense(
            client,
            query_vector,
            manifest,
            top_k
        )

    def sparse_search(query, top_k=5):
        return search_qdrant_sparse(
            client,
            query,
            manifest,
            top_k
        )

    def hybrid_search(query, top_k=5):
        query_vector = encode_gemini_query(
            gemini_client,
            query
        )

        return search_qdrant_hybrid(
            client,
            query,
            query_vector,
            manifest,
            top_k
        )

    try:
        print("\nEvaluating Qdrant dense retrieval...")
        evaluate_retrieval(records, dense_search, top_k=5)

        print("\nEvaluating Qdrant sparse retrieval...")
        evaluate_retrieval(records, sparse_search, top_k=5)

        print("\nEvaluating Qdrant hybrid retrieval...")
        evaluate_retrieval(records, hybrid_search, top_k=5)

    finally:
        client.close()

def run_scoped_retrieval_test(records):
    from embeddings.gemini_embedding import (
        get_gemini_client,
        encode_gemini_query
    )

    from vector_store.qdrant_db import (
        get_qdrant_client,
        COLLECTION_NAME
    )

    from retrieval.qdrant_retrieval import (
        load_index_manifest,
        build_index_filter,
        search_qdrant_dense
    )

    manifest = load_index_manifest()

    service_ids = {
        record["service_id"]
        for record in records
        if record.get("service_id")
    }

    def find_service_id(name):
        matches = [
            service_id
            for service_id in service_ids
            if service_id.endswith(f"::service::{name}")
        ]

        if len(matches) != 1:
            raise ValueError(
                f"Expected one service ID for {name}"
            )

        return matches[0]

    checkout_id = find_service_id("checkout")
    kafka_id = find_service_id("kafka")

    client = get_qdrant_client()
    gemini_client = get_gemini_client()

    query = "How does checkout publish orders to Kafka?"

    query_vector = encode_gemini_query(
        gemini_client,
        query
    )

    scopes = [
        ("Unfiltered", None),
        ("Checkout only", [checkout_id]),
        ("Checkout and Kafka", [checkout_id, kafka_id])
    ]

    try:
        for name, scope in scopes:
            print("\nScope:", name)

            expected_count = sum(
                1
                for record in records
                if scope is None
                or record.get("service_id") in scope
            )

            actual_count = client.count(
                collection_name=COLLECTION_NAME,
                count_filter=build_index_filter(
                    manifest,
                    scope
                ),
                exact=True
            ).count

            print("Eligible local chunks:", expected_count)
            print("Eligible Qdrant points:", actual_count)

            assert actual_count == expected_count

            results = search_qdrant_dense(
                client,
                query_vector,
                manifest,
                top_k=5,
                service_ids=scope
            )

            assert len(results) == min(5, actual_count)

            for rank, result in enumerate(
                results,
                start=1
            ):
                service_id = result.get("service_id")

                if scope is not None:
                    assert service_id in scope

                print("\nRank:", rank)
                print("Service ID:", service_id)
                print("Score:", round(result["score"], 4))
                print(
                    "Content:",
                    result["embedding_text"][:200]
                )

        print("\nService-scoped retrieval validation passed")

    finally:
        client.close()


def run_graph_enhanced_test(records):
    from pathlib import Path

    from graph.graph_db import get_driver
    from graph.graph_ingestion import get_commit

    from embeddings.gemini_embedding import (
        get_gemini_client
    )

    from vector_store.qdrant_db import (
        get_qdrant_client,
        COLLECTION_NAME
    )

    from retrieval.qdrant_retrieval import (
        load_index_manifest,
        build_index_filter
    )

    from retrieval.graph_enhanced_retrieval import (
        retrieve_change_context
    )

    repo_path = Path(
        "data/repositories/opentelemetry-demo"
    )

    commit = get_commit(repo_path)

    repo_id = (
        "astronomy-shop/"
        f"open-telemetry/opentelemetry-demo@{commit}"
    )

    index_manifest = load_index_manifest()

    gemini_client = get_gemini_client()
    qdrant_client = get_qdrant_client()

    query = (
        "What could be affected if the "
        "payment service API changes?"
    )

    try:
        with get_driver() as driver:
            result = retrieve_change_context(
                graph_driver=driver,
                qdrant_client=qdrant_client,
                gemini_client=gemini_client,
                index_manifest=index_manifest,
                repo_id=repo_id,
                service_name="payment",
                deployment_manifest="compose.yaml",
                additional_manifests=["compose.full.yaml"],
                query=query,
                max_hops=2,
                top_k=5
            )

            def print_service_coverage(name, documents):
                from collections import Counter

                distribution = Counter(
                    document["service_id"]
                    for document in documents
                )

                covered_services = len(distribution)

                coverage = covered_services / len(
                    result["scope_service_ids"]
                )

                print(f"\n{name}:")
                print("Retrieved chunks:", len(documents))

                for service_id, count in distribution.items():
                    print(
                        service_id.split("::service::")[-1],
                        count
                    )

                print(
                    "Service coverage:",
                    f"{coverage:.2%}"
                )

            print_service_coverage(
                "Global dense retrieval",
                result["baseline_document_evidence"]
            )

            print_service_coverage(
                "Service-aware dense retrieval",
                result["document_evidence"]
            )

        print("\nQuery:", result["query"])

        graph = result["graph_evidence"]

        print("\nGraph evidence:")
        print("Target:", graph["target"])
        print(
            "Affected services:",
            len(graph["affected_services"])
        )

        for service in graph["affected_services"]:
            print("\nService:", service["service"])
            print("Impact type:", service["impact_type"])
            print("Hops:", service["hops"])
            print("Path:", " -> ".join(service["path"]))

        scope = result["scope_service_ids"]

        print("\nServices in retrieval scope:")

        for service_id in scope:
            print(service_id.split("::service::")[-1])

        local_count = sum(
            1
            for record in records
            if record.get("service_id") in scope
        )

        qdrant_count = qdrant_client.count(
            collection_name=COLLECTION_NAME,
            count_filter=build_index_filter(
                index_manifest,
                scope
            ),
            exact=True
        ).count

        print("\nTotal corpus chunks:", len(records))
        print("Eligible local chunks:", local_count)
        print("Eligible Qdrant points:", qdrant_count)

        assert local_count == qdrant_count

        print("\nDocument evidence:")

        documents = result["document_evidence"]

        assert len(documents) <= min(5, qdrant_count)

        assert any(
            service["service"] == "checkout"
            and service["hops"] == 1
            for service in graph["affected_services"]
        ), "Expected checkout as a direct payment dependent"

        for rank, document in enumerate(
            documents,
            start=1
        ):
            assert document["service_id"] in scope

            print("\nRank:", rank)
            print(
                "Service:",
                document["service_id"].split(
                    "::service::"
                )[-1]
            )
            print("Score:", round(document["score"], 4))
            print(
                "Content:",
                document["embedding_text"][:250]
            )
            print("Source:", document.get("source_url"))
            print("Selection reason:", document["selection_reason"])

        print("\nServices without retrieved documents:")

        for service_id in result[
            "services_without_retrieved_documents"
        ]:
            print(service_id.split("::service::")[-1])

        assert len({
            document["chunk_id"]
            for document in result["document_evidence"]
        }) == len(result["document_evidence"])

        assert not result[
            "services_without_retrieved_documents"
        ], "Expected document coverage for all three services"

        print(
            "\nGraph-enhanced retrieval validation passed"
        )




        from retrieval.evidence_quality import (
            is_low_information
        )

        strategies = [
            (
                "Global dense retrieval",
                result["baseline_document_evidence"]
            ),
            (
                "Service-aware retrieval",
                result["coverage_only_document_evidence"]
            ),
            (
                "Service-aware + quality filtering",
                result["document_evidence"]
            )
        ]

        for name, documents in strategies:
            print_service_coverage(name, documents)

            low_information_count = sum(
                is_low_information(document)
                for document in documents
            )

            print(
                "Low-information chunks:",
                low_information_count
            )

        assert not any(
            is_low_information(document)
            for document in result["document_evidence"]
        )

    finally:
        qdrant_client.close()


def run_rerank_test(records):
    from embeddings.gemini_embedding import (
        get_gemini_client,
        encode_gemini_query
    )

    from vector_store.qdrant_db import (
        get_qdrant_client
    )

    from retrieval.qdrant_retrieval import (
        load_index_manifest,
        search_qdrant_dense
    )

    from retrieval.reranking import (
        load_reranker,
        rerank_documents
    )

    from evaluation.retrieval_evaluation import (
        evaluate_retrieval
    )

    print("Loading cross-encoder reranker...")
    reranker = load_reranker()
    print("Reranker loaded")

    manifest = load_index_manifest()

    gemini_client = get_gemini_client()
    qdrant_client = get_qdrant_client()

    candidate_cache = {}

    def get_candidates(query):
        if query not in candidate_cache:
            query_vector = encode_gemini_query(
                gemini_client,
                query
            )

            candidate_cache[query] = search_qdrant_dense(
                client=qdrant_client,
                query_vector=query_vector,
                manifest=manifest,
                top_k=20
            )

        return candidate_cache[query]

    def dense_search(query, top_k=5):
        return get_candidates(query)[:top_k]

    def reranked_search(query, top_k=5):
        candidates = get_candidates(query)

        return rerank_documents(
            reranker,
            query,
            candidates,
            top_k=top_k
        )

    try:
        print("\nEvaluating dense retrieval baseline...")
        evaluate_retrieval(
            records,
            dense_search,
            top_k=5
        )

        print("\nEvaluating cross-encoder reranking...")
        print("Using the same cached candidate sets")

        evaluate_retrieval(
            records,
            reranked_search,
            top_k=5
        )

    finally:
        qdrant_client.close()


def run_relationship_test(records):
    from pathlib import Path

    from graph.graph_db import get_driver
    from graph.graph_ingestion import get_commit

    from embeddings.gemini_embedding import (
        get_gemini_client
    )

    from vector_store.qdrant_db import (
        get_qdrant_client
    )

    from retrieval.qdrant_retrieval import (
        load_index_manifest
    )

    from retrieval.relationship_retrieval import (
        retrieve_relationship_context
    )

    commit = get_commit(
        Path("data/repositories/opentelemetry-demo")
    )

    repo_id = (
        f"astronomy-shop/open-telemetry/"
        f"opentelemetry-demo@{commit}"
    )

    manifest = load_index_manifest()

    gemini_client = get_gemini_client()
    qdrant_client = get_qdrant_client()

    cases = [
        {
            "relationship_type": "rpc",
            "entity_name": "oteldemo.PaymentService.Charge",
            "query": (
                "Which services call the payment Charge "
                "method and how do they process payments?"
            )
        },
        {
            "relationship_type": "kafka",
            "entity_name": "orders",
            "deployment_manifest": "compose.full.yaml",
            "query": (
                "How are orders published and consumed "
                "through Kafka?"
            )
        }
    ]

    try:
        with get_driver() as driver:
            for case in cases:

                result = retrieve_relationship_context(
                    graph_driver=driver,
                    qdrant_client=qdrant_client,
                    gemini_client=gemini_client,
                    index_manifest=manifest,
                    repo_id=repo_id,
                    **case
                )

                print("\nQuery:", result["query"])
                print("Relationship:", result["relationship_type"])
                print("Entity:", result["entity_name"])

                graph = result["graph_evidence"]

                if result["relationship_type"] == "rpc":
                    print("\nRPC callers:")

                    for caller in graph["callers"]:
                        print(caller["service"])

                    assert any(
                        caller["service"] == "checkout"
                        for caller in graph["callers"]
                    )

                else:
                    print("\nKafka producers:")

                    for producer in graph["producers"]:
                        print(producer["service"])

                    print("\nKafka consumers:")

                    for consumer in graph["consumers"]:
                        print(consumer["service"])

                    assert graph["producers"]
                    assert graph["consumers"]

                print("\nServices in retrieval scope:")

                for service_id in result["scope_service_ids"]:
                    print(
                        service_id.split("::service::")[-1]
                    )

                print("\nDocument evidence:")

                for rank, document in enumerate(
                    result["document_evidence"],
                    start=1
                ):
                    assert (
                        document["service_id"]
                        in result["scope_service_ids"]
                    )

                    print("\nRank:", rank)
                    print(
                        "Service:",
                        document["service_id"].split(
                            "::service::"
                        )[-1]
                    )
                    print(
                        "Content:",
                        document["embedding_text"][:300]
                    )
                    print(
                        "Source:",
                        document.get("source_url")
                    )

                print("\nRelationship retrieval validation passed")

    finally:
        qdrant_client.close()


def run_answer_test(records):
    from pathlib import Path

    from graph.graph_db import get_driver
    from graph.graph_ingestion import get_commit

    from embeddings.gemini_embedding import (
        get_gemini_client
    )

    from vector_store.qdrant_db import (
        get_qdrant_client
    )

    from retrieval.qdrant_retrieval import (
        load_index_manifest
    )

    from retrieval.graph_enhanced_retrieval import (
        retrieve_change_context
    )

    from generation.answer_generator import (
        generate_grounded_answer
    )

    import json
    from time import perf_counter

    commit = get_commit(
        Path("data/repositories/opentelemetry-demo")
    )

    repo_id = (
        "astronomy-shop/"
        f"open-telemetry/opentelemetry-demo@{commit}"
    )

    manifest = load_index_manifest()

    gemini_client = get_gemini_client()
    qdrant_client = get_qdrant_client()

    try:
        with get_driver() as driver:

            print("Retrieving graph and document evidence...")

            retrieval_result = retrieve_change_context(
                graph_driver=driver,
                qdrant_client=qdrant_client,
                gemini_client=gemini_client,
                index_manifest=manifest,
                repo_id=repo_id,
                service_name="payment",
                deployment_manifest="compose.yaml",
                additional_manifests=["compose.full.yaml"],
                query=(
                    "What could be affected if the "
                    "payment service API changes?"
                ),
                max_hops=2,
                top_k=5
            )

        print("Generating grounded answer...")

        start = perf_counter()

        result = generate_grounded_answer(
            gemini_client,
            retrieval_result
        )

        print(
            "\nGeneration time:",
            round(perf_counter() - start, 3),
            "seconds"
        )

        print("\nGenerated answer:")

        for claim in result["answer"]["claims"]:

            citations = " ".join(
                f"[{evidence_id}]"
                for evidence_id in claim["evidence_ids"]
            )

            print(f"- {claim['text']} {citations}")

        print("\nLimitations:")

        for limitation in result["answer"]["limitations"]:
            print("-", limitation)

        print("\nEvidence catalog:")

        for item in result["evidence"]:
            if item["kind"] == "document":
                print(
                    item["id"],
                    item["source_url"]
                )
            else:
                print(
                    item["id"],
                    json.dumps(item["data"])
                )

        print("\nGrounded answer validation passed")

    finally:
        qdrant_client.close()


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "mode",
        choices=[
            "reference",
            "dense",
            "corpus",
            "evaluate",
            "gemini",
            "sparse",
            "hybrid",
            "ingest",
            "qdrant",
            "scoped",
            "graph-enhanced",
            "rerank",
            "relationships",
            "answer"
        ],
        default="reference",
        nargs="?"
    )

    parser.add_argument(
        "--model",
        default=MODEL_NAME
    )
    args = parser.parse_args()

    print(f"Running ImpactTrace: {args.mode}", flush=True)

    indexable, repo_id = build_corpus()

    if args.mode == "corpus":
        return

    records = prepare_records(indexable, repo_id)

    if args.mode == "reference":

        from evaluation.retrieval_evaluation import (
            EVAL_CASES,
            inspect_reference_evidence
        )

        print("\nReference cases:", len(EVAL_CASES))

        inspect_reference_evidence(records)

    elif args.mode == "dense":
        run_dense_test(records)

    elif args.mode == "evaluate":
        run_dense_evaluation(records, args.model)

    elif args.mode == "gemini":
        run_gemini_test(records)

    elif args.mode == "sparse":
        run_sparse_test(records)

    elif args.mode == "hybrid":
        run_hybrid_test(records)

    elif args.mode == "ingest":
        run_qdrant_ingestion_test(records)

    elif args.mode == "qdrant":
        run_qdrant_retrieval_test(records)

    elif args.mode == "scoped":
        run_scoped_retrieval_test(records)

    elif args.mode == "graph-enhanced":
        run_graph_enhanced_test(records)

    elif args.mode == "rerank":
        run_rerank_test(records)

    elif args.mode == "relationships":
        run_relationship_test(records)

    elif args.mode == "answer":
        run_answer_test(records)

if __name__ == "__main__":
    main()