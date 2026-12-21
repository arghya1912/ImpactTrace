import argparse
from pathlib import Path
from collections import defaultdict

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


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "mode",
        choices=["reference", "dense", "corpus"],
        default="reference",
        nargs="?"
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


if __name__ == "__main__":
    main()