import hashlib
import json
from pathlib import Path

import numpy as np
from qdrant_client import models

from vector_store.qdrant_db import (
    COLLECTION_NAME,
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME,
    DENSE_VECTOR_SIZE
)


MANIFEST_PATH = (
    Path(__file__).resolve().parent
    / "artifacts"
    / f"{COLLECTION_NAME}.json"
)


def calculate_fingerprint(data):
    serialized = json.dumps(
        data,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()


def prepare_index_manifest(records, vocabulary):
    ordered_records = sorted(
        records,
        key=lambda record: record["chunk_id"]
    )

    manifest = {
        "collection": COLLECTION_NAME,
        "embedding_model": "gemini-embedding-2",
        "embedding_dimensions": DENSE_VECTOR_SIZE,
        "record_count": len(records),
        "corpus_fingerprint": calculate_fingerprint(
            ordered_records
        ),
        "bm25": {
            "k1": 1.2,
            "b": 0.75,
            "tokenizer_version": "technical-v1",
            "vocabulary": vocabulary
        }
    }

    manifest["index_fingerprint"] = (
        calculate_fingerprint(manifest)
    )

    MANIFEST_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if MANIFEST_PATH.exists():
        existing = json.loads(
            MANIFEST_PATH.read_text(encoding="utf-8")
        )

        if existing != manifest:
            raise ValueError(
                "Index manifest mismatch. "
                "A new index version is required."
            )

        print("Existing index manifest validated")

    else:
        temporary_path = MANIFEST_PATH.with_suffix(".tmp")

        temporary_path.write_text(
            json.dumps(manifest, indent=2),
            encoding="utf-8"
        )

        temporary_path.replace(MANIFEST_PATH)

        print("Index manifest saved:", MANIFEST_PATH.name)

    return manifest


def to_qdrant_sparse(vector):
    items = sorted(vector.items())

    return models.SparseVector(
        indices=[int(index) for index, _ in items],
        values=[float(value) for _, value in items]
    )


def get_indexed_ids(client, manifest):
    indexed_ids = set()
    offset = None

    while True:
        points, offset = client.scroll(
            collection_name=COLLECTION_NAME,
            limit=100,
            offset=offset,
            with_payload=[
                "index_fingerprint",
                "chunk_id"
            ],
            with_vectors=False
        )

        for point in points:
            payload = point.payload or {}

            if (
                payload.get("index_fingerprint")
                != manifest["index_fingerprint"]
            ):
                raise ValueError(
                    "Collection contains points from "
                    "an incompatible index version"
                )

            if payload.get("chunk_id") != str(point.id):
                raise ValueError("Point ID mismatch")

            indexed_ids.add(str(point.id))

        if offset is None:
            break

    return indexed_ids


def ingest_vectors(
    client,
    records,
    dense_vectors,
    sparse_vectors,
    vocabulary,
    batch_size=64
):
    dense_vectors = np.asarray(
        dense_vectors,
        dtype=np.float32
    )

    if dense_vectors.shape != (
        len(records),
        DENSE_VECTOR_SIZE
    ):
        raise ValueError("Invalid dense vector shape")

    if not np.isfinite(dense_vectors).all():
        raise ValueError("Non-finite dense vector values")

    if len(sparse_vectors) != len(records):
        raise ValueError("Sparse vector count mismatch")

    expected_ids = {
        record["chunk_id"]
        for record in records
    }

    if len(expected_ids) != len(records):
        raise ValueError("Duplicate chunk IDs detected")

    manifest = prepare_index_manifest(
        records,
        vocabulary
    )

    existing_ids = get_indexed_ids(
        client,
        manifest
    )

    if not existing_ids.issubset(expected_ids):
        raise ValueError(
            "Unexpected points in collection"
        )

    print("Existing indexed points:", len(existing_ids))

    points = []

    for record, dense, sparse in zip(
        records,
        dense_vectors,
        sparse_vectors
    ):
        points.append(
            models.PointStruct(
                id=record["chunk_id"],
                vector={
                    DENSE_VECTOR_NAME: dense.tolist(),
                    SPARSE_VECTOR_NAME: to_qdrant_sparse(
                        sparse
                    )
                },
                payload={
                    **record,
                    "index_fingerprint":
                        manifest["index_fingerprint"]
                }
            )
        )

    for start in range(0, len(points), batch_size):
        end = min(
            start + batch_size,
            len(points)
        )

        print(f"Upserting points {start + 1}-{end}...")

        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points[start:end],
            wait=True
        )

    actual_ids = get_indexed_ids(
        client,
        manifest
    )

    if actual_ids != expected_ids:
        raise ValueError("Indexed point IDs do not match")

    count = client.count(
        collection_name=COLLECTION_NAME,
        exact=True
    ).count

    if count != len(records):
        raise ValueError("Qdrant point count mismatch")

    print("\nExpected points:", len(records))
    print("Indexed points:", count)
    print("Unique point IDs:", len(actual_ids))
    print("Point ID validation passed")

    sample = client.retrieve(
        collection_name=COLLECTION_NAME,
        ids=[records[0]["chunk_id"]],
        with_payload=True,
        with_vectors=True
    )[0]

    if (
        not isinstance(sample.vector, dict)
        or DENSE_VECTOR_NAME not in sample.vector
        or SPARSE_VECTOR_NAME not in sample.vector
    ):
        raise ValueError("Missing stored vectors")

    print("Sample stored vector names:", list(sample.vector))
    print("\nQdrant ingestion validation passed")