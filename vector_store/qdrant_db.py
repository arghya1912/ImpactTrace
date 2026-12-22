import os

from dotenv import load_dotenv
from qdrant_client import QdrantClient, models


load_dotenv()

COLLECTION_NAME = "impacttrace_documents_v1"

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"

DENSE_VECTOR_SIZE = 768


def get_qdrant_client():
    url = os.getenv("QDRANT_URL")
    api_key = os.getenv("QDRANT_API_KEY")

    if not url or not api_key:
        raise ValueError(
            "Missing Qdrant environment variables"
        )

    return QdrantClient(
        url=url,
        api_key=api_key,
        timeout=30
    )


def ensure_collection(client):
    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,

            vectors_config={
                DENSE_VECTOR_NAME: models.VectorParams(
                    size=DENSE_VECTOR_SIZE,
                    distance=models.Distance.COSINE
                )
            },

            sparse_vectors_config={
                SPARSE_VECTOR_NAME:
                    models.SparseVectorParams()
            }
        )

        print("Collection created:", COLLECTION_NAME)

    else:
        print("Collection already exists:", COLLECTION_NAME)

    info = client.get_collection(COLLECTION_NAME)

    dense = info.config.params.vectors
    sparse = info.config.params.sparse_vectors or {}

    if (
        not isinstance(dense, dict)
        or DENSE_VECTOR_NAME not in dense
        or dense[DENSE_VECTOR_NAME].size != DENSE_VECTOR_SIZE
        or dense[DENSE_VECTOR_NAME].distance
        != models.Distance.COSINE
        or SPARSE_VECTOR_NAME not in sparse
    ):
        raise ValueError(
            "Existing collection configuration is incompatible"
        )

    if sparse[SPARSE_VECTOR_NAME].modifier not in (None, "none"):
        raise ValueError(
            "Unexpected sparse vector modifier"
        )

    payload_schema = info.payload_schema or {}

    for field_name in [
        "index_fingerprint",
        "service_id"
    ]:
        if field_name not in payload_schema:
            client.create_payload_index(
                collection_name=COLLECTION_NAME,
                field_name=field_name,
                field_schema=models.PayloadSchemaType.KEYWORD,
                wait=True
            )

            print("Payload index created:", field_name)

        elif (
            payload_schema[field_name].data_type
            != models.PayloadSchemaType.KEYWORD
        ):
            raise ValueError(
                f"Invalid payload index type: {field_name}"
            )

        else:
            print("Payload index already exists:", field_name)

    info = client.get_collection(COLLECTION_NAME)

    return info


if __name__ == "__main__":
    print("Connecting to Qdrant...")

    client = get_qdrant_client()

    print("Qdrant connection established")

    ensure_collection(client)

    print("\nCollection:", COLLECTION_NAME)
    print("Dense vector dimensions:", DENSE_VECTOR_SIZE)
    print("Dense distance metric: Cosine")
    print("Sparse vectors enabled: True")

    print(
        "Existing points:",
        client.count(
            collection_name=COLLECTION_NAME,
            exact=True
        ).count
    )

    print("\nQdrant collection validation passed")

    client.close()