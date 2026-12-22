import os
import numpy as np
import hashlib
import json
import re
import time
import tempfile

from google.genai import errors
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types
from observability.tracing import observe


MODEL_NAME = "gemini-embedding-2"
DIMENSIONS = 768
QUERY_CACHE_DIR = Path("data/cache/query_embeddings")


def get_gemini_client():

    load_dotenv()

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("GEMINI_API_KEY is missing")

    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=30000,
            retry_options=types.HttpRetryOptions(
                attempts=1
            )
        )
    )


def embed_gemini_texts(client, texts):

    contents = [
        types.Content(
            parts=[types.Part.from_text(text=text)]
        )
        for text in texts
    ]

    response = client.models.embed_content(
        model=MODEL_NAME,
        contents=contents,
        config=types.EmbedContentConfig(
            output_dimensionality=DIMENSIONS
        )
    )

    vectors = np.array(
        [embedding.values for embedding in response.embeddings],
        dtype=np.float32
    )

    assert vectors.shape == (len(texts), DIMENSIONS)
    assert np.isfinite(vectors).all()

    norms = np.linalg.norm(vectors, axis=1, keepdims=True)

    if np.any(norms == 0):
        raise ValueError("Zero-magnitude embedding")

    return vectors / norms


def generate_gemini_embeddings(
    records,
    client,
    batch_size=16
):

    texts = [
        (
            f"title: {record['service_name'] or record['file_path']} "
            f"| text: {record['embedding_text']}"
        )
        for record in records
    ]

    # Cache identity depends on model and actual embedding inputs
    fingerprint = hashlib.sha256(
        json.dumps([
            MODEL_NAME,
            DIMENSIONS,
            [record["chunk_id"] for record in records],
            texts
        ]).encode("utf-8")
    ).hexdigest()

    cache_dir = Path("data/cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    cache_path = cache_dir / f"gemini_{fingerprint}.npy"

    if cache_path.exists():

        vectors = np.load(cache_path, allow_pickle=False)

        assert vectors.ndim == 2
        assert vectors.shape[1] == DIMENSIONS
        assert len(vectors) <= len(records)
        assert np.isfinite(vectors).all()

        print("Cached vectors:", len(vectors))

    else:

        vectors = np.empty(
            (0, DIMENSIONS),
            dtype=np.float32
        )

    for start in range(len(vectors), len(texts), batch_size):

        end = min(start + batch_size, len(texts))

        print(f"Embedding chunks {start + 1}-{end}...", flush=True)

        batch = embed_with_retry(
            client,
            texts[start:end]
        )

        vectors = np.concatenate([vectors, batch], axis=0)

        # Save completed work after every successful batch
        temp_path = cache_path.with_suffix(".tmp.npy")

        np.save(temp_path, vectors)
        temp_path.replace(cache_path)

    return vectors


def embed_with_retry(client, texts, max_attempts=4):

    for attempt in range(max_attempts):

        try:

            return embed_gemini_texts(client, texts)

        except errors.ClientError as error:

            message = str(error)

            # Retry only temporary per-minute rate limits
            if (
                error.code != 429
                or "per minute" not in message.lower()
                or attempt == max_attempts - 1
            ):
                raise

            match = re.search(
                r"retry in\s+(\d+(?:\.\d+)?)s",
                message,
                re.IGNORECASE
            )

            delay = float(match.group(1)) if match else 60

            # Small safety buffer
            wait_time = delay + 2

            print(
                f"Rate limit reached. Retrying in "
                f"{wait_time:.1f} seconds...",
                flush=True
            )

            time.sleep(wait_time)


@observe(
    "gemini_query_embedding",
    input_fields=("query",),
    capture_outputs=False
)
def encode_gemini_query(client, query):

    text = f"task: search result | query: {query.strip()}"

    # Cache identity includes the actual embedding input.
    fingerprint = hashlib.sha256(
        json.dumps([
            "query-v1",
            MODEL_NAME,
            DIMENSIONS,
            text
        ]).encode("utf-8")
    ).hexdigest()

    QUERY_CACHE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    cache_path = QUERY_CACHE_DIR / f"{fingerprint}.npy"

    # Cache hit
    if cache_path.exists():

        try:

            vector = np.load(
                cache_path,
                allow_pickle=False
            )

            if (
                vector.shape == (DIMENSIONS,)
                and np.isfinite(vector).all()
                and np.isclose(
                    np.linalg.norm(vector),
                    1.0,
                    atol=1e-4
                )
            ):

                print(
                    "[Embedding Cache] HIT",
                    flush=True
                )

                return vector.astype(np.float32)

        except (OSError, ValueError):

            print(
                "[Embedding Cache] Invalid cache file",
                flush=True
            )

    # Cache miss
    print(
        "[Embedding Cache] MISS",
        flush=True
    )

    vector = embed_gemini_texts(
        client,
        [text]
    )[0]

    # Save atomically to prevent partially written files.
    temp_path = None

    try:

        with tempfile.NamedTemporaryFile(
            dir=QUERY_CACHE_DIR,
            suffix=".npy",
            delete=False
        ) as temp_file:

            temp_path = Path(temp_file.name)

            np.save(
                temp_file,
                vector,
                allow_pickle=False
            )

        temp_path.replace(cache_path)

        print(
            "[Embedding Cache] Vector saved",
            flush=True
        )

    except OSError:

        print(
            "[Embedding Cache] Unable to save vector",
            flush=True
        )

    finally:

        if temp_path is not None:
            temp_path.unlink(missing_ok=True)

    return vector