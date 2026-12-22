import tempfile
import numpy as np

from pathlib import Path
from unittest.mock import patch

import embeddings.gemini_embedding as embedding


def main():

    fake_vector = np.ones(
        embedding.DIMENSIONS,
        dtype=np.float32
    )

    fake_vector /= np.linalg.norm(fake_vector)

    with tempfile.TemporaryDirectory() as directory:

        with patch.object(
            embedding,
            "QUERY_CACHE_DIR",
            Path(directory)
        ):

            with patch.object(
                embedding,
                "embed_gemini_texts",
                return_value=fake_vector.reshape(1, -1)
            ) as mocked_embed:

                client = object()

                query = "What depends on payment?"

                first = embedding.encode_gemini_query(
                    client,
                    query
                )

                second = embedding.encode_gemini_query(
                    client,
                    query
                )

                assert mocked_embed.call_count == 1

                assert np.array_equal(
                    first,
                    second
                )

                assert first.shape == (
                    embedding.DIMENSIONS,
                )

                print(
                    "\nRepeated query API calls:",
                    mocked_embed.call_count
                )

                embedding.encode_gemini_query(
                    client,
                    "What depends on checkout?"
                )

                assert mocked_embed.call_count == 2

                cached_files = list(
                    Path(directory).glob("*.npy")
                )

                assert len(cached_files) == 2

                print("Unique cache entries:", len(cached_files))
                print("Query cache validation passed")


if __name__ == "__main__":
    main()