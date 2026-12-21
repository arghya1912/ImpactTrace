from transformers import AutoTokenizer
from embeddings.embedding_preparation import build_embedding_text
from documents.document_chunker import count_tokens
from sentence_transformers import SentenceTransformer

def inspect_token_budget(
    records: list,
    model_name: str,
    max_tokens: int
) -> dict:

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    token_counts = [
        len(tokenizer.encode(
            record["embedding_text"],
            add_special_tokens=True,
            truncation=False
        ))
        for record in records
    ]

    return {
        "model": model_name,
        "limit": max_tokens,
        "average_tokens": round(
            sum(token_counts) / len(token_counts), 2
        ),
        "maximum_tokens": max(token_counts),
        "oversized_chunks": sum(
            count > max_tokens
            for count in token_counts
        )
    }


def fit_chunks_to_model(
    chunks: list,
    model_name: str,
    max_tokens: int
) -> list:

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def split(chunk):

        embedding_text = build_embedding_text(chunk)

        token_count = len(tokenizer.encode(
            embedding_text,
            add_special_tokens=True,
            truncation=False
        ))

        if token_count <= max_tokens:
            return [{
                **chunk,
                "embedding_text": embedding_text,
                "model_token_count": token_count
            }]

        content = chunk["content"]
        lines = content.splitlines(keepends=True)

        if len(lines) > 1:
            cut = len("".join(lines[:len(lines) // 2]))
        else:
            midpoint = len(content) // 2
            cut = content.rfind(" ", 0, midpoint)

            if cut <= 0:
                cut = midpoint

        if not 0 < cut < len(content):
            raise ValueError(
                "Unable to split chunk within model budget"
            )

        left = content[:cut]
        right = content[cut:]

        parts = [
            (left, chunk["start_line"]),
            (
                right,
                chunk["start_line"] + left.count("\n")
            )
        ]

        result = []

        for body, start_line in parts:

            if not body.strip():
                continue

            child = {
                **chunk,
                "content": body,
                "token_count": count_tokens(body),
                "start_line": start_line,
                "end_line": (
                    start_line
                    + body.count("\n")
                    - int(body.endswith("\n"))
                )
            }

            result.extend(split(child))

        return result

    prepared = []

    for chunk in chunks:
        prepared.extend(split(chunk))

    return prepared


def load_dense_model(
    model_name: str = "BAAI/bge-small-en-v1.5"
):

    return SentenceTransformer(
        model_name,
        device="cpu",
        trust_remote_code=False
    )


def generate_dense_embeddings(
    records: list,
    model,
    batch_size: int = 16
):

    texts = [
        record["embedding_text"]
        for record in records
    ]

    # Validate against the loaded model's actual tokenizer
    token_counts = [
        len(model.tokenizer.encode(
            text,
            add_special_tokens=True,
            truncation=False
        ))
        for text in texts
    ]

    if max(token_counts) > model.max_seq_length:
        raise ValueError("Embedding input exceeds model limit")

    return model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
        prompt=""
    )


def encode_bge_query(query: str, model):

    instruction = (
        "Represent this sentence for searching relevant passages: "
    )

    query_text = instruction + query.strip()

    token_count = len(model.tokenizer.encode(
        query_text,
        add_special_tokens=True,
        truncation=False
    ))

    if token_count > model.max_seq_length:
        raise ValueError("Query exceeds model token limit")

    return model.encode(
        [query_text],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
        prompt=""
    )[0]