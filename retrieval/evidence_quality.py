PLACEHOLDERS = {
    "tbd",
    "todo",
    "n/a",
    "coming soon",
    "to be determined",
    "to be documented",
    "not yet documented"
}


def extract_document_body(document):
    text = document["embedding_text"].strip()

    prefix, separator, body = text.partition("\n\n")

    if separator and prefix.startswith(
        ("Service:", "Section:", "Workspace:")
    ):
        return body.strip()

    return text


def is_low_information(document):
    body = extract_document_body(document)

    if not body:
        return True

    normalized = " ".join(
        body.casefold()
        .strip(" \n\t*_`#.!:;")
        .split()
    )

    return normalized in PLACEHOLDERS