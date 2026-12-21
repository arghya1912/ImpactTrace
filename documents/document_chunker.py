from markdown_it import MarkdownIt
import tiktoken

parser = MarkdownIt("commonmark")


def split_markdown_sections(document: dict) -> list:

    lines = document["content"].splitlines(keepends=True)

    # Skip YAML front matter
    offset = 0

    if lines and lines[0].strip() == "---":
        for i in range(1, len(lines)):
            if lines[i].strip() in {"---", "..."}:
                offset = i + 1
                break

    body = "".join(lines[offset:])
    tokens = parser.parse(body)

    sections = []
    headings = []
    start = offset

    def add_section(end):
        content = "".join(lines[start:end])

        if not content.strip():
            return

        sections.append({
            **document,
            "content": content,
            "heading_path": [
                title for _, title in headings
            ],
            "start_line": start + 1,
            "end_line": end
        })

    for i, token in enumerate(tokens):

        if token.type != "heading_open" or token.level != 0:
            continue

        heading_start = offset + token.map[0]
        heading_level = int(token.tag[1:])
        heading_title = tokens[i + 1].content

        add_section(heading_start)

        while headings and headings[-1][0] >= heading_level:
            headings.pop()

        headings.append((heading_level, heading_title))
        start = heading_start

    add_section(len(lines))

    return sections



encoder = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(encoder.encode(text, disallowed_special=()))


def split_section(section: dict, max_tokens: int = 400) -> list:

    lines = section["content"].splitlines(keepends=True)
    tokens = parser.parse(section["content"])

    # Locate Markdown blocks, excluding section headings
    starts = sorted({
        token.map[0]
        for token in tokens
        if token.level == 0
        and token.map is not None
        and token.type != "heading_open"
    })

    # Skip heading-only sections
    if not starts:
        return []

    chunks = []

    def add_chunk(start, end):
        content = "".join(lines[start:end])

        if not content.strip():
            return

        chunks.append({
            **section,
            "content": content,
            "start_line": section["start_line"] + start,
            "end_line": section["start_line"] + end - 1,
            "token_count": count_tokens(content)
        })

    chunk_start = starts[0]
    chunk_end = starts[0]

    for block_end in starts[1:] + [len(lines)]:

        candidate = "".join(lines[chunk_start:block_end])

        if (
            count_tokens(candidate) > max_tokens
            and chunk_end > chunk_start
        ):
            add_chunk(chunk_start, chunk_end)
            chunk_start = chunk_end

        chunk_end = block_end

    add_chunk(chunk_start, chunk_end)

    return chunks


def split_oversized_chunk(
    chunk: dict,
    max_tokens: int = 400
) -> list:

    def split(text, start_line):

        token_count = count_tokens(text)

        if not text.strip():
            return []

        if token_count <= max_tokens:
            return [{
                **chunk,
                "content": text,
                "token_count": token_count,
                "start_line": start_line,
                "end_line": (
                    start_line
                    + text.count("\n")
                    - int(text.endswith("\n"))
                )
            }]

        lines = text.splitlines(keepends=True)

        if len(lines) > 1:
            # Prefer splitting between lines
            midpoint = len(lines) // 2
            cut = len("".join(lines[:midpoint]))

        else:
            # Fall back to splitting within a long line
            midpoint = len(text) // 2
            cut = text.rfind(" ", 0, midpoint)

            if cut <= 0:
                cut = midpoint

        left = text[:cut]
        right = text[cut:]

        return (
            split(left, start_line)
            + split(
                right,
                start_line + left.count("\n")
            )
        )

    if count_tokens(chunk["content"]) <= max_tokens:
        return [chunk]

    return split(chunk["content"], chunk["start_line"])