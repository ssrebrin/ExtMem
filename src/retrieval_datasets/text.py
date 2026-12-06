"""Text splitting for retrieval dataset loaders."""

MAX_CHUNK_CHARS = 1400


def split_long_text(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    chunks = []
    remaining = text.strip()
    while len(remaining) > max_chars:
        cut = remaining.rfind(". ", 0, max_chars)
        if cut < max_chars // 2:
            cut = remaining.rfind(" ", 0, max_chars)
        if cut < max_chars // 2:
            cut = max_chars
        else:
            cut += 1
        chunks.append(remaining[:cut].strip())
        remaining = remaining[cut:].strip()
    if remaining:
        chunks.append(remaining)
    return chunks
