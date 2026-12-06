"""Token-aware recursive chunker.

Splits on the most meaningful separator first (paragraphs -> lines -> sentences ->
words) so chunks keep semantic boundaries, then merges pieces up to `chunk_size`
tokens with `overlap` tokens of carry-over to preserve context across chunks.
"""
import hashlib
import re

import tiktoken

from rag.models import Chunk, Document

_enc = tiktoken.get_encoding("cl100k_base")  # tokenizer used only for length estimates
SEPARATORS = ["\n\n", "\n", r"(?<=[.!?])\s+", " "]


def n_tokens(text: str) -> int:
    return len(_enc.encode(text))


def _split(text: str, size: int, seps: list[str]) -> list[str]:
    if n_tokens(text) <= size or not seps:
        return [text]
    sep, rest = seps[0], seps[1:]
    parts = [p for p in re.split(sep, text) if p.strip()]
    if len(parts) == 1:
        return _split(text, size, rest)
    out: list[str] = []
    for p in parts:
        out.extend(_split(p, size, rest) if n_tokens(p) > size else [p])
    return out


def _merge(pieces: list[str], size: int, overlap: int) -> list[str]:
    chunks, current, cur_len = [], [], 0
    for piece in pieces:
        plen = n_tokens(piece)
        if current and cur_len + plen > size:
            chunks.append(" ".join(current).strip())
            # keep a tail of previous pieces as overlap
            tail, tail_len = [], 0
            for prev in reversed(current):
                tl = n_tokens(prev)
                if tail_len + tl > overlap:
                    break
                tail.insert(0, prev)
                tail_len += tl
            current, cur_len = tail, tail_len
        current.append(piece)
        cur_len += plen
    if current:
        chunks.append(" ".join(current).strip())
    return chunks


def chunk_documents(docs: list[Document], size: int = 500, overlap: int = 80) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in docs:
        text = re.sub(r"[ \t]+", " ", doc.text).strip()
        for i, piece in enumerate(_merge(_split(text, size, SEPARATORS), size, overlap)):
            # deterministic id => re-ingesting the same content is idempotent
            cid = hashlib.sha1(f"{doc.metadata.get('path')}|{doc.metadata.get('page')}|{i}|{piece}".encode()).hexdigest()[:16]
            chunks.append(Chunk(id=cid, text=piece, metadata={**doc.metadata, "chunk_index": i}))
    return chunks
