import re
from typing import List, Dict, Optional

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

def split_into_sentences(text: str) -> List[str]:
    """
    Lightweight sentence splitter for punctuated transcript text.
    Keeps punctuation at the end of sentences.
    """
    text = text.strip()
    if not text:
        return []
    sents = _SENT_SPLIT_RE.split(text)
    return [s.strip() for s in sents if s.strip()]

def sentence_aware_chunk(
    text: str,
    target_chars: int = 1200,
    overlap_sents: int = 2,
) -> List[Dict]:
    """
    Chunk text by full sentences with a character budget.
    - Never breaks a sentence unless a single sentence exceeds `target_chars`
    - Adds overlap of the last N sentences to the next chunk
    Returns: list of {"chunk_id": int, "text": str, "char_len": int}
    """

    sentences = split_into_sentences(text)
    if not sentences:
        return []

    chunks: List[Dict] = []
    cur: List[str] = []
    cur_len = 0
    chunk_id = 0

    def flush():
        nonlocal chunk_id, cur, cur_len
        if not cur:
            return
        chunk_text = " ".join(cur).strip()
        chunks.append({
            "chunk_id": chunk_id,
            "text": chunk_text,
            "char_len": len(chunk_text),
        })
        chunk_id += 1

        # prepare overlap
        if overlap_sents > 0:
            overlap = cur[-overlap_sents:] if len(cur) >= overlap_sents else cur[:]
        else:
            overlap = []
        cur = overlap[:]
        cur_len = len(" ".join(cur)) if cur else 0

    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue

        # Edge case: a single sentence is huge -> split it by words
        if len(sent) > target_chars:
            print("This sentence is too long, need to split it.")
            words = sent.split()
            # flush current chunk first
            flush()
            buf: List[str] = []
            buf_len = 0
            for w in words:
                add_len = len(w) + (1 if buf else 0)
                if buf_len + add_len <= target_chars:
                    buf.append(w)
                    buf_len += add_len
                else:
                    chunks.append({
                        "chunk_id": chunk_id,
                        "text": " ".join(buf),
                        "char_len": len(" ".join(buf)),
                    })
                    chunk_id += 1
                    buf = [w]
                    buf_len = len(w)
            if buf:
                chunks.append({
                    "chunk_id": chunk_id,
                    "text": " ".join(buf),
                    "char_len": len(" ".join(buf)),
                })
                chunk_id += 1
            # reset overlap buffer after forced splits
            cur, cur_len = [], 0
            continue

        # Normal case: try to add sentence to current chunk
        add_len = len(sent) + (1 if cur else 0)
        if cur_len + add_len <= target_chars:
            cur.append(sent)
            cur_len += add_len
        else:
            # emit current chunk, then start new with overlap
            flush()
            # after flush, try to add the sentence to the new chunk
            add_len = len(sent) + (1 if cur else 0)
            if cur_len + add_len <= target_chars:
                cur.append(sent)
                cur_len += add_len
            else:
                # sentence still doesn't fit (should be rare unless target_chars is tiny)
                cur = [sent]
                cur_len = len(sent)

    flush()
    return chunks