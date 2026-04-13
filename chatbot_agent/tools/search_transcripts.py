from __future__ import annotations

from collections import defaultdict
from typing import Callable, Optional

from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue


def build_youtube_url(video_id: str) -> str:
    return f"https://www.youtube.com/watch?v={video_id}"


def clean_text(text: str) -> str:
    return " ".join(text.split())


class TranscriptSearchService:
    def __init__(
        self,
        qdrant: QdrantClient,
        collection_name: str,
        chunk_set_id: str,
        embed_query_fn: Callable[[str], list[float]],
    ) -> None:
        self.qdrant = qdrant
        self.collection_name = collection_name
        self.chunk_set_id = chunk_set_id
        self.embed_query_fn = embed_query_fn

    def search(
        self,
        query: str,
        limit: int = 4,
        fetch_limit: int = 8,
        score_threshold: Optional[float] = None,
        max_chunks_per_video: int = 2,
    ) -> str:
        query = query.strip()
        if not query:
            return "No query was provided."

        query_vector = self.embed_query_fn(query)

        qdrant_filter = Filter(
            must=[
                FieldCondition(
                    key="chunk_set_id",
                    match=MatchValue(value=self.chunk_set_id),
                )
            ]
        )

        result = self.qdrant.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=qdrant_filter,
            limit=fetch_limit,
            with_payload=True,
            score_threshold=score_threshold,
        )

        hits = result.points

        if not hits:
            return "No relevant transcript chunks were found."
        
        top_score = hits[0].score
        print(f"TRANSCRIPT SEARCH top score: {top_score:.3f} | query: {query}")

        # guardrail against weak matches
        if score_threshold is not None and top_score is not None and top_score < score_threshold:
            print("TRANSCRIPT SEARCH below threshold → treated as no match")
            return "No relevant transcript chunks were found"

        selected = []
        counts_by_video: dict[str, int] = defaultdict(int)

        for hit in hits:
            payload = hit.payload or {}
            video_id = str(payload.get("video_id", "unknown"))

            if counts_by_video[video_id] >= max_chunks_per_video:
                continue

            selected.append(hit)
            counts_by_video[video_id] += 1

            if len(selected) >= limit:
                break

        if not selected:
            return "Relevant chunks were found, but none passed the final selection rules."

        lines = [f"Top transcript matches for query: {query!r}"]

        for i, hit in enumerate(selected, start=1):
            payload = hit.payload or {}

            title = payload.get("title") or "Unknown title"
            video_id = str(payload.get("video_id", "unknown"))
            chunk_index = payload.get("chunk_index", "unknown")
            chunk_text = clean_text(str(payload.get("text", "")))
            url = build_youtube_url(video_id)

            lines.append(
                "\n".join(
                    [
                        f"{i}. title: {title}",
                        f"   video_id: {video_id}",
                        f"   chunk_index: {chunk_index}",
                        f"   url: {url}",
                        f"   text: {chunk_text}",
                    ]
                )
            )

        return "\n\n".join(lines)