from __future__ import annotations

from collections import defaultdict
from typing import Optional

from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue
from sentence_transformers import SentenceTransformer

from chatbot_agent.config import DATA


# -----------------------------
# Config
# -----------------------------
CHUNK_SET_ID = "v1_sentence_1800chars_1sent"
COLLECTION_NAME = f"scishowkids__{CHUNK_SET_ID}"
QDRANT_PATH = DATA / "qdrant_local"

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


# -----------------------------
# Embedding model (singleton-style)
# -----------------------------
_MODEL: SentenceTransformer | None = None


def get_embedding_model() -> SentenceTransformer:
    global _MODEL
    if _MODEL is None:
        print(f"Loading embedding model: {EMBEDDING_MODEL_NAME}")
        _MODEL = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _MODEL


def embed_query(query: str) -> list[float]:
    model = get_embedding_model()
    return model.encode(query, normalize_embeddings=True).tolist()


# -----------------------------
# Helpers
# -----------------------------
def build_youtube_url(video_id: str) -> str:
    return f"https://www.youtube.com/watch?v={video_id}"


def clean_text(text: str) -> str:
    return " ".join(text.split())


# -----------------------------
# Search Service
# -----------------------------
class TranscriptSearchService:
    def __init__(
        self,
        qdrant: QdrantClient,
        collection_name: str,
        chunk_set_id: str,
    ) -> None:
        self.qdrant = qdrant
        self.collection_name = collection_name
        self.chunk_set_id = chunk_set_id

    def run_search(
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

        query_vector = embed_query(query)

        qdrant_filter = Filter(
            must=[
                FieldCondition(
                    key="chunk_set_id",
                    match=MatchValue(value=self.chunk_set_id),
                )
            ]
        )

        hits = self.qdrant.search(
            collection_name=self.collection_name,
            query_vector=query_vector,
            query_filter=qdrant_filter,
            limit=fetch_limit,
            with_payload=True,
            score_threshold=score_threshold,
        )

        if not hits:
            return "No relevant transcript chunks were found."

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


# -----------------------------
# Initialize Qdrant + service
# -----------------------------
_qdrant_client = QdrantClient(path=str(QDRANT_PATH))

_search_service = TranscriptSearchService(
    qdrant=_qdrant_client,
    collection_name=COLLECTION_NAME,
    chunk_set_id=CHUNK_SET_ID,
)


# -----------------------------
# Tool function for the agent
# -----------------------------
def search_transcripts(query: str) -> str:
    """
    Search the transcript knowledge base and return the 4 most relevant chunks.

    Use this tool for factual questions about the covered video content.
    Each result includes title, video_id, chunk_index, YouTube URL, and full cleaned text.
    """
    return _search_service.run_search(query=query)  