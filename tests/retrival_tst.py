from qdrant_client import QdrantClient
from qdrant_client.models import Filter
from sentence_transformers import SentenceTransformer

from chatbot_agent.config import DATA


# -----------------------------
# Config
# -----------------------------
CHUNK_SET_ID = "v1_sentence_1800chars_1sent"
COLLECTION_NAME = f"scishowkids__{CHUNK_SET_ID}"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
QDRANT_PATH = DATA / "qdrant_local"

TOP_K = 5


def search_query(
    query: str,
    *,
    collection_name: str,
    qdrant_path,
    embedding_model_name: str,
    top_k: int = 5,
) -> None:
    print(f"Loading embedding model: {embedding_model_name}")
    model = SentenceTransformer(embedding_model_name)

    print(f"Opening local Qdrant: {qdrant_path}")
    client = QdrantClient(path=str(qdrant_path))

    print(f"Embedding query: {query!r}")
    query_vector = model.encode(
        query,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).tolist()

    results = client.query_points(
        collection_name=collection_name,
        query=query_vector,
        limit=top_k,
        query_filter=None,   # can add filters later
        with_payload=True,
    ).points

    print("\n" + "=" * 80)
    print(f"Top {top_k} results for query: {query}")
    print("=" * 80)

    if not results:
        print("No results found.")
        return

    for i, point in enumerate(results, start=1):
        payload = point.payload or {}
        text = payload.get("text", "")
        preview = text[:300].replace("\n", " ")
        if len(text) > 300:
            preview += "..."

        print(f"\n[{i}] score={point.score:.4f}")
        print(f"id:          {payload.get('id')}")
        print(f"video_id:    {payload.get('video_id')}")
        print(f"chunk_index: {payload.get('chunk_index')}")
        print(f"text:        {preview}")


if __name__ == "__main__":
    # change this to whatever question you want to test
    #query = "Why do some animals sleep all winter?"
    query = "What is evaporation?"

    search_query(
        query,
        collection_name=COLLECTION_NAME,
        qdrant_path=QDRANT_PATH,
        embedding_model_name=EMBEDDING_MODEL_NAME,
        top_k=TOP_K,
    )