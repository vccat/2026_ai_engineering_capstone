import hashlib
import json
from pathlib import Path
from typing import Iterator

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from chatbot_agent.config import DATA
from chatbot_agent.schema.models import EmbeddingRecord


# -----------------------------
# Config
# -----------------------------
CHUNK_SET_ID = "v1_sentence_1800chars_1sent"
COLLECTION_NAME = f"scishowkids__{CHUNK_SET_ID}"
BATCH_SIZE = 64
RECREATE_COLLECTION = True

EMBEDDINGS_DIR = DATA / "embeddings" / CHUNK_SET_ID
EMBEDDINGS_PATH = EMBEDDINGS_DIR / "embeddings.jsonl"
MANIFEST_PATH = EMBEDDINGS_DIR / "manifest.json"

VIDEO_METADATA_PATH = DATA / "video_metadata.json"

QDRANT_PATH = DATA / "qdrant_local"


# -----------------------------
# Helpers
# -----------------------------
def load_embedding_manifest(manifest_path: Path) -> dict:
    if not manifest_path.exists():
        raise FileNotFoundError(f"Embedding manifest not found: {manifest_path}")

    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    required_fields = [
        "chunk_set_id",
        "embedding_model",
        "vector_size",
        "num_embeddings",
    ]
    missing = [field for field in required_fields if field not in manifest]
    if missing:
        raise ValueError(
            f"Embedding manifest is missing required fields: {missing}"
        )

    return manifest


def load_video_titles(metadata_path: Path) -> dict[str, str]:
    if not metadata_path.exists():
        raise FileNotFoundError(f"Video metadata file not found: {metadata_path}")

    with metadata_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    video_titles: dict[str, str] = {}

    for video_id, value in raw.items():
        if isinstance(value, dict):
            title = value.get("title")
        else:
            title = value

        if title:
            video_titles[video_id] = str(title)

    return video_titles


def iter_embeddings(embeddings_path: Path) -> Iterator[EmbeddingRecord]:
    with embeddings_path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(
                    f"Invalid JSON in embeddings file on line {line_num}: {e}"
                ) from e

            yield EmbeddingRecord(
                id=obj["id"],
                video_id=obj["video_id"],
                chunk_index=obj["chunk_index"],
                text=obj["text"],
                char_len=obj["char_len"],
                embedding=obj["embedding"],
            )


def batch_iterator(
    items: Iterator[PointStruct],
    batch_size: int,
) -> Iterator[list[PointStruct]]:
    batch = []

    for item in items:
        batch.append(item)
        if len(batch) == batch_size:
            yield batch
            batch = []

    if batch:
        yield batch


def stable_numeric_id(text_id: str) -> int:
    digest = hashlib.sha256(text_id.encode("utf-8")).hexdigest()
    return int(digest[:16], 16)


def ensure_collection(
    client: QdrantClient,
    collection_name: str,
    vector_size: int,
    recreate: bool = False,
) -> None:
    if recreate and client.collection_exists(collection_name):
        print(f"Deleting existing collection: {collection_name}")
        client.delete_collection(collection_name)

    if not client.collection_exists(collection_name):
        print(f"Creating collection: {collection_name}")
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=vector_size,
                distance=Distance.COSINE,
            ),
        )


def iter_points(
    embeddings_path: Path,
    *,
    chunk_set_id: str,
    expected_vector_size: int,
    video_titles: dict[str, str],
) -> Iterator[PointStruct]:
    for emb in iter_embeddings(embeddings_path):
        if len(emb.embedding) != expected_vector_size:
            raise ValueError(
                f"Embedding {emb.id} has dimension {len(emb.embedding)}, "
                f"expected {expected_vector_size}"
            )

        title = video_titles.get(emb.video_id)

        yield PointStruct(
            id=stable_numeric_id(emb.id),
            vector=emb.embedding,
            payload={
                "id": emb.id,
                "video_id": emb.video_id,
                "chunk_index": emb.chunk_index,
                "char_len": emb.char_len,
                "text": emb.text,
                "title": title,
                "chunk_set_id": chunk_set_id,
            },
        )


def debug_paths() -> None:
    print("\n" + "=" * 60)
    print("DEBUG: index_qdrant.py path sanity check")
    print("=" * 60)
    print(f"EMBEDDINGS_PATH:    {EMBEDDINGS_PATH} (exists={EMBEDDINGS_PATH.exists()})")
    print(f"MANIFEST_PATH:      {MANIFEST_PATH} (exists={MANIFEST_PATH.exists()})")
    print(f"VIDEO_METADATA_PATH:{VIDEO_METADATA_PATH} (exists={VIDEO_METADATA_PATH.exists()})")
    print(f"QDRANT_PATH:        {QDRANT_PATH}")
    print(f"COLLECTION_NAME:    {COLLECTION_NAME}")
    print("=" * 60 + "\n")


# -----------------------------
# Main pipeline
# -----------------------------
def index_qdrant(
    embeddings_path: Path,
    manifest_path: Path,
    video_metadata_path: Path,
    *,
    collection_name: str,
    qdrant_path: Path,
    batch_size: int = 64,
    recreate_collection: bool = False,
) -> int:
    if not embeddings_path.exists():
        raise FileNotFoundError(f"Embeddings file not found: {embeddings_path}")

    manifest = load_embedding_manifest(manifest_path)
    video_titles = load_video_titles(video_metadata_path)

    embedding_model = manifest["embedding_model"]
    vector_size = manifest["vector_size"]
    expected_num_embeddings = manifest["num_embeddings"]

    print("Embedding manifest loaded:")
    print(f"  embedding_model: {embedding_model}")
    print(f"  vector_size:     {vector_size}")
    print(f"  expected_count:  {expected_num_embeddings}")

    print(f"Loaded titles for {len(video_titles)} videos")

    print("Opening Qdrant local database...")
    client = QdrantClient(path=str(qdrant_path))

    ensure_collection(
        client=client,
        collection_name=collection_name,
        vector_size=vector_size,
        recreate=recreate_collection,
    )

    total_uploaded = 0

    point_stream = iter_points(
        embeddings_path,
        chunk_set_id=CHUNK_SET_ID,
        expected_vector_size=vector_size,
        video_titles=video_titles,
    )

    for batch_num, batch in enumerate(batch_iterator(point_stream, batch_size), start=1):
        client.upload_points(
            collection_name=collection_name,
            points=batch,
        )
        total_uploaded += len(batch)
        print(
            f"Batch {batch_num}: uploaded {len(batch)} points "
            f"(total={total_uploaded})"
        )

    if total_uploaded != expected_num_embeddings:
        raise ValueError(
            f"Uploaded {total_uploaded} embeddings, "
            f"but manifest says {expected_num_embeddings}"
        )

    print("\n" + "-" * 60)
    print(f"Collection:       {collection_name}")
    print(f"Chunk set:        {CHUNK_SET_ID}")
    print(f"Embedding model:  {embedding_model}")
    print(f"Vector size:      {vector_size}")
    print(f"Total uploaded:   {total_uploaded}")
    print(f"Qdrant path:      {qdrant_path}")
    print(f"Metadata path:    {video_metadata_path}")
    print("-" * 60)

    return total_uploaded


if __name__ == "__main__":
    debug_paths()

    index_qdrant(
        embeddings_path=EMBEDDINGS_PATH,
        manifest_path=MANIFEST_PATH,
        video_metadata_path=VIDEO_METADATA_PATH,
        collection_name=COLLECTION_NAME,
        qdrant_path=QDRANT_PATH,
        batch_size=BATCH_SIZE,
        recreate_collection=RECREATE_COLLECTION,
    )