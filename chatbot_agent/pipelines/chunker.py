import json
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from chatbot_agent.config import DATA

from chatbot_agent.chunking.sentence_chunking import sentence_aware_chunk

# -----------------------------
# Chunking configuration
# -----------------------------
CHUNK_VERSION = "v1"
CHUNKER_NAME = "sentence"
TARGET_CHARS = 1800
OVERLAP_SENTS = 1

TEXT_DIR = DATA / "text_for_embedding"

CHUNK_SET_ID = (
    f"{CHUNK_VERSION}_{CHUNKER_NAME}_{TARGET_CHARS}chars_{OVERLAP_SENTS}sent"
)

OUT_DIR = DATA / "chunks" / CHUNK_SET_ID
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_PATH = OUT_DIR / "chunks.jsonl"
MANIFEST_PATH = OUT_DIR / "manifest.json"

# -----------------------------
# Debug helper
# -----------------------------
def debug_paths(
    text_dir: Path,
    out_dir: Path,
    out_path: Path,
    manifest_path: Path,
) -> None:
    print("\n" + "=" * 60)
    print("DEBUG: chunker.py path sanity check")
    print("=" * 60)

    print(f"__file__: {Path(__file__).resolve()}")
    print(f"cwd:     {Path.cwd().resolve()}")

    print(f"sys.executable: {sys.executable}")
    print("sys.path (top 5):")
    for p in sys.path[:5]:
        print(f"  - {p}")

    print("\nResolved paths:")
    print(f"TEXT_DIR:      {text_dir} (exists={text_dir.exists()})")
    print(f"OUT_DIR:       {out_dir} (exists={out_dir.exists()})")
    print(f"OUT_PATH:      {out_path}")
    print(f"MANIFEST_PATH: {manifest_path}")

    print("\nOutput file status:")
    if out_path.exists():
        print(f"chunks.jsonl already exists: {out_path} ({out_path.stat().st_size} bytes)")
    else:
        print(f"chunks.jsonl does not exist yet: {out_path}")

    if manifest_path.exists():
        print(
            f"manifest.json already exists: {manifest_path} "
            f"({manifest_path.stat().st_size} bytes)"
        )
    else:
        print(f"manifest.json does not exist yet: {manifest_path}")

    print("=" * 60 + "\n")

# -----------------------------
# Manifest schema
# -----------------------------
@dataclass
class ChunkManifest:
    chunk_set_id: str
    chunker: str
    version: str
    created_at: str
    input_dir: str
    output_file: str
    num_input_files: int
    num_chunks: int
    params: dict

def write_manifest(
    manifest_path: Path,
    *,
    chunk_set_id: str,
    chunker: str,
    version: str,
    input_dir: Path,
    num_input_files: int,
    num_chunks: int,
    target_chars: int,
    overlap_sents: int,
) -> None:
    manifest = ChunkManifest(
        chunk_set_id=chunk_set_id,
        chunker=chunker,
        version=version,
        created_at=datetime.now().astimezone().isoformat(),
        input_dir=str(input_dir),
        output_file="chunks.jsonl",
        num_input_files=num_input_files,
        num_chunks=num_chunks,
        params={
            "target_chars": target_chars,
            "overlap_sents": overlap_sents,
        },
    )

    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(asdict(manifest), f, ensure_ascii=False, indent=2)

# -----------------------------
# Main chunking logic
# -----------------------------
def chunk_all_txt_files(
    text_dir: Path,
    out_path: Path,
    manifest_path: Path,
    *,
    chunk_set_id: str,
    chunker_name: str,
    chunk_version: str,
    target_chars: int = 1800,
    overlap_sents: int = 1,
    overwrite: bool = False,
) -> int:
    txt_files = sorted(text_dir.glob("*.txt"))
    if not txt_files:
        print(f"No .txt files found in {text_dir}")
        return 0

    if out_path.exists() and not overwrite:
        raise FileExistsError(
            f"{out_path} already exists. "
            f"Delete it first or rerun with overwrite=True."
        )

    total_chunks = 0
    num_nonempty_files = 0

    with out_path.open("w", encoding="utf-8") as f_out:
        for file_path in txt_files:
            text = file_path.read_text(encoding="utf-8", errors="ignore").strip()
            if not text:
                print(f"Skipped empty file: {file_path.name}")
                continue

            num_nonempty_files += 1
            video_id = file_path.stem

            chunks = sentence_aware_chunk(
                text,
                target_chars=target_chars,
                overlap_sents=overlap_sents,
            )

            for i, ch in enumerate(chunks):
                record = {
                    "id": f"{video_id}_{i:04d}",
                    "video_id": video_id,
                    "chunk_index": i,
                    "text": ch["text"],
                    "char_len": ch["char_len"],
                }
                f_out.write(json.dumps(record, ensure_ascii=False) + "\n")
                total_chunks += 1

            print(f"{file_path.name}: {len(chunks)} chunks")

    write_manifest(
        manifest_path,
        chunk_set_id=chunk_set_id,
        chunker=chunker_name,
        version=chunk_version,
        input_dir=text_dir,
        num_input_files=num_nonempty_files,
        num_chunks=total_chunks,
        target_chars=target_chars,
        overlap_sents=overlap_sents,
    )

    print("\n" + "-" * 60)
    print(f"Chunk set:      {chunk_set_id}")
    print(f"Input files:    {num_nonempty_files}")
    print(f"Total chunks:   {total_chunks}")
    print(f"Chunks file:    {out_path}")
    print(f"Manifest file:  {manifest_path}")
    print("-" * 60)

    return total_chunks


if __name__ == "__main__":
    debug_paths(TEXT_DIR, OUT_DIR, OUT_PATH, MANIFEST_PATH)

    chunk_all_txt_files(
        text_dir=TEXT_DIR,
        out_path=OUT_PATH,
        manifest_path=MANIFEST_PATH,
        chunk_set_id=CHUNK_SET_ID,
        chunker_name=CHUNKER_NAME,
        chunk_version=CHUNK_VERSION,
        target_chars=TARGET_CHARS,
        overlap_sents=OVERLAP_SENTS,
        overwrite=False,
    )


