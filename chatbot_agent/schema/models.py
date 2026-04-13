from dataclasses import dataclass

@dataclass
class ChunkRecord:
    id: str
    video_id: str
    chunk_index: int
    text: str
    char_len: int


@dataclass
class EmbeddingRecord:
    id: str
    video_id: str
    chunk_index: int
    text: str
    char_len: int
    embedding: list[float]


@dataclass
class EmbeddingManifest:
    chunk_set_id: str
    embedding_model: str
    vector_size: int
    created_at: str
    input_file: str
    output_file: str
    num_embeddings: int
    batch_size: int


from typing import Literal
from pydantic import BaseModel, Field


class VideoSource(BaseModel):
    video_id: str = Field(..., description="YouTube video ID")
    title: str = Field(..., description="Title of the source video")
    url: str = Field(..., description="Full YouTube URL")


ResponseType = Literal[
    "transcript_answer",
    "definition",
    "clarification",
    "conversation",
    "fallback",
]


class ScienceAnswer(BaseModel):
    answer: str = Field(
        ...,
        description="A clear, child-friendly answer to the user's question.",
    )

    response_type: ResponseType = Field(
        ...,
        description=(
            "Type of response:\n"
            "transcript_answer: science answer supported by transcript search results and accompanied by transcript sources\n"
            "definition: short explanation of the meaning of a scientific term using the glossary tool\n"
            "clarification: asking the user to clarify a vague or ambiguous science question\n"
            "conversation: greeting or casual chat\n"
            "fallback: used when the question is outside the science domain, unsupported by tools, or when available information is weak"
        ),
    )

    sources: list[VideoSource] = Field(
        default_factory=list,
        description="Unique transcript source videos used to support the answer.",
    )

    decision_summary: str | None = Field(
        default=None,
        description=(
            "Optional short note describing how the user query is handled and what kind of responese is provided and why"
        ),
    )