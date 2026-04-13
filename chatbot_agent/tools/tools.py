from __future__ import annotations
from unittest import result

from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient

import streamlit as st

from chatbot_agent.config import DATA
from chatbot_agent.tools.get_glossary_term import glossary_lookup
from chatbot_agent.tools.search_transcripts import TranscriptSearchService


class ScienceTools:
    def __init__(
        self,
        *,
        chunk_set_id: str = "v1_sentence_1800chars_1sent",
        embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> None:
        self.chunk_set_id = chunk_set_id
        self.collection_name = f"scishowkids__{chunk_set_id}"
        self.qdrant_path = DATA / "qdrant_local"
        self.embedding_model_name = embedding_model_name

        print(f"Loading embedding model: {self.embedding_model_name}")
        self.embedding_model = SentenceTransformer(self.embedding_model_name)

        print(f"Opening Qdrant local database at: {self.qdrant_path}")
        self.qdrant_client = QdrantClient(path=str(self.qdrant_path))

        self.transcript_search_service = TranscriptSearchService(
            qdrant=self.qdrant_client,
            collection_name=self.collection_name,
            chunk_set_id=self.chunk_set_id,
            embed_query_fn=self.embed_query,
        )

    def embed_query(self, query: str) -> list[float]:
        return self.embedding_model.encode(
            query,
            normalize_embeddings=True,
        ).tolist()

    def search_transcripts(self, query: str) -> str:
        """
        Search the SciShow Kids transcript knowledge base and return relevant passages.

        Use this as the primary source of information for science questions,
        
        """
        return self.transcript_search_service.search(query=query,score_threshold=0.4)

    def get_glossary_term(self, term: str) -> str:
        """
        Look up a short definition of a scientific term using Simple English Wikipedia.

        Use this tool to answer questions about what a term means.
        """
        print(f"GLOSSARY TOOL CALLED for term: {term}")

        result = glossary_lookup(term)

        print("GLOSSARY TOOL RESULT:")
        print(result)

        return result

        #return glossary_lookup(term)

    def close(self) -> None:
        self.qdrant_client.close()

@st.cache_resource
def create_science_tools() -> ScienceTools:
    return ScienceTools()

def create_science_tools_uncached() -> ScienceTools:
    return ScienceTools()