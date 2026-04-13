# Kids Science Chatbot – AI Engineering Capstone

A child-friendly science chatbot that answers elementary-school level science questions using an agentic decision process.

The system explains scientific concepts in **simple, clear language suitable for children** and prioritizes **grounded answers based on educational transcripts**. Rather than always relying on retrieval, the agent first determines the type of question and then selects an appropriate strategy such as transcript search, glossary lookup, clarification, or fallback response.

The main knowledge source is a curated collection of **SciShow Kids** transcripts, allowing the chatbot to provide reliable and age-appropriate explanations.

---

## Project Goals

This project explores how LLM agents can provide **safe and understandable science explanations for children**.

Key objectives:

- produce explanations understandable by elementary-school students
- ground answers in trusted educational content
- avoid hallucinated scientific claims
- classify question types before deciding how to respond
- evaluate system behavior using structured outputs

---

## Agent Tools

The agent uses two tools:

### transcript search tool

Searches a vector database built from SciShow Kids transcripts.

Sources are included only when retrieved passages clearly support the answer.

---

### glossary lookup tool

Retrieves simplified definitions from Simple English Wikipedia.

Used only for definition-style questions.

---
## Project Structure

```text
.
├── app.py                     # Streamlit UI for interacting with the chatbot
├── main.py                    # simple entry point for running the agent locally
├── pyproject.toml             # project configuration and dependencies (uv)
├── uv.lock                    # locked dependency versions for reproducibility
│
├── chatbot_agent/
│   ├── science_agent.py       # main agent logic and system prompt
│   ├── config.py              # project paths and configuration
│
│   ├── chunking/
│   │   └── sentence_chunking.py   # sentence-aware chunking logic
│
│   ├── pipelines/                 # Knowledge base data processing
│   │   ├── get_transcripts.py     # download SciShow Kids transcripts
│   │   ├── punct.py               # punctuation improvement for some transcripts
│   │   ├── chunker.py             # create sentence-based transcript chunks
│   │   ├── embed.py               # generate embeddings for transcript chunks
│   │   ├── index_qdrant.py        # build Qdrant vector index
│
│   ├── schema/
│   │   └── models.py              # Pydantic data models for structured outputs and data processing
│
│   └── tools/
│       ├── search_transcripts.py  # semantic search tool over transcript embeddings
│       ├── get_glossary_term.py   # glossary lookup via Simple English Wikipedia
│       └── tools.py               # # initializes embedding model, Qdrant client, and exposes agent tools
│
├── evals/
│   ├── cost_tracker.py            # tracks token usage and estimated API cost
│   ├── utils.py                   # shared utilities for evaluation like collecting tool calls
│   ├── README.md                  # directory info
│   └── manual/
│       ├── chatbot_run.py         # run the chatbot on evaluation datasets
│       ├── eval_judge.py          # LLM judge for evaluating answers
│       ├── evals_pipeline.py      # end-to-end evaluation pipeline
│       ├── label_compare.py       # compare human labels vs judge labels to calibrate judge prompts
│       ├── streamlit_labeling.py  # optional UI for manual labeling
│       └── data/
│           ├── questions.csv      # initial evaluation question set
│           ├── questions_v2.csv   # second dataset
│           └── results/           # evaluation outputs (usually gitignored)
│
├── tests/                         # unit tests for agent and tools
│   ├── test_science_agent.py      # tests structured outputs and decision logic
│   ├── test_judge.py              # tests using a llm as judge
│   ├── glossary_tst.py            # tests glossary lookup tool
│   ├── retrival_tst.py            # tests transcript retrieval behavior
│   ├── search_tool_tst.py         # tests search tool
│   └── judge.py                   # test judge creation
|
└── data/
    ├── cache/                     # cached metadata (video ids, transcript availability)
    ├── raw_transcripts/           # downloaded transcript JSON files
    ├── text_for_embedding/        # cleaned transcript text files
    ├── chunks/                    # chunked transcript data and manifest files
    ├── embeddings/                # embedding vectors and metadata
    ├── qdrant_local/              # local Qdrant vector database
    └── video_metadata.json        # video titles and metadata for source attribution
```
---
## Tech Stack

### LLM framework
- Pydantic AI
- OpenAI models

### Retrieval
- sentence-transformers
- all-MiniLM-L6-v2 embeddings
- Qdrant vector database

### Interface
- Streamlit

### Evaluation
- structured outputs
- LLM judge
- pytest

### Environment management
- uv

---

## Installation

Install dependencies:

```bash
uv sync
```

## Running the project

### Run the chatbot

Run Streamlit UI:

```bash
uv run streamlit run app.py
```
Run agent directly:

```bash
uv run python main.py
```

### Building the Knowledge Base

If embeddings or the vector index are not present locally, run the data pipeline steps below.

The pipeline processes SciShow Kids transcripts and builds a searchable vector database.

---

#### 1. Fetch transcripts

Download transcripts from SciShow Kids videos.

```bash
uv run python -m chatbot_agent.pipelines.get_transcripts
```

#### 2. Chunk transcripts

Split transcript text into sentence-aware chunks suitable for embedding.

```bash
uv run python -m chatbot_agent.pipelines.chunker
```

#### 3. Generate embeddings

Create vector embeddings for each transcript chunk using the sentence-transformers model.

```bash
uv run python -m chatbot_agent.pipelines.embed
```

#### 4. Create vector index

Store embeddings in a local Qdrant vector database for semantic search.

```bash
uv run python -m chatbot_agent.pipelines.index_qdrant
```
### Tests

Run tests:

```bash
uv run pytest
```

### Evaluation

Evaluation pipeline:

run the chatbot on a question set
evaluate responses using an LLM judge
generate structured evaluation reports

run evaluation pipeline

```bash
uv run python -m evals.manual.evals_pipeline
```

## Possible Future Improvements
- hybrid search (dense + sparse retrieval)
- larger transcript dataset
- improved evaluation metrics
- UI improvements
- deployment as hosted application