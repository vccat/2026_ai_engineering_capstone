# Evaluation Pipeline
This directory contains the evaluation pipeline for the Kids Science Chatbot, and it mainly focus on human-labeled ground truth.


## Directory Structure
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

## Usage
All scripts should be run as Python modules from the project root using uv run python -m.


# Run the end to end evaluation pipeline on manual questions
uv run python -m evals.manual.evals_pipeline --questions evals/manual/data/questions.csv
uv run python -m evals.manual.evals_pipeline --limit 5

# Start the labeling and review app
uv run streamlit run evals/manual/streamlit_labeling.py

Shared Logic
utils.py: Common functions for tool infomation collection.
cost_tracker.py: Centralized logic for tracking LLM costs across all evaluation phases.