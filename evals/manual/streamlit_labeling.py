from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st


st.set_page_config(page_title="Eval Label Reviewer", layout="wide")


# -----------------------------
# Helpers
# -----------------------------
def load_json_file(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json_file(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def ensure_list_records(data: Any) -> list[dict[str, Any]]:
    if isinstance(data, list):
        return data

    if isinstance(data, dict):
        for key in ["results", "runs", "items", "data"]:
            value = data.get(key)
            if isinstance(value, list):
                return value

    raise ValueError(
        "Unsupported JSON structure. Expected either a top-level list or a dict containing one of: results, runs, items, data."
    )


def make_human_labeled_path(input_path: Path) -> Path:
    stem = input_path.stem
    if stem.endswith("_human"):
        return input_path
    return input_path.with_name(f"{stem}_human.json")


def get_question(record: dict[str, Any]) -> str:
    input_block = record.get("input", {})
    if isinstance(input_block, dict):
        return str(input_block.get("question", ""))
    return ""


def get_expected_group(record: dict[str, Any]) -> str:
    input_block = record.get("input", {})
    if isinstance(input_block, dict):
        return str(input_block.get("group", ""))
    return ""


def get_agent_response(record: dict[str, Any]) -> dict[str, Any] | None:
    response = record.get("agent_response")
    if isinstance(response, dict):
        return response
    return None


def get_tools(record: dict[str, Any]) -> Any:
    return record.get("tools")


def get_tool_counts(record: dict[str, Any]) -> Any:
    return record.get("tool_counts")


def get_usage(record: dict[str, Any]) -> Any:
    return record.get("usage")


def get_cost(record: dict[str, Any]) -> Any:
    return record.get("cost_usd")


def get_human_label(record: dict[str, Any]) -> dict[str, Any]:
    label = record.get("human_label", {})
    return label if isinstance(label, dict) else {}


def next_unlabeled_index(records: list[dict[str, Any]], start_at: int = 0) -> int | None:
    for i in range(start_at, len(records)):
        label = records[i].get("human_label", {}).get("label")
        if label not in {"good", "bad"}:
            return i

    for i in range(0, start_at):
        label = records[i].get("human_label", {}).get("label")
        if label not in {"good", "bad"}:
            return i

    return None


# -----------------------------
# File selection
# -----------------------------
base_dir = Path("evals/manual/data/results").resolve()

json_files = sorted(
    [p for p in base_dir.glob("manual_eval_*.json") if "_human" not in p.stem],
    key=lambda p: p.stat().st_mtime,
    reverse=True,
)

if not json_files:
    st.error("No manual_eval_*.json files found in evals/manual/data/results.")
    st.stop()

json_file_names = [p.name for p in json_files]

selected_name = st.sidebar.selectbox(
    "Select input JSON file",
    json_file_names,
    index=0,
    key="selected_input_file",
)

input_path = base_dir / selected_name
human_output_path = make_human_labeled_path(input_path)
load_path = human_output_path if human_output_path.exists() else input_path

st.sidebar.markdown(f"**Input file:** `{input_path.name}`")
st.sidebar.markdown(f"**Human-labeled file:** `{human_output_path.name}`")
st.sidebar.markdown(f"**Currently loaded:** `{load_path.name}`")


# -----------------------------
# Load data
# -----------------------------
try:
    raw_data = load_json_file(load_path)
    records = ensure_list_records(raw_data)

    if isinstance(raw_data, dict):
        run_metadata = raw_data.get("run_metadata", {})
        if not isinstance(run_metadata, dict):
            run_metadata = {}
    else:
        run_metadata = {}

    SYSTEM_PROMPT = run_metadata.get("system_prompt", "")
    MODEL_NAME = run_metadata.get("model", "")
    PROMPT_VERSION = run_metadata.get("prompt_version", "")
except Exception as e:
    st.error(f"Could not load input file: {e}")
    st.stop()


# -----------------------------
# Session state
# -----------------------------
if "current_index" not in st.session_state or st.session_state.get("loaded_file") != str(load_path):
    st.session_state.loaded_file = str(load_path)
    st.session_state.current_index = next_unlabeled_index(records, 0) or 0

if "just_saved" not in st.session_state:
    st.session_state.just_saved = False

if "scroll_to_top" not in st.session_state:
    st.session_state.scroll_to_top = False


# -----------------------------
# Current record
# -----------------------------
current_index = int(st.session_state.current_index)
current_index = max(0, min(current_index, len(records) - 1))

record = records[current_index]
existing_label = get_human_label(record)
labeled_count = sum(
    1 for r in records
    if r.get("human_label", {}).get("label") in {"good", "bad"}
)

all_labeled_now = all(
    r.get("human_label", {}).get("label") in {"good", "bad"}
    for r in records
)

# -----------------------------
# Header
# -----------------------------
st.title("Evaluation Run Label Reviewer")
st.caption("Review one run at a time, label it, save, and continue.")

top_left, top_right = st.columns([3, 2])
with top_left:
    st.subheader(f"Item {current_index + 1} of {len(records)}")
with top_right:
    st.markdown(f"**Progress:** {labeled_count} / {len(records)} labeled")


# -----------------------------
# Sidebar navigation
# -----------------------------
jump_index = st.sidebar.number_input(
    "Jump to item",
    min_value=0,
    max_value=max(0, len(records) - 1),
    value=current_index,
    step=1,
)

if jump_index != current_index:
    st.session_state.current_index = int(jump_index)
    st.rerun()

col_prev, col_next = st.sidebar.columns(2)
with col_prev:
    if st.button("← Prev", use_container_width=True):
        st.session_state.current_index = max(0, current_index - 1)
        st.rerun()

with col_next:
    if st.button("Next →", use_container_width=True):
        st.session_state.current_index = min(len(records) - 1, current_index + 1)
        st.rerun()

if st.sidebar.button("Go to next unlabeled", use_container_width=True):
    idx = next_unlabeled_index(records, current_index + 1)
    if idx is not None:
        st.session_state.current_index = idx
        st.rerun()


# -----------------------------
# Prompt / metadata
# -----------------------------
st.markdown("---")
st.subheader("Run metadata")

meta_col1, meta_col2 = st.columns(2)
with meta_col1:
    st.markdown("**Model**")
    st.write(MODEL_NAME or "—")
with meta_col2:
    st.markdown("**Prompt version**")
    st.write(PROMPT_VERSION or "—")

st.markdown("**Agent prompt**")
if SYSTEM_PROMPT:
    with st.expander("Show prompt", expanded=False):
        st.code(SYSTEM_PROMPT, language="text")
else:
    st.info("No system_prompt found in run_metadata.")


# -----------------------------
# Main content
# -----------------------------
st.markdown("---")
left_col, right_col = st.columns([3, 2])

with left_col:
    st.subheader("User question")
    st.write(get_question(record) or "No question found.")

with right_col:
    st.subheader("Expected group")
    st.write(get_expected_group(record) or "No group found.")

st.markdown("---")
st.subheader("Final response")

agent_response = get_agent_response(record)
if agent_response is None:
    st.info("No agent_response found in this record.")
else:
    answer = agent_response.get("answer")
    response_type = agent_response.get("response_type")
    sources = agent_response.get("sources")

    if answer is not None:
        st.markdown("**Answer**")
        st.write(answer)

    meta_col1, meta_col2 = st.columns(2)
    with meta_col1:
        st.markdown("**Response type**")
        st.write(response_type if response_type is not None else "—")
    with meta_col2:
        st.markdown("**Cost (USD)**")
        cost = get_cost(record)
        st.write(cost if cost is not None else "—")

    st.markdown("**Usage**")
    usage = get_usage(record)
    if usage is not None:
        st.json(usage, expanded=False)
    else:
        st.write("—")

    st.markdown("**Sources**")
    if sources is not None:
        st.json(sources, expanded=False)
    else:
        st.write("—")

    with st.expander("Show full agent_response", expanded=False):
        st.json(agent_response, expanded=True)

st.markdown("---")
st.subheader("Tools")

col_tools_1, col_tools_2 = st.columns(2)
with col_tools_1:
    st.markdown("**Tool calls**")
    tools = get_tools(record)
    if tools is not None:
        st.json(tools, expanded=False)
    else:
        st.write("—")

with col_tools_2:
    st.markdown("**Tool counts**")
    tool_counts = get_tool_counts(record)
    if tool_counts is not None:
        st.json(tool_counts, expanded=False)
    else:
        st.write("—")

with st.expander("Show raw full record", expanded=False):
    st.json(record, expanded=False)


# -----------------------------
# Labeling form at bottom
# -----------------------------
st.markdown("---")
st.subheader("Label this run")

if all_labeled_now:
    st.success("All questions have been labeled.")
    st.info(f"Saved file: {human_output_path.name}")
    st.stop()

status_placeholder = st.empty()
if st.session_state.just_saved:
    status_placeholder.success("Saved ✓")
    time.sleep(0.8)
    st.session_state.just_saved = False
    status_placeholder.empty()

with st.form(key=f"label_form_{current_index}"):
    decision = st.radio(
        "Decision",
        options=["good", "bad"],
        index=0 if existing_label.get("label") != "bad" else 1,
        horizontal=True,
    )

    comments = st.text_area(
        "Comments",
        value=existing_label.get("comment", ""),
        height=140,
        placeholder="Add notes about why this run is good or bad.",
    )

    submitted = st.form_submit_button(
        "Save and continue",
        use_container_width=True,
    )

if submitted:
    record["human_label"] = {
        "label": decision,
        "comment": comments,
        "labeled_at": datetime.now().isoformat(timespec="seconds"),
    }

    save_json_file(human_output_path, raw_data)

    next_idx = next_unlabeled_index(records, current_index + 1)
    st.session_state.just_saved = True
    st.session_state.scroll_to_top = True

    if next_idx is not None:
        st.session_state.current_index = next_idx

    st.rerun()

if st.session_state.scroll_to_top:
    st.components.v1.html(
        """
        <script>
            const scrollMainToTop = () => {
                const doc = window.parent.document;
                const candidates = [
                    doc.querySelector('[data-testid="stAppViewContainer"]'),
                    doc.querySelector('section.main'),
                    doc.querySelector('.main'),
                    window.parent
                ];
                for (const el of candidates) {
                    if (el && typeof el.scrollTo === 'function') {
                        el.scrollTo({ top: 0, behavior: 'auto' });
                    }
                }
                window.parent.scrollTo({ top: 0, behavior: 'auto' });
            };
            setTimeout(scrollMainToTop, 100);
        </script>
        """,
        height=0,
    )
    st.session_state.scroll_to_top = False