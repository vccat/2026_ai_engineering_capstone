from __future__ import annotations

import asyncio

import streamlit as st
from pydantic_ai import Agent

from chatbot_agent.science_agent import ScienceAgentConfig, create_agent, run_agent
from chatbot_agent.tools.tools import create_science_tools


st.set_page_config(
    page_title="Kids Science Chatbot",
    page_icon="🔬",
    layout="centered",
)

st.title("🔬 Kids Science Chatbot")
st.caption("Ask a science question and get a simple answer grounded in SciShow Kids transcripts.")


# -----------------------------
# Session state
# -----------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "agent_messages" not in st.session_state:
    st.session_state.agent_messages = []


# -----------------------------
# Cached agent loader
# -----------------------------
@st.cache_resource(show_spinner=False)
def load_agent() -> Agent:
    tools = create_science_tools()
    config = ScienceAgentConfig()
    return create_agent(config=config, science_tools=tools)


with st.spinner("Loading chatbot..."):
    agent = load_agent()


# -----------------------------
# Sidebar
# -----------------------------
with st.sidebar:
    st.subheader("Options")

    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.agent_messages = []
        st.rerun()


# -----------------------------
# Helpers
# -----------------------------
def render_sources(sources) -> None:
    if not sources:
        return

    st.markdown("**Sources**")
    for i, src in enumerate(sources, start=1):
        if src.url:
            st.markdown(f"{i}. [{src.title}]({src.url})")
        else:
            st.markdown(f"{i}. {src.title}")


# -----------------------------
# Render existing chat history
# -----------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        if msg["role"] == "assistant":
            if msg.get("response_type"):
                st.caption(f"response_type: {msg['response_type']}")

            if msg.get("sources"):
                render_sources(msg["sources"])

            if msg.get("decision_summary"):
                with st.expander("How this answer was chosen"):
                    st.write(msg["decision_summary"])


# -----------------------------
# Chat input
# -----------------------------
user_input = st.chat_input("Ask a science question...")

if user_input:
    st.session_state.messages.append(
        {
            "role": "user",
            "content": user_input,
        }
    )

    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = asyncio.run(
                run_agent(
                    agent=agent,
                    user_prompt=user_input,
                    message_history=None,
                )
            )

            output = result.output

            st.markdown(output.answer)
            st.caption(f"response_type: {output.response_type}")

            render_sources(output.sources)

            if output.decision_summary:
                with st.expander("How this answer was chosen"):
                    st.write(output.decision_summary)

    #st.session_state.agent_messages.extend(result.new_messages())

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": output.answer,
            "response_type": output.response_type,
            "sources": output.sources,
            "decision_summary": output.decision_summary,
        }
    )

    st.rerun()