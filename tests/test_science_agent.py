import pytest
from time import time

from chatbot_agent.science_agent import (
    ScienceAgentConfig,
    create_agent,
    run_agent,
)
from chatbot_agent.tools.tools import create_science_tools_uncached


@pytest.fixture(scope="module")
def agent():
    t0 = time()

    tools = create_science_tools_uncached()
    config = ScienceAgentConfig()
    agent = create_agent(config=config, science_tools=tools)

    t1 = time()
    print(f"loading agent took {t1 - t0:.2f} seconds")

    return agent


@pytest.mark.asyncio
async def test_agent_runs_for_basic_question(agent):
    user_prompt = "Why is the sky blue?"
    result = await run_agent(
        agent=agent,
        user_prompt=user_prompt,
        message_history=None,
    )

    output = result.output

    assert output is not None
    assert output.answer is not None
    assert len(output.answer) > 0
    assert output.response_type in {
        "answer",
        "definition",
        "clarification",
        "conversation",
        "fallback",
    }


@pytest.mark.asyncio
async def test_agent_returns_sources_for_transcript_question(agent):
    user_prompt = "Why is the sky blue?"
    result = await run_agent(
        agent=agent,
        user_prompt=user_prompt,
        message_history=None,
    )

    output = result.output

    assert output.response_type == "answer"
    assert len(output.sources) >= 1

    first_source = output.sources[0]
    assert first_source.video_id is not None
    assert first_source.title is not None
    assert first_source.url is not None
    assert first_source.url.startswith("https://")


@pytest.mark.asyncio
async def test_agent_handles_definition_question(agent):
    user_prompt = "What is gravity?"
    result = await run_agent(
        agent=agent,
        user_prompt=user_prompt,
        message_history=None,
    )

    output = result.output

    assert output.answer is not None
    assert len(output.answer) > 0
    assert output.response_type in {"answer", "definition", "fallback"}


@pytest.mark.asyncio
async def test_agent_handles_conversation(agent):
    user_prompt = "Hello"
    result = await run_agent(
        agent=agent,
        user_prompt=user_prompt,
        message_history=None,
    )

    output = result.output

    assert output.answer is not None
    assert len(output.answer) > 0
    assert output.response_type in {"conversation", "answer"}


@pytest.mark.asyncio
async def test_agent_decision_summary_present_or_none(agent):
    user_prompt = "Why do leaves change color?"
    result = await run_agent(
        agent=agent,
        user_prompt=user_prompt,
        message_history=None,
    )

    output = result.output

    assert hasattr(output, "decision_summary")
    assert output.decision_summary is None or isinstance(output.decision_summary, str)


def collect_tool_names(messages) -> list[str]:
    tool_names = []

    for message in messages:
        parts = getattr(message, "parts", [])
        for part in parts:
            tool_name = getattr(part, "tool_name", None)
            if tool_name:
                tool_names.append(tool_name)

    return tool_names


@pytest.mark.asyncio
async def test_agent_uses_search_tool_for_science_question(agent):
    user_prompt = "Why is the sky blue?"
    result = await run_agent(
        agent=agent,
        user_prompt=user_prompt,
        message_history=None,
    )

    messages = result.new_messages()
    tool_names = collect_tool_names(messages)

    assert "search_transcripts" in tool_names


@pytest.mark.asyncio
async def test_agent_may_use_glossary_for_definition_question(agent):
    user_prompt = "What is friction?"
    result = await run_agent(
        agent=agent,
        user_prompt=user_prompt,
        message_history=None,
    )

    messages = result.new_messages()
    tool_names = collect_tool_names(messages)

    assert "search_transcripts" in tool_names
    assert "get_glossary_term" in tool_names or result.output.response_type in {
        "answer",
        "definition",
        "fallback",
    }