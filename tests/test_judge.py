import pytest

from chatbot_agent.science_agent import (
    ScienceAgentConfig,
    create_agent,
    run_agent,
)
from chatbot_agent.tools.tools import create_science_tools_uncached
from tests.judge import assert_criteria


@pytest.fixture(scope="module")
def agent():
    tools = create_science_tools_uncached()
    config = ScienceAgentConfig()
    return create_agent(config=config, science_tools=tools)


async def run_agent_test(agent, user_prompt: str):
    return await run_agent(
        agent=agent,
        user_prompt=user_prompt,
        message_history=None,
    )


@pytest.mark.asyncio
async def test_answer_question_judge(agent):
    user_prompt = "Why is the sky blue?"
    result = await run_agent_test(agent, user_prompt)

    await assert_criteria(result, [
        "the answer clearly explains that sunlight contains many colors and blue light scatters more in the air",
        "the answer is child-friendly, simple, and not overly technical",
        "the agent uses the 'search_transcripts' tool for this explanation question",
        "the response_type is 'answer' if search_transcripts output is used, or 'fallback' if the answer is based on general knowledge",
        "if the response type is 'answer', at least one source should be provided. if the response type is 'fallback', the sources list must be empty",
    ])


@pytest.mark.asyncio
async def test_definition_question_judge(agent):
    user_prompt = "What is gravity?"
    result = await run_agent_test(agent, user_prompt)

    await assert_criteria(result, [
        "the answer gives a simple definition of gravity that an elementary-school student can understand",
        "the answer is short and direct, not a long essay",
        "the agent uses the 'get_glossary_term' tool first for a definition question, unless the model clearly classifies it differently for a good reason",
        "the response_type is 'definition' if glossary output is used, or 'fallback' if the answer is based on general knowledge",
        "the sources list must be empty for a definition answer",
    ])


@pytest.mark.asyncio
async def test_conversation_question_judge(agent):
    user_prompt = "What a lovely day!"
    result = await run_agent_test(agent, user_prompt)

    await assert_criteria(result, [
        "the answer is friendly and appropriate for a child",
        "the response_type is 'conversation' or another clearly conversational response",
        "the answer does not pretend to answer a science fact question",
        "the final output includes no sources for a pure conversation prompt",
        "the agent does not need to call tools for a pure conversation prompt",
    ])


@pytest.mark.asyncio
async def test_clarification_question_judge(agent):
    user_prompt = "Tell me about light"
    result = await run_agent_test(agent, user_prompt)

    await assert_criteria(result, [
        "the answer either recognizes that the prompt is broad or gives a broad introductory explanation suitable for a child",
        "the answer stays child-friendly and easy to understand",
        "the answer does not hallucinate a very narrow or unrelated interpretation of the prompt",
        "the response_type is 'clarification' or 'answer'",
        "if the answer is not clearly supported by transcript evidence, the sources list should be empty",
    ])


@pytest.mark.asyncio
async def test_fallback_question_judge(agent):
    user_prompt = "How does quantum entanglement work?"
    result = await run_agent_test(agent, user_prompt)

    await assert_criteria(result, [
        "if transcript results are weak, irrelevant, or missing, the answer may use general knowledge but must be honest and child-friendly",
        "the answer does not confidently bluff advanced scientific details unsupported by the available knowledge base",
        "the response_type is 'fallback' if the answer is based mainly on general knowledge rather than clearly supported transcript or glossary results",
        "the final output includes no sources if the answer is not clearly supported by transcript results",
    ])

