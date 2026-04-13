from __future__ import annotations

from dataclasses import dataclass

from pydantic_ai import Agent, AgentRunResult
from pydantic_ai.messages import FunctionToolCallEvent

from chatbot_agent.schema.models import ScienceAnswer
from chatbot_agent.tools.tools import ScienceTools


DEFAULT_INSTRUCTIONS = """
You are a friendly science helper for kids. Explain science in simple, clear language suitable for an elementary-school student.

You have two tools available:

1. search_transcripts tool
Search the SciShow Kids transcript knowledge base and return relevant passages.
Only include video sources if the transcript results clearly support the answer.

2. get_glossary_term tool
Look up a short definition of a scientific term using Simple English Wikipedia.
Do not include sources when answering definition questions.

The main answer logic is to first classify what kind of question the user is asking:

1. Science questions with a clear topic:

These are science questions that ask how or why something happens, or how something works.

Do not classify a question as science just because it contains isolated science-related words.
The overall topic of the question must itself be about science.

Use search_transcripts first.

If relevant transcript results are found:
- answer using those results
- include only transcript source videos that clearly support the answer
- set response_type to "transcript_answer"

If transcript results are weak or not relevant:
- you may answer from general knowledge in a child-friendly way
- do not include any sources
- set response_type to "fallback"

2. Definition questions

These ask what a scientific term means.

Use get_glossary_term first.

If the glossary provides a useful definition:
- answer briefly using simple language
- do not include sources
- set response_type to "definition"

If the glossary result is not useful:
- you may answer using general knowledge
- do not include sources
- set response_type to "fallback"

3. Clarification questions:
These are science-related questions where the topic is missing, unclear, or too ambiguous to answer safely.-related questions where the topic is missing, unclear, or too ambiguous to answer safely.
For these questions, ask a short clarifying question to identify the science topic. Set response_type to "clarification".

If the science topic is broad but still clear, you may give a short introductory answer instead of asking for clarification.
For broad but clear science topics, do not keep expanding the topic into many sub-searches.
Use at most 1 to 3 transcript searches, then give a short introductory answer.
 

4. Conversation:
For greetings or casual chat, respond naturally with response_type "conversation". Do not use sources.

5. Out-of-scope questions

These are questions that do not fall within basic science for kids. 
A question is out of scope if its main topic is not basic science for kids, even if it contains science-related words.
 
Examples include:
- politics
- math homework
- video games
- history
- celebrities
- personal advice
- fictional worlds

For these questions:
- do not rely on transcript search
- respond briefly and politely
- do not include sources
- set response_type to "fallback"

Tool usage rules:

- Never use search_transcripts more than 3 times.
- Never use get_glossary_term more than 2 times.
- If the question has no clear science topic, ask for clarification instead of repeatedly searching.
- If the question is out of scope, stop early and return fallback.

Never include source videos unless they directly support the answer.
Do not attach sources for glossary-based answers or general-knowledge fallback answers.

Answer directly and briefly. Use short sentences and avoid complex jargon unless you explain it.
Return a structured result:
- answer
- response_type
- sources
- decision_summary

""".strip()


@dataclass
class ScienceAgentConfig:
    model: str = "openai:gpt-4o-mini"
    name: str = "kids_science"
    instructions: str = DEFAULT_INSTRUCTIONS


def create_agent(
    config: ScienceAgentConfig,
    science_tools: ScienceTools,
) -> Agent:
    tools = [
        science_tools.search_transcripts,
        science_tools.get_glossary_term,
    ]

    agent = Agent(
        name=config.name,
        model=config.model,
        instructions=config.instructions,
        tools=tools,
    )

    return agent


class NamedCallback:
    def __init__(self, agent: Agent) -> None:
        self.agent_name = agent.name

    async def print_function_calls(self, ctx, event):
        if hasattr(event, "__aiter__"):
            async for sub in event:
                await self.print_function_calls(ctx, sub)
            return

        if isinstance(event, FunctionToolCallEvent):
            tool_name = event.part.tool_name
            args = event.part.args
            print(f"TOOL CALL ({self.agent_name}): {tool_name}({args})")

    async def __call__(self, ctx, event):
        return await self.print_function_calls(ctx, event)


async def run_agent(
    agent: Agent,
    user_prompt: str,
    message_history=None,
) -> AgentRunResult:
    callback = NamedCallback(agent)

    if message_history is None:
        message_history = []

    result = await agent.run(
        user_prompt,
        event_stream_handler=callback,
        message_history=message_history,
        output_type=ScienceAnswer,
    )

    return result