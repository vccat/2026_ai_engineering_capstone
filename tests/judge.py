from pydantic import BaseModel, Field
from pydantic_ai import Agent

from typing import Dict, Any
from dataclasses import dataclass


#from tests.utils import collect_tools, get_model_name
#from tests.cost_tracker import capture_usage

@dataclass
class ToolCall:
    name: str
    args: Dict[str, Any]


def collect_tools(messages):
    tool_calls = []

    for m in messages:
        for p in m.parts:
            part_kind = p.part_kind

            if part_kind != 'tool-call':
                continue

            if p.tool_name == 'final_result':
                continue

            tool_calls.append(ToolCall(p.tool_name, p.args))

    return tool_calls


judge_instructions = """
You are an expert judge evaluating a kids science chatbot.

Evaluate whether the agent's answer is:
- scientifically reasonable
- child-friendly
- aligned with the requested response type
- honest about uncertainty when knowledge is weak

Be strict but fair.
""".strip()


class JudgeCriterion(BaseModel):
    criterion_description: str = Field(
        description="The specific requirement or rule being evaluated."
    )
    passed: bool = Field(
        description="Whether the requirement was satisfied."
    )
    judgement: str = Field(
        description="Clear explanation of why the criterion passed or failed."
    )


class JudgeFeedback(BaseModel):
    criteria: list[JudgeCriterion] = Field(
        description="Evaluation results for each criterion."
    )
    feedback: str = Field(
        description="Overall summary of the agent's performance."
    )


def create_judge_agent():
    return Agent(
        name="science_judge",
        model="openai:gpt-4o-mini",
        instructions=judge_instructions,
        output_type=JudgeFeedback,
    )


judge_user_prompt_template = """
Evaluate the science agent's performance based on the following criteria:

<CRITERIA>
{criteria}
</CRITERIA>

The agent's structured final output was:
<AGENT_OUTPUT>
{output}
</AGENT_OUTPUT>

Tool calls:
<TOOL_CALLS>
{tool_calls}
</TOOL_CALLS>
""".strip()


async def assert_criteria(result, criteria):
    messages = result.new_messages()
    tool_calls = collect_tools(messages)
    output = str(result.output)

    judge_agent = create_judge_agent()
    judge_user_prompt = judge_user_prompt_template.format(
        criteria="\n".join(criteria),
        output=output,
        tool_calls="\n".join([str(tc) for tc in tool_calls]),
    )

    print(judge_user_prompt)

    judge_result = await judge_agent.run(judge_user_prompt)

    #model = get_model_name(judge_agent)
    #capture_usage(model, judge_result)

    print("judge feedback:")
    print(judge_result.output.feedback)

    for criterion in judge_result.output.criteria:
        print(f"{criterion.criterion_description}: {criterion.judgement}")
        assert criterion.passed, (
            f"{criterion.criterion_description}: {criterion.judgement}"
        )