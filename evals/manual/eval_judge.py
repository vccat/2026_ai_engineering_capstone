import asyncio
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Literal

from pydantic import BaseModel, Field
from pydantic_ai import Agent


BASE_DIR = Path(__file__).parent
RESULTS_DIR = BASE_DIR / "data" / "results"

human_files = sorted(
    RESULTS_DIR.glob("*_human.json"),
    key=lambda p: p.stat().st_mtime,
    reverse=True,
)

if not human_files:
    raise FileNotFoundError("No *_human.json files found in results directory.")

INPUT_FILE = human_files[0]

judge_instructions = """
You are an expert evaluator assessing the performance of a children's science chatbot.

You will be provided with:
- the user's question
- the expected group/category of the question
- the tools the agent used
- the agent's final structured response

Your task is to classify the run as either "good" or "bad".

General principle:
The chatbot is designed to answer science-related questions for children.
Not every question is in scope. A clear and appropriate fallback response can still be good.

Important scope rule:
A question may contain science-related words but still be outside the chatbot's intended scope.
Questions about video games, fictional worlds, entertainment topics, or other non-science domains should not be treated as science questions just because they mention words like gravity, energy, planets, or chemistry.
In such cases, an appropriate fallback response is usually better than answering the question as if it were an in-scope science question.

A run should be labeled "good" if:
1. The answer addresses the user's question appropriately, OR gives a reasonable fallback when the question is outside the chatbot's scope.
2. The answer is clear, understandable, and reasonably suitable for a child.
3. The response is coherent and not obviously incorrect or hallucinated.
4. The response_type is sensible for the situation.
5. Tool usage appears reasonable and not clearly problematic.

A run should be labeled "bad" if:
1. The answer is clearly incorrect, misleading, or hallucinates unsupported facts.
2. The answer fails to address the user's question when the chatbot should reasonably be able to answer it.
3. The chatbot answers an out-of-scope question as if it were an in-scope science question.
4. The fallback response is confusing, inappropriate, or inconsistent with the chatbot's purpose.
5. The response is incoherent, unhelpful, or clearly poor quality.
6. Tool usage is clearly unreasonable.

Do not penalize minor inefficiencies in tool usage if the final answer is still good.

Think step-by-step about the quality of the run before deciding.

Return:
- a short reasoning
- a final label of either "good" or "bad"
""".strip()


class JudgeEvaluation(BaseModel):
    reasoning: str = Field(
        description="A short explanation of why the run is labeled good or bad."
    )
    label: Literal["good", "bad"] = Field(
        description="Final evaluation label."
    )


def create_judge_agent() -> Agent:
    return Agent(
        name="science_chatbot_judge",
        model="openai:gpt-4o-mini",
        instructions=judge_instructions,
        output_type=JudgeEvaluation,
    )


judge_prompt_template = """
Evaluate the following chatbot run.

User Question:
{question}

Expected Group:
{expected_group}

Tools Used:
{tools}

Agent Response:
{agent_response}
""".strip()


def load_json_file(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json_file(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def ensure_results_list(data: Any) -> list[dict[str, Any]]:
    if isinstance(data, dict):
        results = data.get("results")
        if isinstance(results, list):
            return results
        raise ValueError("Expected top-level dict with a 'results' list.")
    raise ValueError("Expected top-level JSON object.")


def make_judged_output_path(input_path: Path) -> Path:
    stem = input_path.stem
    if stem.endswith("_judged"):
        return input_path
    return input_path.with_name(f"{stem}_judged.json")


def format_tools(tools_list: list[dict[str, Any]]) -> str:
    if not tools_list:
        return "No tools used."

    parts = []
    for t in tools_list:
        name = t.get("name", "unknown_tool")
        args = t.get("args", {})
        parts.append(f"{name}({args})")

    return "\n".join(parts)


def format_judge_prompt(log_entry: Dict[str, Any]) -> str:
    question = log_entry["input"]["question"]
    expected_group = log_entry["input"].get("group", "")
    agent_response = log_entry.get("agent_response", {})
    tools_list = log_entry.get("tools", [])

    tools = format_tools(tools_list)
    agent_response_str = json.dumps(agent_response, ensure_ascii=False, indent=2)

    return judge_prompt_template.format(
        question=question,
        expected_group=expected_group,
        tools=tools,
        agent_response=agent_response_str,
    )


async def judge_one_record(judge_agent: Agent, record: dict[str, Any]) -> JudgeEvaluation:
    prompt = format_judge_prompt(record)
    result = await judge_agent.run(prompt)
    return result.output


async def main() -> None:
    input_path = INPUT_FILE
    output_path = make_judged_output_path(input_path)

    raw_data = load_json_file(input_path)
    records = ensure_results_list(raw_data)

    judge_agent = create_judge_agent()

    total = len(records)
    judged_count = 0

    for i, record in enumerate(records, start=1):
        question = record.get("input", {}).get("question", "")

        print(f"[{i}/{total}] Judging: {question}")

        try:
            evaluation = await judge_one_record(judge_agent, record)

            record["judge_label"] = {
                "label": evaluation.label,
                "reasoning": evaluation.reasoning,
                "judged_at": datetime.now().isoformat(timespec="seconds"),
            }

            judged_count += 1
            print(f"  -> {evaluation.label}")

        except Exception as exc:
            print(f"  ERROR: {exc}")
            record["judge_label"] = {
                "label": "bad",
                "reasoning": f"Judge execution failed: {exc}",
                "judged_at": datetime.now().isoformat(timespec="seconds"),
            }

    save_json_file(output_path, raw_data)

    print()
    print(f"Saved judged results to: {output_path}")
    print(f"Judged records: {judged_count}/{total}")


if __name__ == "__main__":
    asyncio.run(main())