import asyncio
import csv
import json
import time
from datetime import datetime
from pathlib import Path

from chatbot_agent.science_agent import (
    ScienceAgentConfig,
    create_agent,
    run_agent,
    DEFAULT_INSTRUCTIONS,
)
from chatbot_agent.tools.tools import create_science_tools_uncached
from evals.cost_tracker import CostAccumulator, cost_usd
from evals.utils import collect_tools, count_tools


QUESTIONS_FILE = Path("evals/manual/data/questions.csv")
RESULTS_DIR = Path("evals/manual/data/results")

PROMPT_VERSION = "v1"


def load_questions(csv_path: Path) -> list[dict]:
    rows = []

    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(
                {
                    "question": row["question"].strip(),
                    "group": row["group"].strip(),
                }
            )

    return rows


def make_results_file() -> Path:
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
    return RESULTS_DIR / f"manual_eval_{timestamp}.json"


async def run_agent_on_question(agent, question_row: dict) -> tuple[dict, object]:
    question = question_row["question"]
    group = question_row["group"]

    result = await run_agent(agent, question)
    science_response = result.output.model_dump()

    tools = collect_tools(result.new_messages())
    tool_counts = count_tools(tools)
    usage = result.usage()

    entry = {
        "input": {
            "question": question,
            "group": group,
        },
        "agent_response": science_response,
        "tools": tools,
        "tool_counts": tool_counts,
        "usage": {
            "input_tokens": usage.input_tokens or 0,
            "output_tokens": usage.output_tokens or 0,
        },
        "cost_usd": cost_usd(
            agent.model.model_name if hasattr(agent.model, "model_name") else str(agent.model),
            usage.input_tokens or 0,
            usage.output_tokens or 0,
        ),
    }

    return entry, usage


async def run_agent_on_all_questions(
    questions: list[dict],
    cost: CostAccumulator,
) -> list[dict]:
    science_tools = create_science_tools_uncached()
    config = ScienceAgentConfig()
    agent = create_agent(config, science_tools)

    results = []
    total = len(questions)

    for i, row in enumerate(questions, 1):
        question = row["question"]
        group = row["group"]

        print(f"\n[{i}/{total}] Group: {group}")
        print(f"Question: {question}")

        try:
            t0 = time.perf_counter()
            result_entry, usage = await run_agent_on_question(agent, row)
            elapsed = time.perf_counter() - t0

            cost.add(usage)

            q_cost = cost_usd(
                cost.model,
                usage.input_tokens or 0,
                usage.output_tokens or 0,
            )

            result_entry["latency_sec"] = round(elapsed, 2)

            print(
                f"  → cost: ${q_cost:.6f}  "
                f"time: {elapsed:.1f}s  "
                f"tokens: {usage.input_tokens or 0:,} in / "
                f"{usage.output_tokens or 0:,} out"
            )

        except Exception as exc:
            print(f"  ERROR running agent: {exc}")

            result_entry = {
                "input": {
                    "question": question,
                    "group": group,
                },
                "agent_response": {
                    "answer": f"Agent error: {exc}",
                    "response_type": "fallback",
                    "sources": [],
                    "decision_summary": "Agent execution failed.",
                },
                "tools": [],
                "tool_counts": {},
                "usage": {
                    "input_tokens": 0,
                    "output_tokens": 0,
                },
                "cost_usd": 0.0,
                "latency_sec": None,
            }

        results.append(result_entry)

    return results


def save_results(payload: dict, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


async def main():
    created_at = datetime.now().strftime("%Y-%m-%d_%H-%M")
    questions = load_questions(QUESTIONS_FILE)

    config = ScienceAgentConfig()
    cost = CostAccumulator(model=config.model)

    results = await run_agent_on_all_questions(questions, cost)
    results_file = RESULTS_DIR / f"manual_eval_{created_at}.json"

    payload = {
        "run_metadata": {
            "created_at": created_at,
            "questions_file": str(QUESTIONS_FILE),
            "model": config.model,
            "prompt_version": PROMPT_VERSION,
            "system_prompt": DEFAULT_INSTRUCTIONS,
            "total_questions": len(questions),
            "total_cost_usd": round(cost.total_cost, 6),
        },
        "results": results,
    }

    save_results(payload, results_file)

    print(f"\nSaved results to: {results_file}")
    print(f"Total cost: ${cost.total_cost:.6f}")


if __name__ == "__main__":
    asyncio.run(main())