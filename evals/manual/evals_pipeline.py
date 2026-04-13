"""
End-to-end evaluation pipeline for the kids' science chatbot.

Steps:
1. Load questions from CSV
2. Run the chatbot agent on each question
3. Apply the LLM judge to each result
4. Save the judged results
5. Print an evaluation report

Usage:
    uv run python -m evals.manual.evals_pipeline
    uv run python -m evals.manual.evals_pipeline --limit 5
    uv run python -m evals.manual.evals_pipeline --questions evals/manual/data/questions.csv
"""

from __future__ import annotations

import asyncio
import argparse
import csv
import json
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from chatbot_agent.science_agent import (
    ScienceAgentConfig,
    create_agent,
    run_agent,
)
from chatbot_agent.tools.tools import create_science_tools_uncached
from evals.cost_tracker import CostAccumulator, cost_usd
from evals.manual.eval_judge import create_judge_agent, format_judge_prompt
from evals.utils import collect_tools, count_tools


BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = DATA_DIR / "results"
DEFAULT_QUESTIONS_FILE = DATA_DIR / "questions.csv"


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def load_questions(csv_path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []

    with csv_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(
                {
                    "question": row["question"].strip(),
                    "group": row["group"].strip(),
                }
            )

    return rows


def save_json_file(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def make_pipeline_results_file() -> Path:
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
    return RESULTS_DIR / f"manual_eval_{timestamp}_judged.json"


def fmt_time(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"

    minutes = int(seconds // 60)
    remaining_seconds = seconds % 60

    if minutes < 60:
        return f"{minutes}m {remaining_seconds:.1f}s"

    hours = minutes // 60
    remaining_minutes = minutes % 60
    return f"{hours}h {remaining_minutes}m {remaining_seconds:.1f}s"


# ---------------------------------------------------------------------------
# Step 1 – run the chatbot agent
# ---------------------------------------------------------------------------

async def run_agent_on_question(agent, question_row: dict[str, str]) -> tuple[dict[str, Any], object]:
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
    questions: list[dict[str, str]],
    cost: CostAccumulator,
) -> list[dict[str, Any]]:
    science_tools = create_science_tools_uncached()
    config = ScienceAgentConfig()
    agent = create_agent(config, science_tools)

    results: list[dict[str, Any]] = []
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


# ---------------------------------------------------------------------------
# Step 2 – apply the judge
# ---------------------------------------------------------------------------

async def judge_result(judge, entry: dict[str, Any]) -> tuple[dict[str, str], object]:
    prompt = format_judge_prompt(entry)
    eval_result = await judge.run(prompt)

    verdict = {
        "label": eval_result.output.label,
        "reasoning": eval_result.output.reasoning,
    }
    return verdict, eval_result.usage()


async def judge_all_results(
    agent_results: list[dict[str, Any]],
    cost: CostAccumulator,
) -> list[dict[str, Any]]:
    judge = create_judge_agent()
    judged_results: list[dict[str, Any]] = []
    total = len(agent_results)

    for i, entry in enumerate(agent_results, 1):
        question = entry["input"]["question"]
        print(f"\n[{i}/{total}] Judging: {question}")

        try:
            t0 = time.perf_counter()
            verdict, usage = await judge_result(judge, entry)
            elapsed = time.perf_counter() - t0

            cost.add(usage)

            q_cost = cost_usd(
                cost.model,
                usage.input_tokens or 0,
                usage.output_tokens or 0,
            )

            judged_entry = {
                **entry,
                "judge_label": {
                    "label": verdict["label"],
                    "reasoning": verdict["reasoning"],
                    "judged_at": datetime.now().isoformat(timespec="seconds"),
                },
            }

            print(
                f"  → [{verdict['label'].upper()}]  "
                f"cost: ${q_cost:.6f}  "
                f"time: {elapsed:.1f}s  "
                f"tokens: {usage.input_tokens or 0:,} in / "
                f"{usage.output_tokens or 0:,} out"
            )

        except Exception as exc:
            print(f"  ERROR judging: {exc}")

            judged_entry = {
                **entry,
                "judge_label": {
                    "label": "bad",
                    "reasoning": f"Judge error: {exc}",
                    "judged_at": datetime.now().isoformat(timespec="seconds"),
                },
            }

        judged_results.append(judged_entry)

    return judged_results


# ---------------------------------------------------------------------------
# Step 3 – reporting
# ---------------------------------------------------------------------------

def report(
    judged_results: list[dict[str, Any]],
    agent_cost: CostAccumulator,
    judge_cost: CostAccumulator,
    agent_elapsed: float,
    judge_elapsed: float,
) -> None:
    total = len(judged_results)
    good = sum(
        1
        for r in judged_results
        if r.get("judge_label", {}).get("label") == "good"
    )
    bad = total - good

    pct_good = good / total * 100 if total else 0.0
    pct_bad = bad / total * 100 if total else 0.0

    total_cost = agent_cost.total_cost + judge_cost.total_cost
    total_elapsed = agent_elapsed + judge_elapsed

    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"Total questions : {total}")
    print(f"Good            : {good:>4}  ({pct_good:.1f}%)")
    print(f"Bad             : {bad:>4}  ({pct_bad:.1f}%)")
    print("=" * 60)
    print("COST & TIME BREAKDOWN")
    print("=" * 60)
    print(f"Agent ({agent_cost.model}):")
    print(f"  Tokens in/out : {agent_cost.input_tokens:,} / {agent_cost.output_tokens:,}")
    print(f"  Cost          : ${agent_cost.total_cost:.6f}")
    print(f"  Time          : {fmt_time(agent_elapsed)}")
    print(f"Judge ({judge_cost.model}):")
    print(f"  Tokens in/out : {judge_cost.input_tokens:,} / {judge_cost.output_tokens:,}")
    print(f"  Cost          : ${judge_cost.total_cost:.6f}")
    print(f"  Time          : {fmt_time(judge_elapsed)}")
    print("-" * 60)
    print(f"Total cost      : ${total_cost:.6f}")
    print(f"Total time      : {fmt_time(total_elapsed)}")
    print("=" * 60)

    print("\nDetailed breakdown:")
    for r in judged_results:
        question = r["input"]["question"]
        label = r.get("judge_label", {}).get("label", "unknown").upper()
        reasoning = r.get("judge_label", {}).get("reasoning", "")[:140]
        marker = "✓" if label == "GOOD" else "✗"

        print(f"\n{marker} [{label}] {question}")
        if reasoning:
            print(f"  {reasoning}...")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the kids' science chatbot on questions and judge the responses."
    )
    parser.add_argument(
        "--questions",
        default=str(DEFAULT_QUESTIONS_FILE),
        help="Path to a CSV file with 'question' and 'group' columns.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path to save the judged results JSON.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Run on a random subset of N questions instead of the full list.",
    )
    args = parser.parse_args()

    questions_path = Path(args.questions)
    if not questions_path.is_absolute():
        questions_path = questions_path.resolve()

    print(f"Loading questions from {questions_path}...")
    questions = load_questions(questions_path)
    print(f"  → {len(questions)} questions loaded.")

    if args.limit is not None:
        k = min(args.limit, len(questions))
        questions = random.sample(questions, k)
        print(f"  → Sampling {k} random questions (--limit {args.limit}).")

    # --- Phase 1: run agent ---
    agent_config = ScienceAgentConfig()
    agent_model = str(agent_config.model)
    agent_cost = CostAccumulator(model=agent_model)

    print("\n" + "━" * 60)
    print("PHASE 1: Running kids' science chatbot")
    print("━" * 60)
    t0 = time.perf_counter()
    agent_results = await run_agent_on_all_questions(questions, agent_cost)
    agent_elapsed = time.perf_counter() - t0

    # --- Phase 2: judge ---
    judge_cost = CostAccumulator(model="openai:gpt-4o-mini")

    print("\n" + "━" * 60)
    print("PHASE 2: Applying LLM judge")
    print("━" * 60)
    t0 = time.perf_counter()
    judged_results = await judge_all_results(agent_results, judge_cost)
    judge_elapsed = time.perf_counter() - t0

    # --- Build payload ---
    created_at = datetime.now().strftime("%Y-%m-%d_%H-%M")
    output_path = Path(args.output) if args.output else make_pipeline_results_file()

    payload = {
        "run_metadata": {
            "created_at": created_at,
            "questions_file": str(questions_path),
            "total_questions": len(questions),
            "agent_model": agent_model,
            "judge_model": "openai:gpt-4o-mini",
            "agent_total_cost_usd": round(agent_cost.total_cost, 6),
            "judge_total_cost_usd": round(judge_cost.total_cost, 6),
            "total_cost_usd": round(agent_cost.total_cost + judge_cost.total_cost, 6),
            "agent_elapsed_sec": round(agent_elapsed, 2),
            "judge_elapsed_sec": round(judge_elapsed, 2),
            "total_elapsed_sec": round(agent_elapsed + judge_elapsed, 2),
        },
        "results": judged_results,
    }

    save_json_file(output_path, payload)
    print(f"\nSaved judged results to: {output_path}")

    # --- Report ---
    report(judged_results, agent_cost, judge_cost, agent_elapsed, judge_elapsed)


if __name__ == "__main__":
    asyncio.run(main())