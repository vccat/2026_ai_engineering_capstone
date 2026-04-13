from __future__ import annotations

import json
from pathlib import Path
from typing import Any


BASE_DIR = Path(__file__).parent
RESULTS_DIR = BASE_DIR / "data" / "results"


def load_json_file(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def ensure_results_list(data: Any) -> list[dict[str, Any]]:
    if isinstance(data, dict):
        results = data.get("results")
        if isinstance(results, list):
            return results
        raise ValueError("Expected top-level dict with a 'results' list.")
    raise ValueError("Expected top-level JSON object.")


def get_latest_judged_file(results_dir: Path) -> Path:
    judged_files = sorted(
        results_dir.glob("*_human_judged.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not judged_files:
        raise FileNotFoundError("No *_human_judged.json files found in results directory.")
    return judged_files[0]


def get_label(record: dict[str, Any], field_name: str) -> str | None:
    block = record.get(field_name, {})
    if isinstance(block, dict):
        label = block.get("label")
        if isinstance(label, str):
            return label
    return None


def summarize_alignment(records: list[dict[str, Any]]) -> dict[str, int]:
    summary = {
        "total_records": 0,
        "both_present": 0,
        "aligned": 0,
        "not_aligned": 0,
        "missing_human": 0,
        "missing_judge": 0,
        "human_good_judge_bad": 0,
        "human_bad_judge_good": 0,
    }

    for record in records:
        summary["total_records"] += 1

        human_label = get_label(record, "human_label")
        judge_label = get_label(record, "judge_label")

        if human_label is None:
            summary["missing_human"] += 1
        if judge_label is None:
            summary["missing_judge"] += 1

        if human_label is None or judge_label is None:
            continue

        summary["both_present"] += 1

        if human_label == judge_label:
            summary["aligned"] += 1
        else:
            summary["not_aligned"] += 1

            if human_label == "good" and judge_label == "bad":
                summary["human_good_judge_bad"] += 1
            elif human_label == "bad" and judge_label == "good":
                summary["human_bad_judge_good"] += 1

    return summary


def print_non_aligned_records(records: list[dict[str, Any]]) -> None:
    mismatches = []

    for i, record in enumerate(records):
        human_label = get_label(record, "human_label")
        judge_label = get_label(record, "judge_label")

        if human_label is None or judge_label is None:
            continue

        if human_label != judge_label:
            mismatches.append((i, record))

    if not mismatches:
        print("\nNo non-aligned records found.")
        return

    print(f"\nNon-aligned records: {len(mismatches)}")
    print("=" * 100)

    for idx, record in mismatches:
        question = record.get("input", {}).get("question", "")
        group = record.get("input", {}).get("group", "")
        response = record.get("agent_response", {})
        answer = response.get("answer", "")
        response_type = response.get("response_type", "")
        human = record.get("human_label", {})
        judge = record.get("judge_label", {})

        print(f"\nRecord index: {idx}")
        print(f"Question: {question}")
        print(f"Expected group: {group}")
        print(f"Response type: {response_type}")
        print(f"Human label: {human.get('label')}")
        print(f"Human comment: {human.get('comment', '')}")
        print(f"Judge label: {judge.get('label')}")
        print(f"Judge reasoning: {judge.get('reasoning', '')}")
        print("Answer:")
        print(answer)
        print("-" * 100)


def main() -> None:
    input_file = get_latest_judged_file(RESULTS_DIR)
    raw_data = load_json_file(input_file)
    records = ensure_results_list(raw_data)

    summary = summarize_alignment(records)

    print(f"Compared file: {input_file.name}")
    print("=" * 100)
    print(f"Total records: {summary['total_records']}")
    print(f"Records with both labels present: {summary['both_present']}")
    print(f"Aligned: {summary['aligned']}")
    print(f"Not aligned: {summary['not_aligned']}")
    print(f"Missing human label: {summary['missing_human']}")
    print(f"Missing judge label: {summary['missing_judge']}")
    print(f"Human good / Judge bad: {summary['human_good_judge_bad']}")
    print(f"Human bad / Judge good: {summary['human_bad_judge_good']}")

    if summary["both_present"] > 0:
        agreement_rate = summary["aligned"] / summary["both_present"] * 100
        print(f"Agreement rate: {agreement_rate:.1f}%")

    print_non_aligned_records(records)


if __name__ == "__main__":
    main()