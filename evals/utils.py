from collections import Counter

def collect_tools(messages) -> list[dict]:
    """
    Extract tool calls from PydanticAI message history.

    Returns:
        [
            {"name": "search_transcripts", "args": {...}},
            {"name": "get_glossary_term", "args": {...}},
        ]
    """

    tools = []

    for message in messages:

        if not hasattr(message, "parts"):
            continue

        for part in message.parts:

            if getattr(part, "part_kind", None) != "tool-call":
                continue

            # skip final structured output tool
            if part.tool_name == "final_result":
                continue

            tools.append(
                {
                    "name": part.tool_name,
                    "args": part.args,
                }
            )

    return tools

def count_tools(tools: list[dict]) -> dict[str, int]:
    counts = Counter(tool["name"] for tool in tools)

    return {
        "search_transcripts": counts.get("search_transcripts", 0),
        "get_glossary_term": counts.get("get_glossary_term", 0),
    }