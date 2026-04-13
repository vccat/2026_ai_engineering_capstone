from __future__ import annotations

import asyncio

from chatbot_agent.science_agent import (
    ScienceAgentConfig,
    create_agent,
    run_agent,
)

from chatbot_agent.tools.tools import create_science_tools


TEST_QUESTION = "Why is the sky blue?"


async def main() -> None:
    science_tools = create_science_tools()

    try:
        config = ScienceAgentConfig()
        agent = create_agent(config=config, science_tools=science_tools)

        result = await run_agent(
            agent=agent,
            user_prompt=TEST_QUESTION,
        )

        print("\n" + "=" * 60)
        print("FINAL STRUCTURED RESULT")
        print("=" * 60)
        print(result.output.model_dump_json(indent=2))

        print("\n" + "=" * 60)
        print("FINAL ANSWER")
        print("=" * 60)
        print(result.output.answer)

        print("\n" + "=" * 60)
        print("RESPONSE TYPE")
        print("=" * 60)
        print(result.output.response_type)

        print("\n" + "=" * 60)
        print("SOURCES")
        print("=" * 60)
        if result.output.sources:
            for i, source in enumerate(result.output.sources, start=1):
                print(f"{i}. {source.title}")
                print(f"   video_id: {source.video_id}")
                print(f"   url: {source.url}")
        else:
            print("No transcript sources returned.")

        if result.output.decision_summary:
            print("\n" + "=" * 60)
            print("DECISION SUMMARY")
            print("=" * 60)
            print(result.output.decision_summary)

    finally:
        science_tools.close()


if __name__ == "__main__":
    asyncio.run(main())