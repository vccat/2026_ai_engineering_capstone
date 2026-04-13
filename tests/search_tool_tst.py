from chatbot_agent.tools.tools import create_science_tools

TEST_QUERIES = [
    "What is a volcano?",
    "Why do volcanoes erupt?",
    "How do whales breathe?",
    "What causes earthquakes?",
]


def run_smoke_test():
    print("\n" + "=" * 60)
    print("SMOKE TEST: Search Tools")
    print("=" * 60)
    tools = create_science_tools()

    try:
        for i, query in enumerate(TEST_QUERIES, start=1):
            print("\n" + "-" * 60)
            print(f"Test {i}: {query}")
            print("-" * 60)

            try:
                result = tools.search_transcripts(query)
                if not result or "No relevant transcript chunks" in result:
                    print("⚠️  No results returned")
                else:
                    print(result)

            except Exception as e:
                print("❌ ERROR during search:")
                print(type(e).__name__, str(e))
                raise  # fail fast
    
    finally:
        tools.close()

    print("\n" + "=" * 60)
    print("SMOKE TEST COMPLETED")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    run_smoke_test()