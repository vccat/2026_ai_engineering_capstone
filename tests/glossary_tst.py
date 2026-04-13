from chatbot_agent.tools.get_glossary_term import get_glossary_term

TEST_TERMS = [
    "volcano",
    "gravity",
    "magma",
    "earthquake",
    "photosynthesis",
]


def run_smoke_test():
    print("\n" + "=" * 60)
    print("SMOKE TEST: get_glossary_term()")
    print("=" * 60)

    for i, term in enumerate(TEST_TERMS, start=1):
        print("\n" + "-" * 60)
        print(f"Test {i}: {term}")
        print("-" * 60)

        try:
            result = get_glossary_term(term)

            if "No glossary definition found" in result:
                print("⚠️  No result found")
            else:
                print(result)

        except Exception as e:
            print("❌ ERROR:")
            print(type(e).__name__, str(e))
            raise

    print("\n" + "=" * 60)
    print("SMOKE TEST COMPLETED")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    run_smoke_test()