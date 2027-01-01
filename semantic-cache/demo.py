from fake_llm import FakeLLM
from semantic_cache import SemanticCache


def main() -> None:
    llm = FakeLLM()
    cache = SemanticCache(llm, threshold=0.85)
    requests = [
        ("How can I get a refund for my order?", "shop-a"),
        ("Please tell me how to request a refund for my purchase", "shop-a"),
        ("How can I get my money back for my order?", "shop-a"),
        ("How can I cancel my order?", "shop-a"),
        ("How can I get a refund for my order?", "shop-b"),
        ("What is the price for 2 tickets?", "shop-a"),
        ("What is the price for 3 tickets?", "shop-a"),
    ]
    for index, (prompt, tenant) in enumerate(requests, 1):
        result = cache.ask(prompt, tenant=tenant)
        label = f"HIT  similarity={result.similarity:.2f}" if result.cached else "MISS"
        print(f"{index}. [{tenant}] {label}: {prompt}")
        print(f"   {result.answer}")

    stats = cache.stats()
    print(f"\n{len(requests)} requests, {len(llm.calls)} model calls, "
          f"{stats.hits} cache hits ({stats.hit_rate:.0%})")


if __name__ == "__main__":
    main()
