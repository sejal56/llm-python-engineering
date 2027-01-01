import unittest

from fake_llm import FakeLLM
from semantic_cache import SemanticCache, cosine, local_embed


class SemanticCacheTest(unittest.TestCase):
    def setUp(self):
        self.now = 0.0
        self.llm = FakeLLM()
        self.cache = SemanticCache(self.llm, capacity=2, ttl_seconds=10,
                                   clock=lambda: self.now)

    def test_paraphrase_reuses_answer(self):
        first = self.cache.ask("How can I get a refund for my order?")
        second = self.cache.ask("Please tell me how to obtain a refund for my purchase")
        self.assertFalse(first.cached)
        self.assertTrue(second.cached)
        self.assertEqual(first.answer, second.answer)
        self.assertEqual(1, len(self.llm.calls))

    def test_unrelated_prompt_is_a_miss(self):
        self.cache.ask("refund order")
        self.assertFalse(self.cache.ask("shipping time").cached)
        self.assertEqual(2, len(self.llm.calls))

    def test_different_numbers_do_not_share_answers(self):
        self.cache.ask("price for 2 tickets")
        self.assertFalse(self.cache.ask("price for 3 tickets").cached)
        self.assertTrue(self.cache.ask("cost for 3 tickets").cached)

    def test_negation_does_not_share_answers(self):
        self.cache.ask("Can I cancel my order?")
        self.assertFalse(self.cache.ask("Can I not cancel my order?").cached)

    def test_namespaces_are_isolated(self):
        cache = SemanticCache(self.llm)
        cache.ask("refund order", tenant="a", model="m1", system="brief")
        self.assertFalse(cache.ask("refund order", tenant="b", model="m1", system="brief").cached)
        self.assertFalse(cache.ask("refund order", tenant="a", model="m2", system="brief").cached)
        self.assertFalse(cache.ask("refund order", tenant="a", model="m1", system="detailed").cached)
        self.assertTrue(cache.ask("refund order", tenant="a", model="m1", system="brief").cached)

    def test_entries_expire_without_extending_ttl_on_hits(self):
        self.cache.ask("refund order")
        self.now = 9
        self.assertTrue(self.cache.ask("refund order").cached)
        self.now = 10
        self.assertEqual(0, self.cache.stats().size)
        self.assertFalse(self.cache.ask("refund order").cached)

    def test_least_recently_used_entry_is_evicted(self):
        self.cache.ask("refund order")
        self.cache.ask("shipping time")
        self.assertTrue(self.cache.ask("refund order").cached)
        self.cache.ask("cancel booking")
        self.assertEqual(2, self.cache.stats().size)
        self.assertTrue(self.cache.ask("refund order").cached)
        self.assertFalse(self.cache.ask("shipping time").cached)

    def test_chooses_most_similar_entry(self):
        llm_answers = iter(["first answer", "second answer"])
        table = {
            "query first": {"a": 1.0},
            "query second": {"a": 0.0, "b": 1.0},
            "query": {"a": 0.6, "b": 0.8},
        }
        cache = SemanticCache(lambda _: next(llm_answers), table.__getitem__, threshold=0.5)
        cache.ask("query first")
        cache.ask("query second")
        result = cache.ask("query")
        self.assertTrue(result.cached)
        self.assertEqual("second answer", result.answer)

    def test_model_errors_are_not_cached(self):
        calls = []

        def flaky(prompt):
            calls.append(prompt)
            if len(calls) == 1:
                raise RuntimeError("model unavailable")
            return "recovered"

        cache = SemanticCache(flaky)
        with self.assertRaises(RuntimeError):
            cache.ask("refund order")
        self.assertEqual(0, cache.stats().size)
        self.assertEqual("recovered", cache.ask("refund order").answer)
        self.assertTrue(cache.ask("refund order").cached)

    def test_invalid_prompts_and_settings(self):
        for prompt in ("", "   ", None):
            with self.assertRaises(ValueError):
                self.cache.ask(prompt)
        for options in ({"threshold": 0}, {"threshold": 1.1}, {"capacity": 0}, {"ttl_seconds": 0}):
            with self.assertRaises(ValueError):
                SemanticCache(self.llm, **options)
        self.assertEqual([], self.llm.calls)

    def test_clear_during_model_call_prevents_stale_insertion(self):
        cache = None

        def clearing_llm(prompt):
            cache.clear()
            return "answer"

        cache = SemanticCache(clearing_llm)
        self.assertEqual("answer", cache.ask("refund order").answer)
        self.assertEqual(0, cache.stats().size)

        self.cache.ask("refund order")
        self.cache.clear()
        self.assertFalse(self.cache.ask("refund order").cached)

    def test_zero_vectors_only_match_exact_prompts(self):
        self.assertEqual(0.0, cosine({}, {"a": 1}))
        self.assertEqual({}, local_embed("the please"))
        self.cache.ask("the")
        self.assertTrue(self.cache.ask(" THE ").cached)
        self.assertFalse(self.cache.ask("please").cached)

    def test_rejects_invalid_embeddings(self):
        cache = SemanticCache(self.llm, lambda _: {"x": float("nan")})
        with self.assertRaises(ValueError):
            cache.ask("refund order")
        self.assertEqual([], self.llm.calls)

    def test_statistics(self):
        self.assertEqual(0.0, self.cache.stats().hit_rate)
        self.cache.ask("refund order")
        self.cache.ask("refund order")
        stats = self.cache.stats()
        self.assertEqual((1, 1, 1), (stats.hits, stats.misses, stats.size))
        self.assertEqual(0.5, stats.hit_rate)


if __name__ == "__main__":
    unittest.main()
