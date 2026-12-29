import unittest

from extractor import ExtractionError, extract_json, extract_ticket, validate
from fake_llm import FakeLLM


class ExtractJsonTests(unittest.TestCase):
    def test_plain_json(self):
        self.assertEqual(extract_json('{"a": 1}'), {"a": 1})

    def test_markdown_fence(self):
        self.assertEqual(extract_json('```json\n{"a": 1}\n```'), {"a": 1})

    def test_prose_around_json(self):
        self.assertEqual(extract_json('Result: {"a": 1}. Hope that helps!'), {"a": 1})

    def test_no_json(self):
        with self.assertRaises(ValueError):
            extract_json("I cannot help with that")

    def test_broken_json(self):
        with self.assertRaises(ValueError):
            extract_json('{"a": ')


class ValidateTests(unittest.TestCase):
    def test_valid_and_normalised(self):
        result = validate({"customer_name": " Sam ", "category": "Billing", "priority": "LOW"})
        self.assertEqual(result, {"customer_name": "Sam", "category": "billing", "priority": "low"})

    def test_missing_required(self):
        with self.assertRaisesRegex(ValueError, "customer_name"):
            validate({"category": "billing", "priority": "low"})

    def test_wrong_type(self):
        with self.assertRaisesRegex(ValueError, "must be str"):
            validate({"customer_name": 42, "category": "billing", "priority": "low"})

    def test_unknown_priority(self):
        with self.assertRaisesRegex(ValueError, "priority"):
            validate({"customer_name": "Sam", "category": "billing", "priority": "urgent"})


class ExtractTicketTests(unittest.TestCase):
    def test_success_first_try(self):
        llm = FakeLLM(['{"customer_name": "Sam", "category": "billing", "priority": "low"}'])
        self.assertEqual(extract_ticket(llm, "email")["customer_name"], "Sam")
        self.assertEqual(len(llm.prompts), 1)

    def test_repair_retry_includes_error_feedback(self):
        llm = FakeLLM([
            '{"customer_name": "Sam", "category": "billing", "priority": "urgent"}',
            '{"customer_name": "Sam", "category": "billing", "priority": "high"}',
        ])
        result = extract_ticket(llm, "email")
        self.assertEqual(result["priority"], "high")
        self.assertIn("previous answer was invalid", llm.prompts[1])
        self.assertIn("priority", llm.prompts[1])

    def test_gives_up_after_max_attempts(self):
        llm = FakeLLM(["not json", "still not json", "{}"])
        with self.assertRaises(ExtractionError):
            extract_ticket(llm, "email", max_attempts=3)
        self.assertEqual(len(llm.prompts), 3)


if __name__ == "__main__":
    unittest.main()
