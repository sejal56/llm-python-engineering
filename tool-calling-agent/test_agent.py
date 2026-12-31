import json
import unittest

from agent import Agent, AgentStepLimitError, FinalAnswer, Tool, ToolCall
from fake_model import TOOLS, FakeShopModel


class ScriptedModel:
    def __init__(self, replies):
        self.replies = list(replies)
        self.histories = []

    def next_step(self, messages, tools):
        self.histories.append(messages)
        return self.replies.pop(0)


class AgentTests(unittest.TestCase):
    def run_calls(self, calls, tools=TOOLS):
        model = ScriptedModel([calls, FinalAnswer("done")])
        result = Agent(model, tools).run("test")
        return [json.loads(m["content"]) for m in result.messages if m["role"] == "tool"]

    def test_demo_flow_uses_two_dependent_tools(self):
        result = Agent(FakeShopModel(), TOOLS).run("What is the cost of 3 keyboard?")
        self.assertEqual("3 x keyboard costs USD 148.50; in stock.", result.answer)
        self.assertEqual(3, result.model_calls)

    def test_direct_answer_needs_no_tools(self):
        result = Agent(ScriptedModel([FinalAnswer("Hello")]), TOOLS).run("Hi")
        self.assertEqual(1, result.model_calls)
        self.assertEqual("Hello", result.answer)

    def test_multiple_calls_preserve_matching_ids(self):
        model = ScriptedModel([[
            ToolCall("a", "lookup_product", {"product": "mouse"}),
            ToolCall("b", "calculate_total", {"unit_price_cents": 100, "quantity": 2}),
        ], FinalAnswer("done")])
        result = Agent(model, TOOLS).run("test")
        tool_messages = [m for m in result.messages if m["role"] == "tool"]
        self.assertEqual(["a", "b"], [m["tool_call_id"] for m in tool_messages])
        self.assertEqual(0, json.loads(tool_messages[0]["content"])["result"]["stock"])
        self.assertEqual(200, json.loads(tool_messages[1]["content"])["result"])

    def test_unknown_tool_is_reported_to_model(self):
        outputs = self.run_calls([ToolCall("a", "delete_everything", {})])
        self.assertEqual([{"ok": False, "error": "Unknown tool: delete_everything"}], outputs)

    def test_invalid_arguments_never_execute_tool(self):
        executed = []
        tool = Tool("count", "Record a number", {"n": int}, lambda n: executed.append(n))
        outputs = self.run_calls([
            ToolCall("1", "count", {}),
            ToolCall("2", "count", {"n": 1, "extra": 2}),
            ToolCall("3", "count", {"n": True}),
            ToolCall("4", "count", "not an object"),
        ], [tool])
        self.assertTrue(all(not o["ok"] for o in outputs))
        self.assertEqual([], executed)

    def test_model_can_recover_from_tool_error(self):
        model = ScriptedModel([
            ToolCall("1", "lookup_product", {"product": "laptop"}),
            ToolCall("2", "lookup_product", {"product": "monitor"}),
            FinalAnswer("Found monitor"),
        ])
        result = Agent(model, TOOLS).run("Find a product")
        tools = [json.loads(m["content"]) for m in result.messages if m["role"] == "tool"]
        self.assertFalse(tools[0]["ok"])
        self.assertTrue(tools[1]["ok"])
        self.assertEqual("Found monitor", result.answer)

    def test_step_limit_stops_infinite_loop(self):
        class LoopModel:
            calls = 0

            def next_step(self, messages, tools):
                self.calls += 1
                return ToolCall(str(self.calls), "lookup_product", {"product": "mouse"})

        model = LoopModel()
        with self.assertRaises(AgentStepLimitError) as caught:
            Agent(model, TOOLS, max_steps=3).run("loop")
        self.assertEqual(3, model.calls)
        self.assertEqual(3, len([m for m in caught.exception.messages if m["role"] == "tool"]))

    def test_batch_limits_and_duplicate_ids_execute_nothing(self):
        executed = []
        tools = [Tool("noop", "Do nothing", {}, lambda: executed.append(1))]
        for calls in [
            [ToolCall(str(i), "noop", {}) for i in range(3)],
            [ToolCall("same", "noop", {}), ToolCall("same", "noop", {})],
            [],
        ]:
            with self.subTest(calls=calls):
                with self.assertRaises(ValueError):
                    Agent(ScriptedModel([calls]), tools, max_tool_calls=2).run("test")
        self.assertEqual([], executed)

    def test_model_cannot_mutate_host_history(self):
        class MutatingModel:
            def next_step(self, messages, tools):
                messages[1]["content"] = "changed"
                return FinalAnswer("ok")

        result = Agent(MutatingModel(), TOOLS).run("original")
        self.assertEqual("original", result.messages[1]["content"])

    def test_configuration_rejects_duplicates_and_bad_limits(self):
        with self.assertRaises(ValueError):
            Agent(FakeShopModel(), TOOLS + [TOOLS[0]])
        with self.assertRaises(ValueError):
            Agent(FakeShopModel(), TOOLS, max_steps=0)

    def test_unexpected_tool_errors_are_not_hidden(self):
        def broken():
            raise RuntimeError("bug")

        with self.assertRaises(RuntimeError):
            self.run_calls([ToolCall("a", "broken", {})], [Tool("broken", "Broken", {}, broken)])


if __name__ == "__main__":
    unittest.main()
