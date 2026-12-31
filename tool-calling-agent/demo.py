"""Run: python3 demo.py"""
from agent import Agent
from fake_model import TOOLS, FakeShopModel

agent = Agent(FakeShopModel(), TOOLS)

for i, question in enumerate([
    "What is the cost of 3 keyboard?",
    "What is the cost of 2 mouse?",
    "What is the cost of 1 laptop?",
]):
    result = agent.run(question)
    print(f"Question: {question}")
    if i == 0:
        for message in result.messages[2:]:
            if message["role"] == "tool":
                print(f"  tool {message['name']} [{message['tool_call_id']}] -> {message['content']}")
            elif "tool_calls" in message:
                for call in message["tool_calls"]:
                    print(f"  model calls {call['name']}({call['arguments']})")
    print(f"Answer ({result.model_calls} model calls): {result.answer}")
    print()
