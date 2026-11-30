"""Person 1, once the vLLM server is up: does past reasoning reach the rendered prompt?

PEAR's chat template only keeps past reasoning that arrives in message["reasoning_content"]
(with preserve_thinking true). Some vLLM versions rename or drop that field on *input* messages.
If they do, full_history would silently become drop_reasoning. This sends the same two-turn
conversation with and without 2000 words of past reasoning and compares prompt_tokens.

    python scripts/check_server_prompt.py --base-url http://localhost:8000/v1 --model qwen3_8_27b
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stagecompact.clients import OpenAIClient  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--base-url", default="http://localhost:8000/v1")
ap.add_argument("--model", default="qwen3_8_27b")
a = ap.parse_args()

client = OpenAIClient(a.base_url, a.model, chat_template_kwargs={"reasoning_effort": "low"})
action = '```json\n{"arm": {"x": 0, "y": 0, "z": 0, "roll": 0, "pitch": 0, "yaw": 0}, "gripper": {"width": 0}}\n```'
reasoning = "word " * 2000


def prompt_tokens(extra: dict) -> int:
    msgs = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "obs1"},
            {"role": "assistant", "content": action, **extra}, {"role": "user", "content": "obs2"}]
    return client.chat(msgs, max_tokens=1).prompt_tokens


without = prompt_tokens({})
results = {key: prompt_tokens({key: reasoning}) - without for key in ("reasoning_content", "reasoning")}
print(f"prompt tokens without past reasoning: {without}")
for key, gain in results.items():
    print(f"  with it in message[{key!r}]: +{gain} tokens -> {'KEPT' if gain > 1500 else 'DROPPED'}")
if results["reasoning_content"] > 1500:
    print("OK: full_history really carries past reasoning (AssistantFormat mode 'field').")
else:
    print("PROBLEM: this server drops reasoning_content on input, so full_history == drop_reasoning.\n"
          "Do not open gate 1. Fix: upgrade/downgrade vLLM, or render prompts ourselves for /v1/completions.")
    sys.exit(1)
