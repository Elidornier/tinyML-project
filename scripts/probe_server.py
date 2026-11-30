"""Measure a running PEAR/vLLM server: prefill and decode speed, and whether prefix caching hits.

Run it against a server that is already up (cluster/orcd/probe.sbatch starts one for you):
    python scripts/probe_server.py --base-url http://localhost:8000/v1 --model qwen3_8_27b \
        --effort low --effort-key reasoning_effort --workers 4 --out logs/probe/probe.json

What it measures (text only, no images):
  1. Cold prefill: a fresh prompt of N tokens, 1 output token. Prefill tok/s = prompt tokens / time to first token.
  2. Warm prefill: the same prompt with a different last line. Shows whether `cached_tokens` is reported and
     how much of the prompt it covers (should be ~all of it).
  3. Decode: one stream, then --workers streams at once (the final runs use 4 per GPU). Output length is fixed
     with ignore_eos, so the speed doesn't depend on what the model says.
  4. Multi-turn: the model answers, its answer (reasoning in reasoning_content, as our loop writes it back) goes into
     the history, and a new user turn follows. The second call's cached share is what our within-stage
     prefix-cache accounting assumes is high (>90%).
It prints a block to paste under "Findings" in TEAM_PLAN.md and writes everything to --out as JSON.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stagecompact.actions import split_response  # noqa: E402
from stagecompact.clients import OpenAIClient  # noqa: E402
from stagecompact.context_policy import AssistantFormat  # noqa: E402

WORDS = ("robot gripper bowl plate basket drawer cabinet stove mug book caddy soup sauce ketchup butter milk "
         "cream cheese orange juice box table shelf left right front back above below open close lift place "
         "turn move reach grasp release align descend rotate camera wrist view state arm").split()


def filler(n_words: int, rng: random.Random) -> str:
    lines, line = [], []
    for _ in range(n_words):
        line.append(rng.choice(WORDS))
        if len(line) == 16:
            lines.append(" ".join(line))
            line = []
    lines.append(" ".join(line))
    return "\n".join(lines)


class Probe:
    def __init__(self, base_url: str, model: str, effort_key: str, effort: str | None, timeout: float):
        from openai import OpenAI
        self.cli = OpenAI(base_url=base_url, api_key="EMPTY", timeout=timeout)
        self.model = model
        self.ctk = {effort_key: effort} if effort else None

    def call(self, messages, max_tokens: int, ignore_eos: bool = False, effort: bool = False) -> dict:
        """One streamed chat call. Returns token counts, time to first token, decode time and the text."""
        extra = {"ignore_eos": ignore_eos} if ignore_eos else {}
        if ignore_eos:
            extra["min_tokens"] = max_tokens
        if effort and self.ctk:
            extra["chat_template_kwargs"] = self.ctk
        t0 = time.perf_counter()
        t_first = None
        content, reasoning, usage = [], [], None
        stream = self.cli.chat.completions.create(
            model=self.model, messages=messages, max_tokens=max_tokens, temperature=1.0, top_p=0.95,
            stream=True, stream_options={"include_usage": True}, extra_body=extra)
        for ch in stream:
            if ch.usage is not None:
                usage = ch.usage
            if not ch.choices:
                continue
            d = ch.choices[0].delta
            piece_c = getattr(d, "content", None)
            piece_r = getattr(d, "reasoning_content", None) or getattr(d, "reasoning", None)
            if (piece_c or piece_r) and t_first is None:
                t_first = time.perf_counter()
            if piece_c:
                content.append(piece_c)
            if piece_r:
                reasoning.append(piece_r)
        t_end = time.perf_counter()
        t_first = t_first or t_end
        cached = None
        if usage is not None:
            det = getattr(usage, "prompt_tokens_details", None)
            cached = getattr(det, "cached_tokens", None) if det is not None else None
        return dict(prompt_tokens=usage.prompt_tokens if usage else None,
                    completion_tokens=usage.completion_tokens if usage else None,
                    cached_tokens=cached, ttft_s=t_first - t0, decode_s=t_end - t_first, total_s=t_end - t0,
                    content="".join(content), reasoning="".join(reasoning) or None)


def decode_rate(r: dict) -> float | None:
    if not r["completion_tokens"] or r["completion_tokens"] < 2 or r["decode_s"] <= 0:
        return None
    return (r["completion_tokens"] - 1) / r["decode_s"]


def pct(a, b) -> str:
    return "n/a" if a is None or not b else f"{a / b:.1%}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--model", default="qwen3_8_27b")
    ap.add_argument("--effort", default="low", help="effort for the multi-turn test (empty string: none)")
    ap.add_argument("--effort-key", default="reasoning_effort")
    ap.add_argument("--prefill-sizes", default="8000,32000",
                    help="comma-separated approximate prompt lengths in tokens; keep below the server's max length")
    ap.add_argument("--decode-tokens", type=int, default=1024)
    ap.add_argument("--workers", type=int, default=4, help="concurrent streams for the batched decode test")
    ap.add_argument("--multiturn-max-tokens", type=int, default=4096)
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--out", default=None, help="write all measurements here as JSON")
    a = ap.parse_args()

    p = Probe(a.base_url, a.model, a.effort_key, a.effort or None, a.timeout)
    rng = random.Random(0)
    out: dict = {"base_url": a.base_url, "model": a.model, "time": time.strftime("%Y-%m-%d %H:%M:%S")}

    # warm-up: first call after start-up compiles kernels and is not representative
    p.call([{"role": "user", "content": "Say ok."}], max_tokens=8)

    # 1 + 2: prefill, cold then warm
    out["prefill"] = []
    for size in [int(s) for s in a.prefill_sizes.split(",") if s]:
        body = f"[probe {time.time_ns()}]\n" + filler(size, rng)       # unique start, so nothing is cached
        cold = p.call([{"role": "user", "content": body + "\nReply with one word."}], max_tokens=1)
        warm = p.call([{"role": "user", "content": body + "\nNow reply with a different word."}], max_tokens=1)
        row = dict(target=size, cold=cold, warm=warm,
                   cold_prefill_tok_s=cold["prompt_tokens"] / cold["ttft_s"] if cold["prompt_tokens"] else None)
        out["prefill"].append(row)
        print(f"prefill ~{size:>6} tok: cold {cold['prompt_tokens']} tok in {cold['ttft_s']:.2f}s "
              f"({row['cold_prefill_tok_s'] or 0:,.0f} tok/s, cached={cold['cached_tokens']}) | "
              f"warm {warm['ttft_s']:.2f}s, cached={warm['cached_tokens']} "
              f"({pct(warm['cached_tokens'], warm['prompt_tokens'])})", flush=True)

    # 3: decode, single stream then batched
    msgs = [{"role": "user", "content": "Describe a kitchen in detail."}]
    single = p.call(msgs, max_tokens=a.decode_tokens, ignore_eos=True)
    out["decode_single"] = dict(r=single, tok_s=decode_rate(single))
    print(f"decode 1 stream: {decode_rate(single) or 0:.1f} tok/s", flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        t0 = time.perf_counter()
        rs = list(ex.map(lambda i: p.call([{"role": "user", "content": f"Describe kitchen number {i} in detail."}],
                                          max_tokens=a.decode_tokens, ignore_eos=True), range(a.workers)))
        wall = time.perf_counter() - t0
    per = [x for x in (decode_rate(r) for r in rs) if x]
    agg = sum(r["completion_tokens"] or 0 for r in rs) / wall
    out["decode_batched"] = dict(workers=a.workers, per_stream_tok_s=per, aggregate_tok_s=agg, wall_s=wall)
    print(f"decode {a.workers} streams: {statistics.mean(per) if per else 0:.1f} tok/s each, "
          f"{agg:.1f} tok/s total", flush=True)

    # 4: multi-turn through our own client (template kwargs as in the runs), the answer written back exactly as
    # the loop does it: split_response, then the default AssistantFormat (reasoning in reasoning_content)
    client = OpenAIClient(a.base_url, a.model, max_tokens=a.multiturn_max_tokens, timeout=a.timeout,
                          chat_template_kwargs={a.effort_key: a.effort} if a.effort else None)

    def turn(messages) -> dict:
        c = client.chat(messages)
        return dict(prompt_tokens=c.prompt_tokens, completion_tokens=c.completion_tokens,
                    cached_tokens=c.cached_tokens, total_s=c.wall_s, content=c.text, reasoning=c.reasoning)

    sys_msg = {"role": "system", "content": "You control a robot arm. Think, then answer with one short action."}
    u1 = {"role": "user", "content": f"[probe {time.time_ns()}]\n" + filler(2000, rng) +
          "\nThe gripper is 10 cm above the bowl. What next?"}
    t1 = turn([sys_msg, u1])
    r1, rest1 = split_response(t1["content"], t1["reasoning"])
    a1, extra1 = AssistantFormat().render(r1, rest1.strip())
    u2 = {"role": "user", "content": "The gripper is now 2 cm above the bowl. What next?"}
    t2 = turn([sys_msg, u1, {"role": "assistant", "content": a1, **extra1}, u2])
    # If the template keeps past reasoning, turn 2's prompt grows by about all of turn 1's output; if it drops
    # it, it grows by the action text only. Turn 1's prompt + output is the prefix that should be cached.
    prev_total = (t1["prompt_tokens"] or 0) + (t1["completion_tokens"] or 0)
    growth = (t2["prompt_tokens"] or 0) - (t1["prompt_tokens"] or 0)
    out["multiturn"] = dict(turn1=t1, turn2=t2, reasoning_split_by_server=t1["reasoning"] is not None,
                            prompt_growth=growth,
                            growth_vs_turn1_output=growth / t1["completion_tokens"] if t1["completion_tokens"] else None,
                            turn2_cached_share=(t2["cached_tokens"] / t2["prompt_tokens"])
                            if t2["cached_tokens"] is not None and t2["prompt_tokens"] else None,
                            turn2_cached_vs_turn1_total=(t2["cached_tokens"] / prev_total)
                            if t2["cached_tokens"] is not None and prev_total else None)
    print(f"multi-turn: turn 1 prompt={t1['prompt_tokens']} gen={t1['completion_tokens']} | turn 2 "
          f"prompt={t2['prompt_tokens']} (+{growth}) cached={t2['cached_tokens']} "
          f"({pct(t2['cached_tokens'], prev_total)} of turn 1 prompt+output); "
          f"reasoning split by server: {t1['reasoning'] is not None}", flush=True)

    # summary to paste into TEAM_PLAN.md -> Findings
    pf = out["prefill"][-1] if out["prefill"] else None
    mt = out["multiturn"]
    cached_reported = any(r["warm"]["cached_tokens"] is not None for r in out["prefill"])
    print("\n---- paste under Findings in TEAM_PLAN.md ----")
    print(f"- {time.strftime('%Y-%m-%d')}, Person 1: server probe ({a.model}, {a.base_url})")
    if pf:
        print(f"  - prefill (cold, ~{pf['cold']['prompt_tokens']} tok): {pf['cold_prefill_tok_s'] or 0:,.0f} tok/s")
    print(f"  - decode: {out['decode_single']['tok_s'] or 0:.1f} tok/s single stream; "
          f"{out['decode_batched']['aggregate_tok_s']:.1f} tok/s total over {a.workers} streams")
    print(f"  - cached_tokens reported: {'yes' if cached_reported else 'NO'}; warm repeat of the same prompt: "
          f"{pct(pf['warm']['cached_tokens'], pf['warm']['prompt_tokens']) if pf else 'n/a'} cached")
    g = mt["growth_vs_turn1_output"]
    print(f"  - multi-turn (own reasoning written back in reasoning_content): turn 2 cached "
          f"{pct(t2['cached_tokens'], prev_total)} of turn 1 prompt+output; prompt grew by "
          f"{'n/a' if g is None else f'{g:.0%}'} of turn 1's output; server splits reasoning: "
          f"{mt['reasoning_split_by_server']}")
    if not cached_reported:
        print("  WARNING: no cached_tokens in usage. Is vLLM running with --enable-prompt-tokens-details?")
    if g is not None and g < 0.8:
        print("  WARNING: turn 2's prompt grew by much less than turn 1's output, so past reasoning is not reaching the\n"
              "  prompt. Then full_history is really drop_reasoning: do not open gate 1 (see check_server_prompt.py).")
    elif mt["turn2_cached_vs_turn1_total"] is not None and mt["turn2_cached_vs_turn1_total"] < 0.9:
        print("  WARNING: under 90% of turn 1's prompt+output was cached on turn 2, so re-rendering the past turn does\n"
              "  not reproduce the generated tokens. Our within-stage cache accounting assumes it does.")

    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=2))
        print(f"\nwrote {a.out}")


if __name__ == "__main__":
    sys.exit(main())
