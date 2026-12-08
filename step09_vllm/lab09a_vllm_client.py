"""
Step 9 — Meet the real engine (vLLM).

A small load client for a running vLLM server. Sends N concurrent streaming
requests, measures TTFT and TPOT per request from the stream itself, then
scrapes the server's /metrics for the engine's own view: queue depth, KV cache
usage, preemptions.

Start the server first (separate terminal, see the Step 9 page), e.g.:
  vllm serve HuggingFaceTB/SmolLM2-360M-Instruct --port 8000 --max-model-len 2048

Run:  python lab09a_vllm_client.py --concurrency 8
      python lab09a_vllm_client.py --concurrency 32 --max-tokens 128
"""

import argparse, json, re, threading, time
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://localhost:8000")
ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-360M-Instruct")
ap.add_argument("--concurrency", type=int, default=8)
ap.add_argument("--max-tokens", type=int, default=64)
ap.add_argument("--rounds", type=int, default=3)
args = ap.parse_args()

PROMPTS = [
    "Explain in simple words why the sky is blue.",
    "Write a short paragraph about the history of the bicycle.",
    "List the steps to make a cup of tea.",
    "Describe what a hard hat is for, on a construction site.",
]


def one_request(i, out):
    """Stream one chat completion; record TTFT and per-token gaps."""
    body = json.dumps({
        "model": args.model,
        "messages": [{"role": "user", "content": PROMPTS[i % len(PROMPTS)]}],
        "max_tokens": args.max_tokens, "temperature": 0, "stream": True,
    }).encode()
    req = urllib.request.Request(f"{args.url}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter(); first = None; n = 0; last = t0
    with urllib.request.urlopen(req) as r:
        for line in r:
            if not line.startswith(b"data:") or b"[DONE]" in line: continue
            chunk = json.loads(line[5:])
            if chunk["choices"][0]["delta"].get("content"):
                now = time.perf_counter()
                if first is None: first = now
                n += 1; last = now
    out[i] = dict(ttft=(first - t0) * 1000 if first else None,
                  tpot=((last - first) / max(1, n - 1)) * 1000 if n > 1 else None,
                  tokens=n, total=(last - t0) * 1000)


def metrics():
    """Pull the handful of gauges/counters we learned to read in Step 3."""
    txt = urllib.request.urlopen(f"{args.url}/metrics").read().decode()
    want = ["num_requests_running", "num_requests_waiting", "gpu_cache_usage_perc",
            "num_preemptions_total", "prefix_cache_hits_total", "prefix_cache_queries_total"]
    found = {}
    for w in want:
        m = re.search(rf"^vllm:{w}(?:\{{[^}}]*\}})?\s+([0-9.e+-]+)", txt, re.M)
        if m: found[w] = float(m.group(1))
    return found


# warm-up: one request so graphs/caches are hot
one_request(0, {})

print(f"vLLM @ {args.url} | model {args.model.split('/')[-1]} | concurrency {args.concurrency} | max_tokens {args.max_tokens}\n")
all_rows = []
for rnd in range(args.rounds):
    out = {}
    th = [threading.Thread(target=one_request, args=(i, out)) for i in range(args.concurrency)]
    t0 = time.perf_counter()
    for t in th: t.start()
    for t in th: t.join()
    wall = time.perf_counter() - t0
    rows = [out[i] for i in range(args.concurrency) if out[i]["tpot"] is not None]
    toks = sum(r["tokens"] for r in out.values())
    ttft = sorted(r["ttft"] for r in rows); tpot = sorted(r["tpot"] for r in rows)
    p = lambda xs, q: xs[min(len(xs) - 1, int(q * (len(xs) - 1)))]
    print(f"round {rnd+1}: TTFT p50 {p(ttft,.5):6.1f} ms  p95 {p(ttft,.95):6.1f} | "
          f"TPOT p50 {p(tpot,.5):5.2f} ms  p95 {p(tpot,.95):5.2f} | "
          f"{toks/wall:7.0f} tok/s | mid-run metrics {metrics()}")
    all_rows += rows

tpot = sorted(r["tpot"] for r in all_rows)
print(f"\noverall TPOT p50 {tpot[len(tpot)//2]:.2f} ms  →  one decode trip ≈ {tpot[len(tpot)//2]:.2f} ms "
      f"at ~{args.concurrency} rows")
print("compare: Step 2 eager B=8 ≈ 42 ms · Step 6 hand graph B=8 = 6.85 ms · memory floor 2.95 ms")
print("\nfinal metrics:", metrics())
