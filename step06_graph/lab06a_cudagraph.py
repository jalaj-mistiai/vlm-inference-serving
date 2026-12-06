"""
Step 6 — Killing the 35 ms (CUDA graphs).

Three ways to run the SAME decode trip, timed:
  A eager          : Python issues ~400 kernel launches per trip (what we have had since Step 1)
  B torch.compile  : the graph is captured and fused; fewer, bigger kernels
  C CUDA graph     : the whole trip is RECORDED once, then replayed with ONE launch

Everything else is identical — same model, same cache, same tokens. Only the way the
work reaches the GPU changes.

Run:  python lab06a_cudagraph.py
"""

import time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL = "HuggingFaceTB/SmolLM2-360M-Instruct"
TRIPS = 50
CTX   = 512          # pretend context length: the cache we decode against
BATCH = 8            # rows in the trip

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16).cuda().eval()
cfg = model.config
LAYERS   = cfg.num_hidden_layers
KV_HEADS = cfg.num_key_value_heads
HEAD_DIM = cfg.hidden_size // cfg.num_attention_heads
print(f"{MODEL.split('/')[-1]} on {torch.cuda.get_device_name()} | B={BATCH} ctx={CTX}")

def now_ms():
    torch.cuda.synchronize(); return time.perf_counter() * 1000

def fresh_cache():
    """A static KV cache of fixed shape — required for CUDA graphs, fine for the others."""
    from transformers import StaticCache
    return StaticCache(config=cfg, max_batch_size=BATCH, max_cache_len=CTX + TRIPS + 8,
                       device="cuda", dtype=torch.float16)

def prime(cache):
    """Fill the cache with CTX tokens so every trip decodes against a realistic context."""
    ids = torch.randint(0, cfg.vocab_size, (BATCH, CTX), device="cuda")
    pos = torch.arange(CTX, device="cuda").unsqueeze(0).expand(BATCH, -1)
    with torch.no_grad():
        model(ids, past_key_values=cache, cache_position=pos, use_cache=True)
    return cache

# ---------------------------------------------------------------- A: eager
@torch.no_grad()
def run_eager():
    cache = prime(fresh_cache())
    nxt = torch.randint(0, cfg.vocab_size, (BATCH, 1), device="cuda")
    times = []
    for t in range(TRIPS):
        pos = torch.tensor([CTX + t], device="cuda")
        t0 = now_ms()
        out = model(nxt, past_key_values=cache, cache_position=pos, use_cache=True)
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
        times.append(now_ms() - t0)
    return times

# ---------------------------------------------------------------- B: torch.compile
@torch.no_grad()
def run_compiled():
    compiled = torch.compile(model, mode="reduce-overhead", fullgraph=True)
    cache = prime(fresh_cache())
    nxt = torch.randint(0, cfg.vocab_size, (BATCH, 1), device="cuda")
    for t in range(5):                                   # warm-up: compilation happens here
        pos = torch.tensor([CTX + t], device="cuda")
        out = compiled(nxt, past_key_values=cache, cache_position=pos, use_cache=True)
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
    times = []
    for t in range(5, TRIPS + 5):
        pos = torch.tensor([CTX + t], device="cuda")
        t0 = now_ms()
        out = compiled(nxt, past_key_values=cache, cache_position=pos, use_cache=True)
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
        times.append(now_ms() - t0)
    return times

# ---------------------------------------------------------------- C: hand-captured CUDA graph
@torch.no_grad()
def run_cudagraph():
    cache = prime(fresh_cache())
    # static input buffers: the graph replays the SAME memory addresses every time
    static_ids = torch.randint(0, cfg.vocab_size, (BATCH, 1), device="cuda")
    static_pos = torch.tensor([CTX], device="cuda")

    s = torch.cuda.Stream()                              # warm-up on a side stream before capture
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            model(static_ids, past_key_values=cache, cache_position=static_pos, use_cache=True)
    torch.cuda.current_stream().wait_stream(s)

    graph = torch.cuda.CUDAGraph()                       # RECORD the whole trip once
    with torch.cuda.graph(graph):
        static_out = model(static_ids, past_key_values=cache,
                           cache_position=static_pos, use_cache=True)

    times = []
    for t in range(TRIPS):
        static_pos.copy_(torch.tensor([CTX + t], device="cuda"))   # update inputs in place
        t0 = now_ms()
        graph.replay()                                   # ONE launch for the whole trip
        nxt = static_out.logits[:, -1].argmax(-1, keepdim=True)
        times.append(now_ms() - t0)
        static_ids.copy_(nxt)
    return times

# ---------------------------------------------------------------- report
def report(name, times):
    times = sorted(times)
    mid = times[len(times) // 2]
    print(f"{name:16s} median {mid:6.2f} ms/trip | min {times[0]:6.2f} | max {times[-1]:6.2f} "
          f"| decode throughput {BATCH * 1000 / mid:7.0f} tok/s")
    return mid

print()
eager_ms = report("A eager", run_eager())
try:
    comp_ms = report("B torch.compile", run_compiled())
except Exception as e:
    comp_ms = None; print(f"B torch.compile   skipped: {type(e).__name__}: {str(e)[:90]}")
graph_ms = report("C CUDA graph", run_cudagraph())

print(f"\nspeed-up vs eager: "
      + (f"compile {eager_ms/comp_ms:4.1f}x | " if comp_ms else "")
      + f"CUDA graph {eager_ms/graph_ms:4.1f}x")
weights_ms = (360e6 * 2) / 300e9 * 1000
kv_ms      = (BATCH * CTX * 40e3) / 300e9 * 1000
print(f"memory floor for this trip: weights {weights_ms:.2f} ms + KV {kv_ms:.2f} ms = {weights_ms+kv_ms:.2f} ms")
print("that floor is what remains once Python is out of the way — the GPU's own work.")
