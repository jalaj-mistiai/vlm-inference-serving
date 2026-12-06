"""
Step 5 — Prefix caching (simulator, no GPU).

Same 12 requests, same paged continuous scheduler as Step 4. New: every prompt now
starts with the SAME 256-token system prompt, then its own tokens.

  sharing off : every request prefills all its tokens and holds all its blocks
  sharing on  : the 16 blocks of the shared prefix are computed ONCE, kept in a
                hash table, and every later request points at them (ref count)

Run:  python lab05a_prefix_sim.py
"""

import random
from dataclasses import dataclass

PARAMS, WEIGHT_B, KV_B_TOKEN = 360e6, 360e6 * 2, 40e3
TFLOPS, BW, OVERHEAD_MS = 60e12, 300e9, 35.0
def trip_ms(tokens_in_trip, context_tokens):
    compute = 2 * PARAMS * tokens_in_trip / TFLOPS * 1000
    memory  = (WEIGHT_B + context_tokens * KV_B_TOKEN) / BW * 1000
    return OVERHEAD_MS + max(compute, memory)

CAP, POOL_TOKENS, BLOCK = 12, 4000, 16
PREFIX = 256                                   # shared system prompt, 16 whole blocks

@dataclass
class Req:
    id: int; arrival: float; own: int; out: int
    ttft: float = None; done: float = None; gen: int = 0
    @property
    def prompt(self): return PREFIX + self.own

def make_trace(n=12, seed=3):
    random.seed(seed); t, reqs = 0.0, []
    for i in range(n):
        t += random.expovariate(1 / 150)
        reqs.append(Req(i, round(t), random.randint(20, 400), random.randint(10, 120)))
    return reqs

class Paged:
    def __init__(self, sharing):
        self.sharing = sharing
        self.free = POOL_TOKENS // BLOCK
        self.held = {}                          # req id -> private blocks
        self.prefix_blocks = 0                  # shared blocks allocated (0 or 16)
        self.prefix_refs = 0                    # how many running requests point at them
        self.prefill_tokens = 0                 # tokens actually computed in prefill
    def blocks(self, tokens): return -(-tokens // BLOCK)
    def need_private(self, r, ctx):             # blocks this request needs beyond the shared prefix
        return self.blocks(ctx) - (PREFIX // BLOCK if self.sharing else 0)
    def can_admit(self, r):
        need = self.need_private(r, r.prompt + 1)
        if self.sharing and self.prefix_blocks == 0: need += PREFIX // BLOCK   # first user pays for it
        return need <= self.free
    def admit(self, r):
        if self.sharing:
            if self.prefix_blocks == 0:                                  # cache miss: compute prefix once
                self.prefix_blocks = PREFIX // BLOCK; self.free -= self.prefix_blocks
                tokens_to_compute = r.prompt
            else:                                                        # cache hit: skip the prefix
                tokens_to_compute = r.own
            self.prefix_refs += 1
        else:
            tokens_to_compute = r.prompt
        n = self.need_private(r, r.prompt + 1); self.held[r.id] = n; self.free -= n
        self.prefill_tokens += tokens_to_compute
        return tokens_to_compute
    def grow(self, r):
        need = self.need_private(r, r.prompt + r.gen + 1)
        if need > self.held[r.id]:
            if self.free == 0: return False
            self.free -= 1; self.held[r.id] += 1
        return True
    def free_req(self, r):
        self.free += self.held.pop(r.id)
        if self.sharing: self.prefix_refs -= 1  # prefix blocks stay cached (ref 0 = evictable, not freed)
    def used_tokens(self): return (POOL_TOKENS // BLOCK - self.free) * BLOCK

def run(mem, reqs):
    queue = sorted(reqs, key=lambda r: r.arrival)
    running, now, peak = [], 0.0, 0
    while queue or running:
        new, tokens_in = [], 0
        while queue and len(running) < CAP and queue[0].arrival <= now and mem.can_admit(queue[0]):
            r = queue.pop(0); tokens_in += mem.admit(r); running.append(r); new.append(r)
        if not running:
            now = queue[0].arrival; continue
        tokens_in += len(running) - len(new)
        context = sum(r.prompt + r.gen for r in running)
        now += trip_ms(tokens_in, context)
        peak = max(peak, mem.used_tokens())
        for r in list(running):
            r.gen += 1
            if r in new: r.ttft = now
            if r.gen == r.out:
                r.done = now; mem.free_req(r); running.remove(r); continue
            if not mem.grow(r):
                mem.free_req(r); running.remove(r); r.gen = 0; queue.insert(0, r)
    return now, peak

print(f"12 requests, each = {PREFIX}-token shared prefix + 20..400 own tokens, pool {POOL_TOKENS} tokens\n")
for sharing in (False, True):
    reqs = make_trace(); mem = Paged(sharing)
    end, peak = run(mem, reqs)
    ttft = sorted(r.ttft - r.arrival for r in reqs); p95 = ttft[int(0.95 * (len(ttft) - 1))]
    total_prompt = sum(r.prompt for r in reqs)
    print(f"sharing {'on ' if sharing else 'off'} | prefill tokens computed {mem.prefill_tokens:5d} of {total_prompt:5d} "
          f"({100*mem.prefill_tokens/total_prompt:3.0f}%) | mean TTFT {sum(ttft)/len(ttft):5.0f} ms | p95 TTFT {p95:5.0f} ms "
          f"| makespan {end:5.0f} ms | peak pool use {peak:4d} tokens")

print("\nhit rate = requests that found the prefix already cached: 11 of 12 (the first one pays).")
print("vLLM reports this as prefix cache hit rate; for a fixed system prompt it sits near 100% after warm-up.")
