"""
Step 4 — KV memory as blocks (paged attention), simulator, no GPU.

Same 12-request trace and continuous scheduler as Step 3. New: the KV pool is
FINITE, and the scheduler can only admit a request if memory says yes.
Two memory policies compete on the same pool:

  contiguous : every request reserves MAX_MODEL_LEN tokens up front, in one piece
  paged      : the pool is BLOCK_TOKENS-sized blocks; a request takes blocks as it
               grows and gives them back when done

If a running row cannot get a block, it is PREEMPTED: blocks freed, back to the
queue, prefill redone later.

Run:  python lab04a_block_sim.py
"""

import random
from dataclasses import dataclass
import matplotlib.pyplot as plt

# ---------------------------------------------------------------- reference card
PARAMS, WEIGHT_B, KV_B_TOKEN = 360e6, 360e6 * 2, 40e3
TFLOPS, BW, OVERHEAD_MS = 60e12, 300e9, 35.0

def trip_ms(tokens_in_trip, context_tokens):
    compute = 2 * PARAMS * tokens_in_trip / TFLOPS * 1000
    memory  = (WEIGHT_B + context_tokens * KV_B_TOKEN) / BW * 1000
    return OVERHEAD_MS + max(compute, memory)

# ---------------------------------------------------------------- knobs
CAP           = 12        # max_num_seqs: big, so MEMORY is the limit this time
POOL_TOKENS   = 4000      # KV pool = 4,000 tokens = 160 MB (tiny on purpose)
MAX_MODEL_LEN = 1024      # what 'contiguous' reserves per request
BLOCK_TOKENS  = 16        # vLLM default block size

@dataclass
class Req:
    id: int; arrival: float; prompt: int; out: int
    ttft: float = None; done: float = None; gen: int = 0
    cached: int = 0        # tokens of KV this request currently holds
    preempted: int = 0

def make_trace(n=12, seed=3):
    random.seed(seed); t, reqs = 0.0, []
    for i in range(n):
        t += random.expovariate(1 / 150)
        reqs.append(Req(i, round(t), random.randint(20, 400), random.randint(10, 120)))
    return reqs

# ---------------------------------------------------------------- two memory managers, same interface
class Contiguous:
    """Reserve MAX_MODEL_LEN per request, whole, up front."""
    name = "contiguous"
    def __init__(self):  self.used = 0
    def can_admit(self, r):  return self.used + MAX_MODEL_LEN <= POOL_TOKENS
    def admit(self, r):      self.used += MAX_MODEL_LEN
    def grow(self, r):       return r.prompt + r.gen <= MAX_MODEL_LEN   # inside the reservation?
    def free(self, r):       self.used -= MAX_MODEL_LEN
    def tokens_used(self):   return self.used
    def tokens_live(self, running): return sum(r.prompt + r.gen for r in running)

class Paged:
    """Pool of BLOCK_TOKENS-sized blocks; take one more block only when the last is full."""
    name = "paged"
    def __init__(self):  self.free_blocks = POOL_TOKENS // BLOCK_TOKENS; self.held = {}
    def blocks_for(self, tokens):  return -(-tokens // BLOCK_TOKENS)        # ceil
    def can_admit(self, r):  return self.blocks_for(r.prompt + 1) <= self.free_blocks
    def admit(self, r):
        n = self.blocks_for(r.prompt + 1); self.held[r.id] = n; self.free_blocks -= n
    def grow(self, r):
        need = self.blocks_for(r.prompt + r.gen + 1)
        if need > self.held[r.id]:
            if self.free_blocks == 0: return False                         # no block left -> preempt
            self.free_blocks -= 1; self.held[r.id] += 1
        return True
    def free(self, r):       self.free_blocks += self.held.pop(r.id)
    def tokens_used(self):   return (POOL_TOKENS // BLOCK_TOKENS - self.free_blocks) * BLOCK_TOKENS
    def tokens_live(self, running): return sum(r.prompt + r.gen for r in running)

# ---------------------------------------------------------------- continuous scheduler, now memory-gated
def run(mem, reqs):
    queue = sorted(reqs, key=lambda r: r.arrival)
    running, now, trips, log = [], 0.0, 0, []        # log: (time, tokens_used, tokens_live, n_running)
    while queue or running:
        new = []
        while queue and len(running) < CAP and queue[0].arrival <= now and mem.can_admit(queue[0]):
            r = queue.pop(0); mem.admit(r); r.cached = 0; r.gen = 0; running.append(r); new.append(r)
        if not running:
            now = queue[0].arrival; continue
        tokens_in = sum(r.prompt for r in new) + (len(running) - len(new))
        context   = sum(r.prompt + r.gen for r in running)
        now += trip_ms(tokens_in, context); trips += 1
        for r in list(running):
            r.gen += 1
            if r in new: r.ttft = r.ttft if r.ttft is not None else now
            if r.gen == r.out:
                r.done = now; mem.free(r); running.remove(r); continue
            if not mem.grow(r):                           # cache full -> preempt this row
                mem.free(r); running.remove(r); r.preempted += 1; r.gen = 0
                queue.insert(0, r)                        # back to the front of the queue
        log.append((now, mem.tokens_used(), mem.tokens_live(running), len(running)))
    return now, trips, log

results = {}
for Mem in (Contiguous, Paged):
    reqs = make_trace(); mem = Mem()
    end, trips, log = run(mem, reqs)
    results[Mem.name] = (reqs, end, trips, log)

# ---------------------------------------------------------------- report
print(f"pool {POOL_TOKENS} tokens | contiguous reserves {MAX_MODEL_LEN}/request -> max {POOL_TOKENS//MAX_MODEL_LEN} concurrent | paged block {BLOCK_TOKENS}\n")
for name, (reqs, end, trips, log) in results.items():
    ttft = sorted(r.ttft - r.arrival for r in reqs); p95 = ttft[int(0.95 * (len(ttft) - 1))]
    lat  = [r.done - r.arrival for r in reqs]
    peak = max(n for _, _, _, n in log)
    waste = 100 * (1 - sum(l for _, _, l, _ in log) / max(1, sum(u for _, u, _, _ in log)))
    pre  = sum(r.preempted for r in reqs)
    print(f"{name:11s} p95 TTFT {p95:6.0f} ms | mean latency {sum(lat)/len(lat):6.0f} ms | makespan {end:6.0f} ms | "
          f"peak concurrent {peak:2d} | reserved-but-unused {waste:3.0f}% | preemptions {pre}")

# the real-L4 number, same arithmetic at full scale
L4_POOL = 20e9 / KV_B_TOKEN
print(f"\non the real L4 (20 GB of KV = {L4_POOL:,.0f} tokens):")
print(f"  contiguous @ max_model_len 2048 -> {L4_POOL/2048:,.0f} concurrent requests, whatever their real length")
print(f"  paged      @ avg context 300    -> {L4_POOL/300:,.0f} concurrent requests (then compute, not memory, is the cap)")

# ---------------------------------------------------------------- plot: memory over time, both policies
fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
for ax, (name, (reqs, end, trips, log)) in zip(axes, results.items()):
    t = [x[0] for x in log]
    ax.fill_between(t, [x[1] for x in log], step="post", alpha=.3, label="reserved (held by requests)")
    ax.step(t, [x[2] for x in log], where="post", label="live (tokens actually in cache)")
    ax.axhline(POOL_TOKENS, ls="--", color="grey", lw=1, label="pool")
    ax.set_title(f"{name}: KV pool use over time"); ax.set_ylabel("tokens"); ax.legend(loc="upper right"); ax.grid(alpha=.3)
axes[1].set_xlabel("ms")
fig.tight_layout(); fig.savefig("lab04a.png", dpi=130)
print("\nwrote lab04a.png")
