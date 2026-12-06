"""
Step 3 — Requests come and go (scheduler simulator, no GPU).

The same 12 requests go through two schedulers. Each trip is priced with the
reference-card formula, so the only thing that differs is WHO rides WHICH trip.

  static     : batch of up to CAP, padded to its longest prompt, runs until its
               longest answer ends; nobody joins or leaves mid-run
  continuous : every trip — finish done rows, admit waiting rows, run a mixed
               prefill+decode trip with no padding

Run:  python lab03a_sched_sim.py
"""

import random
from dataclasses import dataclass, field
import matplotlib.pyplot as plt

# ---------------------------------------------------------------- reference card (SmolLM2-360M on L4)
PARAMS      = 360e6
WEIGHT_B    = PARAMS * 2            # fp16 bytes
KV_B_TOKEN  = 40e3                  # bytes of KV per token
TFLOPS      = 60e12                 # realistic, not peak
BW          = 300e9                 # bytes / s
OVERHEAD_MS = 35.0                  # Python launching kernels, measured

def trip_ms(tokens_in_trip, context_tokens):
    """One forward pass: overhead + max(compute, memory)."""
    compute = 2 * PARAMS * tokens_in_trip / TFLOPS * 1000
    memory  = (WEIGHT_B + context_tokens * KV_B_TOKEN) / BW * 1000
    return OVERHEAD_MS + max(compute, memory)

# ---------------------------------------------------------------- the request trace
CAP = 4
random.seed(3)

@dataclass
class Req:
    id: int
    arrival: float        # ms
    prompt: int           # tokens
    out: int              # tokens to generate (stops here = "EOS")
    ttft: float = None    # ms, absolute time of first token
    done: float = None    # ms, absolute time of last token
    gen: int = 0          # tokens generated so far (sim state)

def make_trace(n=12):
    t, reqs = 0.0, []
    for i in range(n):
        t += random.expovariate(1 / 150)                    # ~one arrival every 150 ms
        reqs.append(Req(i, round(t), random.randint(20, 400), random.randint(10, 120)))
    return reqs

# ---------------------------------------------------------------- scheduler 1: static batching
def run_static(reqs):
    queue, now, row_trips = sorted(reqs, key=lambda r: r.arrival), 0.0, 0
    while queue:
        if queue[0].arrival > now:                          # nothing waiting yet: idle until next arrival
            now = queue[0].arrival
        batch = [r for r in queue if r.arrival <= now][:CAP]
        queue = [r for r in queue if r not in batch]
        B, T = len(batch), max(r.prompt for r in batch)    # padded to the longest prompt

        now += trip_ms(B * T, B * T)                        # prefill, pads included
        for r in batch:
            r.ttft, r.gen = now, 1
        n_decode = max(r.out for r in batch) - 1           # run until the LONGEST answer ends
        for k in range(n_decode):
            now += trip_ms(B, B * (T + k + 1))
            for r in batch:
                r.gen += 1
                if r.gen == r.out and r.done is None:
                    r.done = now
        for r in batch:
            if r.done is None:                              # finished exactly at prefill (out == 1)
                r.done = r.ttft
        row_trips += B * (1 + n_decode)
    return now, row_trips

# ---------------------------------------------------------------- scheduler 2: continuous batching
def run_continuous(reqs):
    queue = sorted(reqs, key=lambda r: r.arrival)
    running, now, row_trips = [], 0.0, 0
    while queue or running:
        # 1. admit while there is a seat and the request has arrived
        new = []
        while queue and len(running) < CAP and queue[0].arrival <= now:
            r = queue.pop(0); running.append(r); new.append(r)
        if not running:                                     # idle: jump to the next arrival
            now = queue[0].arrival
            continue
        # 2. build the trip: new rows bring their whole prompt, old rows bring one token
        tokens_in = sum(r.prompt for r in new) + (len(running) - len(new))
        context   = sum(r.prompt + r.gen for r in running)
        # 3. run it
        now += trip_ms(tokens_in, context)
        row_trips += len(running)
        for r in running:
            r.gen += 1
            if r in new:
                r.ttft = now
            if r.gen == r.out:
                r.done = now
        # 4. finished rows leave; their seat is free next trip
        running = [r for r in running if r.done is None]
    return now, row_trips

# ---------------------------------------------------------------- run both on the same trace
def fresh():
    random.seed(3); return make_trace()

static_reqs, cont_reqs = fresh(), fresh()
static_end, static_rt = run_static(static_reqs)
cont_end,   cont_rt   = run_continuous(cont_reqs)
useful = sum(r.out for r in static_reqs)                   # row-trips that produced a wanted token

def summary(name, reqs, end, rt):
    ttft = sorted(r.ttft - r.arrival for r in reqs)
    lat  = [r.done - r.arrival for r in reqs]
    p95  = ttft[int(0.95 * (len(ttft) - 1))]
    print(f"{name:11s} mean TTFT {sum(ttft)/len(ttft):7.0f} ms | p95 TTFT {p95:7.0f} ms | "
          f"mean latency {sum(lat)/len(lat):7.0f} ms | makespan {end:7.0f} ms | "
          f"{useful*1000/end:5.0f} tok/s | useful row-trips {100*useful/rt:4.0f}%")

print(f"{'id':>3} {'arrive':>7} {'prompt':>6} {'out':>4} | {'TTFT static':>12} {'TTFT cont':>10} | {'latency static':>14} {'latency cont':>12}")
for s, c in zip(static_reqs, cont_reqs):
    print(f"{s.id:>3} {s.arrival:>7.0f} {s.prompt:>6} {s.out:>4} | {s.ttft-s.arrival:>12.0f} {c.ttft-c.arrival:>10.0f} | "
          f"{s.done-s.arrival:>14.0f} {c.done-c.arrival:>12.0f}")
print()
summary("static",     static_reqs, static_end, static_rt)
summary("continuous", cont_reqs,   cont_end,   cont_rt)

# ---------------------------------------------------------------- Gantt: grey = waiting for first token, colour = generating
fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
for ax, reqs, title in [(axes[0], static_reqs, f"static, cap {CAP}"), (axes[1], cont_reqs, f"continuous, cap {CAP}")]:
    for r in reqs:
        ax.barh(r.id, r.ttft - r.arrival, left=r.arrival, color="lightgrey")
        ax.barh(r.id, r.done - r.ttft, left=r.ttft, color="tab:blue")
    ax.set_title(title); ax.set_ylabel("request"); ax.invert_yaxis(); ax.grid(axis="x", alpha=.3)
axes[1].set_xlabel("ms   (grey = waiting for first token, blue = generating)")
fig.tight_layout(); fig.savefig("lab03a.png", dpi=130)
print("\nwrote lab03a.png")
