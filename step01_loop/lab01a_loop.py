"""
Step 1 — The loop is the engine.

Two hand-written greedy generation loops on a tiny model:
  loop_naive   : feeds the WHOLE sequence into the model on every trip
  loop_cached  : feeds the prompt once (prefill), then ONE token per trip (decode)

Both must produce the same tokens. Only the time per trip should differ.
Run:  python lab01a_loop.py
"""

import csv
import time
import torch
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL = "HuggingFaceTB/SmolLM2-360M-Instruct"
NEW_TOKENS = 128

# ---------------------------------------------------------------- the model
# One pure function: ids in -> scores for the next token out. Nothing else.
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16).cuda().eval()

prompt = "Explain in simple words why the sky is blue and why sunsets look red. Keep it short."
prompt_ids = tok(prompt, return_tensors="pt").input_ids.cuda()   # shape [1, P]
print("prompt tokens:", prompt_ids.shape[1])


def now_ms():
    """Wall clock AFTER the GPU has finished everything queued so far."""
    torch.cuda.synchronize()
    return time.perf_counter() * 1000


# ---------------------------------------------------------------- loop A: naive
@torch.no_grad()
def loop_naive():
    seq = prompt_ids                      # the engine's only state: the token list
    tokens, times = [], []
    for trip in range(NEW_TOKENS):
        t0 = now_ms()
        logits = model(seq, use_cache=False).logits   # full forward pass over ALL of seq
        nxt = logits[0, -1].argmax()                  # greedy: best score at the last position
        t1 = now_ms()

        seq = torch.cat([seq, nxt.view(1, 1)], dim=1) # append, go again
        tokens.append(nxt.item())
        times.append(t1 - t0)
    return tokens, times


# ---------------------------------------------------------------- loop B: cached
@torch.no_grad()
def loop_cached():
    tokens, times = [], []

    # --- trip 0: PREFILL. Same forward pass as naive trip 0, but we KEEP the K/V.
    t0 = now_ms()
    out = model(prompt_ids, use_cache=True)
    kv = out.past_key_values                          # <- the engine's memory
    nxt = out.logits[0, -1].argmax()
    t1 = now_ms()
    tokens.append(nxt.item())
    times.append(t1 - t0)

    # --- trips 1..N-1: DECODE. One new token in, cache does the remembering.
    for trip in range(NEW_TOKENS - 1):
        t0 = now_ms()
        out = model(nxt.view(1, 1), past_key_values=kv, use_cache=True)
        kv = out.past_key_values                      # cache grew by one token
        nxt = out.logits[0, -1].argmax()
        t1 = now_ms()
        tokens.append(nxt.item())
        times.append(t1 - t0)
    return tokens, times


# ---------------------------------------------------------------- run
with torch.no_grad():
    model(prompt_ids)                                 # warm-up, not timed

tok_a, ms_a = loop_naive()
tok_b, ms_b = loop_cached()

# same tokens?
same = sum(1 for a, b in zip(tok_a, tok_b) if a == b)
print(f"identical tokens: {same}/{NEW_TOKENS}")
if same != NEW_TOKENS:
    first = next(i for i, (a, b) in enumerate(zip(tok_a, tok_b)) if a != b)
    print(f"  first difference at trip {first}  (fp16 drift — note it, we discuss it later)")
print("\nnaive :", tok.decode(tok_a))
print("\ncached:", tok.decode(tok_b))

print(f"\nnaive  trip 1 {ms_a[0]:6.1f} ms   trip {NEW_TOKENS} {ms_a[-1]:6.1f} ms")
print(f"cached trip 1 {ms_b[0]:6.1f} ms   trip {NEW_TOKENS} {ms_b[-1]:6.1f} ms   (trip 1 = prefill)")

# ---------------------------------------------------------------- save
with open("lab01a.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["trip", "ms_naive", "ms_cached"])
    for i, (a, b) in enumerate(zip(ms_a, ms_b), start=1):
        w.writerow([i, f"{a:.3f}", f"{b:.3f}"])

plt.figure(figsize=(8, 4))
plt.plot(range(1, NEW_TOKENS + 1), ms_a, label="naive (whole sequence each trip)")
plt.plot(range(1, NEW_TOKENS + 1), ms_b, label="cached (prefill, then 1 token)")
plt.xlabel("trip"); plt.ylabel("ms per trip"); plt.legend(); plt.grid(alpha=.3)
plt.title(f"{MODEL.split('/')[-1]} on {torch.cuda.get_device_name()}")
plt.tight_layout(); plt.savefig("lab01a.png", dpi=130)
print("\nwrote lab01a.csv and lab01a.png")
