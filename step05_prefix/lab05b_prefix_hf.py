"""
Step 5 — Prefix caching, measured on the L4 with plain HuggingFace.

One long system prompt (~6,000 tokens) shared by 8 different questions.
  A: no reuse  — every request prefills system prompt + question from scratch
  B: reuse     — prefill the system prompt ONCE, keep its KV, and for each request
                 copy that cache and prefill only the question tokens

TTFT is what we time: the prefill trip that produces the first output token.
Run:  python lab05b_prefix_hf.py
"""

import copy
import time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL = "HuggingFaceTB/SmolLM2-360M-Instruct"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16).cuda().eval()

def now_ms():
    torch.cuda.synchronize(); return time.perf_counter() * 1000

# a long "site safety manual" as the shared system prompt (~6,000 tokens)
manual = ("Site safety manual, section {i}: workers in zone {i} must wear a hard hat, a high-visibility vest and "
          "eye protection at all times. Handrails are mandatory on every staircase and elevated walkway. "
          "Mobile phones are not to be used while walking near conveyor belts or moving vehicles. ")
system = "".join(manual.format(i=i) for i in range(1, 200))
questions = [
    "Is a hard hat required in zone 12?", "What must be used on staircases?", "Can I text while walking near a conveyor?",
    "Which zone requires eye protection?", "Summarise the vest rule in one line.", "What is mandatory on walkways?",
    "Are phones allowed near vehicles?", "Name three required items of PPE.",
]

sys_ids = tok(system, return_tensors="pt").input_ids.cuda()
print("system prompt tokens:", sys_ids.shape[1])

@torch.no_grad()
def ttft_no_reuse(q):
    ids = torch.cat([sys_ids, tok(q, return_tensors="pt").input_ids.cuda()], dim=1)
    t0 = now_ms()
    out = model(ids, use_cache=True)                      # prefill everything
    tokn = out.logits[0, -1].argmax()
    return now_ms() - t0, ids.shape[1], tokn

@torch.no_grad()
def build_prefix_cache():
    out = model(sys_ids, use_cache=True)                  # prefill the system prompt once
    return out.past_key_values

@torch.no_grad()
def ttft_reuse(q, prefix_cache):
    q_ids = tok(q, return_tensors="pt").input_ids.cuda()
    cache = copy.deepcopy(prefix_cache)                   # private copy: this request will append to it
    t0 = now_ms()
    out = model(q_ids, past_key_values=cache, use_cache=True)   # prefill ONLY the question
    tokn = out.logits[0, -1].argmax()
    return now_ms() - t0, q_ids.shape[1], tokn

# warm-up
with torch.no_grad():
    model(sys_ids[:, :64], use_cache=True)

print(f"\n{'question':>42} | {'A: tokens prefilled':>20} {'A TTFT ms':>10} | {'B: tokens prefilled':>20} {'B TTFT ms':>10} | same first token?")
prefix_cache = build_prefix_cache()
a_total = b_total = 0
for q in questions:
    a_ms, a_tok, a_first = ttft_no_reuse(q)
    b_ms, b_tok, b_first = ttft_reuse(q, prefix_cache)
    a_total += a_ms; b_total += b_ms
    print(f"{q:>42} | {a_tok:>20} {a_ms:>10.1f} | {b_tok:>20} {b_ms:>10.1f} | {'yes' if a_first == b_first else 'NO'}")
print(f"\nmean TTFT   A (no reuse) {a_total/len(questions):6.1f} ms   B (reuse) {b_total/len(questions):6.1f} ms   "
      f"speed-up {a_total/b_total:4.1f}x")
print("(the one-off cost of building the prefix cache is paid once, then shared by every request)")
