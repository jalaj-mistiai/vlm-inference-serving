"""
Step 8 — Guess, then check (speculative decoding).

A small DRAFT model guesses K tokens one at a time. The big TARGET model then checks
all K guesses in ONE forward pass and keeps the longest correct prefix, plus one
token of its own. Greedy everywhere, so the output is IDENTICAL to the target
decoding alone — the only thing that changes is how many target trips it takes.

We measure the thing that decides everything: the ACCEPTANCE RATE.
Run:  python lab08a_specdec.py
"""

import time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

TARGET = "HuggingFaceTB/SmolLM2-360M-Instruct"
DRAFT  = "HuggingFaceTB/SmolLM2-135M-Instruct"     # same tokenizer family
K      = 4                                          # tokens the draft guesses per round
NEW    = 128

tok    = AutoTokenizer.from_pretrained(TARGET)
target = AutoModelForCausalLM.from_pretrained(TARGET, dtype=torch.float16).cuda().eval()
draft  = AutoModelForCausalLM.from_pretrained(DRAFT,  dtype=torch.float16).cuda().eval()
EOS    = tok.eos_token_id

PROMPTS = [
    "Explain in simple words why the sky is blue.",
    "Write a short paragraph about the history of the bicycle.",
    "List the steps to make a cup of tea.",
    "Describe what a hard hat is for, on a construction site.",
]


def now_ms():
    torch.cuda.synchronize(); return time.perf_counter() * 1000


def chat(p):
    return tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                   add_generation_prompt=True)


# ---------------------------------------------------------------- A: target alone, plain greedy
@torch.no_grad()
def plain(ids):
    seq, trips = ids, 0
    t0 = now_ms()
    for _ in range(NEW):
        nxt = target(seq, use_cache=False).logits[0, -1].argmax()
        trips += 1
        seq = torch.cat([seq, nxt.view(1, 1)], 1)
        if nxt.item() == EOS: break
    return seq[0, ids.shape[1]:].tolist(), trips, now_ms() - t0


# ---------------------------------------------------------------- B: speculative, greedy
@torch.no_grad()
def speculative(ids):
    seq = ids
    target_trips = draft_trips = 0
    proposed = accepted = 0
    t0 = now_ms()
    while seq.shape[1] - ids.shape[1] < NEW:
        # 1. DRAFT: guess K tokens, one trip each on the small model
        d = seq
        guesses = []
        for _ in range(K):
            g = draft(d, use_cache=False).logits[0, -1].argmax()
            draft_trips += 1
            guesses.append(g)
            d = torch.cat([d, g.view(1, 1)], 1)
        guesses = torch.stack(guesses)                       # [K]

        # 2. VERIFY: one target trip over prompt + all K guesses
        logits = target(d, use_cache=False).logits[0]        # [len, vocab]
        target_trips += 1
        # the target's own choice at each guessed position:
        # position -K-1 predicts guess 0, -K predicts guess 1, ... -2 predicts guess K-1, -1 predicts the token after
        checks = logits[-K - 1:].argmax(-1)                  # [K+1]

        # 3. ACCEPT the longest prefix where target agrees with draft
        n_ok = 0
        for i in range(K):
            if checks[i].item() == guesses[i].item(): n_ok += 1
            else: break
        proposed += K; accepted += n_ok

        # keep n_ok accepted guesses, then the target's own token at the first disagreement
        # (or, if all K matched, the target's token after them) — this is the free "+1"
        keep = torch.cat([guesses[:n_ok], checks[n_ok].view(1)])
        seq = torch.cat([seq, keep.view(1, -1)], 1)
        if EOS in keep.tolist(): break
    gen = seq[0, ids.shape[1]:].tolist()
    if EOS in gen: gen = gen[:gen.index(EOS) + 1]
    return gen[:NEW], target_trips, draft_trips, accepted / max(1, proposed), now_ms() - t0


# ---------------------------------------------------------------- run
with torch.no_grad():                                         # warm-up
    w = tok(chat(PROMPTS[0]), return_tensors="pt").input_ids.cuda()
    target(w); draft(w)

print(f"target {TARGET.split('/')[-1]} | draft {DRAFT.split('/')[-1]} | K={K} | {NEW} new tokens\n")
print(f"{'prompt':34s} {'plain trips':>11} {'spec target trips':>17} {'draft trips':>11} {'accept':>7} {'tok/target-trip':>15} {'same?':>6}")
tot = dict(plain_t=0, spec_t=0, plain_ms=0, spec_ms=0, acc=[], gen=0)
for p in PROMPTS:
    ids = tok(chat(p), return_tensors="pt").input_ids.cuda()
    a_gen, a_trips, a_ms = plain(ids)
    b_gen, b_trips, b_draft, acc, b_ms = speculative(ids)
    n = min(len(a_gen), len(b_gen))
    same = a_gen[:n] == b_gen[:n]
    print(f"{p[:34]:34s} {a_trips:>11} {b_trips:>17} {b_draft:>11} {acc:>7.0%} {len(b_gen)/b_trips:>15.2f} {'yes' if same else 'NO':>6}")
    tot["plain_t"] += a_trips; tot["spec_t"] += b_trips
    tot["plain_ms"] += a_ms;   tot["spec_ms"] += b_ms; tot["acc"].append(acc); tot["gen"] += len(b_gen)

acc = sum(tot["acc"]) / len(tot["acc"])
print(f"\ntarget forward passes: plain {tot['plain_t']}  →  speculative {tot['spec_t']}   "
      f"({tot['plain_t']/tot['spec_t']:.2f}× fewer)")
print(f"mean acceptance rate α = {acc:.0%}")
print(f"wall clock (eager, overhead-bound): plain {tot['plain_ms']:.0f} ms, speculative {tot['spec_ms']:.0f} ms")

# what the measured tokens-per-target-trip buys when trips cost what they cost in a real engine
# (use the MEASURED figure: accepted/proposed is not the per-position α the geometric formula wants)
exp_tokens = tot["gen"] / tot["spec_t"]
print(f"\nmeasured tokens per target trip: {exp_tokens:.2f}   (accepted/proposed = {acc:.0%})")
for t_target, t_draft, label in ((3.0, 1.2, "L4 floor, 360M/135M"), (55, 8, "H100, 70B/1B")):
    per_round = t_target + K * t_draft
    print(f"  {label:22s} target trip {t_target} ms, draft trip {t_draft} ms → "
          f"{exp_tokens / per_round * 1000:6.0f} tok/s vs plain {1000 / t_target:6.0f} tok/s "
          f"→ {exp_tokens / per_round * t_target:4.2f}×")
