"""
Step 2 — The second user (batching).

Same cached loop as Step 1, with one change: the input has B rows, one per user.
We run B = 1, 2, 4, 8, 16, 32 and time prefill and each decode trip.

What to watch: decode ms/trip should barely move as B grows, so tokens/s ~ B.
Run:  python lab02a_batch.py
"""

import csv
import time
import torch
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL = "HuggingFaceTB/SmolLM2-360M-Instruct"
NEW_TOKENS = 64
BATCH_SIZES = [1, 2, 4, 8, 16, 32]

QUESTIONS = [                                   # different lengths on purpose -> padding
    "Why is the sky blue?",
    "Write a haiku about rain.",
    "Explain what a KV cache is in two short sentences.",
    "Name three everyday uses of copper and say why copper suits each one.",
]

tok = AutoTokenizer.from_pretrained(MODEL)
tok.padding_side = "left"                       # pad on the LEFT so the last real token is in the last column
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16).cuda().eval()
EOS = tok.eos_token_id


def now_ms():
    torch.cuda.synchronize()
    return time.perf_counter() * 1000


def build_batch(B):
    """B chat prompts -> ids [B, T] and mask [B, T], left-padded."""
    chats = [[{"role": "user", "content": QUESTIONS[i % len(QUESTIONS)]}] for i in range(B)]
    texts = [tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in chats]
    enc = tok(texts, return_tensors="pt", padding=True)
    return enc.input_ids.cuda(), enc.attention_mask.cuda()


@torch.no_grad()
def run_batch(B):
    ids, mask = build_batch(B)
    B, T = ids.shape

    # --- prefill: all B prompts in one forward pass
    pos = (mask.cumsum(-1) - 1).clamp(min=0)    # positions count from the first REAL token in each row
    t0 = now_ms()
    out = model(ids, attention_mask=mask, position_ids=pos, use_cache=True)
    kv = out.past_key_values
    nxt = out.logits[:, -1].argmax(-1)          # [B]  one next token per row
    prefill_ms = now_ms() - t0

    # --- decode: one token per row per trip
    generated = [nxt]                           # list of [B] tensors, stacked at the end
    decode_ms = []
    for trip in range(NEW_TOKENS - 1):
        mask = torch.cat([mask, torch.ones(B, 1, dtype=mask.dtype, device=mask.device)], dim=1)
        pos = mask.sum(-1, keepdim=True) - 1    # [B, 1]  each row's next position
        t0 = now_ms()
        out = model(nxt.view(B, 1), attention_mask=mask, position_ids=pos,
                    past_key_values=kv, use_cache=True)
        kv = out.past_key_values
        nxt = out.logits[:, -1].argmax(-1)
        decode_ms.append(now_ms() - t0)
        generated.append(nxt)

    gen = torch.stack(generated, dim=1).cpu()   # [B, NEW_TOKENS]
    # the trip at which each row first emitted EOS (None = never)
    finished_at = []
    for row in gen.tolist():
        finished_at.append(row.index(EOS) if EOS in row else None)
    return T, prefill_ms, decode_ms, gen, finished_at


# ---------------------------------------------------------------- run
with torch.no_grad():                           # warm-up both paths, not timed
    ids, mask = build_batch(2)
    o = model(ids, attention_mask=mask, use_cache=True)
    model(ids[:, -1:], attention_mask=torch.cat([mask, mask[:, :1]], 1),
          past_key_values=o.past_key_values, use_cache=True)

rows = []
print(f"{'B':>3} {'prompt_T':>8} {'prefill_ms':>10} {'decode_ms':>9} {'tok/s':>8}")
for B in BATCH_SIZES:
    T, prefill_ms, decode_ms, gen, finished_at = run_batch(B)
    mean_decode = sum(decode_ms) / len(decode_ms)
    tok_s = B * 1000 / mean_decode               # tokens produced per second across all rows
    rows.append((B, T, prefill_ms, mean_decode, tok_s))
    print(f"{B:>3} {T:>8} {prefill_ms:>10.1f} {mean_decode:>9.1f} {tok_s:>8.0f}")

    if B == 4:                                   # show the waste of static batching
        print("\n--- B=4: when each row hit EOS (out of", NEW_TOKENS, "trips) ---")
        for i in range(B):
            text = tok.decode(gen[i], skip_special_tokens=True).replace("\n", " ")
            print(f"row {i}: EOS at trip {finished_at[i]} | {text[:90]}...")
        print()

# ---------------------------------------------------------------- save
with open("lab02a.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["B", "prompt_T", "prefill_ms", "decode_ms_per_trip", "tokens_per_s"])
    for r in rows:
        w.writerow([r[0], r[1], f"{r[2]:.3f}", f"{r[3]:.3f}", f"{r[4]:.1f}"])

Bs = [r[0] for r in rows]
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(Bs, [r[3] for r in rows], marker="o", label="decode ms/trip")
ax[0].plot(Bs, [r[2] for r in rows], marker="s", label="prefill ms")
ax[0].set_xscale("log", base=2); ax[0].set_xlabel("batch size B"); ax[0].set_ylabel("ms"); ax[0].legend(); ax[0].grid(alpha=.3)
ax[1].plot(Bs, [r[4] for r in rows], marker="o")
ax[1].set_xscale("log", base=2); ax[1].set_xlabel("batch size B"); ax[1].set_ylabel("decode tokens/s"); ax[1].grid(alpha=.3)
fig.suptitle(f"{MODEL.split('/')[-1]} on {torch.cuda.get_device_name()}")
fig.tight_layout(); fig.savefig("lab02a.png", dpi=130)
print("wrote lab02a.csv and lab02a.png")
