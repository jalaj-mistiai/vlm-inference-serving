"""
Step 7 — Fewer bytes per number (quantisation).

The same model, loaded at three weight precisions, then the same decode trip timed
on each. We measure two different things, because they move for different reasons:

  MEMORY  — deterministic. Halve the bytes per weight, halve the bytes read.
  TIME    — only moves if the trip was waiting on those bytes.

Also computes the KV-cache side: fp16 vs fp8 per token, and what that does to
how many users fit on the card.

Needs: pip install bitsandbytes    (int8/int4 are skipped cleanly if missing)
Run:   python lab07a_quant.py
"""

import time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL  = "HuggingFaceTB/SmolLM2-360M-Instruct"
BATCH  = 8
CTX    = 512
TRIPS  = 30
BW     = 300e9          # L4 bandwidth, bytes/s
POOL   = 20e9           # KV pool on a 24 GB L4

tok = AutoTokenizer.from_pretrained(MODEL)
print(f"{MODEL.split('/')[-1]} | B={BATCH} ctx={CTX}\n")


def now_ms():
    torch.cuda.synchronize()
    return time.perf_counter() * 1000


def load(kind):
    """Load the same model at a given weight precision."""
    if kind == "fp16":
        return AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16).cuda().eval()
    if kind == "int8":
        from transformers import BitsAndBytesConfig
        cfg = BitsAndBytesConfig(load_in_8bit=True)
        return AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=cfg,
                                                    dtype=torch.float16).eval()
    if kind == "int4":
        from transformers import BitsAndBytesConfig
        cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_compute_dtype=torch.float16)
        return AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=cfg,
                                                    dtype=torch.float16).eval()


@torch.no_grad()
def measure(model):
    """Prefill a context, then time TRIPS decode trips. Returns ms/trip and the text."""
    ids = tok(["Explain in one sentence why the sky is blue."] * BATCH,
              return_tensors="pt").input_ids.cuda()
    pad = torch.randint(0, model.config.vocab_size, (BATCH, CTX - ids.shape[1]), device="cuda")
    ids = torch.cat([pad, ids], dim=1)                     # pad out to CTX tokens of context

    out = model(ids, use_cache=True)                       # prefill
    kv  = out.past_key_values
    nxt = out.logits[:, -1].argmax(-1, keepdim=True)

    for _ in range(3):                                     # warm-up, not timed
        o = model(nxt, past_key_values=kv, use_cache=True)
        kv, nxt = o.past_key_values, o.logits[:, -1].argmax(-1, keepdim=True)

    times, gen = [], []
    for _ in range(TRIPS):
        t0 = now_ms()
        o = model(nxt, past_key_values=kv, use_cache=True)
        kv, nxt = o.past_key_values, o.logits[:, -1].argmax(-1, keepdim=True)
        times.append(now_ms() - t0)
        gen.append(nxt[0].item())
    times.sort()
    return times[len(times) // 2], tok.decode(gen)


# ---------------------------------------------------------------- weights
rows = []
for kind in ("fp16", "int8", "int4"):
    try:
        model = load(kind)
    except Exception as e:
        print(f"{kind:5s} skipped: {type(e).__name__}: {str(e)[:70]}")
        continue
    mem_mb = model.get_memory_footprint() / 1e6
    ms, text = measure(model)
    read_ms = mem_mb * 1e6 / BW * 1000                     # time to read the weights once
    rows.append((kind, mem_mb, read_ms, ms, text))
    print(f"{kind:5s} weights {mem_mb:7.0f} MB | read {read_ms:5.2f} ms | decode {ms:6.2f} ms/trip")
    del model
    torch.cuda.empty_cache()

print("\ngenerated text (first 70 chars), to check quality survived:")
for kind, _, _, _, text in rows:
    print(f"  {kind:5s} {text[:70]!r}")

if len(rows) > 1:
    base = rows[0][3]
    print("\nspeed vs fp16:", "  ".join(f"{k} {base/m:4.2f}x" for k, _, _, m, _ in rows[1:]))

# ---------------------------------------------------------------- KV cache
cfg = AutoTokenizer.from_pretrained(MODEL) and AutoModelForCausalLM.from_pretrained(
    MODEL, dtype=torch.float16).config
kv_per_token = 2 * cfg.num_hidden_layers * cfg.num_key_value_heads * \
               (cfg.hidden_size // cfg.num_attention_heads)

print(f"\nKV cache, {cfg.num_hidden_layers} layers × {cfg.num_key_value_heads} kv heads × "
      f"{cfg.hidden_size // cfg.num_attention_heads} head dim:")
for name, nbytes in (("fp16", 2), ("fp8", 1)):
    per_tok = kv_per_token * nbytes
    print(f"  {name}: {per_tok/1e3:5.1f} KB/token | {POOL/per_tok:9,.0f} tokens in a 20 GB pool "
          f"| {POOL/per_tok/2048:6.0f} users at 2k context")
