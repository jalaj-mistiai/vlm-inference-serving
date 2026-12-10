"""
lab10a_vlm_client.py — Step 10: when the prompt is a picture.

Two measurements against a running `vllm serve <VLM>`:

  A. tokens vs TTFT      one frame, resized to several long-edge sizes, one at a time.
                         usage.prompt_tokens tells you how many visual tokens each size cost,
                         TTFT tells you what prefill charged for them.
  B. cameras per GPU     one size, concurrency sweep. requests/s ÷ frames-per-second-per-camera
                         = how many cameras one GPU can watch.

Needs: pip install pillow   (everything else is stdlib)

  python lab10a_vlm_client.py --frames ../../vlm-inference-optimization/data/frames
  python lab10a_vlm_client.py --frames <dir> --sizes 448,672,896,1280 --concurrency 1,4,8,16
"""
import argparse, base64, glob, io, json, os, re, statistics, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://localhost:8000")
ap.add_argument("--frames", required=True, help="dir of .jpg/.png frames")
ap.add_argument("--sizes", default="448,672,896,1280", help="long-edge px for part A")
ap.add_argument("--size", type=int, default=672, help="long-edge px for part B")
ap.add_argument("--concurrency", default="1,4,8,16")
ap.add_argument("--repeats", type=int, default=3)
ap.add_argument("--max-tokens", type=int, default=8)
ap.add_argument("--question", default="Is anyone in this image not wearing a hard hat? Answer yes, no or uncertain.")
args = ap.parse_args()

MODEL = json.load(urllib.request.urlopen(f"{args.url}/v1/models"))["data"][0]["id"]
FRAMES = sorted(glob.glob(os.path.join(args.frames, "*.jp*g")) + glob.glob(os.path.join(args.frames, "*.png")))
assert FRAMES, f"no frames in {args.frames}"


def encode(path, long_edge):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = long_edge / max(w, h)
    im = im.resize((max(1, round(w * s)), max(1, round(h * s))))
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode(), im.size


def one_request(path, long_edge):
    """returns dict(ttft_ms, total_ms, prompt_tokens, out_tokens, text)"""
    b64, _ = encode(path, long_edge)
    body = {
        "model": MODEL, "max_tokens": args.max_tokens, "temperature": 0, "stream": True,
        "stream_options": {"include_usage": True},
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
            {"type": "text", "text": args.question}]}],
    }
    req = urllib.request.Request(f"{args.url}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter(); ttft = None; text = ""; usage = {}
    with urllib.request.urlopen(req) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            ev = json.loads(line[5:])
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices", []):
                d = ch.get("delta", {}).get("content")
                if d:
                    if ttft is None:
                        ttft = (time.perf_counter() - t0) * 1000
                    text += d
    return dict(ttft_ms=ttft or 0, total_ms=(time.perf_counter() - t0) * 1000,
                prompt_tokens=usage.get("prompt_tokens", 0), out_tokens=usage.get("completion_tokens", 0),
                text=text.strip())


def metrics():
    txt = urllib.request.urlopen(f"{args.url}/metrics").read().decode()
    out = {}
    for k in ["num_requests_running", "num_requests_waiting", "num_preemptions_total",
              "gpu_cache_usage_perc", "kv_cache_usage_perc"]:
        m = re.search(rf"^vllm:{k}(?:\{{[^}}]*\}})?\s+([0-9.e+-]+)", txt, re.M)
        if m:
            out[k] = float(m.group(1))
    return out


p = lambda xs, q: statistics.quantiles(xs, n=100)[q - 1] if len(xs) > 1 else xs[0]

print(f"vLLM @ {args.url} | model {MODEL} | {len(FRAMES)} frames | question: {args.question!r}\n")

# ---------- A. tokens vs TTFT ----------
print("A · visual tokens vs TTFT (concurrency 1)")
print(f"{'long edge':>10} {'px':>12} {'prompt tok':>11} {'TTFT p50':>10} {'total p50':>10}  answer")
one_request(FRAMES[0], 448)  # warm-up
for size in [int(s) for s in args.sizes.split(",")]:
    rs = [one_request(f, size) for f in FRAMES[: args.repeats]]
    _, px = encode(FRAMES[0], size)
    print(f"{size:>10} {px[0]:>5}x{px[1]:<6} {rs[0]['prompt_tokens']:>11} "
          f"{p([r['ttft_ms'] for r in rs], 50):>8.0f}ms {p([r['total_ms'] for r in rs], 50):>8.0f}ms  {rs[0]['text'][:40]!r}")

# ---------- B. cameras per GPU ----------
print(f"\nB · concurrency sweep at long edge {args.size} (max_tokens {args.max_tokens})")
print(f"{'conc':>5} {'req/s':>7} {'TTFT p50':>9} {'TTFT p95':>9} {'total p95':>10} {'cams@1fps':>10} {'cams@0.2fps':>12}  metrics")
for conc in [int(c) for c in args.concurrency.split(",")]:
    n = conc * 4
    paths = [FRAMES[i % len(FRAMES)] for i in range(n)]
    t0 = time.perf_counter()
    with ThreadPoolExecutor(conc) as ex:
        futs = [ex.submit(one_request, pth, args.size) for pth in paths]
        time.sleep(0.5); mid = metrics()
        rs = [f.result() for f in futs]
    wall = time.perf_counter() - t0
    rps = n / wall
    print(f"{conc:>5} {rps:>7.2f} {p([r['ttft_ms'] for r in rs], 50):>7.0f}ms {p([r['ttft_ms'] for r in rs], 95):>7.0f}ms "
          f"{p([r['total_ms'] for r in rs], 95):>8.0f}ms {rps/1.0:>10.1f} {rps/0.2:>12.1f}  {mid}")

print("\nprompt tokens at this size:", rs[0]["prompt_tokens"], "| final metrics:", metrics())
