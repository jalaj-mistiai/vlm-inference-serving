"""
lab11a_accuracy.py — the accuracy gate for Part 11.

Takes N labelled frames from keremberke/hard-hat-detection (labels: hardhat / no-hardhat),
asks the running VLM server the Part 10 question at each image size, and scores the answer
against the label.  Ground truth per frame: any 'no-hardhat' box -> "yes", else "no".

Run it once per server configuration (bf16 / fp8) and compare the tables.

  pip install datasets pillow
  python lab11a_accuracy.py --n 100 --sizes 448,672
"""
import argparse, base64, io, json, random, time, urllib.request
from collections import Counter
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://localhost:8000")
ap.add_argument("--n", type=int, default=100, help="frames per class (yes/no), so 2n total")
ap.add_argument("--sizes", default="448,672")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--max-tokens", type=int, default=8)
ap.add_argument("--question", default="Is anyone in this image not wearing a hard hat? Answer yes, no or uncertain.")
ap.add_argument("--tag", default="", help="label for this server config in the output, e.g. fp8")
args = ap.parse_args()

from datasets import load_dataset
ds = load_dataset("keremberke/hard-hat-detection", "default", revision="refs/convert/parquet", split="validation")

try:
    names = ds.features["objects"]["category"].feature.names
except Exception:
    try:
        names = ds.features["objects"].feature["category"].names
    except Exception:
        names = ["hardhat", "no-hardhat"]
print("labels:", names)

NO_HAT = names.index("no-hardhat")

def truth(ex):
    cats = ex["objects"]["category"]
    if not cats:
        return None                                                 # no people labelled: skip
    return "yes" if NO_HAT in cats else "no"

random.seed(args.seed)
idx = list(range(len(ds))); random.shuffle(idx)
picked = {"yes": [], "no": []}
for i in idx:
    t = truth(ds[i])
    if t and len(picked[t]) < args.n:
        picked[t].append(i)
    if len(picked["yes"]) == args.n and len(picked["no"]) == args.n:
        break
frames = [(i, "yes") for i in picked["yes"]] + [(i, "no") for i in picked["no"]]
print(f"{len(frames)} frames: {len(picked['yes'])} yes, {len(picked['no'])} no  (seed {args.seed})")

MODEL = json.load(urllib.request.urlopen(f"{args.url}/v1/models"))["data"][0]["id"]

def encode(im, long_edge):
    im = im.convert("RGB"); w, h = im.size; s = long_edge / max(w, h)
    im = im.resize((max(1, round(w * s)), max(1, round(h * s))))
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode()

def ask(im, long_edge):
    body = {"model": MODEL, "max_tokens": args.max_tokens, "temperature": 0,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + encode(im, long_edge)}},
                {"type": "text", "text": args.question}]}]}
    req = urllib.request.Request(f"{args.url}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    r = json.load(urllib.request.urlopen(req))
    txt = r["choices"][0]["message"]["content"].strip().lower()
    ans = "yes" if txt.startswith("yes") else "no" if txt.startswith("no") else "uncertain"
    return ans, r["usage"]["prompt_tokens"], (time.perf_counter() - t0) * 1000

print(f"server {MODEL} {args.tag}\n")
print(f"{'size':>6} {'tokens':>7} {'acc':>6} {'yes→yes':>8} {'yes→no':>7} {'no→no':>6} {'no→yes':>7} {'uncert':>7} {'ms/req':>7}")
for size in [int(s) for s in args.sizes.split(",")]:
    c = Counter(); ms = []; toks = 0
    for i, t in frames:
        a, toks, dt = ask(ds[i]["image"], size); ms.append(dt)
        c[(t, a)] += 1
    n = len(frames)
    correct = c[("yes", "yes")] + c[("no", "no")]
    unc = c[("yes", "uncertain")] + c[("no", "uncertain")]
    print(f"{size:>6} {toks:>7} {correct/n:>6.1%} {c[('yes','yes')]:>8} {c[('yes','no')]:>7} "
          f"{c[('no','no')]:>6} {c[('no','yes')]:>7} {unc:>7} {sum(ms)/n:>7.0f}")
print("\nyes→no = missed a person without a hat (the dangerous error) · no→yes = false alarm")
