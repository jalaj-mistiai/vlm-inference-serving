"""
lab12a_agent_prefix.py — what a timestamp in the system prompt costs an agent.

Simulates a multi-turn agent conversation: a fixed system prompt with tool definitions,
then N turns, each appending a user message, a tool call and a tool result.  The whole
history is re-sent every turn, which is how every agent framework works.

Run twice against the same server:

  --mode static      system prompt is byte-identical every turn   -> prefix cache hits
  --mode timestamp   a current timestamp sits at the FRONT        -> first block misses,
                                                                     everything after is recomputed

The server must be launched WITH prefix caching (the default):

  vllm serve Qwen/Qwen3-VL-4B-Instruct --port 8000 --max-model-len 8192 \
    --limit-mm-per-prompt '{"image":1}' --quantization fp8

  python lab12a_agent_prefix.py --mode static
  python lab12a_agent_prefix.py --mode timestamp
"""
import argparse, datetime, json, re, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://localhost:8000")
ap.add_argument("--mode", choices=["static", "timestamp"], default="static")
ap.add_argument("--turns", type=int, default=10)
ap.add_argument("--max-tokens", type=int, default=16)
args = ap.parse_args()

MODEL = json.load(urllib.request.urlopen(f"{args.url}/v1/models"))["data"][0]["id"]

TOOLS = """You have access to the following tools.

get_site_status(site_id: str) -> dict
    Returns the current operational status of a site, including active alerts,
    camera health, personnel on site, and the last incident timestamp.

query_incidents(site_id: str, since: str, category: str) -> list
    Returns incidents matching the filters. Categories: ppe, vehicle, access, fall.
    Each incident has an id, timestamp, camera, severity and a one-line summary.

get_camera_feed_summary(camera_id: str, window_minutes: int) -> dict
    Returns a summary of what has been observed on a camera in the time window,
    including object counts, zone entries and any verdicts raised by the model.

acknowledge_alert(alert_id: str, note: str) -> dict
    Marks an alert as reviewed by an operator and records a free-text note.
    Returns the updated alert record.

escalate(alert_id: str, to: str, reason: str) -> dict
    Escalates an alert to a named supervisor with a reason. Returns a ticket id.

Call tools one at a time. Always ground your answer in tool output.
Never speculate about site conditions you have not retrieved."""

BASE_SYSTEM = f"""You are an operations assistant for an industrial safety monitoring platform.
You help site supervisors understand what is happening across their cameras and act on alerts.

{TOOLS}

Answer concisely. When a supervisor asks about a site, retrieve its status first."""

TOOL_RESULT = json.dumps({
    "site_id": "site-07", "status": "operational",
    "cameras": [{"id": f"cam-{i:02d}", "health": "ok", "fps": 12.0, "last_frame_age_s": 0.4}
                for i in range(1, 9)],
    "active_alerts": [{"id": "alt-3391", "category": "ppe", "severity": "medium",
                       "camera": "cam-03", "summary": "person without hard hat near conveyor"}],
    "personnel_on_site": 34, "last_incident": "2026-12-14T18:22:11Z",
}, indent=1)

QUESTIONS = [
    "What's the current status of site-07?",
    "Any PPE incidents in the last hour?",
    "Which camera raised that one?",
    "What else has cam-03 seen in the last 30 minutes?",
    "How many people are on site right now?",
    "Has this happened on cam-03 before this week?",
    "Acknowledge the hard hat alert with a note that the supervisor was informed.",
    "Are the other cameras healthy?",
    "What was the last incident before today?",
    "Escalate anything still unresolved to the shift supervisor.",
]


def system_prompt():
    if args.mode == "timestamp":
        # the one line that kills it: varies every turn, sits at the very front
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        return f"Current time: {now}\nSession: {time.time_ns()}\n\n" + BASE_SYSTEM
    return BASE_SYSTEM


def metrics():
    txt = urllib.request.urlopen(f"{args.url}/metrics").read().decode()
    out = {}
    for k in ["prefix_cache_queries_total", "prefix_cache_hits_total"]:
        m = re.search(rf"^vllm:{k}(?:\{{[^}}]*\}})?\s+([0-9.e+-]+)", txt, re.M)
        if m:
            out[k] = float(m.group(1))
    return out


def ask(messages):
    body = {"model": MODEL, "max_tokens": args.max_tokens, "temperature": 0,
            "stream": True, "stream_options": {"include_usage": True}, "messages": messages}
    req = urllib.request.Request(f"{args.url}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter(); ttft = None; usage = {}
    with urllib.request.urlopen(req) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            ev = json.loads(line[5:])
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices", []):
                if ch.get("delta", {}).get("content") and ttft is None:
                    ttft = (time.perf_counter() - t0) * 1000
    return ttft or 0, usage.get("prompt_tokens", 0)


print(f"{MODEL} | mode={args.mode} | {args.turns} turns\n")
before = metrics()

history = []
print(f"{'turn':>5} {'prompt tok':>11} {'TTFT ms':>9}  question")
for t in range(args.turns):
    q = QUESTIONS[t % len(QUESTIONS)]
    history.append({"role": "user", "content": q})
    messages = [{"role": "system", "content": system_prompt()}] + history
    ttft, toks = ask(messages)
    print(f"{t+1:>5} {toks:>11} {ttft:>9.0f}  {q[:48]}")
    # the agent 'calls a tool' and we append the result, as a framework would
    history.append({"role": "assistant", "content": f"Calling get_site_status(site_id='site-07')."})
    history.append({"role": "user", "content": f"Tool result:\n{TOOL_RESULT}"})

after = metrics()
dq = after["prefix_cache_queries_total"] - before["prefix_cache_queries_total"]
dh = after["prefix_cache_hits_total"] - before["prefix_cache_hits_total"]
print(f"\nprefix cache over this run: {dh:,.0f} hits / {dq:,.0f} queried tokens = {dh/max(dq,1):.1%}")
