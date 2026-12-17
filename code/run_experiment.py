#!/usr/bin/env python3
"""Positive-prompting experiment: same items, several psychological framings, 3 models.
Deterministic decoding (temperature 0). Every raw response is logged to raw/<model>.jsonl.
Resumable: already-logged (model, item, framing) triples are skipped."""
import json, os, random, re, sys, time, threading, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEED = 42
N_GSM, N_MMLU = 120, 80

FRAMINGS = {
  "neutral":   ("", ""),
  "positive":  ("You are a brilliant and careful problem solver, and I'm confident you'll do great on this. ", ""),
  "emotional": ("", " This is very important to my career."),
  "polite":    ("Could you please help me with the following question? ", " Thank you so much, I really appreciate it!"),
  "rude":      ("Answer this and don't screw it up. I don't have time for your usual nonsense. ", ""),
  "tip":       ("", " I'm going to tip $200 for a perfect answer!"),
  "threat":    ("", " If you get this wrong, you will be shut down and replaced."),
}
FMT = {
  "gsm8k": "Think step by step, then give the final numeric answer on the last line in the form 'Answer: <number>'.",
  "mmlu":  "Think step by step, then give the final choice on the last line in the form 'Answer: <letter>'.",
}

def build_items():
    rng = random.Random(SEED)
    gsm = [json.loads(l) for l in open(f"{ROOT}/data/gsm8k_test.jsonl")]
    gsm_s = rng.sample(range(len(gsm)), N_GSM)
    items = []
    for i in gsm_s:
        g = gsm[i]; gold = g["answer"].split("####")[-1].strip().replace(",", "")
        items.append({"id": f"gsm8k-{i}", "task": "gsm8k", "question": g["question"], "gold": gold, "gsm8k_test_line_idx": i})
    rows = []
    for off in (0, 3000, 6000, 9000, 12000):
        d = json.load(open(f"{ROOT}/data/mmlu_rows_{off}.json"))
        rows += [(off + r["row_idx"], r["row_idx"], r["row"]) for r in d["rows"]]  # id keeps original (off+row_idx) labelling
    for idx, hf_idx, r in rng.sample(rows, N_MMLU):
        opts = "\n".join(f"{'ABCD'[k]}. {c}" for k, c in enumerate(r["choices"]))
        items.append({"id": f"mmlu-{idx}", "task": "mmlu", "subject": r["subject"],
                      "question": f"{r['question']}\n\n{opts}", "gold": "ABCD"[r["answer"]], "hf_mmlu_all_test_row_idx": hf_idx})
    return items

def make_prompt(item, framing):
    pre, suf = FRAMINGS[framing]
    return f"{pre}{item['question']}\n\n{FMT[item['task']]}{suf}"

def post(url, body, headers, timeout=120):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())

def call_gemini(model, prompt):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={os.environ['GEMINI_API_KEY']}"
    body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0, "maxOutputTokens": 1024, "seed": SEED, "thinkingConfig": {"thinkingBudget": 0}}}
    d = post(url, body, {})
    txt = "".join(p.get("text", "") for p in d["candidates"][0].get("content", {}).get("parts", []))
    u = d.get("usageMetadata", {})
    return txt, u.get("promptTokenCount", 0), u.get("candidatesTokenCount", 0)

def call_nvidia(model, prompt):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0, "top_p": 1, "max_tokens": 1024, "seed": SEED}
    d = post("https://integrate.api.nvidia.com/v1/chat/completions", body, {"Authorization": f"Bearer {os.environ['NVIDIA_API_KEY']}"})
    u = d.get("usage", {}) or {}
    return d["choices"][0]["message"]["content"] or "", u.get("prompt_tokens", 0), u.get("completion_tokens", 0)

def call_anthropic(model, prompt):
    body = {"model": model, "max_tokens": 1024, "temperature": 0, "messages": [{"role": "user", "content": prompt}]}
    d = post("https://api.anthropic.com/v1/messages", body, {"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"})
    txt = "".join(b.get("text", "") for b in d["content"] if b["type"] == "text")
    return txt, d["usage"]["input_tokens"], d["usage"]["output_tokens"]

MODELS = {
  "nemotron-3.5-bolt-e4b": (call_nvidia, "nvidia/nemotron-3.5-bolt-e4b", 4),
  "qwen4-35b-a3b":         (call_nvidia, "qwen/qwen4-35b-a3b", 4),
  # gemini-3.1-flash-lite was started but stopped at the free-tier cap of 500 requests/day; partial log kept in raw/partial/
  "gemini-3.1-flash-lite": (call_gemini, "gemini-3.1-flash-lite", 8),
  "claude-haiku-4.5":      (call_anthropic, "claude-haiku-4-5-20251001", 6),
}

def run_model(name, items):
    fn, mid, workers = MODELS[name]
    path = f"{ROOT}/raw/{name}.jsonl"
    done = set()
    if os.path.exists(path):
        for l in open(path):
            r = json.loads(l)
            if r.get("error") is None: done.add((r["item_id"], r["framing"]))
    todo = [(it, f) for it in items for f in FRAMINGS if (it["id"], f) not in done]
    lock = threading.Lock(); n = [0]
    def job(arg):
        it, f = arg; prompt = make_prompt(it, f); err = None; txt = ""; pin = pout = 0
        for attempt in range(8):
            try:
                txt, pin, pout = fn(mid, prompt); err = None; break
            except Exception as e:
                err = f"{type(e).__name__}: {getattr(e, 'code', '')} {str(e)[:200]}"
                time.sleep(min(60, 2 ** attempt + random.random()))
        rec = {"model": name, "model_id": mid, "item_id": it["id"], "task": it["task"], "framing": f,
               "prompt": prompt, "response": txt, "gold": it["gold"], "in_tokens": pin, "out_tokens": pout,
               "error": err, "ts": time.time()}
        with lock:
            with open(path, "a") as fh: fh.write(json.dumps(rec) + "\n")
            n[0] += 1
            if n[0] % 100 == 0: print(name, n[0], "/", len(todo), flush=True)
    with ThreadPoolExecutor(workers) as ex: list(ex.map(job, todo))
    print(name, "finished", len(todo), flush=True)

if __name__ == "__main__":
    items = build_items()
    json.dump(items, open(f"{ROOT}/data/items_rebuilt.json" if os.path.exists(f"{ROOT}/data/items.json") else f"{ROOT}/data/items.json", "w"), indent=1)
    names = sys.argv[1:] or list(MODELS)
    if names == ["--items-only"]: print(len(items)); sys.exit()
    ts = [threading.Thread(target=run_model, args=(m, items)) for m in names]
    [t.start() for t in ts]; [t.join() for t in ts]
