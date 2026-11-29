"""
Run the benchmark tasks against one model and save every answer.

Uses only the Python standard library (no pip install needed).

Examples
--------
Local model through Ollama (must be running: open the Ollama app first):
    python3 scripts/run_benchmark.py --backend ollama --model llama3.2:3b

Cloud model through any OpenAI-compatible API (Gemini, Groq, OpenRouter, OpenAI ...):
    export GEMINI_API_KEY="your key"
    python3 scripts/run_benchmark.py --backend openai \
        --base-url https://generativelanguage.googleapis.com/v1beta/openai \
        --api-key-env GEMINI_API_KEY --model gemini-2.5-flash --sleep 7

Quick test on 2 invoices only:
    python3 scripts/run_benchmark.py --backend ollama --model llama3.2:3b --runs 1 --limit 2 --label test

The script is resumable: answers that already exist are skipped, so if it stops
(rate limit, laptop sleeps, Ctrl+C) just run the same command again.
"""
import argparse
import csv
import io
import json
import os
import platform
import re
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
PROMPTS = os.path.join(ROOT, "prompts")
CAT_BATCH = 20


# ------------------------------------------------------------------ helpers
def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def _ssl_context():
    """Verify HTTPS certificates. Python from python.org on macOS ships without a certificate list,
    so also load macOS's own list (/etc/ssl/cert.pem) and certifi if it is installed."""
    ctx = ssl.create_default_context()
    for cafile in ("/etc/ssl/cert.pem",):
        if os.path.exists(cafile):
            try:
                ctx.load_verify_locations(cafile)
            except Exception:
                pass
    try:
        import certifi
        ctx.load_verify_locations(certifi.where())
    except Exception:
        pass
    return ctx


SSL_CTX = _ssl_context()


def http_json(url, payload=None, headers=None, timeout=600):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, method="POST" if data else "GET")
    req.add_header("Content-Type", "application/json")
    req.add_header("Accept", "application/json")
    # Some API firewalls (e.g. Cloudflare error 1010) block Python's default "Python-urllib" identity.
    req.add_header("User-Agent", "Mozilla/5.0 (Macintosh) accounting-ai-benchmark/1.0")
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    with urllib.request.urlopen(req, timeout=timeout, context=SSL_CTX) as r:
        return json.loads(r.read().decode())


class HTTPStatusError(Exception):
    def __init__(self, code, body):
        super().__init__(f"HTTP {code}: {body[:300]}")
        self.code, self.body = code, body


def http_json_curl(url, payload, headers, timeout=600):
    """POST JSON with the system `curl` (used for cloud APIs: some firewalls block Python's own client)."""
    cmd = ["curl", "-sS", "--max-time", str(timeout), "-X", "POST", url,
           "-H", "Content-Type: application/json", "-H", "Accept: application/json",
           "--data-binary", "@-", "-w", "\n__HTTP_STATUS__%{http_code}"]
    for k, v in headers.items():
        cmd += ["-H", f"{k}: {v}"]
    p = subprocess.run(cmd, input=json.dumps(payload).encode(), capture_output=True, timeout=timeout + 30)
    if p.returncode != 0:
        raise ConnectionError(p.stderr.decode(errors="replace").strip() or f"curl exit code {p.returncode}")
    out = p.stdout.decode(errors="replace")
    body, _, code = out.rpartition("\n__HTTP_STATUS__")
    code = int(code.strip() or 0)
    if code != 200:
        raise HTTPStatusError(code, body)
    return json.loads(body)


def parse_json(text):
    """Get a JSON object out of a model answer (tolerates ```json fences and extra text)."""
    if text is None:
        return None
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    try:
        return json.loads(t)
    except Exception:
        pass
    a, b = t.find("{"), t.rfind("}")
    if a != -1 and b > a:
        try:
            return json.loads(t[a:b + 1])
        except Exception:
            return None
    return None


def sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return None


# ------------------------------------------------------------------ backends
class Ollama:
    def __init__(self, model, url, json_mode=True, num_ctx=12288):
        self.model, self.url, self.json_mode, self.num_ctx = model, url.rstrip("/"), json_mode, num_ctx

    def ask(self, prompt, json_mode=None):
        json_mode = self.json_mode if json_mode is None else json_mode
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "keep_alive": "30m",
            "options": {"temperature": 0, "num_ctx": self.num_ctx, "num_predict": 3072},
        }
        if json_mode:
            payload["format"] = "json"
        t0 = time.perf_counter()
        r = http_json(f"{self.url}/api/chat", payload)
        wall = time.perf_counter() - t0
        ns = 1e9
        m = {
            "wall_time_s": round(wall, 3),
            "load_s": round(r.get("load_duration", 0) / ns, 3),
            "prompt_tokens": r.get("prompt_eval_count"),
            "prompt_eval_s": round(r.get("prompt_eval_duration", 0) / ns, 3),
            "output_tokens": r.get("eval_count"),
            "generation_s": round(r.get("eval_duration", 0) / ns, 3),
        }
        if (m["prompt_tokens"] or 0) + (m["output_tokens"] or 0) >= self.num_ctx - 16:
            print(f"\n    WARNING: prompt filled the context window ({self.num_ctx} tokens); the model may not "
                  f"have seen the whole input. Re-run with a larger --num-ctx.")
            m["context_overflow"] = True
        if m["output_tokens"] and r.get("eval_duration"):
            m["tokens_per_s"] = round(r["eval_count"] / (r["eval_duration"] / ns), 2)
        return r.get("message", {}).get("content", ""), m

    def system_info(self):
        info = {}
        try:
            info["ollama_version"] = http_json(f"{self.url}/api/version").get("version")
        except Exception:
            pass
        try:
            for mdl in http_json(f"{self.url}/api/ps").get("models", []):
                if mdl.get("name", "").startswith(self.model) or mdl.get("model", "").startswith(self.model):
                    info["model_memory_bytes"] = mdl.get("size")
                    info["model_memory_on_gpu_bytes"] = mdl.get("size_vram")
                    info["model_details"] = mdl.get("details")
        except Exception:
            pass
        try:
            d = http_json(f"{self.url}/api/show", {"model": self.model}).get("details", {})
            info["parameter_size"] = d.get("parameter_size")
            info["quantization"] = d.get("quantization_level")
        except Exception:
            pass
        return info


class OpenAICompatible:
    def __init__(self, model, base_url, api_key, json_mode=True, reasoning_effort=None, reasoning_tasks=()):
        self.model, self.base, self.key, self.json_mode = model, base_url.rstrip("/"), api_key, json_mode
        self.reasoning_effort, self.reasoning_tasks = reasoning_effort, set(reasoning_tasks)
        self.current_task = ""

    def ask(self, prompt, json_mode=None):
        json_mode = self.json_mode if json_mode is None else json_mode
        payload = {"model": self.model, "messages": [{"role": "user", "content": prompt}], "temperature": 0}
        if self.reasoning_effort and (not self.reasoning_tasks or self.current_task in self.reasoning_tasks):
            payload["reasoning_effort"] = self.reasoning_effort
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        t0 = time.perf_counter()
        r = http_json_curl(f"{self.base}/chat/completions", payload, {"Authorization": f"Bearer {self.key}"})
        wall = time.perf_counter() - t0
        u = r.get("usage") or {}
        m = {"wall_time_s": round(wall, 3), "prompt_tokens": u.get("prompt_tokens"),
             "output_tokens": u.get("completion_tokens"), "total_tokens": u.get("total_tokens")}
        if "reasoning_effort" in payload:
            m["reasoning_effort"] = payload["reasoning_effort"]
        return r["choices"][0]["message"].get("content", ""), m

    def system_info(self):
        return {"base_url": self.base}


NO_JSON_TASKS = set()  # tasks for which the provider rejected strict JSON mode in this session


def _wait_hint(body):
    """Seconds the provider asks us to wait, e.g. 'Please try again in 1m27.5s' -> 87.5"""
    m = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", body or "")
    if not m:
        return None
    return int(m.group(1) or 0) * 60 + float(m.group(2))


def ask_with_retry(backend, prompt, task="", max_tries=10):
    delay = 10
    for attempt in range(1, max_tries + 1):
        use_json = backend.json_mode and task not in NO_JSON_TASKS
        try:
            if hasattr(backend, "current_task"):
                backend.current_task = task
            raw, m = backend.ask(prompt, json_mode=use_json)
            if not use_json:
                m["json_mode"] = False
            if not (raw or "").strip() and attempt < max_tries:
                # e.g. a reasoning model used its whole output budget on hidden reasoning
                print(f"    Empty answer ({m.get('output_tokens')} output tokens used). Waiting {delay}s and retrying...")
                time.sleep(delay)
                delay = min(delay * 2, 300)
                continue
            return raw, m
        except (urllib.error.HTTPError, HTTPStatusError) as e:
            body = e.body if isinstance(e, HTTPStatusError) else e.read().decode(errors="replace")
            if e.code == 400 and use_json and "json_validate_failed" in body:
                # The provider rejected the model's answer as invalid JSON (happens with long prompts).
                # From now on ask for this task without strict JSON mode; answers are still parsed as JSON.
                NO_JSON_TASKS.add(task)
                print("    Provider rejected the answer as invalid JSON; using normal mode for this task. Waiting 65s...")
                time.sleep(65)  # the failed attempt used up the per-minute token allowance
                continue
            if e.code == 400 and use_json and "response_format" in body:
                print("    This API does not accept JSON mode; retrying without it.")
                backend.json_mode = False
                continue
            if e.code in (429, 500, 502, 503, 504) and attempt < max_tries:
                hint = _wait_hint(body)
                wait = min(max(delay, (hint or 0) + 3), 600)
                msg = _short_reason(body)
                print(f"    HTTP {e.code}{': ' + msg if msg else ''}. Waiting {round(wait)}s and retrying...")
                time.sleep(wait)
                delay = min(delay * 2, 300)
                continue
            raise RuntimeError(f"HTTP {e.code}: {body[:300]}")
        except ConnectionError as e:
            if attempt < max_tries:
                print(f"    Connection problem ({e}). Retrying in {delay}s...")
                time.sleep(delay)
                delay = min(delay * 2, 300)
                continue
            raise
        except urllib.error.URLError as e:
            if "CERTIFICATE_VERIFY_FAILED" in str(e.reason):
                raise RuntimeError(
                    "Python cannot verify the website's certificate. On a Mac, open Finder > Applications > "
                    "Python 3.x and double-click 'Install Certificates.command', then run this command again.")
            if attempt < max_tries:
                print(f"    Connection problem ({e.reason}). Retrying in {delay}s...")
                time.sleep(delay)
                delay = min(delay * 2, 300)
                continue
            raise
    raise RuntimeError(f"Gave up after {max_tries} attempts (the provider kept refusing: rate limit or busy server). "
                       "Wait a while (or until tomorrow for a daily limit) and run the same command again.")


def _short_reason(body):
    """Pull the provider's human-readable message out of an error body, e.g. 'Please try again in 7m12s'."""
    try:
        j = json.loads(body)
        j = j[0] if isinstance(j, list) else j
        return str(j.get("error", {}).get("message", ""))[:220]
    except Exception:
        return body.strip()[:220]


# ------------------------------------------------------------------ tasks
def build_jobs(tasks, limit):
    chart = read(os.path.join(DATA, "chart_of_accounts.csv")).strip()
    jobs = []
    if "invoices" in tasks:
        tpl = read(os.path.join(PROMPTS, "extract_invoice.txt"))
        files = sorted(os.listdir(os.path.join(DATA, "invoices_text")))
        if limit:
            files = files[:limit]
        for fn in files:
            inv_id = fn[:-4]
            text = read(os.path.join(DATA, "invoices_text", fn)).strip()
            jobs.append(("invoices", inv_id, tpl.replace("{INVOICE_TEXT}", text)))
    if "categorise" in tasks:
        tpl = read(os.path.join(PROMPTS, "categorise.txt"))
        rows = list(csv.reader(io.StringIO(read(os.path.join(DATA, "ledger_for_categorisation.csv")))))[1:]
        batches = [rows[i:i + CAT_BATCH] for i in range(0, len(rows), CAT_BATCH)]
        if limit:
            batches = batches[:1]
        for n, b in enumerate(batches, start=1):
            entries = "\n".join(", ".join(r) for r in b)
            jobs.append(("categorise", f"batch_{n}",
                         tpl.replace("{CHART_OF_ACCOUNTS}", chart).replace("{ENTRIES}", entries)))
    if "errors" in tasks:
        tpl = read(os.path.join(PROMPTS, "detect_errors.txt"))
        ledger = read(os.path.join(DATA, "ledger_for_review.csv")).strip()
        jobs.append(("errors", "ledger",
                     tpl.replace("{CHART_OF_ACCOUNTS}", chart).replace("{LEDGER}", ledger)))
    return jobs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["ollama", "openai"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", help="folder name for results (default: based on model name)")
    ap.add_argument("--runs", type=int, default=3, help="how many times to repeat every task (default 3)")
    ap.add_argument("--tasks", default="invoices,categorise,errors")
    ap.add_argument("--limit", type=int, default=0, help="only first N invoices / 1 batch (for testing)")
    ap.add_argument("--sleep", type=float, default=0, help="seconds to wait between requests (free API tiers)")
    ap.add_argument("--ollama-url", default="http://localhost:11434")
    ap.add_argument("--base-url", help="OpenAI-compatible base URL, ending before /chat/completions")
    ap.add_argument("--api-key-env", default="API_KEY", help="name of the environment variable holding the key")
    ap.add_argument("--no-json-mode", action="store_true")
    ap.add_argument("--reasoning-effort", choices=["low", "medium", "high"],
                    help="for reasoning models via API (e.g. gpt-oss): how much hidden reasoning to allow")
    ap.add_argument("--reasoning-tasks", default="", help="comma list of tasks the reasoning effort applies to (default: all)")
    ap.add_argument("--num-ctx", type=int, default=12288, help="Ollama context window in tokens (default 12288)")
    a = ap.parse_args()

    label = a.label or re.sub(r"[^A-Za-z0-9._-]+", "_", a.model)
    out_root = os.path.join(ROOT, "results", label)
    os.makedirs(out_root, exist_ok=True)

    if a.backend == "ollama":
        backend = Ollama(a.model, a.ollama_url, json_mode=not a.no_json_mode, num_ctx=a.num_ctx)
    else:
        key = os.environ.get(a.api_key_env)
        if not a.base_url or not key:
            sys.exit(f"Need --base-url and an API key in the environment variable {a.api_key_env}.")
        backend = OpenAICompatible(a.model, a.base_url, key, json_mode=not a.no_json_mode,
                                   reasoning_effort=a.reasoning_effort,
                                   reasoning_tasks=[t for t in a.reasoning_tasks.split(",") if t])

    tasks = [t.strip() for t in a.tasks.split(",")]
    jobs = build_jobs(tasks, a.limit)
    print(f"Model: {a.model} ({a.backend}) -> results/{label}/   {len(jobs)} prompts x {a.runs} runs")

    sysinfo_path = os.path.join(out_root, "system_info.json")
    sysinfo_saved = os.path.exists(sysinfo_path)

    done = 0
    total = len(jobs) * a.runs
    for run in range(1, a.runs + 1):
        for task, item, prompt in jobs:
            done += 1
            out_dir = os.path.join(out_root, f"run{run}", task)
            os.makedirs(out_dir, exist_ok=True)
            out = os.path.join(out_dir, f"{item}.json")
            if os.path.exists(out):
                continue
            print(f"[{done}/{total}] run {run} {task} {item} ...", end=" ", flush=True)
            try:
                raw, metrics = ask_with_retry(backend, prompt, task)
            except Exception as e:
                print(f"FAILED: {e}")
                print("Stopping. Fix the problem and run the same command again to continue.")
                sys.exit(1)
            parsed = parse_json(raw)
            rec = {"model": a.model, "backend": a.backend, "run": run, "task": task, "item": item,
                   "timestamp": datetime.now().isoformat(timespec="seconds"),
                   "parse_ok": parsed is not None, "parsed": parsed, "raw": raw, "metrics": metrics}
            with open(out, "w", encoding="utf-8") as f:
                json.dump(rec, f, indent=2, ensure_ascii=False)
            print(f"{metrics['wall_time_s']}s" + ("" if parsed is not None else "  (answer was not valid JSON)"))

            if not sysinfo_saved:
                info = {"model": a.model, "backend": a.backend, "recorded": rec["timestamp"],
                        "machine": platform.machine(), "os": platform.platform(),
                        "python": platform.python_version()}
                if sys.platform == "darwin":
                    info["cpu"] = sh(["sysctl", "-n", "machdep.cpu.brand_string"])
                    mem = sh(["sysctl", "-n", "hw.memsize"])
                    info["ram_bytes"] = int(mem) if mem and mem.isdigit() else mem
                info.update(backend.system_info())
                with open(sysinfo_path, "w") as f:
                    json.dump(info, f, indent=2)
                sysinfo_saved = True
            if a.sleep:
                time.sleep(a.sleep)
    print("Finished. Now run:  python3 scripts/score.py")


if __name__ == "__main__":
    main()
