"""Leave this running.   python stack.py
It reads stack.json, runs every experiment in it that is not finished, and reads the file again every 20 seconds. So new experiments are added by editing stack.json. No stop, no restart.
- Every job is its own process and loads the code fresh, so changed code is used from the next job on.
- A failed job is tried twice. When any .py file changes, failed jobs are tried again by themselves.
- Stop: Ctrl+C. The same command continues where it stopped.
stack.json: {"workers": 3, "jobs": [{"name": folder in results/pipe, "run": "script.py block", "each": {setting: [values]}, "with": {fixed settings}, "after": [names that must be finished first], "redo": 2}]}
The order in the file is the order of importance. "redo": raise the number to run a finished job again. For an old script: {"name", "command": "last.py --only x", "done_when": "text it prints when finished"}"""
import hashlib, glob, itertools, json, os, shutil, socket, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); QUICK = "--quick" in sys.argv; BASE = os.path.join(ROOT, "results_quick" if QUICK else "results", "pipe"); LIST = os.path.join(HERE, sys.argv[sys.argv.index("--file") + 1] if "--file" in sys.argv else "stack.json")
say = lambda *x: print(time.strftime("[%m-%d %H:%M:%S]"), *x, flush=True)
def code(): return hashlib.md5(b"".join(open(p, "rb").read() for d in (HERE, os.path.join(ROOT, "tfbrain_wm")) for p in sorted(glob.glob(os.path.join(d, "*.py"))))).hexdigest()
def read(old):
    """a half-written or wrong file never stops the run: the last good list stays in use"""
    try: x = json.load(open(LIST, encoding="utf-8")); [(j["name"], j.get("run") or j["command"]) for j in x["jobs"]]; return x, None
    except Exception as e: return old, f"{type(e).__name__}: {e}"
def tasks(x):
    T = []
    for j in x["jobs"]:
        each = j.get("each", {})
        for v in itertools.product(*each.values()):
            a = dict(zip(each, v)); i = "_".join(str(q) for q in v).replace(" ", "-") or "all"; i += f"_redo{j['redo']}" if j.get("redo") else ""; d = os.path.join(BASE, j["name"], i); s = lambda q: q if isinstance(q, str) else json.dumps(q)
            cmd = j["command"].split() if "command" in j else [*j["run"].split(), "--out", d, *(f"{k}={s(q)}" for k, q in {**j.get("with", {}), **a}.items())]; T.append(dict(id=f"{j['name']}/{i}", job=j["name"], dir=d, cmd=cmd + (["--quick"] if QUICK else []), after=j.get("after", []), text=j.get("done_when"), slots=j.get("slots", 1)))
    return T
finished = lambda t: os.path.exists(os.path.join(t["dir"], "metrics.json"))
def failed(t):
    try: return json.load(open(os.path.join(t["dir"], "failed.json")))
    except Exception: return dict(tries=0, code="")
def kill(p): subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True) if os.name == "nt" else p.kill()
def main():
    lock = socket.socket()
    try: lock.bind(("127.0.0.1", 47813 + QUICK))
    except OSError: sys.exit("stack.py is already running in another window.")
    os.makedirs(BASE, exist_ok=True); x, live, took, last, bad = dict(workers=3, jobs=[]), {}, {}, None, None
    try:
        while True:
            x, err = read(x)
            if err != bad: say("stack.json cannot be read, the old list stays in use:", err) if err else say("stack.json is fine again"); bad = err
            now = code(); T = tasks(x)
            for i, (p, t, t0, log) in list(live.items()):
                if p.poll() is None: continue
                log.close(); del live[i]; txt = open(log.name, encoding="utf-8", errors="replace").read(); s = time.time() - t0
                if t["text"] and p.returncode == 0 and t["text"] in txt: json.dump(dict(seconds=s), open(os.path.join(t["dir"], "metrics.json"), "w"))
                if p.returncode == 0 and finished(t): took.setdefault(t["job"], []).append(s); say(f"done    {i}  {s:.0f}s")
                else: f = failed(t); json.dump(dict(tries=f["tries"] + 1 if f["code"] == t["code"] else 1, code=t["code"], error=txt[-1500:]), open(os.path.join(t["dir"], "failed.json"), "w"), indent=1); say(f"FAILED  {i}  {(txt.strip().splitlines() or ['no output'])[-1][:200]}")
            open_ = [t for t in T if not finished(t)]; dead = {t["id"] for t in open_ if (f := failed(t))["code"] == now and f["tries"] >= 2}; names = {t["job"] for t in T}; ready = [t for t in open_ if t["id"] not in live and t["id"] not in dead and all(a in names and not any(o["job"] == a for o in open_) for a in t["after"])]
            for t in ready:
                if sum(q[1]["slots"] for q in live.values()) + min(t["slots"], x.get("workers", 3)) > x.get("workers", 3): break
                os.makedirs(t["dir"], exist_ok=True); t["code"] = now; log = open(os.path.join(t["dir"], "log.txt"), "w", encoding="utf-8"); live[t["id"]] = (subprocess.Popen([sys.executable, *(os.path.join(HERE, t["cmd"][0]), *t["cmd"][1:])], cwd=HERE, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}), t, time.time(), log)
            avg = [s for v in took.values() for s in v]; left = sum(sum(took.get(t["job"], avg)) / max(len(took.get(t["job"], avg)), 1) for t in open_) / max(x.get("workers", 3), 1) / 3600; state = (len(T) - len(open_), sum(t["id"] not in live and t["id"] not in dead for t in open_), len(dead), len(live))
            json.dump(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), finished=state[0], waiting=state[1], failed=sorted(dead), running=sorted(live), hours_left=round(left, 1), list_error=bad), open(os.path.join(BASE, "STATUS.json"), "w"), indent=1)
            if state != last: say(f"{state[0]} finished, {state[3]} running, {state[1]} waiting, {state[2]} failed" + (f", about {left:.1f} h left" if avg and open_ else "") if live else f"Nothing to run now: {state[0]} finished, {state[2]} failed, {state[1]} waiting for those. Leave this window open, new experiments start by themselves."); last = state
            if QUICK and not live: return
            time.sleep(2 if QUICK else 20 if not live else 5)
    except KeyboardInterrupt: say("stopping. Finished jobs are kept, the same command continues."); [kill(q[0]) for q in live.values()]
if __name__ == "__main__": main()
