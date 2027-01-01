"""Transformer, LSTM and GRU on the three real machines, on exactly the test windows, training episodes and 300 labelled rows of our own runs (results/pipe/real, _redo1).
stack.py starts the jobs. By hand:   python real_rivals.py test --out DIR name=emps "change=as it is" kind=lstm
tune    5 settings per model and machine, development seed 900. Only the training part of the recordings is used: first 64% to train, 64 to 80% to compare the settings. No test data
test    the best setting, seeds 100 to 104, on the seen and the new situation
table   everything next to our equation and our neural version -> results/pipe/REAL_RIVALS.md
The rivals see the 8 past frames and the past commands, their answers are limited to the labelled range, like ours."""
import json, os
import numpy as np, torch
import pipeline as P
from pipeline import FI, FM, WH, DEV, H8
KINDS, MACHINES, CHANGES = FI.KINDS, WH.MACHINES, WH.CHANGE
where = lambda base, block, *a: os.path.join(base, block, "_".join(str(v) for v in a).replace(" ", "-"), "metrics.json")

def fit(name, change, kind, config, seeds, c, base=None):
    X = dict(f=[], u=[], win=[], le=[], lf=[], ly=[]); tests = {}; cfg = dict(FM.CONFIGS[config]); steps = int(c["seq_steps"] * cfg.pop("steps", 1.)); J = cfg.get("J", 4); L = min(16, c["T"] - J)
    for s in seeds:
        _, _, S, Y, U, ok, te, _, info = WH.machine(name, change, s, c); old = base and where(base, "real", s, name, change, "redo1")
        if old and not c["quick"]: assert np.allclose(info["not_covered"], json.load(open(old))["not_covered"], atol=1e-6), f"not the same test windows as {old}"
        i = S.shape[-1] - 1 - (2 if change == "state visible" else 0)      # this sensor is the command that led to the frame
        a, b = S[:, H8:, i].flatten().double(), U.flatten().double(); sd = b.std() / a.std(); mu = b.mean() - sd * a.mean(); assert (a * sd + mu - b).abs().max() < 1e-3 * sd, "the commands do not line up with the frames"
        e, t = ok.nonzero().unbind(1); q = torch.randperm(len(e), device=DEV, generator=torch.Generator(DEV).manual_seed(55 + s))[:c["few"]]; e, t = e[q], t[q] + H8 - 1      # the rows pipeline.real gives to our method
        X["f"].append(S); X["u"].append(S[:, 1:, i]); X["win"].append(torch.cartesian_prod(torch.arange(len(S), device=DEV), torch.arange(S.shape[1] - L - J + 1, device=DEV))); X["le"].append(e); X["lf"].append(t); X["ly"].append(Y[e, t])
        for h, v in te.items(): tests.setdefault(h, []).append(dict(v, O=v["o0"], U=((v["U"] - mu) / sd).float()))
    return FI.fit_rivals(kind, X, tests, 0., seeds, steps, L, cfg)
def tune(c, base, name, kind, config):
    keep = WH.recordings
    def part(n): A, _, k = keep(n); A = [tuple(x[:int(.8 * len(x))] for x in r) for r in A]; return A, A, k
    WH.recordings = part
    try: r = fit(name, "as it is", kind, config, [900], c)
    finally: WH.recordings = keep
    return dict(r, score=r["runs"][0]["seen"]["mean"])
def test(c, base, name, change, kind):
    score = {i: json.load(open(p))["score"] for i in range(len(FM.CONFIGS)) if os.path.exists(p := where(base, "real_tune", name, kind, i))}; assert len(score) == len(FM.CONFIGS) or c["quick"], "tuning runs are missing"
    k = min(score, key=score.get) if score else 0; return dict(fit(name, change, kind, k, P.seeds_of(c, 5), c, base), picked=k, tuning=score)
def table(c, base):
    seeds = P.seeds_of(c, 5); out, txt = {}, ["# Real machines, same test windows for everybody", "", f"Mean error over {len(seeds)} seeds. In brackets: in how many seeds our equation is better.", ""]
    for h in ("seen", "new"):
        txt += [f"## {h} situation", "", "| Machine | Training data | Equation | Neural version | " + " | ".join(k.upper() if k != "transformer" else "Transformer" for k in KINDS) + " |", "|---" * (4 + len(KINDS)) + "|"]
        for n in MACHINES:
            for x in CHANGES:
                ours = [json.load(open(p)) for s in seeds if os.path.exists(p := where(base, "real", s, n, x, "redo1"))]; r = {"equation": [m["tfbrain"][h]["mean"] for m in ours], "neural": [m["neural"][h]["mean"] for m in ours]}
                for k in KINDS: r[k] = [q[h]["mean"] for q in json.load(open(where(base, "real_rivals", n, x, k)))["runs"]] if os.path.exists(where(base, "real_rivals", n, x, k)) else []
                show = lambda k: "-" if not r[k] else f"{np.mean(r[k]):.3f}" + (f" ({sum(a < b for a, b in zip(r['equation'], r[k]))} of {len(seeds)})" if k != "equation" and len(r["equation"]) == len(r[k]) else ""); out[f"{h}, {n}, {x}"] = r; txt.append(f"| {n} | {x} | " + " | ".join(show(k) for k in r) + " |")
        txt.append("")
    open(os.path.join(base, "REAL_RIVALS.md"), "w", encoding="utf-8").write("\n".join(txt)); print("\n".join(txt)); return dict(errors=out)
if __name__ == "__main__": P.main(globals())
