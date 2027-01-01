"""Combinations of difficult conditions.   python last.py --only combos      (stack.py starts it. Can be stopped and restarted.)
Six features in 32 combinations (a half design: every single effect and every pair can still be told apart), on 5 worlds with 3 seeds = 480 datasets.
         noise (level 0.10, not 0.02) | few sensors (8, not 64) | many states (two copies of the world side by side) | late actions (4 steps) | rule switches once, untold | gap (episodes never enter the middle 40% of one state)
Here: the first version of TFBrain, its neural version, LSTM and Transformer on the same episodes and the same 300 labels. The final version runs on the same data with "pipeline.py combo"."""
import argparse, copy, json, os, queue, sys, time, traceback, multiprocessing as mp
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path[:0] = [HERE, ROOT]
import torch, torch.nn.functional as F
import blocks as B, many, many_ours as MO
from blocks import W, DEV, clock
from tfbrain_wm.check import measure
H8 = W.HIST; D = MO.D; CH = 64; FEATURES = ("noise", "few sensors", "many states", "late actions", "rule switches", "gap"); WORLDS = ("pendulum", "lotka", "lorenz", "sir", "rossler"); STATE = dict(pendulum=2, lotka=0, lorenz=2, sir=0, rossler=0); GROUP = 32
RECIPES = [r for r in ([int(x) for x in f"{i:06b}"] for i in range(64)) if sum(r) % 2 == 0]      # half design: an even number of features. Main effects and pairs are not mixed with each other
RIVAL = dict(steps=2., d=256)                                                                      # one middle setting for LSTM and Transformer everywhere: twice the steps and twice the width of the main run

class Twin:
    """two copies of a world side by side, both get the same action"""
    def __init__(s, w): s.w, s.d = w, len(w.names); s.name = w.name + "_twin"; s.names = w.names + [n + "_b" for n in w.names]; s.u, s.drive, s.rule = w.u, w.drive, w.rule
    def init(s, n, g): return torch.cat([s.w.init(n, g), s.w.init(n, g)], -1)
    def act(s, n, g): return s.w.act(n, g)
    def step(s, x, u, rule=None): return torch.cat([s.w.step(x[..., :s.d], u, rule), s.w.step(x[..., s.d:], u, rule)], -1)
    def valid(s, x): return s.w.valid(x[..., :s.d]) & s.w.valid(x[..., s.d:])
def dataset(world, recipe, seed, c):
    noise, few, twin, late, switch, gap = recipe; w0 = W.make(world); w = Twin(w0) if twin else w0; sen = W.Sensors(w, seed, DEV, noise=.1 if noise else .02, channels=8 if few else CH); i = STATE[world]; late = 4 if late else 0; T8 = c["T"] + H8; R = [copy.deepcopy(w0.rule) for _ in "ab"]; e, t = w0.drive; R[0][e][t] *= .6; R[1][e][t] *= 1.4
    def run(n, K, g):
        s = w.init(n, g); S, U = [s], []; a = torch.rand(n, device=DEV, generator=g) < .5; k = torch.randint(K, (n,), device=DEV, generator=g)
        for j in range(K): u = w.act(n, g); s = torch.where((a ^ (j >= k))[:, None], w.step(s, u, R[0]), w.step(s, u, R[1])) if switch else w.step(s, u); S.append(s); U.append(u)
        S, U = torch.stack(S, 1), torch.stack(U, 1); ok = (w.valid(S) & torch.isfinite(S).all(-1)).all(1); return S[ok], U[ok]
    g = torch.Generator(DEV).manual_seed(seed); S, U = run(4000, T8 - 1 + late, g); x = S[..., i]; lo, hi = (float(torch.quantile(x.flatten()[:1_000_000], q)) for q in (.3, .7)); n = c["n_cell"]; keep, tries = [], 0
    while True:
        k = ~((x > lo) & (x < hi)).any(1) if gap else torch.ones(len(S), dtype=torch.bool, device=DEV); keep.append((S[k], U[k])); tries += 1
        if sum(len(a) for a, _ in keep) >= n or tries > 60: break
        S, U = run(4000, T8 - 1 + late, g); x = S[..., i]
    S, U = (torch.cat(v)[:n] for v in zip(*keep)); S, U = S[:, :T8], U[:, late:]; assert len(S) >= 100, "too few episodes with a gap"      # late: the action shown at step t works at step t + late
    a, b = run(c["Eo"] + 60, H8 - 1 + c["H"] + late, torch.Generator(DEV).manual_seed(500_000 + seed)); a, b = a[:c["Eo"], :H8 + c["H"]], b[:c["Eo"], late:]
    clean = copy.copy(sen); clean.noise = 0.; pc = lambda o: F.pad(o, (0, CH - o.shape[-1])); ps = lambda s: F.pad(s, (0, D - s.shape[-1])); fr = clean(S[:, :, None], None); d = S.shape[-1]; go = torch.Generator(DEV).manual_seed(900_000 + seed); obs = lambda o: o + sen.noise * torch.randn(o.shape, device=DEV, generator=go)
    e = torch.randint(len(S), (c["few"],), device=DEV, generator=g); f = torch.randint(H8 - 1, T8 - 1, (c["few"],), device=DEV, generator=g); y = S[e, f]; m = measure(obs(fr), U, y, torch.stack([e, f], 1)); m["train_episodes"] = len(S); m["label_values"] = [[round(float(v), 4) for v in q] for q in y.T]; m["start_in_gap"] = float(((a[:, H8 - 1, i] > lo) & (a[:, H8 - 1, i] < hi)).float().mean())
    return dict(world=world, recipe=recipe, seed=seed, names=w.names, dims=d, frames=pc(fr), U=U, noise=sen.noise, chan=pc(torch.ones(fr.shape[-1], device=DEV)), labels=(e, f, ps(y)), T=dict(O=pc(obs(clean(a[:, :H8, None], None))), U=b, S=ps(a), sd=ps(a[:, H8 - 1:].flatten(0, 1).std(0) + 1e-6)), measured=m, inside=(a[:, H8 - 1, i] > lo) & (a[:, H8 - 1, i] < hi))
def errors(P, x):
    """P [n, H, D]: mean error over the real states, all test starts, and split by whether the start lies in the gap region"""
    d, T = x["dims"], x["T"]; l, h = x["labels"][2].amin(0), x["labels"][2].amax(0); r = .25 * (h - l); P = torch.minimum(torch.maximum(torch.nan_to_num(P, 0., 0., 0.), l - r), h + r)[..., :d]; e = ((P - T["S"][:, H8:, :d]) / T["sd"][:d]).pow(2).mean(-1).sqrt().clamp(max=2.); q = lambda k: float(e[k].mean()) if k.any() else None; return dict(mean=float(e.mean()), e1=float(e[:, 0].mean()), elast=float(e[:, -1].mean()), start_in_gap=q(x["inside"]), start_outside=q(~x["inside"]))
def stack(X, k): L = [x["T"][k] for x in X]; n = min(map(len, L)); return torch.stack([a[:n] for a in L])
def cells(): return [(w, r, s) for s in (100, 101, 102) for w in WORLDS for r in RECIPES]
def group_cells(group, c): A = cells() if not c["quick"] else [(w, r, 100) for w in ("lotka", "pendulum", "lorenz", "sir", "rossler") for r in (RECIPES[0], RECIPES[-1], [0, 1, 0, 0, 0, 1])]; return A[group * GROUP:(group + 1) * GROUP]
def combos(group, method, c):
    X = [dataset(*q, c) for q in group_cells(group, c)]; seeds = [x["seed"] for x in X]; T8 = c["T"] + H8; all_ = lambda x, a, b: torch.stack(torch.meshgrid(torch.arange(len(x["frames"]), device=DEV), torch.arange(a, b, device=DEV), indexing="ij"), -1).flatten(0, 1)
    if method in ("tfbrain", "neural"):
        Q = {k: [x[k] for x in X] for k in ("frames", "noise", "chan", "U", "dims", "labels")}; Q["pairs"] = [all_(x, H8 - 1, T8 - 1) for x in X]; Q["wins"] = [all_(x, H8 - 1, T8 - 8) for x in X]; m, sec = clock(MO.fit, Q, seeds, method == "neural", c["tf_steps"]); n = min(len(x["T"]["O"]) for x in X); z = m.encode(stack(X, "O")[:, :, -1]); P = MO.roll(m, z, stack(X, "U")[:, :, H8 - 1:]); true = stack(X, "S")[:, :, H8 - 1]
        eyes = [float(((z[a] - true[a])[:, :x["dims"]] / x["T"]["sd"][:x["dims"]]).pow(2).mean(-1).sqrt().clamp(max=2.).mean()) for a, x in enumerate(X)]; rule = MO.roll(m, true, stack(X, "U")[:, :, H8 - 1:])
    else:
        J, L = 4, 16; steps = int(c["seq_steps"] * RIVAL["steps"]); m, sec = clock(many.train, method, torch.stack([F.pad(x["frames"], (0, 0, 0, 0, 0, max(len(y["frames"]) for y in X) - len(x["frames"]))) for x in X]), torch.stack([F.pad(x["U"], (0, 0, 0, max(len(y["U"]) for y in X) - len(x["U"]))) for x in X]), [all_(x, 0, T8 - L - J + 1) for x in X], tuple(torch.stack([x["labels"][q] for x in X]) for q in range(3)), torch.tensor([x["noise"] for x in X], device=DEV)[:, None, None, None] * torch.stack([x["chan"] for x in X])[:, None, None], seeds, steps, L=L, J=J, d=64 if c["quick"] else RIVAL["d"], lr=1e-3, chan=torch.stack([x["chan"] for x in X]))
        P = torch.cat([many.predict(m, stack(X, "O")[:, i:i + 64], stack(X, "U")[:, i:i + 64]) for i in range(0, stack(X, "O").shape[1], 64)], 1); eyes = rule = None
    out = []
    for a, x in enumerate(X):
        n = P.shape[1]; x["T"] = {k: v[:n] if k != "sd" else v for k, v in x["T"].items()}; x["inside"] = x["inside"][:n]; o = dict(world=x["world"], recipe=dict(zip(FEATURES, x["recipe"])), seed=x["seed"], measured=x["measured"], error=errors(P[a], x))
        if eyes: o.update(eyes=eyes[a], rule_error=errors(rule[a], x)["mean"])
        if method == "tfbrain": o.update(terms=int((m.A[a] != 0).sum()), equation=m.coef(a, x["names"]))
        out.append(o)
    return dict(cells=out, train_s=sec, models=len(X))

def save(d, r, block, args, t0): os.makedirs(d, exist_ok=True); json.dump(dict(r, block=block, args=args, seconds=time.time() - t0), open(d + "/tmp.json", "w"), indent=1, default=float); os.replace(d + "/tmp.json", d + "/metrics.json")
def work(q, quick, out):
    torch.set_num_threads(max(1, (os.cpu_count() or 4) // 8)); c = {**B.CFG, **(B.QUICK if quick else {}), "quick": quick, "n_cell": 200 if quick else 600}
    while mp.parent_process().is_alive():
        try: k, a = q.get(timeout=20)
        except queue.Empty: return
        t0 = time.time()
        try:
            save(os.path.join(out, "last", k, "_".join(map(str, a.values()))), combos(**a, c=c), k, a, t0)
            print(time.strftime("[%m-%d %H:%M:%S]"), k, *a.values(), f"{time.time() - t0:.0f}s", flush=True)
        except Exception: open(os.path.join(out, "failures.log"), "a").write(f"\n=== {k} {a}\n{traceback.format_exc()}"); print("FAILED", k, a, traceback.format_exc().splitlines()[-1], flush=True)
        if DEV.type == "cuda": torch.cuda.empty_cache()
def todo(out, quick):
    n = -(-len(cells()) // GROUP) if not quick else 1; J = [("combos", dict(group=g, method=m)) for g in range(n) for m in ("tfbrain", "neural", "transformer", "lstm")]
    return [j for j in J if not os.path.exists(os.path.join(out, "last", j[0], "_".join(map(str, j[1].values())), "metrics.json"))]
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("--quick", action="store_true"); p.add_argument("--workers", type=int, default=3); p.add_argument("--only"); a = p.parse_args(); out = os.path.join(ROOT, "results_quick" if a.quick else "results"); say = lambda *x: print(time.strftime("[%m-%d %H:%M:%S]"), *x, flush=True)
    if not torch.cuda.is_available() and not a.quick: sys.exit("PyTorch cannot see your GPU.")
    pick = lambda: [j for j in todo(out, a.quick) if not a.only or a.only in " ".join([j[0], *map(str, j[1].values())])]; J = pick(); say(f"{len(J)} jobs left")
    if J: ctx = mp.get_context("spawn"); q = ctx.Queue(); [q.put(j) for j in J]; X = [ctx.Process(target=work, args=(q, a.quick, out), daemon=True) for _ in range(min(a.workers, len(J)))]; [x.start() for x in X]; [x.join() for x in X]
    J = pick(); say(f"{len(J)} jobs are missing. See failures.log, or run the same command again." if J else "LAST RUN DONE.")
if __name__ == "__main__": main()
