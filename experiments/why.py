"""Data of the three real machines (wind tunnel, EMPS, Silverbox), each tested in a situation not seen in training.
Three kinds of training data: as it is, no gap (some of the new situation is added to training), state visible (the state is given as a sensor).
split: every error is split in two, reading the state from the sensors, and predicting from the TRUE start state."""
import copy, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path[:0] = [HERE, ROOT]
import numpy as np, torch, torch.nn.functional as F
import blocks as B, fit_map as FM
from blocks import W, TB, DEV
H8 = W.HIST; MACHINES = ("fan", "emps", "silverbox"); CHANGE = ("as it is", "no gap", "state visible"); GAPS = dict(pendulum=2, lotka=0, lorenz=2); CUT = ("none", "gap 10%", "gap 20%", "gap 40%", "random 40%")

def recordings(name):
    """training recordings, new-situation recordings: lists of (sensors, states, command that led to each row), and the step length in rows"""
    t = lambda x: torch.tensor(x, dtype=torch.float32, device=DEV)
    if name == "fan": Z = np.load(os.path.join(ROOT, "data", "fan.npz")); f = lambda k: tuple(t(Z[f"{k}_{q}"]) for q in "oyu"); return [f("slow"), f("fast")], [f("half")], 1
    Z = np.load(os.path.join(ROOT, "data", "machines.npz")); f = lambda k: (lambda x: (x[:, [0, 2]], x[:, :2], x[:, 2]))(t(Z[f"{name}_{k}"])); return [f("train")], [f("new")], int(Z[name + "_k"])
def machine(name, change, seed, c):
    A, N, k = recordings(name); T, H = c["T"], c["H"]; g = torch.Generator(DEV).manual_seed(seed); names = ["w1", "w2"] if name == "fan" else ["p", "v"]
    if change == "state visible": A, N = ([(torch.cat([o, y], 1), y, u) for o, y, u in R] for R in (A, N))
    first = lambda R, a, b: [tuple(x[int(a * len(x)):int(b * len(x))] for x in r) for r in R]; train, seen, spare, new = first(A, 0, .8), first(A, .8, 1), first(N, 0, .5), first(N, .5, 1)      # new situation: first half may be used to repair, second half is only for testing
    if change == "no gap": train = train + spare
    mu, sd = torch.cat([r[0] for r in train]).mean(0), torch.cat([r[0] for r in train]).std(0) + 1e-6; ys = torch.cat([r[1] for r in first(A, 0, .8)]).std(0)
    def cut(R, n, L, gen):
        O, Y, U = [], [], []
        for o, y, u in R: s = torch.randint(len(o) - (L + 1) * k, (n // len(R),), device=DEV, generator=gen)[:, None] + k * torch.arange(L, device=DEV); O.append(((o - mu) / sd)[s]); Y.append(y[s]); U.append(u[s[:, :-1] + k])      # U[:, j] leads from row j to row j + 1
        return torch.cat(O), torch.cat(Y), torch.cat(U)
    S, Y, U = cut(train, c["n_ep"], T + H8, g); U = U[:, H8 - 1:]; te = torch.Generator(DEV).manual_seed(500_000 + seed); tests = {}
    for n, R in (("seen", seen), ("new", new)): o, y, u = cut(R, c["Eo"], H8 + H, te); tests[n] = dict(o0=o[:, :H8], S=y, U=u, sd=ys)
    q = torch.cat([r[1] for r in first(A, 0, .8)]); miss = missing(q, tests["new"]["S"][:, H8 - 1:].flatten(0, 1)); so, sy, _ = cut(spare, 30, H8, te); return names, FM.Frames(S.shape[-1]), S, Y, U, torch.ones_like(U, dtype=torch.bool), tests, dict(encoder="stack"), dict(not_covered=miss, repair=(so, sy[:, -1]))
def missing(train, test, bins=20):
    """share of test values, per state, that fall where training has almost nothing (under a tenth of an even share) or that lie outside its range"""
    o = []
    for i in range(train.shape[1]): lo, hi = train[:, i].min(), train[:, i].max(); b = lambda x: ((x[:, i] - lo) / (hi - lo) * bins).floor().long(); h = torch.bincount(b(train).clamp(0, bins - 1), minlength=bins).float() / len(train); j = b(test); o.append(float(((j < 0) | (j >= bins + 1) | (h[j.clamp(0, bins - 1)] < .1 / bins)).float().mean()))
    return o
def clean(world, cut, seed, c):
    w = W.make(world); sen = W.Sensors(w, seed, DEV); i = GAPS[world]; (S, U, ok), g = B.data(w, seed, c); x = S[..., i]; q = lambda p: float(torch.quantile(S[:, H8 - 1:][ok.any(1)][..., i].flatten()[:1_000_000], p)); inside = lambda x, p: (x > q(.5 - p / 2)) & (x < q(.5 + p / 2)); now, nxt = x[:, H8 - 1:-1], x[:, H8:]
    if cut != "none": gap = ok & ~inside(now, .4 if "random" in cut else float(cut[4:6]) / 100) & ~inside(nxt, .4 if "random" in cut else float(cut[4:6]) / 100)
    if cut == "none": pass
    elif "random" in cut:      # the same number of steps goes, but in blocks of 5 anywhere, so useful stretches stay as rare as with a gap
        r = torch.rand(len(ok), ok.shape[1] // 5 + 1, device=DEV, generator=g).repeat_interleave(5, 1)[:, :ok.shape[1]]; keep = float(gap.sum() / ok.sum()); ok = ok & (r < keep)
    else: ok = gap
    T = B.openloop(w, sen, {**c, "Eo": 4000}, seed); m = inside(T["S"][:, H8 - 1, i], .1).nonzero()[:, 0][:c["Eo"]]; T = {k: (v[m] if k != "sd" and v is not None else v) for k, v in T.items()}; return w.names, sen, S, S, U, ok, dict(new=T), {}, dict(state=i, kept=float(ok.float().mean()), test_starts=len(m), windows=int(ok.unfold(1, 8, 1).all(-1).sum()))
def split(m, q):
    """eyes: error of the state read at the start. rule: prediction error from the TRUE start. both: prediction error as used. Each per state and on average"""
    x, t, U = m.encode(q["o0"]), q["S"][:, H8 - 1], q["U"][:, H8 - 1:]; f = lambda p: [float(v) for v in ((torch.nan_to_num(p, 1e3, 1e3, -1e3) - q["S"][:, H8:H8 + U.shape[1]]) / q["sd"]).clamp(-2, 2).pow(2).mean(0).sqrt().mean(0)]; e = [float(v) for v in ((x - t) / q["sd"]).clamp(-2, 2).pow(2).mean(0).sqrt()]
    return dict(eyes=e, rule=f(B.roll(m.predict, t, U)), both=f(B.roll(m.predict, x, U)), mean=B.roll_err(B.roll(m.predict, x, U), q)["mean"])
def run(j, c):
    a = j[1]; names, sen, S, Y, U, ok, tests, enc, info = machine(a["name"], a["change"], a["seed"], c) if j[0] == "real" else clean(a["name"], a["change"], a["seed"], c); rep = info.pop("repair", None); e, t = ok.nonzero().unbind(1); k = torch.randperm(len(e), device=DEV, generator=torch.Generator(DEV).manual_seed(55 + a["seed"]))[:c["few"]]; lab = (e[k], t[k], Y[e[k], t[k] + H8 - 1]); out = dict(info)
    for n, kw in (("equation", {}), ("neural", dict(black_box=True))):
        m = TB.fit(sen, S, U, ok, names, a["seed"], steps=c["tf_steps"], rows=min(12000, c["rows"]), labels=lab, **enc, **kw); out[n] = {h: split(m, q) for h, q in tests.items()}
        if n == "equation": out["text"] = m.equation()
        if rep is None or a["change"] != "as it is": continue
        torch.manual_seed(a["seed"]); m2 = copy.deepcopy(m); [p.requires_grad_(True) for p in m2.enc.parameters()]; opt = torch.optim.AdamW(m2.enc.parameters(), 3e-4, weight_decay=1e-4); h8 = torch.arange(H8, device=DEV); ol, yl = S[lab[0][:, None], lab[1][:, None] + h8], lab[2]; so, sy = rep; lo, hi = torch.minimum(m.lo, sy.amin(0)), torch.maximum(m.hi, sy.amax(0)); m2.lo, m2.hi = lo, hi
        for _ in range(500 if c["tf_steps"] > 1000 else 20): b = torch.randint(len(ol), (64,), device=DEV); l = F.mse_loss(m2.encode(ol[b]) / m.sd, yl[b] / m.sd) + F.mse_loss(m2.encode(so) / m.sd, sy / m.sd); opt.zero_grad(); l.backward(); opt.step()
        [p.requires_grad_(False) for p in m2.parameters()]; out[n + ", 30 new labels for the eyes"] = {h: split(m2, q) for h, q in tests.items()}
    return out

name = lambda j: "_".join(str(v) for v in j[1].values()).replace(" ", "-").replace("%", "pct")
