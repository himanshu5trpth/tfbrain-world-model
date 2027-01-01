"""From transparency to cause and effect.   python causes.py causes --out DIR world=lag case=fake seed=100
We change ONE named quantity by hand in the true world (by one usual spread), leave everything else alone, and look at all others 10 steps later. That real effect is the answer every method must predict.
world   lag, square, switch: three quantities a, b, c, where c drives a.      lotka, lorenz, sir: the worlds as they are (case "real")
case    cause    a really drives b
        fake     c drives both, so a and b move together, but changing a does nothing to b. c is one of the named quantities
        hidden   the same as fake, but nobody names c. Here every method that only sees a and b may be fooled
methods equation (ours) | neural (our neural version) | regression_all (a straight line on all named quantities) | regression_pair (plain correlation: a straight line on the one that is changed)
        SHAP, LIME, IG, Jacobian of the neural version: they give no effect size, so they are only asked WHICH links exist"""
import numpy as np, torch
import pipeline as P, rivals as V
from pipeline import B, W, DEV, H8, R, full
K, LINK = 10, .05      # steps after the change; an effect under 5% of the usual spread counts as no link (for the truth and for every method)

class Three(W.World):
    """c follows the action. a follows c. b follows a (cause) or c (fake)"""
    def __init__(s, kind, cause):
        q = "a" if cause else "c"; a = {"lag": "c", "square": "c*c", "switch": "c"}[kind]; b = {} if kind == "switch" else {"a" if cause else a: .12}
        super().__init__(kind, ["a", "b", "c"], {"a": {a: .15, "a": -.15}, "b": {**b, "b": -.12}, "c": {"u": .5, "c": -.08}}, (-1., 1.), [(0., 1.)] * 3, [(0., 1.)] * 3, (0, 0., 9.), None, None, None, None); s.sw = {"a": 0, "c": 2}[q] if kind == "switch" else None
    def init(s, n, g, task=False): c = 3 * torch.rand(n, device=g.device, generator=g) - 1.5; e = lambda: .3 * torch.randn(n, device=g.device, generator=g); f = c * c if s.name == "square" else c; return torch.stack([f + e(), (2.1 * (c > 0).float() if s.name == "switch" else f) + e(), c], -1)      # a and b start close to what c makes of them
    def delta(s, x, u, rule=None): d = super().delta(x, u, rule); return d if s.sw is None else d + torch.stack([0 * u, .25 * (x[..., s.sw] > 0).float(), 0 * u], -1)

def effects(step, x, U, i, size, limit=None):
    """what changes in every quantity K steps after quantity i was changed by size"""
    y = x.clone(); y[:, i] = y[:, i] + size
    if limit: y = limit(y)
    for j in range(K): x, y = step(x, U[:, j]), step(y, U[:, j])
    return y - x
def causes(c, base, world, case, seed, **over):
    w = W.make(world) if case == "real" else Three(world, case == "cause"); d = len(w.names); n = d - (case == "hidden"); names = w.names[:n]; w, sen = P.with_actions(w, P.eight(w, seed, DEV), P.chosen(base, "actions", False)); g = torch.Generator(DEV).manual_seed(seed); S, U, ok = W.rollouts(w, c["n_ep"], c["T"], g); e, t = ok.nonzero().unbind(1); k = torch.randperm(len(e), device=DEV, generator=torch.Generator(DEV).manual_seed(55 + seed))[:c["few"]]
    q = {**P.settings(c, "chosen", base), **over, "labels": (e[k], t[k], S[e[k], t[k] + H8 - 1][:, :n])}; m, b = (full.fit(sen, S, U, ok, names, seed, black_box=v, **q) for v in (False, True))
    N = 400 if c["quick"] else 2000; g = torch.Generator(DEV).manual_seed(800_000 + seed); A, UA, v = W.rollouts(w, N, 25, g); i0 = torch.randint(25 - K, (N,), device=DEV, generator=g); r = torch.arange(N, device=DEV); good = v.all(1); win = A[r[:, None], i0[:, None] + torch.arange(H8, device=DEV)][good]; act = UA[r[:, None], i0[:, None] + torch.arange(K, device=DEV)][good]; x = win[:, -1]; sd = x.std(0); sign = torch.where(torch.rand(len(x), device=DEV, generator=g) < .5, 1., -1.)
    with torch.no_grad(): o = sen(win, g); zm, zb = m.encode(o), b.encode(o)
    # straight lines on recorded data only: quantities now (as our model reads them) -> quantities K steps later
    ep, st = torch.randint(len(S), (20000,), device=DEV, generator=g), torch.randint(U.shape[1] - K, (20000,), device=DEV, generator=g); u_ok = ok.all(1)[ep]; ep, st = ep[u_ok][:8000], st[u_ok][:8000]; h = torch.arange(H8, device=DEV); enc = lambda s: torch.cat([m.encode(sen(S[ep[j:j + 2048, None], s[j:j + 2048, None] + h], g)) for j in range(0, len(ep), 2048)]); now, later = enc(st), enc(st + K); line = lambda X: torch.linalg.lstsq(torch.cat([X, torch.ones_like(X[:, :1])], 1), later).solution; all_ = line(now)
    out = dict(true={}, equation={}, neural={}, regression_all={}, regression_pair={}); rows = []
    for i in range(n):
        size = sign * sd[i]; T = effects(w.step, x, act, i, size); E = dict(equation=effects(m.predict, zm, act, i, size, m.limit), neural=effects(b.predict, zb, act, i, size, b.limit), regression_all=size[:, None] * all_[i], regression_pair=size[:, None] * line(now[:, i:i + 1])[0])
        for j in range(n):
            if i == j: continue
            f = lambda z: float(z.pow(2).mean().sqrt() / sd[j]); tr = T[:, j]; big = f(tr); row = dict(changed=names[i], looked_at=names[j], true=big, true_link=big > LINK)
            for a, z in E.items(): z = z[:, j]; row[a] = dict(size=f(z), link=f(z) > LINK, error=f(z - tr), slope=float((z * tr).sum() / tr.pow(2).sum()) if big > LINK else None)
            rows.append(row)
    # which inputs does the neural version use for every quantity, according to the usual explainers
    X = torch.cat([zb, act[:, :1]], 1); ex = V.explain(lambda v: b.predict(v[:, :n], v[:, n], clamp=False) - v[:, :n], X, seed)
    near = {}      # the true DIRECT links, for the explainers and for the terms of the equation: does j move in one step when i is changed?
    for i in range(n): y = x.clone(); y[:, i] = y[:, i] + sign * sd[i]; near[names[i]] = [bool(((w.step(y, act[:, 0]) - y) - (w.step(x, act[:, 0]) - x))[:, j].abs().max() > 1e-6) for j in range(n)]
    eq = m.coef(); has = lambda t: {f for p in t.replace("[", "").replace("]", "").split("*") for f in [p.split(">")[0]]}; direct = dict(true={}, equation_terms={}, **{a: {} for a in ex})
    for i, a in enumerate(names):
        for j, z in enumerate(names):
            if i == j: continue
            l = f"{a}->{z}"; direct["true"][l] = near[a][j]; direct["equation_terms"][l] = any(a in has(t_) for t_ in eq[z]) if m.kind != "leaf" else None      # a leaf tree has no single terms to look at
            for q_, (one, _) in ex.items(): direct[q_][l] = bool(one[i, j] >= .05 * one[:, j].max())
    importance = {q_: {f"{a}->{z}": float(one[i, j]) for i, a in enumerate(names) for j, z in enumerate(names) if i != j} for q_, (one, _) in ex.items()}      # raw values, so another cut-off can be tried later
    return dict(links=rows, direct=direct, importance=importance, error={a: P.imagine(q_, {h_: {**{k_: v_ for k_, v_ in T_.items() if k_ not in ("S", "sd")}, "S": T_["S"][..., :n], "sd": T_["sd"][:n]} for h_ in ("same", "held") for T_ in [B.openloop(w, sen, c, seed, h_ == "held")]})["error"] for a, q_ in (("equation", m), ("neural", b))}, read_r2=[float(1 - (zm[:, j] - x[:, j]).pow(2).mean() / x[:, j].var()) for j in range(n)], correlation=torch.corrcoef(x[:, :n].T).tolist(), picked=m.history[-1]["picked"], train_s=m.train_s, **m.describe())
if __name__ == "__main__": P.main(dict(causes=causes))
