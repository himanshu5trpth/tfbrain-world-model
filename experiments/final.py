"""fit_rivals: trains the Transformer, LSTM and GRU for all seeds at once and scores them.      repair: the world changes in five ways, find the ONE term that changed from 50 or 200 new steps and add it to the model."""
import copy, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path[:0] = [HERE, ROOT]
import torch
import blocks as B, many
from blocks import W, M, R, DEV, clock
H8 = W.HIST; KINDS = ("transformer", "lstm", "gru"); WORLDS = ("pendulum", "lotka", "lorenz", "sir", "cartpole", "rossler"); TAU = .06      # TAU: the same alarm level as the fault tests

def fit_rivals(kind, X, tests, noise, seeds, steps, L, cfg):
    Y = torch.stack(X["ly"]); m, sec = clock(many.train, kind, torch.stack(X["f"]), torch.stack(X["u"]), X["win"], (torch.stack(X["le"]), torch.stack(X["lf"]), Y), noise, seeds, steps, L=L, **cfg); r = Y.amax(1) - Y.amin(1); lo, hi = Y.amin(1) - .25 * r, Y.amax(1) + .25 * r; runs = [dict(seed=s) for s in seeds]
    for h, Q in tests.items():
        if not Q: continue
        n = max(len(q["U"]) for q in Q); pad = lambda x: torch.cat([x, x[:1].expand(n - len(x), *x.shape[1:])]); P = many.predict(m, torch.stack([pad(q["O"]) for q in Q]), torch.stack([pad(q["U"]) for q in Q]))
        for i, q in enumerate(Q): p = P[i, :len(q["U"])]; runs[i][h] = B.roll_err(torch.minimum(torch.maximum(torch.nan_to_num(p, 0., 0., 0.), lo[i]), hi[i]), q); runs[i][h + "_unlimited"] = B.roll_err(p, q)["mean"]
    return dict(runs=runs, config=dict(cfg, steps=steps), params=m.params, train_s_all_seeds=sec)

def changes(w, sd):
    if w.name == "cartpole": return {"nothing": ({}, None), "gravity x0.7": ({"g": .7}, None), "gravity x1.3": ({"g": 1.3}, None), "push x0.5": ({"a": .5}, None), "push reversed": ({"a": -1.}, None)}
    def mul(p, f): r = copy.deepcopy(w.rule); r[p[0]][p[1]] *= f; return r, p
    return {"nothing": (w.rule, None), "main term x0.6": mul(w.drive, .6), "main term x1.4": mul(w.drive, 1.4), "action reversed": mul(w.action, -1.), "new friction": w.faulty("friction", .3, sd)}
class Patch:
    """What changed since training? First the model's old mistakes are fitted on old data and taken out. In what is left on the new steps, every possible term is tried alone.
    The one that explains most is added to the model, if it is big enough (TAU, as in the fault tests) and sure enough (4 standard errors)."""
    def __init__(self, m, C, u, C2):
        self.m = m; L, E = self.gap(C, u, C2); s = L.pow(2).mean(0).sqrt(); X = L / s; self.old = torch.linalg.solve(X.T @ X + 1e-3 * len(X) * torch.eye(len(s), dtype=X.dtype, device=X.device), X.T @ E) / s[:, None]; self.sd = (C2 - C).double().std(0)
    def gap(self, C, u, C2): return R.design(self.m.terms, self.m.names, C, u).double(), (C2 - self.m.predict(C, u)).double()
    def find(self, C, u, C2):
        L, E = self.gap(C, u, C2); E = E - L @ self.old; ll = L.pow(2).sum(0)[:, None]; d = L.T @ E / ll; se = ((E.pow(2).sum(0)[None] - d.pow(2) * ll).clamp(min=0) / max(len(L) - 1, 1) / ll).sqrt(); size = d.abs() * (ll / len(L)).sqrt() / self.sd; size = torch.where(d.abs() > 4 * se, size, torch.zeros_like(size))
        i, q = divmod(int(size.argmax()), size.shape[1]); s = float(size[i, q]); t = self.m.terms[i]; add = float(d[i, q])
        if s < TAU: return self.m.predict, None
        m, names = self.m, self.m.names
        def step(s_, u_): v = R.design([t], names, s_, u_)[..., 0]; o = m.predict(s_, u_).clone(); o[..., q] = o[..., q] + add * v; return torch.minimum(torch.maximum(o, m.lo), m.hi)
        return step, dict(eq=names[q], term=t, add=add, size=s)
FT = [(500, 3e-4), (2000, 3e-4), (500, 3e-3)]
def repair(world, seed, c):
    w = W.make(world); sen = W.Sensors(w, seed, DEV); D, g = B.data(w, seed, c); eq, bb = B.tf(w, sen, D, seed, c), B.tf(w, sen, D, seed, c, black_box=True); Q = B.rows(w, sen, D, g, c["rows"]); out = {}; T = {h: B.openloop(w, sen, c, seed, h == "held") for h in ("same", "held")}
    bb.terms = eq.terms; rb = B.tf_reading(bb, Q, w); out["neural_read"] = dict(B.eq_score(rb.coef("belief"), w.rule, w.exact), r2=[float(x) for x in rb.r2["belief"]], equation=rb.coef("belief")); out["equation_read"] = dict(B.eq_score(eq.coef(), w.rule, w.exact), terms=int((eq.A != 0).sum()))
    for h, q in T.items():
        U = q["U"][:, H8 - 1:]; a, b = (B.roll(m.predict, m.encode(q["o0"]), U) for m in (eq, bb)); both = B.roll(rb.step("belief"), bb.encode(q["o0"]), U); out["error_" + h] = dict(equation=B.roll_err(a, q)["mean"], neural=B.roll_err(b, q)["mean"], equation_read_from_neural=B.roll_err(both, q)["mean"]); out["disagree_" + h] = float(((a - b) / q["sd"]).pow(2).mean(-1).sqrt().clamp(max=2.).mean())      # needs no labels and no truth
    enc = {n: (m, m.encode(Q["o"]), m.encode(Q["o2"])) for n, m in (("equation", eq), ("neural", bb))}; P = {n: Patch(m, a, Q["u"], b) for n, (m, a, b) in enc.items()}; S, U, ok = D; s, u = S[:, H8 - 1:-1][ok], U[ok]; sd = {t: float(R.design([t], w.names, s, u)[:, 0].std()) for t in R.library(w.names)}; bb.probe = B.IDENT; see = {"equation": lambda o, _: eq.encode(o), "neural": lambda o, _: bb.encode(o)}
    out["changes"] = {}
    for name, (rule, target) in changes(w, sd).items():
        pl = lambda step, n: B.plan(w, sen, c, seed, step, see[n], rule=rule); o = dict(B.bounds(w, c, seed, rule), target=target, before={n: pl(m.predict, n) for n, (m, _, _) in enc.items()}); (S2, U2, ok2), g2 = B.data(w, seed, c, rule, 100, 7); N = B.rows(w, sen, (S2, U2, ok2), g2, 1000); k = torch.randperm(len(N["u"]), device=DEV, generator=g2)
        for n in (50, 200):
            i = k[:n]; r = {}
            for a, p in P.items(): step, what = p.find(p.m.encode(N["o"][i]), N["u"][i], p.m.encode(N["o2"][i])); r[a] = dict(reward=pl(step, a) if what else o["before"][a], what=what)
            torch.manual_seed(seed); r["finetuned"] = [pl(M.finetune(bb, N["o"][i], N["u"][i], N["o2"][i], max(5, int(st * c["steps"] / 8000)), lr, scale=bb.sd).predict, "neural") for st, lr in FT]; o[n] = r
        out["changes"][name] = o
    return out
