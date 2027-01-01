"""Shared parts of all experiments: settings, data, test episodes, errors, planning. Also two studies of the first version of TFBrain (method, encoder), started by earlier.py."""
import os, sys, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tfbrain_wm import worlds as W, models as M, reader as R, planner as P, tfbrain as TB
import rivals as V
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CFG = dict(steps=8000, img_steps=8000, seq_steps=5000, sae_steps=8000, n_ep=1500, T=25, rows=30000, img_rows=8000, labels=1000, tf_steps=4000, few=300, E=32, Eo=256, H=50, sur=1500, pn=256, pT=None)
QUICK = dict(steps=400, img_steps=12, seq_steps=40, sae_steps=60, n_ep=300, T=20, rows=4000, img_rows=600, labels=500, tf_steps=200, few=100, E=4, Eo=32, H=20, sur=300, pn=32, pT=12)
sync = lambda: torch.cuda.synchronize() if DEV.type == "cuda" else None
def clock(f, *a, **k): sync(); t = time.perf_counter(); r = f(*a, **k); sync(); return r, time.perf_counter() - t
size = lambda m: int(sum(p.numel() for p in m.parameters()))

def data(w, seed, c, rule=None, n_ep=None, stream=0):
    g = torch.Generator(DEV).manual_seed(1000 * stream + seed); return W.rollouts(w, n_ep or c["n_ep"], c["T"], g, rule), g
def rows(w, sen, D, g, n, nuis=None):
    """transitions for reading: observation now and next, action, true states"""
    S, U, ok = D; e, t = ok.nonzero().unbind(1); k = torch.randperm(len(e), device=DEV, generator=g)[:n]; e, t = e[k].sort().values, t[k][e[k].sort().indices]; h = torch.arange(W.HIST, device=DEV)
    a, b = S[e[:, None], t[:, None] + h], S[e[:, None], t[:, None] + 1 + h]; q = (nuis[e],) if nuis is not None else ()
    chunk = lambda x: torch.cat([sen(x[i:i + 1024], g, *(y[i:i + 1024] for y in q)) for i in range(0, len(x), 1024)]); return dict(o=chunk(a), o2=chunk(b), s=a[:, -1], s2=b[:, -1], u=U[e, t], e=e)
def reading(m, B, w, n_lab, g=None, seed=0, **k):
    i = torch.randperm(len(B["s"]), device=DEV, generator=torch.Generator(DEV).manual_seed(55 + seed))[:n_lab]; return R.read(m, B["o"], B["u"], B["o2"], B["s"][i], w.names, label_idx=i, **k)

def eq_score(coef, rule, exact):
    """learned equation against the true rule, over the equations that can be written exactly"""
    if not exact: return {}
    T = {(e, t): v for e in exact for t, v in rule[e].items() if v != 0}; L = {(e, t): v for e in exact for t, v in (coef.get(e) or {}).items()}; hit = T.keys() & L.keys()
    return dict(f1=2 * len(hit) / max(len(T) + len(L), 1), recall=len(hit) / len(T), precision=len(hit) / max(len(L), 1), extra=len(L) - len(hit), sign=float(np.mean([np.sign(L[k]) == np.sign(T[k]) for k in hit])) if hit else 0.,
                coef_err=float(np.mean([abs(L.get(k, 0) - v) / abs(v) for k, v in T.items()])))

def openloop(w, sen, c, seed, held=False, nuis=None):
    """fresh test episodes for long imagination. held=True keeps each action for 10 steps at an extreme value: a pattern never seen in training"""
    g = torch.Generator(DEV).manual_seed(500_000 + seed); n, H = c["Eo"], c["H"]; s = w.init(n, g); S = [s]; U = []; lim = torch.tensor(w.u, device=DEV)
    for t in range(W.HIST - 1 + H):
        if held and t >= W.HIST - 1: a = lim[torch.randint(2, (n,), device=DEV, generator=g)] if (t - W.HIST + 1) % 10 == 0 else a
        else: a = w.act(n, g)
        s = w.step(s, a); S.append(s); U.append(a)
    S, U = torch.stack(S, 1), torch.stack(U, 1); ok = (w.valid(S) & torch.isfinite(S).all(-1)).all(1); S, U = S[ok], U[ok]; O = torch.stack([sen(S[:, max(0, t - W.HIST + 1):t + 1] if t >= W.HIST - 1 else S[:, :1].repeat(1, W.HIST, 1), g) for t in range(W.HIST)], 1) if len(sen.shape) == 1 else None
    return dict(S=S, U=U, O=O, o0=sen(S[:, :W.HIST], g), sd=S[:, W.HIST - 1:].flatten(0, 1).std(0) + 1e-6)     # o0: what a world model sees at the start (8 frames). O: seven copies of the first frame, then the last one. No experiment here uses O. It stays because its sensor noise is drawn before that of o0
def roll_err(pred, T):
    """pred [b, H, d] named states. Error in units of each state's usual spread, capped at 2, at 1, 10 and last step"""
    e = ((torch.nan_to_num(pred, 1e3, 1e3, -1e3) - T["S"][:, W.HIST:W.HIST + pred.shape[1]]) / T["sd"]).pow(2).mean(-1).sqrt().clamp(max=2.).mean(0); H = len(e); return {"e1": float(e[0]), "e10": float(e[min(9, H - 1)]), "elast": float(e[-1]), "mean": float(e.mean())}
@torch.no_grad()
def roll(step, x, U, readout=lambda s: s): 
    o = []
    for j in range(U.shape[1]): x = step(x, U[:, j]); o.append(readout(x))
    return torch.stack(o, 1)
def imagine(m, r, T):
    U = T["U"][:, W.HIST - 1:]; z = m.encode(T["o0"]); s = r.probe(z); return dict(equation=roll_err(roll(r.step("world"), s, U), T), belief=roll_err(roll(r.step("belief"), s, U), T), black_box=roll_err(roll(m.predict, z, U, r.probe), T), stay=roll_err(s[:, None].expand(-1, U.shape[1], -1), T))
def plan(w, sen, c, seed, step, state=None, readout=None, rule=None, **k):
    return P.episode(w, sen, state, step, readout or (lambda s: s), seed, c["E"], rule, device=DEV, n=c["pn"], T=c["pT"], **k)[0 if not k.get("act") else slice(None)]
def bounds(w, c, seed, rule=None):
    t = lambda s, u: w.step(s, u, rule); return dict(random=plan(w, None, c, seed, None, rule=rule), oracle=plan(w, None, c, seed, t, lambda o, s: s, rule=rule))

IDENT = lambda z: z
def tf(w, sen, D, seed, c, n_lab=None, **k): (S, U, ok) = D; return TB.fit(sen, S, U, ok, w.names, seed, n_lab=n_lab or c["few"], steps=c["img_steps"] if len(sen.shape) == 3 else c["tf_steps"], rows=min(12000, c["rows"]), batch=128 if len(sen.shape) == 3 else 256, **k)
def tf_reading(m, B, w): i = torch.arange(min(3000, len(B["s"])), device=DEV); return R.read(m, B["o"], B["u"], B["o2"], m.encode(B["o"][i]), w.names, label_idx=i, probe=IDENT)
def start_err(m, B): p = torch.cat([m.encode(B["o"][i:i + 4096]) for i in range(0, len(B["o"]), 4096)]); return {a: float(1 - (p[:, i] - B["s"][:, i]).pow(2).mean() / B["s"][:, i].var()) for i, a in enumerate(range(p.shape[1]))}
def tf_imagine(m, T): return roll_err(roll(m.predict, m.encode(T["o0"]), T["U"][:, W.HIST - 1:]), T)

# ------------------------------------------------------------------------------------------------ M. the method itself
def method(world, seed, c, img=False, **_):
    """TFBrain on its own: equation, long imagination, planning, repair, caution slider, label curve. black_box = the same training with a neural network in place of the equation"""
    w = W.make(world); sen = (W.Pixels if img else W.Sensors)(w, seed, DEV); D, g = data(w, seed, c); m, tt = clock(tf, w, sen, D, seed, c); bb, tb = clock(tf, w, sen, D, seed, c, black_box=True); B = rows(w, sen, D, g, c["img_rows"] if img else c["rows"]); r = tf_reading(m, B, w); T = openloop(w, sen, c, seed)
    out = dict(train_s=tt, train_black_box_s=tb, params=size(m), terms=int((r.A["world"] != 0).sum()), warnings=r.warnings(), history=m.history, equation=dict(world=r.coef("world"), true=w.rule), world=dict(eq_score(r.coef("world"), w.rule, w.exact), r2=float(np.mean(r.r2["world"]))), probe_r2=start_err(m, B))
    out["imagine"] = dict(equation=tf_imagine(m, T), black_box=tf_imagine(bb, T), stay=roll_err(m.encode(T["o0"])[:, None].expand(-1, c["H"], -1), T)); L = {}
    if img: return out
    torch.manual_seed(seed); y = B["s"][torch.randperm(len(B["s"]), device=DEV)]; i = torch.arange(c["few"], device=DEV); out["control_shuffled"] = eq_score(R.read(Raw, B["o"], B["u"], B["o2"], y[i], w.names, label_idx=i).coef("world"), w.rule, w.exact)
    for n in (30, 100, 300, 1000, 3000):
        for k, wt in (("joint", 1.), ("labels_only", 0.)): q = m if (n == c["few"] and wt) else tf(w, sen, D, seed, c, n, weight=wt); L.setdefault(n, {})[k] = dict(eq_score(q.coef(), w.rule, w.exact), roll=tf_imagine(q, T)["mean"], state_r2=float(np.mean(list(start_err(q, B).values()))))
    out["labels"] = L; st = lambda o, _: m.encode(o); zz = lambda o, _: bb.encode(o); b = bounds(w, c, seed); true = V.Symbolic("sindy", B["s"], B["u"], B["s2"] - B["s"], w.names); bb.probe = IDENT
    out["plan"] = dict(b, equation=plan(w, sen, c, seed, r.step("world"), st), black_box=plan(w, sen, c, seed, bb.predict, zz), sindy_true_state=plan(w, None, c, seed, lambda a, u: a + true.f(a, u), lambda o, a: a))
    out["repair"] = repair(w, sen, bb, r, c, seed, st, zz); out["slider"] = {f"{md}_{q}": plan(w, sen, c, seed, r.step("world"), st, act=P.slider(r.step("world"), w, q, md)) for md in ("fuzzy", "scale", "blend") for q in ((0., .25, .5, .75, 1.) if md == "fuzzy" else (.25, .5, .75, 1.))}
    return out

def one_number(r, C, u, dC):
    """the single coefficient whose change explains most of the new data (closed form)"""
    L = R.design(r.terms, r.names, C, u).double(); E = dC.double() - L @ torch.tensor(r.A["world"], device=L.device).T; best = (0, None)
    for i, e in enumerate(r.names):
        for j in np.nonzero(r.A["world"][i])[0]:
            l = L[:, j]; d = float(l @ E[:, i] / (l @ l)); gain = d * d * float(l @ l) / float((r.C2 - r.C)[:, i].double().var() * len(l))
            if gain > best[0]: best = (gain, (i, j, d))
    q = r.edit(r.names[0], r.terms[0], r.A["world"][0, 0], "world")
    if best[1]: i, j, d = best[1]; q.A["edited"][i, j] += d; return q, (r.names[i], r.terms[j], float(q.A["edited"][i, j]))
    return q, None
def repair(w, sen, m, r, c, seed, st, zz):
    enc, ro = r.model.encode, getattr(m, "probe", r.probe); sc = getattr(m, "sd", 1.)
    """the world changes. Who recovers the lost reward from a few new steps?"""
    rule = w.shift; b = bounds(w, c, seed, rule); out = dict(b, stale_equation=plan(w, sen, c, seed, r.step("world"), st, rule=rule), stale_black_box=plan(w, sen, c, seed, m.predict, zz, ro, rule=rule), changed=[(e, t) for e in w.rule for t in w.rule[e] if rule.get(e, w.rule[e]).get(t) != w.rule[e][t]])
    D, g = data(w, seed, c, rule, 100, 7); N = rows(w, sen, D, g, 1000); sh = torch.randperm(len(N["u"]), device=DEV, generator=g)
    for n in (50, 200, 1000):
        k = sh[:n]; C, C2, u = r.probe(enc(N["o"][k])), r.probe(enc(N["o2"][k])), N["u"][k]; q, what = one_number(r, C, u, C2 - C); L = R.design(r.terms, r.names, C, u).double(); f = r.edit(r.names[0], r.terms[0], r.A["world"][0, 0], "world")
        for i in range(len(r.names)):                                                        # refit all coefficients the equation already has, pulled towards the old values
            s = np.nonzero(r.A["world"][i])[0]
            if len(s): Ls = L[:, s]; e = (C2 - C)[:, i].double() - Ls @ torch.tensor(r.A["world"][i, s], device=L.device); f.A["edited"][i, s] += torch.linalg.solve(Ls.T @ Ls + 1e-3 * n * torch.diag(torch.tensor(r.sd[s] ** 2, device=L.device)), Ls.T @ e).cpu().numpy()
        m2, tf = clock(M.finetune, m, N["o"][k], u, N["o2"][k], 500 if c["steps"] > 1000 else 50, scale=sc)
        out[n] = dict(one_number=plan(w, sen, c, seed, q.step("edited"), st, rule=rule), what=what, refit=plan(w, sen, c, seed, f.step("edited"), st, rule=rule), finetuned_black_box=plan(w, sen, c, seed, m2.predict, lambda o, _: m2.encode(o), ro, rule=rule), finetune_s=tf)
    return out

# ------------------------------------------------------------------------------------------------ D. which encoder?
HIDE = {"pendulum": (2,), "cartpole": (1, 4), "lotka": ()}
def encoder(world, seed, c, kind, **_):
    """speeds are hidden from the sensors, so the encoder must work them out from the last 8 frames (lotka: nothing hidden, history should not matter)"""
    w = W.make(world); sen = W.Sensors(w, seed, DEV, hide=HIDE[world], history=True); D, g = data(w, seed, c); m, tt = clock(tf, w, sen, D, seed, c, encoder=kind); B = rows(w, sen, D, g, c["rows"] // 2); T = openloop(w, sen, c, seed); m.encode(B["o"][:256]); _, ms = clock(m.encode, B["o"][:256])
    return dict(train_s=tt, params=size(m.enc), encode_ms=1000 * ms, probe_r2=dict(zip(w.names, start_err(m, B).values())), world=eq_score(m.coef(), w.rule, w.exact), imagine=dict(equation=tf_imagine(m, T)))

class Raw:
    """no world model: the sensors themselves"""
    encode = staticmethod(lambda o: o); predict = staticmethod(lambda z, u: z)
