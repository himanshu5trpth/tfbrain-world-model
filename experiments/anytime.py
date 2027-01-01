"""Pick any time, also one the model was never trained on. The model sees every 4th step only. We ask for the times in between and compare with the true values there.
saved   no training: the equations of the finished main test give the trained times, and only the blend in between is tested (gaps of 2, 4, 8 steps)
train   the full pipeline (split tree, 3/4 of the usual training to keep the test short) is trained on every 4th step, then asked for 1/4, 1/2 and 3/4 of the way
Ways to get a time in between:
  nearest   the closest trained time                         line      a straight line between the two trained times (any model can do this)
  fuzzy     one rule per trained time, "near this time: value + trend", blended by closeness. The trend is used only if it helps on trained times that are left out in turn (no in-between values are used)
  equation  a rule for a quarter step, found by the same tree + L1 + genetic algorithm, so that four small steps give the trained step       network   the same idea with a small network in place of the equation
  sindy     SINDy on the same named states: the rate is the change between two trained times divided by the gap, then small steps       sindy_small   SINDy in place of our search in step 2 of small_steps"""
import glob, json, os, re, time, numpy as np, torch, torch.nn as nn
import pipeline as P
from pipeline import B, W, DEV, H8, full
from tfbrain_wm.models import mlp

class Skip:
    """the same world seen only every k steps. The action is held in between"""
    def __init__(s, w, k): s.w, s.k = w, k
    def __getattr__(s, n): return getattr(s.__dict__["w"], n)
    def step(s, x, u, rule=None):
        for _ in range(s.k): x = s.w.step(x, u, rule)
        return x
def path(step, x, u, k):
    """[b, k, d]: the k small steps under one held action"""
    o = []
    for _ in range(k): x = step(x, u); o.append(x)
    return torch.stack(o, 1)
def blend(Z, tau, trend):
    """Z [b, H + 1, d] values at the trained times -> [b, H, d] at the share tau of every interval. Without trend this is the straight line"""
    a, b = Z[:, :-1], Z[:, 1:]
    if not trend: return a + tau * (b - a)
    D = torch.cat([Z[:, 1:2] - Z[:, :1], (Z[:, 2:] - Z[:, :-2]) / 2, Z[:, -1:] - Z[:, -2:-1]], 1); return (1 - tau) * (a + tau / 2 * D[:, :-1]) + tau * (b - (1 - tau) / 2 * D[:, 1:])      # half the trend: exact for a steady bend, the full trend overshoots
def trend_helps(Z, sd):
    """leave out every second trained time and predict it from the others"""
    e = [float(((blend(Z[:, ::2], .5, t)[:, :Z[:, 1::2].shape[1]] - Z[:, 1::2][:, :(Z.shape[1] - 1) // 2]) / sd).pow(2).mean()) for t in (False, True)]; return e[1] < e[0] * (1 - full.MARGIN)
def err(p, t, sd): return float(((torch.nan_to_num(p, 1e3, 1e3, -1e3) - t) / sd).pow(2).mean(-1).sqrt().clamp(max=2.).mean())
def score(ways, truth, sd, k):
    """ways: name -> f(j) = prediction at j small steps after every trained time"""
    return {n: dict(between=float(np.mean(v)), at=v) for n, f in ways.items() for v in [[err(f(j), truth[:, :, j - 1], sd) for j in range(1, k)]]}
def simple(Z, k, trend): return dict(nearest=lambda j: Z[:, :-1] if 2 * j <= k else Z[:, 1:], line=lambda j: blend(Z, j / k, False), fuzzy=lambda j: blend(Z, j / k, trend))

def readable(m, names):
    """a predictor from a saved equation"""
    cut = [(a, float(t), float(w)) for a, t, w in (re.match(r"(.+)>(-?[\d.]+) \(edge ([\d.]+)\)", s).groups() for s in m["splits"])]
    def value(t, s, u):
        r = re.match(r"\[(.+)>(-?[\d.]+)\]\*(.+)", t)
        if not r: return W.term_value(t, s, u, names)
        a, c, w = next(q for q in cut if q[0] == r[1] and f"{q[1]:.2f}" == f"{float(r[2]):.2f}" or q[0] == r[1] and abs(q[1] - float(r[2])) < .0056); return torch.sigmoid((s[..., names.index(a)] - c) / max(w, 1e-3)) * W.term_value(r[3], s, u, names)
    return lambda s, u: s + torch.stack([sum((c * value(t, s, u) for t, c in m["equation"][e].items()), torch.zeros_like(u)) for e in names], -1)
@torch.no_grad()
def saved(c, base):
    out = {}; n = 0
    for p in sorted(glob.glob(os.path.join(base, "main", "*_redo2", "metrics.json"))):
        q = json.load(open(p)); a, m = q["args"], q["tfbrain"]
        if m["version"] == "leaf": continue      # the leaves of the tree were not saved
        w = P.W.make(a["world"]); (D, _, ok), _ = B.data(w, a["seed"], c, n_ep=300); D = D[:, H8 - 1:-1][ok]; lo, hi = D.amin(0), D.amax(0); r = .25 * (hi - lo); one = readable(m, w.names); step = lambda x, u: torch.minimum(torch.maximum(one(x, u), lo - r), hi + r); n += 1      # the same limits as in the main test
        for k in (2, 4, 8):
            v = Skip(w, k); g = torch.Generator(DEV).manual_seed(500_000 + a["seed"]); s = w.init(c["Eo"], g)
            for _ in range(H8 - 1): s = w.step(s, w.act(len(s), g))      # starts like the main test, after 7 steps
            S, U = [s], []
            for _ in range(48 // k): u = w.act(len(s), g); s = v.step(s, u); S.append(s); U.append(u)
            S, U = torch.stack(S, 1), torch.stack(U, 1); ok = (w.valid(S) & torch.isfinite(S).all(-1)).all(1); S, U = S[ok], U[ok]; sd = S.flatten(0, 1).std(0) + 1e-6
            truth = torch.stack([path(w.step, S[:, h], U[:, h], k) for h in range(U.shape[1])], 1); x, Z, F = S[:, 0], [S[:, 0]], []
            for h in range(U.shape[1]): f = path(step, x, U[:, h], k); x = f[:, -1]; Z.append(x); F.append(f)
            Z, F = torch.stack(Z, 1), torch.stack(F, 1); t = trend_helps(Z, sd); out.setdefault(a["world"], {}).setdefault(str(k), {})[a["seed"]] = dict(score(dict(simple(Z, k, t), equation=lambda j: F[:, :, j - 1]), truth, sd, k), trend=bool(t), at_trained=err(Z[:, 1:], S[:, 1:], sd))
    return dict(runs=n, worlds=out)

class Small(full.Search):
    """the same search (tree, L1 + genetic algorithm), but one step of the equation is a small step: k of them per trained step"""
    def __init__(s, k, *a, **q): super().__init__(*a, **q); s.k = k
    @torch.no_grad()
    def imagine(s, change, K=1):
        x = s.zv[None, :, 0].expand(K, -1, -1); e = 0.; H = s.uv.shape[1]
        for h in range(H):
            for _ in range(s.k): x = s.m.limit(x + change(x, s.uv[None, :, h].expand(K, -1)))
            e = e + ((torch.nan_to_num(x, 9., 9., 9.) - s.zv[None, :, h + 1]) / s.sd).pow(2).mean(-1).sqrt().clamp(max=2.).mean(1) / H
        return e.cpu().numpy()
def small_steps(m, s, k, steps, seed, gens):
    """a rule for one small step, so that k small steps give the trained step. s: encoded steps of the trained model. No labels and no in-between values are used.
    1 a small network learns it    2 tree + L1 + genetic algorithm write it as an equation    3 the numbers are polished on the trained steps"""
    x0, u, goal = s.X[:, 1:-1].float(), s.X[:, -1].float(), (s.X[:, 1:-1] + s.y).float(); torch.manual_seed(seed); net = mlp(m.mu.numel() + 1, m.mu.numel()).to(DEV); o = torch.optim.Adam(net.parameters(), 2e-3); sch = torch.optim.lr_scheduler.CosineAnnealingLR(o, steps); f = lambda x, v: m.limit(x + net(torch.cat([(x - m.mu) / m.sd, v[..., None]], -1)) * m.sd * .1)
    with torch.enable_grad():
        for _ in range(steps): i = torch.randint(len(x0), (512,), device=DEV); l = ((path(f, x0[i], u[i], k)[:, -1] - goal[i]) / m.sd).pow(2).mean(); o.zero_grad(); l.backward(); o.step(); sch.step()
    with torch.no_grad(): t = path(f, x0, u, k); X = torch.cat([x0, *t[:, :-1].unbind(1)])[::2]; Y = torch.cat([t[:, 0] - x0, *(t[:, 1:] - t[:, :-1]).unbind(1)])[::2]; V = u.repeat(k)[::2]
    lib = lambda x, v, y: (lambda z: lambda a, b: m.limit(a + z.f(a, b)))(B.V.Symbolic("sindy", x, v, y, m.names)); rival = dict(sindy=lib(x0, u, s.y.float() / k), sindy_small=lib(X, V, Y))
    q = Small(k, m, X, V, Y, s.zv[:, :11], s.uv[:, :10], gens=gens, pop=s.pop); c = q.run("split"); kind = q.pick(c); _, _, A, e, _ = c[kind]
    T = lambda x, v: (lambda z: m.base(z) if e is None else torch.cat([m.base(z), e(z)], 1))(full.columns(x, v)); scale = T(x0, u).pow(2).mean(0).sqrt()[:, None] + 1e-6; on = (A != 0).float(); a = nn.Parameter((A.float() * scale).clone(memory_format=torch.contiguous_format)); opt = torch.optim.LBFGS([a], max_iter=60, history_size=20, line_search_fn="strong_wolfe"); eq = lambda x, v: m.limit(x + T(x, v) @ (a * on / scale))
    def loss(): opt.zero_grad(); l = ((path(eq, x0[:6000], u[:6000], k)[:, -1] - goal[:6000]) / m.sd).pow(2).mean(); l.backward(); return l
    with torch.enable_grad(): opt.step(loss)
    a.requires_grad_(False); A = a * on / scale; names = m.all + (e.names if e is not None else []); return eq, f, rival, dict(version=kind, equation={n: {names[i]: float(A[i, z]) for i in range(len(A)) if A[i, z] != 0} for z, n in enumerate(m.names)}, splits=[f"{m.col[i]}>{t:.3f} (edge {w:.3f})" for i, t, w in e.at] if e is not None else [])
def train(c, base, world, seed, k=4):
    w0 = P.W.make(world); d = len(w0.names); w, sen = P.with_actions(Skip(w0, k), P.eight(Skip(w0, k), seed, DEV)); (S, U, ok), _ = B.data(w, seed, c); z = P.settings({**c, "tf_steps": c["tf_steps"] * 3 // 4}, "chosen", base); m = full.fit(sen, S, U, ok, w0.names, seed, tree="split", **z); s = m.search(z["rows"]); t0 = time.time(); eq, net, rival, numbers = small_steps(m, s, k, 200 if c["quick"] else 2000, seed, 3 if c["quick"] else 25)
    trend = trend_helps(s.zv, m.sd); out = dict(trend=bool(trend), train_s=m.train_s, small_step_s=time.time() - t0, coarse=m.describe(), quarter_step=numbers, true_rule=w0.rule)
    with torch.no_grad():
        for h in ("same", "held"):
            q = P.only(B.openloop(w, sen, {**c, "H": 12}, seed, h == "held"), d)
            if len(q["S"]) < 20: continue      # CartPole: with one strong push held for long, the cart leaves the allowed area in every test episode
            u = q["U"][:, H8 - 1:]; R = q["S"][:, H8 - 1:]; x = m.encode(q["o0"]); Z = torch.cat([x[:, None], B.roll(m.predict, x, u)], 1); H = u.shape[1]; truth = torch.stack([path(w0.step, R[:, i], u[:, i], k) for i in range(H)], 1)
            def fine(f):
                x_, o = x, []
                for i in range(H): p = path(f, x_, u[:, i], k); x_ = p[:, -1]; o.append(p)
                return torch.stack(o, 1)
            G = {n: fine(f) for n, f in dict(rival, equation=eq, network=net).items()}; out[h] = dict(score(dict(simple(Z, k, trend), **{n: (lambda j, v=v: v[:, :, j - 1]) for n, v in G.items()}), truth, q["sd"], k), at_trained=dict(trained_model=err(Z[:, 1:], R[:, 1:], q["sd"]), **{n: err(v[:, :, -1], R[:, 1:], q["sd"]) for n, v in G.items()}))
    return out
if __name__ == "__main__": P.main(globals())
