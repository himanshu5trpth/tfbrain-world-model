"""Transparent removal.   python removal.py removal --out DIR world=lotka seed=100 role=unrelated version=both
A number ("tilt", like a tilted camera) is mixed into every sensor and stays the same within an episode.
role      unrelated: it has nothing to do with the rule.   matters: it is a real part of the rule.
version   named    the model is asked to read it, it is one of the named quantities, so the equation can use it or not
          ignored  the model is not told about it, nothing is removed            qr      its directions are cut out of the transformer's output (QR), all through training
          hidden   the transformer is trained so that a feed-forward network cannot find it            both    hidden + qr            random  as many random directions are cut out (control)
Measured  how much of it a straight line and a feed-forward network can still recover (R2, new episodes), from the transformer's output and from the named quantities (all that the rule ever sees). The true state is the yardstick: if the tilt really drives the world, a perfect reading shows some of it too;
          the prediction error of the other quantities; and, for "named", whether it appears in their equations. If it matters, removal must cost accuracy and the equation must show it. If not, neither."""
import copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import pipeline as P, rivals as V
from pipeline import B, W, DEV, H8, R, full
PUSH = dict(pendulum=("w", "1", .1), lotka=("x", "x", .03), lorenz=("x", "1", .1)); BINS = 5

class Tilted:
    """a world with the tilt as an extra, constant last state"""
    def __init__(s, w, role): s.w, s.d, s.role = w, len(w.names), role; s.names = [*w.names, "tilt"]; s.u, s.act = w.u, w.act; s.name = w.name
    def init(s, n, g): return torch.cat([s.w.init(n, g), 3.4 * torch.rand(n, 1, device=g.device, generator=g) - 1.7], -1)
    def step(s, x, u, rule=None):
        r = None
        if s.role == "matters": e, t, k = PUSH[s.name]; r = copy.deepcopy(s.w.rule); r[e][t] = r[e].get(t, 0.) + k * x[..., s.d]
        return torch.cat([s.w.step(x[..., :s.d], u, r), x[..., s.d:]], -1)
    def valid(s, x): return s.w.valid(x[..., :s.d])
class See:
    def __init__(s, w, seed): s.f = P._Sensors(w, seed, DEV, nuisance=True, history=True); s.shape = s.f.shape; s.d = len(w.names)
    def __call__(s, S, g=None): return s.f(S[..., :s.d], g, S[..., s.d])

class Cut(nn.Module):
    """the last layer of the transformer: normalise, cut directions out, read the named quantities"""
    def __init__(s, out): super().__init__(); s.norm, s.read = out[0], out[1]; d = s.read.in_features; s.register_buffer("keep", torch.eye(d, device=s.read.weight.device)); s.h = None
    def forward(s, x): s.h = s.norm(x) @ s.keep; return s.read(s.h)
class Hook:
    def __init__(s, tilt, version, seed): s.v = version; s.tilt = tilt; q = torch.quantile(tilt, torch.linspace(0, 1, BINS + 1, device=DEV)[1:-1]); s.bin = torch.bucketize(tilt, q); s.g = torch.Generator(DEV).manual_seed(seed + 9)
    def attach(s, m):
        m.enc.out = s.cut = Cut(m.enc.out); s.m = m; d = s.cut.read.in_features
        if s.v in ("hidden", "both"): s.judge = full.mlp(d, BINS).to(DEV); s.opt = torch.optim.Adam(s.judge.parameters(), 1e-3)
        if s.v == "random": Q = torch.linalg.qr(torch.randn(d, BINS - 1, device=DEV, generator=s.g))[0]; s.cut.keep = torch.eye(d, device=DEV) - Q @ Q.T
    @torch.no_grad()
    def refresh(s, e, see):
        """group mean minus overall mean, one direction per group, made orthogonal by QR and cut out"""
        if s.v not in ("qr", "both"): return
        k = torch.randint(len(e), (4096,), device=DEV, generator=s.g); s.cut.keep = torch.eye(len(s.cut.keep), device=DEV); s.m.encode(see(k)); h, b = s.cut.h, s.bin[e[k]]; D = torch.stack([h[b == j].mean(0) - h.mean(0) for j in range(BINS)], 1); Q = torch.linalg.qr(D[:, :-1])[0]; s.cut.keep = torch.eye(len(D), device=DEV) - Q @ Q.T      # the groups' directions add up to about zero, so the last one is not new
    def loss(s, share, a):
        if s.v not in ("hidden", "both"): return 0.
        h = s.cut.h; y = s.bin[a].repeat_interleave(len(h) // len(a))
        for _ in range(3): k = torch.randint(len(h), (512,), device=DEV, generator=s.g); l = F.cross_entropy(s.judge(h[k].detach()), y[k]); s.opt.zero_grad(set_to_none=True); l.backward(); s.opt.step()      # the feed-forward judge learns to find the tilt ...
        [p.requires_grad_(False) for p in s.judge.parameters()]; l = -F.log_softmax(s.judge(h), -1).mean() - np.log(BINS); [p.requires_grad_(True) for p in s.judge.parameters()]; return WEIGHT * min(1., max(0., share - .15) / .25) * l      # ... and the transformer learns to leave it guessing
WEIGHT = .01      # a stronger push (1 and .1) ruined the reading of the state in a small development test and hid no more
def recover(h, y, seed, steps):
    """R2 on episodes the probe never saw. 0 = nothing can be recovered"""
    n = 2 * len(h) // 3; r2 = lambda p: float(1 - (p[n:] - y[n:]).pow(2).mean() / y[n:].var()); return dict(line=r2(R.Probe(h[:n], y[:n, None])(h)[:, 0]), feed_forward=r2(V.surrogate(h[:n], y[:n, None], seed, steps)[0](h)[:, 0]))
def removal(c, base, world, seed, role, version, weight=None, **over):
    global WEIGHT; WEIGHT = weight or WEIGHT
    w0 = W.make(world); d = len(w0.names); w, sen = P.with_actions(Tilted(w0, role), See(w0, seed), P.chosen(base, "actions", False)); g = torch.Generator(DEV).manual_seed(seed); S, U, ok = W.rollouts(w, c["n_ep"], c["T"], g); e, t = ok.nonzero().unbind(1); k = torch.randperm(len(e), device=DEV, generator=torch.Generator(DEV).manual_seed(55 + seed))[:c["few"]]; named = version == "named"; n = d + named
    hook = Hook(S[:, 0, d], version, seed); q = {**P.settings(c, "chosen", base), **over}; m = full.fit(sen, S, U, ok, w.names[:n], seed, labels=(e[k], t[k], S[e[k], t[k] + H8 - 1][:, :n]), hook=hook, **q); hook.cut.h = None
    err = {}
    for h in ("same", "held"): T = B.openloop(w, sen, c, seed, h == "held"); err[h] = B.roll_err(B.roll(m.predict, m.encode(T["o0"]), T["U"][:, H8 - 1:])[..., :d], dict(S=T["S"][..., :d], sd=T["sd"][:d]))
    N = 600 if c["quick"] else 6000; g = torch.Generator(DEV).manual_seed(700_000 + seed); A, _, v = W.rollouts(w, N, c["T"], g); i = torch.randint(c["T"], (N,), device=DEV, generator=g); f = v[torch.arange(N, device=DEV), i]; A = A[torch.arange(N, device=DEV)[:, None], i[:, None] + torch.arange(H8, device=DEV)][f]; out, hid = [], []
    with torch.no_grad():
        for j in range(0, len(A), 2048): out.append(m.encode(sen(A[j:j + 2048], g))); hid.append(hook.cut.h)
    z, h, y, st = torch.cat(out)[:, :d], torch.cat(hid), A[:, -1, d], A[:, -1, :d]; eq = m.coef(); uses = {a: {t_: v_ for t_, v_ in eq[a].items() if "tilt" in t_} for a in w0.names} if named else None
    return dict(error=dict(err, mean=(err["same"]["mean"] + err["held"]["mean"]) / 2), recover_from_transformer=recover(h, y, seed, c["sur"]), recover_from_named=recover(z, y, seed, c["sur"]), recover_from_true_state=recover(st, y, seed, c["sur"]), read_r2={a: float(1 - (z[:, j] - st[:, j]).pow(2).mean() / st[:, j].var()) for j, a in enumerate(w0.names)}, tilt_in_equations=uses, true_role=role, true_term=PUSH[world] if role == "matters" else None, picked=m.history[-1]["picked"], train_s=m.train_s, **m.describe())
if __name__ == "__main__": P.main(dict(removal=removal))
