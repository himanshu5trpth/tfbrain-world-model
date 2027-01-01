"""TFBrain, K models at once (different worlds, data and seeds). Same steps as tfbrain_wm.tfbrain.fit for single-frame sensors. Smaller worlds are padded to D states, fewer sensors to C channels."""
import math, numpy as np, torch, torch.nn.functional as F
from blocks import TB, R
D = 6; V = [f"v{i}" for i in range(D)]; TERMS = R.library(V); COL = ["1", *V, "u"]; IJ = [[COL.index((t.split("*") + ["1"])[k]) for t in TERMS] for k in (0, 1)]

class Ours:
    def __init__(self, c, seeds, dev, neural):
        ms = []
        for s in seeds: torch.manual_seed(s); ms.append(TB.TFBrain((c,), V, black_box=neural))
        self.K, self.neural = len(ms), neural; g = lambda q: {n: torch.stack([dict(getattr(m, q).named_parameters())[n].detach() for m in ms]).to(dev).requires_grad_(True) for n, _ in getattr(ms[0], q).named_parameters()}; self.enc, self.dyn = g("enc"), g("dyn") if neural else None; self.i, self.j = (torch.tensor(x, device=dev) for x in IJ); self.A = torch.zeros(self.K, len(TERMS), D, device=dev)
    def net(self, P, x):
        s = x.shape; x = x.reshape(self.K, -1, s[-1])
        for a, b in ((0, 1), (3, 4)): x = torch.baddbmm(P[f"{a}.bias"][:, None], x, P[f"{a}.weight"].mT); x = F.silu(F.layer_norm(x, x.shape[-1:]) * P[f"{b}.weight"][:, None] + P[f"{b}.bias"][:, None])
        return torch.baddbmm(P["6.bias"][:, None], x, P["6.weight"].mT).view(*s[:-1], -1)
    def at(self, v, x): return v.view(self.K, *[1] * (x.dim() - 2), D)
    def encode(self, o): x = self.net(self.enc, o); return (x * self.at(self.sd, x) + self.at(self.mu, x)) * self.at(self.dm, x)
    def terms(self, s, u): X = torch.cat([torch.ones_like(u)[..., None], s, u[..., None]], -1); return X[..., self.i] * X[..., self.j]
    def predict(self, s, u):
        a = lambda v: self.at(v, s)
        if self.neural: s = s + self.net(self.dyn, torch.cat([(s - a(self.mu)) / a(self.sd), u[..., None]], -1)) * a(self.sd) * .1 * a(self.dm)
        else: X = self.terms(s, u); s = s + torch.bmm(X.reshape(self.K, -1, X.shape[-1]), self.A).view_as(s)
        return torch.minimum(torch.maximum(s, a(self.lo)), a(self.hi))
    def coef(self, k, names): return {e: {"*".join(names[V.index(f)] if f in V else f for f in t.split("*")): float(self.A[k, i, q]) for i, t in enumerate(TERMS) if self.A[k, i, q] != 0} for q, e in enumerate(names)}

def fit(X, seeds, neural, steps, batch=256, H=8, refit=250, warm=.15, rows=12000, lr=1e-3):
    """X: lists with one entry per model. frames [n, T8, c] noise-free sensor values, noise, chan (1 for a real sensor), U [n, T8 - 1] actions, dims, pairs (episode, frame) of usable steps, wins (episode, first frame) of usable 8-step windows, labels (episode, frame, value)"""
    K = len(seeds); dev = X["U"][0].device; pad = lambda L: torch.stack([F.pad(x, (0, 0) * (x.dim() - 1) + (0, max(len(y) for y in L) - len(x))) for x in L]); fr, U, pr, wn = (pad(X[q]) for q in ("frames", "U", "pairs", "wins")); np_, nw = (torch.tensor([len(x) for x in X[q]], device=dev) for q in ("pairs", "wins")); noise = torch.tensor(X["noise"], device=dev, dtype=torch.float32); chan = torch.stack(X["chan"])
    m = Ours(fr.shape[-1], seeds, dev, neural); k1 = torch.arange(K, device=dev)[:, None]; k2 = k1[..., None]; m.dm = torch.zeros(K, D, device=dev)
    for a, d in enumerate(X["dims"]): m.dm[a, :d] = 1.
    def see(e, f): kk = k1 if e.dim() == 2 else k2; x = fr[kk, e, f]; s = (K, *[1] * (x.dim() - 1)); return x + noise.view(s) * torch.randn_like(x) * chan.view(K, *[1] * (x.dim() - 2), -1)
    le, lf, ly = (torch.stack([l[q] for l in X["labels"]]) for q in range(3)); ol, ul = see(le, lf), U[k1, le, lf]; m.mu, m.sd = ly.mean(1), ly.std(1) + 1e-6; m.sd = torch.where(m.dm > 0, m.sd, torch.ones_like(m.sd)); r = ly.amax(1) - ly.amin(1); m.lo, m.hi = ly.amin(1) - .25 * r, ly.amax(1) + .25 * r; ys = (ly - m.mu[:, None]) / m.sd[:, None]; nd = m.dm.sum(1); mse = lambda x: ((x * x) * m.dm.view(K, *[1] * (x.dim() - 2), D)).flatten(1).sum(1) / nd / (x[0].numel() / D)
    L = m.terms(ly, ul); allow = []
    for a, d in enumerate(X["dims"]): T = [i for i, t in enumerate(TERMS) if all(f not in V[d:] for f in t.split("*"))]; keep, _ = R.separable(L[a][:, T]) if L.shape[1] > 1.2 * len(T) else (range(len(T)), []); allow.append([T[i] for i in keep])
    def equation(n):
        with torch.no_grad():
            q = pr[k1, (torch.rand(K, n, device=dev) * np_[:, None]).long()]; e, f = q[..., 0], q[..., 1]; enc = lambda dt: torch.cat([m.encode(see(e[:, i:i + 2048], f[:, i:i + 2048] + dt)) for i in range(0, n, 2048)], 1); s, s2 = enc(0), enc(1); Z = m.terms(s, U[k1, e, f]); m.A.zero_(); m.r2 = np.full((K, D), np.nan)
            for a, d in enumerate(X["dims"]): B, r2 = R.sparse_fit(Z[a][:, allow[a]], (s2 - s)[a, :, :d]); m.A[a, torch.tensor(allow[a], device=dev)[:, None], torch.arange(d, device=dev)] = torch.tensor(B.T, dtype=torch.float32, device=dev); m.r2[a, :d] = r2
    ps = list(m.enc.values()); al = ps + (list(m.dyn.values()) if neural else []); opt = torch.optim.AdamW(al, lr, weight_decay=1e-4); w0 = int(warm * steps); h = torch.arange(H + 1, device=dev)
    for i in range(steps):
        for p in opt.param_groups: p["lr"] = lr * min(1, (i + 1) / 200) * (.02 + .98 * .5 * (1 + math.cos(math.pi * i / steps)))
        b = torch.randint(ly.shape[1], (K, min(ly.shape[1], batch)), device=dev); loss = mse(m.net(m.enc, ol[k1, b]) - ys[k1, b])
        if i >= w0:
            if (i - w0) % refit == 0 and not neural: equation(rows)
            q = wn[k1, (torch.rand(K, batch, device=dev) * nw[:, None]).long()]; e, f = q[..., :1], q[..., 1:] + h; z = m.encode(see(e, f)); u = U[k2, e, f[..., :H]]; x = z[:, :, 0]
            for j in range(H): x = m.predict(x, u[..., j]); loss = loss + mse((x - z[:, :, j + 1]) / m.sd[:, None]) / H
        opt.zero_grad(set_to_none=True); loss.sum().backward(); n = torch.stack([p.grad.flatten(1).pow(2).sum(1) for p in ps]).sum(0).sqrt(); s = (5. / (n + 1e-6)).clamp(max=1.); [p.grad.mul_(s.view(-1, *[1] * (p.dim() - 1))) for p in ps]; opt.step()
    [p.requires_grad_(False) for p in al]; None if neural else equation(rows * 2); return m
@torch.no_grad()
def roll(m, x, U):
    o = []
    for j in range(U.shape[2]): x = m.predict(x, U[:, :, j]); o.append(x)
    return torch.stack(o, 2)
