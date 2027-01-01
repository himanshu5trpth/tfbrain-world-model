"""TFBrain, the method. Encoder: observation -> named state. Equation: named state + action -> next named state.
The two are trained together: a few labelled rows fix what the numbers mean, and every unlabelled sequence must agree with ONE short
equation. The equation is refitted in closed form (L1 path + pruning) while the encoder learns, so it stays readable all the time."""
import math, time, torch, torch.nn as nn, torch.nn.functional as F
from .models import WorldModel, mlp
from .reader import library, design, separable, sparse_fit
from .worlds import HIST

class TFBrain(nn.Module):
    def __init__(self, obs_shape, names, action="u", encoder="last", black_box=False):
        super().__init__(); self.names, self.action = list(names), action; self.shape = tuple(obs_shape); d = len(names)
        self.enc = WorldModel("ae", obs_shape, d, encoder).enc; self.register_buffer("mu", torch.zeros(d)); self.register_buffer("sd", torch.ones(d)); self.register_buffer("lo", torch.zeros(d)); self.register_buffer("hi", torch.zeros(d)); self.A = None; self.dyn = mlp(d + 1, d) if black_box else None      # black_box: the same method with a neural network in place of the equation (ablation)
    def encode(self, o): return self.enc(o.flatten(0, o.dim() - len(self.shape) - 1)).view(*o.shape[:-len(self.shape)], -1) * self.sd + self.mu
    def predict(self, s, u, clamp=True):
        if self.dyn is not None: s = s + self.dyn(torch.cat([(s - self.mu) / self.sd, u[..., None]], -1)) * self.sd * .1; return torch.minimum(torch.maximum(s, self.lo), self.hi)
        X = torch.cat([torch.ones_like(u)[..., None], s, u[..., None]], -1); s = s + (X[..., self.i] * X[..., self.j]) @ self.A; return torch.minimum(torch.maximum(s, self.lo), self.hi) if clamp else s
    def set_library(self, labels, u, check=True, pairs=True):
        T = [t for t in library(self.names, self.action) if pairs or "*" not in t]; keep, lost = separable(design(T, self.names, labels, u, self.action)) if check and len(labels) > 1.2 * len(T) else (range(len(T)), []); self.terms = [T[k] for k in keep]; self.inseparable = [T[k] for k in lost]
        col = ["1", *self.names, self.action]; self.i, self.j = (torch.tensor([col.index((t.split("*") + ["1"])[k]) for t in self.terms], device=labels.device) for k in (0, 1))
    def refit(self, s, u, s2, tol, **k):
        A, r2 = sparse_fit(design(self.terms, self.names, s, u, self.action), s2 - s, tol, **k); self.A = torch.tensor(A.T, dtype=torch.float32, device=s.device); self.r2 = r2
    def coef(self): return {e: {t: float(c) for t, c in zip(self.terms, self.A[:, q]) if c != 0} for q, e in enumerate(self.names)}
    def equation(self): return "\n".join(f"change of {e} = " + (" ".join(f"{c:+.4g}*{t}" if t != "1" else f"{c:+.4g}" for t, c in d.items()) or "0") for e, d in self.coef().items())

def fit(sensor, S, U, ok, names, seed, n_lab=1000, steps=6000, batch=256, H=8, refit=250, warm=.15, weight=1., tol=None, lr=1e-3, encoder="last", rows=12000, l1=True, prune=True, check=True, pairs=True, black_box=False, labels=None):
    """S: [n, T+HIST, d] states: used to draw observations, and as labels for n_lab rows only. labels=(episode, step, value) replaces those labels."""
    dev = S.device; torch.manual_seed(seed); g = torch.Generator(dev).manual_seed(seed); m = TFBrain(sensor.shape, names, encoder=encoder, black_box=black_box).to(dev); h8 = torch.arange(HIST, device=dev); H = min(H, U.shape[1] - 1)
    e, t = ok.nonzero().unbind(1); k = torch.randperm(len(e), device=dev, generator=torch.Generator(dev).manual_seed(55 + seed)); L = k[:n_lab]; O = lambda e, t: sensor(S[e[..., None], t[..., None] + h8], g)
    el, tl, y = (e[L], t[L], S[e[L], t[L] + HIST - 1]) if labels is None else labels; n_lab = len(el); ul = U[el, tl]; ol = O(el, tl); m.mu, m.sd = y.mean(0), y.std(0) + 1e-6; r = y.amax(0) - y.amin(0); m.lo, m.hi = y.amin(0) - .25 * r, y.amax(0) + .25 * r; m.set_library(y, ul, check, pairs); ys = (y - m.mu) / m.sd
    good = ok.unfold(1, H, 1).all(-1).nonzero(); opt = torch.optim.AdamW([*m.enc.parameters(), *(m.dyn.parameters() if black_box else ())], lr, weight_decay=1e-4); kk = torch.arange(H + 1, device=dev); w0 = int(warm * steps); m.history = []
    def equation(n):
        with torch.no_grad():
            q = torch.randint(len(e), (n,), device=dev, generator=g); enc = lambda dt: torch.cat([m.encode(O(e[q[i:i + 2048]], t[q[i:i + 2048]] + dt)) for i in range(0, n, 2048)]); m.refit(enc(0), U[e[q], t[q]], enc(1), tol, l1=l1, prune=prune)
    for i in range(steps):
        for p in opt.param_groups: p["lr"] = lr * min(1, (i + 1) / 200) * (.02 + .98 * .5 * (1 + math.cos(math.pi * i / steps)))
        b = torch.randint(n_lab, (min(n_lab, batch),), device=dev, generator=g); la = F.mse_loss((m.encode(ol[b]) - m.mu) / m.sd, ys[b]); loss = la; lc = torch.zeros((), device=dev)
        if weight and i >= w0:
            if (i - w0) % refit == 0 and not black_box: equation(rows)
            a, c = good[torch.randint(len(good), (batch,), device=dev, generator=g)].unbind(1); z = m.encode(O(a[:, None].expand(-1, H + 1), c[:, None] + kk)); x = z[:, 0]; u = U[a[:, None], c[:, None] + kk[:H]]
            for j in range(H): x = m.predict(x, u[:, j]); lc = lc + F.mse_loss(x / m.sd, z[:, j + 1] / m.sd) / H
            loss = la + weight * lc
        opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(m.enc.parameters(), 5.); opt.step()
        if i % 250 == 0 or i == steps - 1: m.history.append((i, float(la.detach()), float(lc.detach())))
    m.eval(); [p.requires_grad_(False) for p in m.parameters()]; None if black_box else equation(rows * 2); m.label_rows = L; return m


class _Arrays:
    def __init__(self, shape): self.shape = shape
    def __call__(self, S, g=None): return S[..., -1, :]
def fit_arrays(obs, actions, labels, label_index, names, seed=0, device=None, **k):
    """for your own data. obs [episodes, T+1, channels], actions [episodes, T], label_index [m, 2] = (episode, step), labels [m, states].
    Returns a trained model: .equation(), .encode(obs) -> named state, .predict(state, action) -> next named state."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu")); f = lambda x: torch.as_tensor(x, dtype=torch.float32, device=dev); o, u, y = f(obs), f(actions), f(labels); i = torch.as_tensor(label_index, device=dev, dtype=torch.long)
    if o.shape[1] != u.shape[1] + 1: raise ValueError("obs needs one more step than actions")
    if not torch.isfinite(o).all() or not torch.isfinite(u).all() or not torch.isfinite(y).all(): raise ValueError("obs, actions and labels must not contain NaN or infinity")
    if i.shape != (len(y), 2) or i[:, 0].max() >= len(o) or i[:, 1].max() >= u.shape[1] or i.min() < 0: raise ValueError("label_index must be [m, 2] with valid (episode, step) pairs")
    mu, sd = o.mean((0, 1)), o.std((0, 1)) + 1e-6; pad = ((o - mu) / sd)[:, :1].repeat(1, HIST - 1, 1); S = torch.cat([pad, (o - mu) / sd], 1); m = fit(_Arrays((o.shape[-1],)), S, u, torch.ones_like(u, dtype=torch.bool), names, seed, labels=(i[:, 0], i[:, 1], y), rows=min(12000, u.numel()), **k)
    raw = m.encode; m.encode = lambda x: raw((f(x) - mu) / sd); return m
