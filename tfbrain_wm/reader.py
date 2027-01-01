"""Read the equation inside a world model.

    r = read(model, obs, actions, next_obs, labels, names)
    r.world()   what the data do            r.belief()  what the model imagines
    r.diff()    terms where they disagree   r.edit(...)  change one number, then plan with r.step

model needs encode(obs) -> z and predict(z, u) -> z_next. labels = true state values for a FEW rows (label_idx)."""
import copy, warnings, numpy as np, torch
from sklearn.linear_model import lars_path_gram
warnings.filterwarnings("ignore", message="(Regressors|Early|lars)", module="sklearn")

def library(names, u="u"):
    n = list(names); return ["1"] + n + [u] + [f"{a}*{b}" for i, a in enumerate(n) for b in n[i + 1:]] + [f"{u}*{a}" for a in n] + [f"{a}*{a}" for a in n]

def design(terms, names, C, u, uname="u"):
    cols = {a: C[..., i] for i, a in enumerate(names)}; cols[uname] = u; o = torch.ones_like(u); cols["1"] = o; out = []
    for t in terms:
        v = o
        for f in t.split("*"): v = v * cols[f]
        out.append(v)
    return torch.stack(out, -1)

def separable(L, tol=1e-3):
    """keep a term only if the terms kept before it cannot rebuild it (finds cos^2 + sin^2 = 1 and the like). L: [n, p], first column = 1"""
    L = L.double(); L = L / (L.pow(2).mean(0).sqrt() + 1e-12); keep, lost = [], []
    for j in range(L.shape[1]):
        if keep:
            K = L[:, keep]; r = L[:, j] - K @ torch.linalg.lstsq(K, L[:, j:j + 1]).solution[:, 0]
            if r.pow(2).mean().sqrt() < tol ** .5 * max(float(L[:, j].std()), 1e-6): lost.append(j); continue
        keep.append(j)
    return keep, lost

def sparse_fit(L, y, tol=None, va=None, l1=True, prune=True):
    """L1 path picks the candidates, then the smallest equation that loses less than `tol` of held-out R2 is kept, refitted without shrinkage. tol=None: 0.002, or a tenth of the
    unexplained part when the numbers are noisy.
    L: [n, p] (first column = 1), y: [n, q]. Returns coefficients [q, p], held-out R2 [q]."""
    L, y = L.double(), y.double(); n, p = L.shape
    if va is None: va = torch.rand(n, device=L.device, generator=torch.Generator(L.device).manual_seed(0)) < .2
    sd = L.std(0); sd[0] = 1.; mu = L.mean(0); mu[0] = 0.; X = (L - mu) / sd.clamp(min=1e-12); ym, ys = y.mean(0), y.std(0).clamp(min=1e-12); Y = (y - ym) / ys
    g = lambda m: [a.cpu().numpy() / float(m.sum()) for a in (X[m].T @ X[m], X[m].T @ Y[m], Y[m].pow(2).sum(0))]
    Gt, bt, _ = g(~va); Gv, bv, cv = g(va); out, r2 = np.zeros((y.shape[1], p)), np.zeros(y.shape[1])
    for q in range(y.shape[1]):
        if float(y[:, q].std()) < 1e-9: continue                      # nothing changes: empty equation
        ols = lambda s: np.linalg.solve(Gt[np.ix_(s, s)] + 1e-10 * np.eye(len(s)), bt[s, q])
        val = lambda s: 1 - (cv[q] - 2 * (w := ols(s)) @ bv[s, q] + w @ Gv[np.ix_(s, s)] @ w) / cv[q]
        _, _, path = lars_path_gram(bt[1:, q], Gt[1:, 1:], n_samples=1, method="lasso", max_iter=4 * p)       # L1 path (columns are centred, so the constant drops out)
        best = (-np.inf, [0])
        for c in path.T[1:]:
            s = [0] + [j + 1 for j in np.nonzero(c)[0]]; v = val(s)
            if v > best[0] + 1e-4: best = (v, s)
        s = list(best[1]); top = val(s); cut = max(.002, .1 * (1 - top)) if tol is None else tol
        while prune and len(s) > 1:                                   # drop the cheapest term while it costs less than tol of held-out R2
            iv = np.linalg.inv(Gt[np.ix_(s, s)] + 1e-10 * np.eye(len(s))); c = (iv @ bt[s, q]) ** 2 / np.diag(iv); c[0] = np.inf; j = s[int(c.argmin())]
            if top - val([k for k in s if k != j]) > cut: break
            s.remove(j)
        if not l1: s = list(range(p))
        w = np.zeros(p); w[s] = ols(s); r2[q] = val(s); out[q] = w * float(ys[q]) / sd.cpu().numpy(); m = mu.cpu().numpy()
        out[q, 0] = float(ym[q]) + w[0] * float(ys[q]) - out[q, 1:] @ m[1:]
        if abs(out[q, 0]) < .03 * float((L @ torch.tensor(out[q], device=L.device)).std() + 1e-12): out[q, 0] = 0.
    return out, r2

class Probe:
    """latent -> named numbers. direction: ridge (default) | whitened | mean (the two earlier TFBrain versions, for the ablation)"""
    def __init__(self, Z, y, direction="ridge"):
        Z, y = Z.double(), y.double(); self.m = Z.mean(0); X = Z - self.m; ym = y.mean(0); n, d = X.shape
        if direction == "ridge":
            U, s, Vt = torch.linalg.svd(X, full_matrices=False); b = U.T @ (y - ym); W, best = torch.zeros(d, y.shape[1], dtype=X.dtype, device=X.device), torch.full((y.shape[1],), 1e99, dtype=X.dtype, device=X.device)
            for l in s[0] ** 2 * torch.logspace(-9, 0, 28, device=X.device, dtype=X.dtype):        # generalised cross-validation
                f = s ** 2 / (s ** 2 + l); e = ((y - ym - U @ (f[:, None] * b)) ** 2).mean(0) / (1 - f.sum() / n) ** 2; w = Vt.T @ ((s / (s ** 2 + l))[:, None] * b); k = e < best
                W[:, k] = w[:, k]; best = torch.where(k, e, best)
        else:
            C = X.T @ X / n; P = torch.linalg.inv(C + 1e-4 * C.trace() / d * torch.eye(d, device=X.device, dtype=X.dtype)) if direction == "whitened" else torch.eye(d, device=X.device, dtype=X.dtype); V = []
            for i in range(y.shape[1]):
                q = torch.quantile(y[:, i], torch.tensor([.33, .67], device=y.device, dtype=y.dtype)); V.append(P @ (X[y[:, i] >= q[1]].mean(0) - X[y[:, i] <= q[0]].mean(0)))
            W = torch.stack(V, 1); s = X @ W; W = W * ((s * (y - ym)).sum(0) / s.pow(2).sum(0))
        self.W, self.b = W, ym
    def __call__(self, z): return ((z.double() - self.m) @ self.W + self.b).float()

class Reading:
    def __init__(self, model, obs, act, obs2, labels, names, label_idx=None, action="u", direction="ridge", tol=None, probe=None, l1=True, prune=True, check=True, pairs=True):
        with torch.no_grad():
            self.model, self.names, self.action, self.tol, self.kw = model, list(names), action, tol, dict(l1=l1, prune=prune); b = 8192; f = lambda g, *a: torch.cat([g(*(x[i:i + b] for x in a)) for i in range(0, len(a[0]), b)])
            z = f(model.encode, obs); z2 = f(model.encode, obs2); zb = f(model.predict, z, act); i = torch.arange(len(labels), device=z.device) if label_idx is None else label_idx
            self.probe = probe or Probe(z[i], labels, direction); self.C, self.C2, self.Cb, self.u = self.probe(z), self.probe(z2), self.probe(zb), act; self.z = z
            T = [t for t in library(self.names, action) if pairs or "*" not in t]; keep, lost = separable(design(T, self.names, labels, act[i], action)) if check else (range(len(T)), []); self.terms = [T[k] for k in keep]; self.inseparable = [T[k] for k in lost]
            self.L = design(self.terms, self.names, self.C, act, action); self.sd = self.L.double().std(0).cpu().numpy(); self.sd[0] = 1.
            lo, hi = labels.amin(0), labels.amax(0); self.lo, self.hi = lo - .25 * (hi - lo), hi + .25 * (hi - lo)
            self.A, self.r2 = {}, {}; self.fit("world", self.C2 - self.C); self.fit("belief", self.Cb - self.C)
    def fit(self, which, dy): self.A[which], self.r2[which] = sparse_fit(self.L, dy, self.tol, **self.kw)
    def coef(self, which): return {e: {t: float(c) for t, c in zip(self.terms, self.A[which][i]) if c != 0} for i, e in enumerate(self.names)}
    def text(self, which): return "\n".join(f"change of {e} = " + (" ".join(f"{c:+.4g}*{t}" if t != "1" else f"{c:+.4g}" for t, c in d.items()) or "0") for e, d in self.coef(which).items())
    def world(self): return self.text("world")
    def belief(self): return self.text("belief")
    def step(self, which="world"):
        """(named state, action) -> next named state, for planning"""
        A = torch.tensor(self.A[which], dtype=torch.float32, device=self.C.device); used = [j for j in range(A.shape[1]) if (A[:, j] != 0).any()]; T = [self.terms[j].split("*") for j in used]; A = A[:, used].T; col = ["1", *self.names, self.action]      # every term is a product of two columns
        i, j = (torch.tensor([col.index((t + ["1"])[k]) for t in T], device=A.device, dtype=torch.long) for k in (0, 1))
        def f(s, u): X = torch.cat([torch.ones_like(u)[..., None], s, u[..., None]], -1); return torch.minimum(torch.maximum(s + (X[..., i] * X[..., j]) @ A, self.lo), self.hi)
        return f
    def edit(self, eq, term, value, which="belief"):
        r = copy.copy(self); r.A = dict(self.A); r.A["edited"] = self.A[which].copy(); r.A["edited"][self.names.index(eq), self.terms.index(term)] = value; return r
    def diff(self, a="belief", b="world", n_boot=200, blocks=50, seed=0):
        """per equation and term: difference, 95% block-bootstrap interval, and size (difference x usual spread of the term / spread of the change). b may be a rule {eq: {term: coef}}"""
        ref = b if isinstance(b, dict) else None; rng = np.random.default_rng(seed); n = len(self.L) // blocks; L = self.L[:n * blocks].double().view(blocks, n, -1); out = []
        w = rng.multinomial(blocks, np.ones(blocks) / blocks, n_boot).astype(float); Y = {"world": self.C2 - self.C, "belief": self.Cb - self.C}; G = torch.einsum("bni,bnj->bij", L, L).cpu().numpy()
        for i, e in enumerate(self.names):
            B = np.array([ref.get(e, {}).get(t, 0.) for t in self.terms]) if ref is not None else self.A[b][i]; Ai = self.A[a][i]; s = np.nonzero((Ai != 0) | (B != 0))[0]
            if len(s) == 0: continue
            y = Y[a][:n * blocks, i].double().view(blocks, n) - (0 if ref is not None else Y[b][:n * blocks, i].double().view(blocks, n)); h = torch.einsum("bni,bn->bi", L, y).cpu().numpy()
            D = np.array([np.linalg.solve(np.tensordot(k, G[:, s][:, :, s], 1) + 1e-9 * np.eye(len(s)), k @ h[:, s]) for k in w]) - (B[s] if ref is not None else 0); lo, hi = np.percentile(D, [2.5, 97.5], 0)
            d = D.mean(0); spread = float(Y["world"][:, i].double().std())
            out += [dict(eq=e, term=self.terms[j], diff=float(d[k]), lo=float(lo[k]), hi=float(hi[k]), size=float(abs(d[k]) * self.sd[j] / (spread + 1e-12)), sure=bool(lo[k] > 0 or hi[k] < 0)) for k, j in enumerate(s)]
        return sorted(out, key=lambda r: -r["size"])
    def suspects(self, b="world", n_boot=200, blocks=50, seed=0):
        """which SINGLE term best explains the gap between what the model imagines and b ("world" = the data, or a known rule)? One line per equation and term, best first.
        Looking at one term at a time avoids terms that cancel each other. size: share of the usual change (as a standard deviation) that the term explains; sure: 95% block-bootstrap interval excludes 0"""
        n = len(self.L) // blocks; L = self.L[:n * blocks].double().view(blocks, n, -1); D = (self.Cb - self.C2).double() if b == "world" else (self.Cb - self.C).double() - self.L.double() @ torch.tensor([[b.get(e, {}).get(t, 0.) for e in self.names] for t in self.terms], dtype=torch.float64, device=self.L.device)
        ll = L.pow(2).sum(1).cpu().numpy(); ly = torch.einsum("bni,bnq->biq", L, D[:n * blocks].view(blocks, n, -1)).cpu().numpy(); w = np.random.default_rng(seed).multinomial(blocks, np.ones(blocks) / blocks, n_boot).astype(float); out = []
        for q, e in enumerate(self.names):
            sd = float((self.C2 - self.C)[:, q].double().std()) + 1e-12
            for j, t in enumerate(self.terms):
                c = ly[:, j, q].sum() / ll[:, j].sum(); lo, hi = np.percentile(w @ ly[:, j, q] / (w @ ll[:, j]), [2.5, 97.5]); out.append(dict(eq=e, term=t, diff=float(c), lo=float(lo), hi=float(hi), size=float(abs(c) * np.sqrt(ll[:, j].sum() / (n * blocks)) / sd), sure=bool(lo > 0 or hi < 0)))
        return sorted(out, key=lambda r: -r["size"])
    def warnings(self):
        w = [f"cannot be told apart from other terms, left out: {', '.join(self.inseparable)}"] if self.inseparable else []
        return w + [f"the equation of {e} explains only {r:.0%} of the {k}: do not trust it" for k in self.r2 for e, r in zip(self.names, self.r2[k]) if r < .9]

def read(model, obs, actions, next_obs, labels, names, **kw): return Reading(model, obs, actions, next_obs, labels, names, **kw)
