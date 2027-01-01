"""Everything TFBrain is compared with: explainers, neural sequence models, symbolic and neurosymbolic methods."""
import math, sys, os, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tfbrain_wm.reader import library, design, separable, sparse_fit
from tfbrain_wm.models import mlp, WorldModel

# ---------------------------------------------------------------- explainers of a black-box step, on the named inputs
def surrogate(X, Y, seed, steps=1500):
    """smooth network on the named inputs that copies the model's own step; every explainer explains this same function"""
    torch.manual_seed(seed); mx, sx, my, sy = X.mean(0), X.std(0) + 1e-6, Y.mean(0), Y.std(0) + 1e-9; net = nn.Sequential(nn.Linear(X.shape[1], 96), nn.SiLU(), nn.Linear(96, 96), nn.SiLU(), nn.Linear(96, Y.shape[1])).to(X.device)
    opt = torch.optim.Adam(net.parameters(), 3e-3); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps): k = torch.randint(len(X), (1024,), device=X.device); l = F.mse_loss(net((X[k] - mx) / sx), (Y[k] - my) / sy); opt.zero_grad(); l.backward(); opt.step(); sch.step()
    [p.requires_grad_(False) for p in net.parameters()]; r2 = float(1 - F.mse_loss(net((X - mx) / sx), (Y - my) / sy)); return (lambda x: net((x - mx) / sx) * sy + my), r2

def explain(f, X, seed, n=128, m=64):
    """importance of each input and each pair of inputs, per output: {method: (single [d, q], pair [d, d, q])}. SHAP is exact (all input subsets), not sampled."""
    g = torch.Generator(X.device).manual_seed(seed); x = X[torch.randperm(len(X), device=X.device, generator=g)[:n]]; b = X[torch.randperm(len(X), device=X.device, generator=g)[:m]]; d, sd, mu = X.shape[1], X.std(0), X.mean(0); out = {}
    fo = lambda v: f(v[None])[0]; J = torch.func.vmap(torch.func.jacrev(fo)); Hs = torch.func.vmap(torch.func.hessian(fo))
    j, h = J(x), Hs(x); out["jacobian"] = (j.abs().mean(0).T * sd[:, None], h.abs().mean(0).permute(1, 2, 0) * sd[:, None, None] * sd[None, :, None])
    a = torch.linspace(.05, .95, 10, device=X.device); dx = x - mu; ig = sum(J(mu + t * dx) for t in a) / 10; ih = sum(Hs(mu + t * dx) * t for t in a) / 10
    out["ig"] = ((ig * dx[:, None]).abs().mean(0).T, 2 * (ih * dx[:, None, :, None] * dx[:, None, None, :]).abs().mean(0).permute(1, 2, 0))
    V = {}                                                                                  # value of every subset of inputs, others drawn from the background
    for k in range(2 ** d):
        s = torch.tensor([(k >> i) & 1 for i in range(d)], dtype=torch.bool, device=X.device); V[k] = f(torch.where(s, x[:, None], b[None]).flatten(0, 1)).view(n, m, -1).mean(1)
    S1 = torch.zeros(n, d, V[0].shape[1], device=X.device); S2 = torch.zeros(n, d, d, V[0].shape[1], device=X.device); c = math.factorial
    for i in range(d):
        for k in range(2 ** d):
            if (k >> i) & 1: continue
            s = bin(k).count("1"); S1[:, i] += c(s) * c(d - s - 1) / c(d) * (V[k | 1 << i] - V[k])
            for e in range(i + 1, d):
                if not (k >> e) & 1: q = c(s) * c(d - s - 2) / c(d - 1) * (V[k | 1 << i | 1 << e] - V[k | 1 << i] - V[k | 1 << e] + V[k]); S2[:, i, e] += q; S2[:, e, i] += q
    out["shap"] = (S1.abs().mean(0), S2.abs().mean(0))
    iu = [(i, e) for i in range(d) for e in range(i + 1, d)]; z = torch.randn(n, 200, d, device=X.device, generator=g) * .5; P = torch.cat([torch.ones(n, 200, 1, device=X.device), z, torch.stack([z[..., i] * z[..., e] for i, e in iu], -1)], -1)
    w = torch.exp(-z.pow(2).sum(-1) / d).sqrt()[..., None]; y = f((x[:, None] + z * sd).flatten(0, 1)).view(n, 200, -1); B = torch.linalg.lstsq(P * w, y * w).solution; q = torch.zeros(d, d, y.shape[-1], device=X.device)
    for k, (i, e) in enumerate(iu): q[i, e] = q[e, i] = B[:, 1 + d + k].abs().mean(0)
    out["lime"] = (B[:, 1:1 + d].abs().mean(0), q); return out

def parts(terms, names):
    """an equation or an explanation as the set of inputs and input pairs it uses, so both can be scored the same way. terms: {term: size}"""
    big = max((abs(v) for t, v in terms.items() if t != "1"), default=0); s = set()
    for t, v in terms.items():
        if t == "1" or abs(v) < .05 * big: continue
        k = sorted(set(t.split("*"))); s |= set(k)
        if len(k) == 2: s.add("*".join(k))
    return s
def expl_parts(single, pair, inputs, k=None):
    I = {a: float(single[i]) for i, a in enumerate(inputs)}; I.update({"*".join(sorted((inputs[i], inputs[e]))): float(pair[i, e]) for i in range(len(inputs)) for e in range(i + 1, len(inputs))})
    return set(sorted(I, key=I.get)[-k:]) if k else {a for a, v in I.items() if v >= .05 * max(I.values())}
def f1(a, b): return 2 * len(a & b) / max(len(a) + len(b), 1)

# ---------------------------------------------------------------- neural sequence models: read the past, predict the next observation, feed it back
class Seq(nn.Module):
    def __init__(self, kind, c, d=128, hist=8):
        super().__init__(); self.kind, self.hist = kind, hist; self.inp = nn.Linear(c + 1, d); self.out = mlp(d, c)
        if kind in ("lstm", "gru"): self.net = getattr(nn, kind.upper())(d, d, 2, batch_first=True)
        elif kind == "transformer": self.pos = nn.Parameter(torch.randn(1, 128, d) * .02); self.net = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 4 * d, 0., "gelu", batch_first=True, norm_first=True), 3, enable_nested_tensor=False)
        else: self.net = mlp(hist * (c + 1), d)
    def hidden(self, o, u):
        """o, u: [b, t, .] -> [b, t, d], causal"""
        x = torch.cat([o, u[..., None]], -1)
        if self.kind == "mlp": p = F.pad(x, (0, 0, self.hist - 1, 0)); return self.net(p.unfold(1, self.hist, 1).transpose(2, 3).flatten(2))
        h = self.inp(x)
        if self.kind == "transformer": n = h.shape[1]; return self.net(h + self.pos[:, :n], mask=nn.Transformer.generate_square_subsequent_mask(n, device=h.device), is_causal=True)
        return self.net(h)[0]
    def forward(self, o, u): return o + self.out(self.hidden(o, u))                         # next observation at every step
    @torch.no_grad()
    def rollout(self, o, u):
        """o: [b, k, c] known past, u: [b, k-1+H] actions -> H predicted observations. Recurrent models keep their memory; the others re-read a window of 32."""
        H = u.shape[1] - o.shape[1] + 1; out = []; k = o.shape[1]
        if self.kind in ("lstm", "gru"):
            h, m = self.net(self.inp(torch.cat([o, u[:, :k, None]], -1))); x = o[:, -1] + self.out(h[:, -1]); out.append(x)
            for j in range(1, H): h, m = self.net(self.inp(torch.cat([x, u[:, k - 1 + j, None]], -1))[:, None], m); x = x + self.out(h[:, -1]); out.append(x)
        else:
            for j in range(H): x = self(o[:, -32:], u[:, :k + j][:, -32:])[:, -1]; out.append(x); o = torch.cat([o, x[:, None]], 1)
        return torch.stack(out, 1)

def train_seq(kind, O, U, seed, steps, labels, batch=128, L=16, lr=1e-3):
    """O: [n, T+1, c] observations, U: [n, T]. One-step loss at every position plus a 4-step fed-back loss, plus the same state labels TFBrain gets.
    labels: (episode, step, state value) for the labelled rows; the state is read from the model's memory by a linear head trained along with it."""
    torch.manual_seed(seed); m = Seq(kind, O.shape[-1]).to(O.device); le, lt, ly = labels; m.head = nn.Linear(128, ly.shape[1]).to(O.device); m.mu, m.sd = ly.mean(0), ly.std(0) + 1e-6; opt = torch.optim.AdamW(m.parameters(), lr, weight_decay=1e-5); q8 = torch.arange(-7, 1, device=O.device); n, T = U.shape; L = min(L, T - 4)
    for i in range(steps):
        for q in opt.param_groups: q["lr"] = lr * min(1, (i + 1) / 200) * (.02 + .98 * .5 * (1 + math.cos(math.pi * i / steps)))
        e = torch.randint(n, (batch,), device=O.device); t = torch.randint(T - L - 3, (batch,), device=O.device)[:, None] + torch.arange(L + 4, device=O.device); o, u = O[e[:, None], torch.cat([t, t[:, -1:] + 1], 1)], U[e[:, None], t]
        loss = F.mse_loss(m(o[:, :L], u[:, :L]), o[:, 1:L + 1]); x = o[:, :L]
        for j in range(4): y = m(x, u[:, :L + j])[:, -1]; loss = loss + F.mse_loss(y, o[:, L + j]) / 4; x = torch.cat([x, y[:, None]], 1)
        k = torch.randint(len(le), (min(len(le), batch),), device=O.device); w = lt[k][:, None] + q8; loss = loss + F.mse_loss(m.head(m.hidden(O[le[k][:, None], w], U[le[k][:, None], w])[:, -1]), (ly[k] - m.mu) / m.sd)
        opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step()
    m.eval(); [p.requires_grad_(False) for p in m.parameters()]; return m

# ---------------------------------------------------------------- symbolic methods: from (state, action) to the change of the state
class Symbolic:
    """kind: sindy (thresholded least squares) | gp (genetic symbolic regression) | tree (if-then rules) | linear (Koopman / DMD with control)"""
    def __init__(self, kind, X, u, dX, names, seed=0):
        self.kind, self.names = kind, list(names); self.terms = {e: None for e in names}; n = len(X)
        if kind == "sindy":
            T = library(names); keep, _ = separable(design(T, names, X[:4000], u[:4000])); T = [T[i] for i in keep]; L = design(T, names, X, u).double(); s = L.pow(2).mean(0).sqrt(); Ls = L / s; A = []
            for q in range(dX.shape[1]):                                                    # STLSQ: drop terms under 5% of the output spread, refit, repeat
                y = dX[:, q].double(); k = torch.ones(len(T), dtype=torch.bool, device=X.device)
                for _ in range(10):
                    w = torch.zeros(len(T), dtype=torch.float64, device=X.device); w[k] = torch.linalg.lstsq(Ls[:, k], y[:, None]).solution[:, 0]; k2 = w.abs() > .05 * y.std()
                    if (k2 == k).all() or not k2.any(): break
                    k = k2
                A.append(torch.where(k, w, 0.) / s)
            A = torch.stack(A, 1).float(); self.f = lambda s_, u_: design(T, names, s_, u_) @ A; self.terms = {e: {t: float(A[i, q]) for i, t in enumerate(T) if A[i, q] != 0} for q, e in enumerate(names)}
        elif kind == "linear":
            L = torch.cat([torch.ones(n, 1, device=X.device), X, u[:, None]], 1); A = torch.linalg.lstsq(L, dX).solution; self.f = lambda s_, u_: torch.cat([torch.ones_like(u_)[..., None], s_, u_[..., None]], -1) @ A
            self.terms = {e: {t: float(A[i, q]) for i, t in enumerate(["1", *names, "u"])} for q, e in enumerate(names)}
        else:
            r = np.random.default_rng(seed); k = r.choice(n, min(n, 20000 if kind == "tree" else 3000), replace=False); Z = torch.cat([X, u[:, None]], 1).cpu().numpy().astype(float)[k]; Y = dX.cpu().numpy().astype(float)[k]; sy = Y.std(0) + 1e-12; dev = X.device
            if kind == "tree":
                from sklearn.tree import DecisionTreeRegressor
                m = DecisionTreeRegressor(max_leaf_nodes=64, min_samples_leaf=20, random_state=seed).fit(Z, Y / sy); fn = lambda z: m.predict(z) * sy; self.size = int(m.get_n_leaves())
            else:
                from gplearn.genetic import SymbolicRegressor
                ms = [SymbolicRegressor(population_size=1500, generations=20, function_set=("add", "sub", "mul"), parsimony_coefficient=2e-4, const_range=(-1, 1), feature_names=[*names, "u"], random_state=seed).fit(Z, Y[:, q] / sy[q]) for q in range(Y.shape[1])]
                fn = lambda z: np.stack([a.predict(z) for a in ms], 1) * sy; self.text = {e: f"{sy[q]:.3g} * {ms[q]._program}" for q, e in enumerate(names)}; self.terms = {e: poly(ms[q]._program, [*names, "u"], sy[q]) for q, e in enumerate(names)}
            self.f = lambda s_, u_: torch.tensor(fn(torch.cat([s_, u_[..., None]], -1).flatten(0, -2).cpu().numpy().astype(float)), dtype=torch.float32, device=dev).view(*s_.shape)

def poly(program, names, scale):
    """multiply out a genetic program into named terms, so it can be scored like the other equations"""
    st = []
    for x in reversed(program.program):
        if hasattr(x, "arity"):
            a, b = st.pop(), st.pop(); r = {}
            if x.name == "mul":
                for p, c in a.items():
                    for q, d in b.items(): k = tuple(sorted(p + q, key=names.index)); r[k] = r.get(k, 0) + c * d
            else:
                r = dict(a); sg = 1 if x.name == "add" else -1
                for q, d in b.items(): r[q] = r.get(q, 0) + sg * d
            st.append(r)
        else: st.append({(names[x],): 1.} if isinstance(x, (int, np.integer)) else {(): float(x)})
    out = {}
    for k, v in st[0].items():
        k = list(k); t = "*".join(["u"] * k.count("u") + [a for a in k if a != "u"]) or "1"; out[t] = out.get(t, 0) + v * scale
    return {t: v for t, v in out.items() if abs(v) > 1e-9}

# ---------------------------------------------------------------- neurosymbolic: SINDy autoencoder (coordinates and equation learned together, no labels)
def sindy_ae(O, U, O2, d, seed, steps=6000, lr=2e-3):
    torch.manual_seed(seed); c = O.shape[-1]; dev = O.device; enc, dec = mlp(c, d, 128).to(dev), mlp(d, c, 128).to(dev); v = [f"z{i}" for i in range(d)]; T = library(v); X = nn.Parameter(torch.randn(len(T), d, device=dev) * 1e-2); mask = torch.ones_like(X)
    opt = torch.optim.Adam([*enc.parameters(), *dec.parameters(), X], lr); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, lr * .02)
    for i in range(steps):
        k = torch.randint(len(O), (512,), device=dev); z, z2 = enc(O[k]), enc(O2[k]); p = z + design(T, v, z, U[k]) @ (X * mask)
        loss = F.mse_loss(dec(z), O[k]) + F.mse_loss(dec(p), O2[k]) + F.mse_loss(p, z2) + 1e-4 * (X * mask).abs().sum() + 1e-2 * ((z.mean(0) ** 2).sum() + ((z.std(0) - 1) ** 2).sum())
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_([*enc.parameters(), *dec.parameters(), X], 5.); opt.step(); sch.step()
        if i in (steps // 2, 3 * steps // 4): mask = ((X * mask).abs() > .005).float()
    A = (X * mask).detach(); return enc.eval(), (lambda s, u: s + design(T, v, s, u) @ A), {e: {T[i]: float(A[i, q]) for i in range(len(T)) if A[i, q] != 0} for q, e in enumerate(v)}
