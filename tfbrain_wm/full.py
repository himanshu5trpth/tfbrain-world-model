"""TFBrain, the full pipeline:   last 8 sensor frames -> transformer -> named concepts -> tree -> L1 + genetic algorithm -> fuzzy -> next concepts

  transformer  reads the last 8 frames. Its output is trained to BE the named quantities (a few labels) and to obey the readable rule (all unlabelled sequences).
  tree         three versions are tried and the data picks (tree="auto"):
                 none   one equation everywhere
                 split  a split is chosen by how much it improves the equation; it adds terms that only act in that region
                 leaf   the tree predicts the change; its leaf values become inputs of the equation (the original TFBrain)
  L1 + GA      L1 proposes short equations, the genetic algorithm picks the terms, least squares sets the numbers.
               An equation is judged by 25 imagined steps on held-out sequences (no labels needed) plus a small price per term.
  fuzzy        split: a soft edge around every split. leaf: two fuzzy sets on the output (Sugeno).
The simplest version is kept unless a more complex one is at least 2% better on the held-out sequences."""
import itertools, math, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.tree import DecisionTreeRegressor
from .models import WorldModel, mlp
from .reader import library, design, separable, sparse_fit
from .worlds import HIST
PRICE, MARGIN = .0015, .02      # price per term, and how much better a more complex version must be. Both fixed before the confirmation run
WIDTHS, DEPTHS, SETS = (.001, .15, .4), (3, 6, 10), (.5, 1., 1.5, 2., 3., 4.)

def columns(s, u): return torch.cat([torch.ones_like(u)[..., None], s, u[..., None]], -1)      # [..., 1 + states + 1]
class Split:
    """'only in this region' terms. at: [(column, threshold, width of the soft edge)]"""
    def __init__(self, at, col, dev): self.at = at; self.i = torch.tensor([a[0] for a in at], device=dev); self.t, self.w = (torch.tensor([a[k] for a in at], device=dev, dtype=torch.float32) for k in (1, 2)); self.names = [f"[{col[i]}>{t:.2f}]*{c}" for i, t, _ in at for c in col]; self.hard = False; self.leaves = 0
    def __call__(self, X): g = torch.sigmoid((X[..., self.i] - self.t) / self.w); g = g.detach() if self.hard else g; return (g[..., None] * X[..., None, :]).flatten(-2)      # a hard edge gives no useful gradient
    def refresh(self, X, Y): pass
class Leaf:
    """leaf values of a tree that predicts the change: mean change of every state, how unusual the state is, how many examples the leaf holds"""
    def __init__(self, depth, X, Y, mu, sd, names):
        q = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=50, random_state=0).fit(X[:, 1:].cpu().numpy(), (Y / Y.std(0).clamp(min=1e-9)).cpu().numpy()).tree_; me = np.arange(q.node_count); end = q.children_left < 0; T = lambda v, t=torch.long: torch.tensor(np.asarray(v), dtype=t, device=X.device)
        self.l, self.r = (T(np.where(end, me, k)) for k in (q.children_left, q.children_right)); self.f, self.t = T(np.where(end, 0, q.feature)), T(q.threshold, torch.float32); self.depth, self.leaves, self.n = q.max_depth, int(end.sum()), q.node_count; self.mu, self.sd = mu, sd; self.names = [f"leaf change of {a}" for a in names] + ["leaf unusual", "leaf size"]; self.V = None; self.refresh(X, Y)
    def where(self, X):
        a = X[..., 1:]; k = torch.zeros(X.shape[:-1], dtype=torch.long, device=X.device)
        for _ in range(self.depth): k = torch.where(a.gather(-1, self.f[k][..., None])[..., 0] <= self.t[k], self.l[k], self.r[k])
        return k
    def refresh(self, X, Y): k = self.where(X); n = torch.bincount(k, minlength=self.n).float(); Q = torch.cat([Y, ((X[:, 1:-1] - self.mu) / self.sd).abs().mean(1, keepdim=True)], 1).float(); self.V = torch.cat([torch.zeros(self.n, Q.shape[1], device=X.device).index_add_(0, k, Q) / n.clamp(min=1)[:, None], (n / n.max())[:, None]], 1)
    def __call__(self, X): return self.V[self.where(X)]
class Sugeno:
    """two fuzzy sets (low, high) on the predicted change, a straight line in each"""
    def __init__(self, s, y, width):
        self.width, self.c, d = width, s.mean(0), s.std(0) + 1e-9; self.d, self.w, self.co = d, width * d, []
        for m in self.sets(s): a, b = (m * s).sum(0) / m.sum(0), (m * y).sum(0) / m.sum(0); k = (m * (s - a) * (y - b)).sum(0) / ((m * (s - a) ** 2).sum(0) + 1e-15); self.co.append((b - k * a, k))
    def sets(self, s): return [torch.exp(-.5 * ((s - self.c + q * self.d) / self.w) ** 2) + 1e-12 for q in (1, -1)]
    def __call__(self, s): M = self.sets(s); return sum(m * (a + k * s) for m, (a, k) in zip(M, self.co)) / sum(M)

class Newest(nn.Module):
    """a direct path for the newest frame, and the transformer adds what the older frames say (it starts at zero)"""
    def __init__(self, enc, c, out): super().__init__(); self.past, self.now = enc, mlp(c, out); nn.init.zeros_(enc.out[-1].weight); nn.init.zeros_(enc.out[-1].bias)
    @property
    def out(self): return self.past.out
    def forward(self, x): return self.now(x[:, -1]) + self.past(x)
class TFBrain(nn.Module):
    def __init__(self, obs_shape, names, action="u", encoder="transformer", black_box=False):
        super().__init__(); d = len(names); self.names, self.action, self.shape, self.col = list(names), action, tuple(obs_shape), ["1", *names, action]; self.enc = WorldModel("ae", obs_shape, d, "transformer" if encoder == "newest" else encoder).enc; self.enc = Newest(self.enc, obs_shape[1], d) if encoder == "newest" else self.enc; self.dyn = mlp(d + 1, d) if black_box else None      # black_box: the same training with a neural network in place of the readable part (our neural version)
        for k in ("mu", "sd", "lo", "hi"): self.register_buffer(k, torch.ones(d))
        self.extra = self.fuzzy = self.A = None; self.kind = "neural" if black_box else "none"
    def encode(self, o): return self.enc(o.flatten(0, o.dim() - len(self.shape) - 1)).view(*o.shape[:-len(self.shape)], -1) * self.sd + self.mu
    def limit(self, s): return torch.minimum(torch.maximum(s, self.lo), self.hi)
    def set_library(self, y, u):
        T = library(self.names, self.action); keep, lost = separable(design(T, self.names, y, u, self.action)) if len(y) > 1.2 * len(T) else (range(len(T)), []); self.terms = [T[k] for k in keep]; self.inseparable = [T[k] for k in lost]      # terms: up to two factors. The search also gets products of three states
        self.all = self.terms + ["*".join(t) for t in itertools.combinations_with_replacement(self.names, 3)] if len(self.names) <= 6 else list(self.terms); self.ix = torch.tensor([[self.col.index(f) for f in (t.split("*") + ["1", "1"])[:3]] for t in self.all], device=y.device)
    def base(self, X, ix=None): i = self.ix if ix is None else ix; return X[..., i[:, 0]] * X[..., i[:, 1]] * X[..., i[:, 2]]
    def put(self, kind, A, extra=None, fuzzy=None):
        """A [all terms + extra terms, states]"""
        n = len(self.all); self.kind, self.A, self.fuzzy = kind, A, fuzzy; self.on = (A[:n] != 0).any(1).nonzero()[:, 0]; self.extra = extra if extra is not None and bool((A[n:] != 0).any()) else None; self._ix, self._A, self._E = self.ix[self.on], A[self.on].float(), A[n:].float()
    def change(self, s, u):
        X = columns(s, u); y = self.base(X, self._ix) @ self._A
        if self.extra is not None: y = y + self.extra(X) @ self._E
        return y if self.fuzzy is None else self.fuzzy(y)
    def predict(self, s, u, clamp=True):
        s = s + (self.dyn(torch.cat([(s - self.mu) / self.sd, u[..., None]], -1)) * self.sd * .1 if self.dyn is not None else self.change(s, u)); return self.limit(s) if clamp else s
    def coef(self): N = self.all + (self.extra.names if self.extra is not None else []); return {e: {t: float(c) for t, c in zip(N, self.A[:, q]) if c != 0} for q, e in enumerate(self.names)}
    def equation(self): return "\n".join(f"change of {e} = " + (" ".join(f"{c:+.4g}*{t}" if t != "1" else f"{c:+.4g}" for t, c in d.items()) or "0") for e, d in self.coef().items())
    def describe(self): return dict(version=self.kind, terms=int((self.A != 0).sum()), leaves=self.extra.leaves if self.extra is not None else 0, splits=[f"{self.col[i]}>{t:.3f} (edge {w:.3f})" for i, t, w in self.extra.at] if isinstance(self.extra, Split) else [], fuzzy_sets_width=self.fuzzy.width if self.fuzzy else None, equation=self.coef())

class Search:
    """x, u, y: encoded steps (state, action, change). zv [N, H + 1, d], uv [N, H]: held-out encoded sequences"""
    def __init__(self, m, x, u, y, zv, uv, pop=96, gens=60): self.m, self.X, self.y, self.zv, self.uv, self.pop, self.gens = m, columns(x, u), y, zv, uv, pop, gens; self.B = m.base(self.X); self.sd, self.mu = x.std(0) + 1e-6, x.mean(0); self.d = y.shape[1]
    def rows(self, extra): return self.B if extra is None else torch.cat([self.B, extra(self.X)], 1)
    @torch.no_grad()
    def imagine(self, change, K=1):
        x = self.zv[None, :, 0].expand(K, -1, -1); e = 0.; H = self.uv.shape[1]
        for h in range(H): x = self.m.limit(x + change(x, self.uv[None, :, h].expand(K, -1))); e = e + ((torch.nan_to_num(x, 9., 9., 9.) - self.zv[None, :, h + 1]) / self.sd).pow(2).mean(-1).sqrt().clamp(max=2.).mean(1) / H
        return e.cpu().numpy()
    def l1(self, L, tol): return sparse_fit(L[::3], self.y[::3], tol)[0].T
    @torch.no_grad()
    def ga(self, extra=None, start=()):
        """L1 fills the first generation. Only the choice of terms evolves. Returns the chosen terms, the numbers and the score"""
        L = self.rows(extra); n, d = L.shape[1], self.d; s = L.double().pow(2).mean(0).sqrt() + 1e-9; Q = L.double() / s; G, b = Q.T @ Q / len(Q), Q.T @ self.y.double() / len(Q); eye = torch.eye(n, dtype=G.dtype, device=G.device); rng = np.random.default_rng(0)
        def solve(M): k = torch.tensor(np.stack(M), device=G.device).to(G.dtype).transpose(1, 2); return (torch.linalg.solve(G * k[..., None] * k[..., None, :] + eye * (1 - k[..., None]) + 1e-7 * eye, (b.T * k)[..., None])[..., 0] * k / s).transpose(1, 2)      # exact least squares for the chosen terms only: [K, terms, states]
        def score(M):
            A = solve(M).float(); f = lambda x, u: (lambda X: torch.bmm(self.m.base(X) if extra is None else torch.cat([self.m.base(X), extra(X)], -1), A))(columns(x, u)); return self.imagine(f, len(M)) + PRICE * np.array([x.sum() for x in M])
        M = [np.pad(x, ((0, n - len(x)), (0, 0))) for x in start] + [self.l1(L, t) != 0 for t in (.05, .02, .01, .005, .002, .0005, None)]; k = len(M); mut = lambda x: np.where(rng.random(x.shape) < 1.5 / x.size * rng.integers(1, 5), ~x, x)
        while len(M) < self.pop: M.append(mut(M[rng.integers(k)]))
        f = score(M)
        for _ in range(self.gens):
            o = np.argsort(f)[:12]; M, f, kids = [M[i] for i in o], f[o], []
            for _ in range(self.pop - 12): a, c = rng.integers(12, size=2); cut = rng.random((1, d) if rng.random() < .5 else M[0].shape) < .5; kids.append(mut(np.where(cut, M[a], M[c])))
            M += kids; f = np.r_[f, score(kids)]
        i = int(f.argmin()); return M[i], solve([M[i]])[0], float(f[i])
    @torch.no_grad()
    def splits(self, k=2):
        """greedy: the split whose region terms lower the equation's own one-step error the most"""
        P, q, Y, at = self.B.double(), self.X.double(), (self.y / self.y.std(0).clamp(min=1e-9)).double(), []; grid = torch.linspace(.05, .95, 37, device=P.device)
        for _ in range(k):
            Q = torch.linalg.qr(P / (P.pow(2).mean(0).sqrt() + 1e-12))[0]; r = Y - Q @ (Q.T @ Y); best = (0., None)
            for i in range(1, self.X.shape[1]):
                for t in torch.quantile(self.X[:, i], grid).tolist():
                    g = (self.X[:, i] > t).double()[:, None] * q; g = g - Q @ (Q.T @ g); gg = g.T @ g; b = g.T @ r; v = float((b * torch.linalg.solve(gg + 1e-6 * (gg.trace() + 1e-12) * torch.eye(len(gg), dtype=gg.dtype, device=gg.device), b)).sum())
                    if v > best[0]: best = (v, (i, t))
            if best[1] is None: break
            at.append(best[1]); P = torch.cat([P, (self.X[:, best[1][0]] > best[1][1]).double()[:, None] * q], 1)
        return at
    def run(self, tree="auto", fuzzy=True):
        """every version that was asked for: name -> (score on held-out sequences, kind, numbers, tree, fuzzy sets)"""
        M0, A0, f0 = self.ga(); out = {"none": (f0, "none", A0, None, None)}; sd = [1., *self.sd.tolist(), float(self.X[:, -1].std())]
        if tree in ("auto", "split"):
            at = self.splits(); T = [Split([(i, t, max(w * sd[i], 1e-6)) for i, t in at], self.m.col, self.X.device) for w in (WIDTHS if fuzzy else WIDTHS[:1])] if at else []; r = []
            for w, e in zip(WIDTHS, T): _, A, f = self.ga(e, [M0]); e.hard = w < .05; r.append((f, "split", A, e, None))
            if r: out["split, no fuzzy"] = r[0]; out["split"] = min(r, key=lambda v: v[0])
        if tree in ("auto", "leaf"):
            r = []
            for k in DEPTHS: e = Leaf(k, self.X, self.y, self.mu, self.sd, self.m.names); _, A, f = self.ga(e, [M0]); r.append((f, "leaf", A, e, None))
            f, _, A, e, _ = out["leaf, no fuzzy"] = min(r, key=lambda v: v[0])
            if not fuzzy: out["leaf"] = out["leaf, no fuzzy"]; return out
            s0 = self.rows(e) @ A.float(); raw = lambda x, u: (lambda X: torch.cat([self.m.base(X), e(X)], -1) @ A.float())(columns(x, u)); q = [(float(self.imagine(lambda x, u: z(raw(x, u)))[0]), z) for z in (Sugeno(s0, self.y, w) for w in SETS)]; v, z = min(q, key=lambda v: v[0]); out["leaf"] = (v + PRICE * int((A != 0).sum()), "leaf", A, e, z)
        return out
    @staticmethod
    def pick(out):
        p = "none"
        for k in ("split", "leaf"):
            if k in out and out[k][0] < out[p][0] * (1 - MARGIN): p = k
        return p
    @torch.no_grad()
    def renumber(self):
        """same terms and same splits, fresh numbers (cheap, used while training)"""
        m = self.m; e = m.extra
        if e is not None: e.refresh(self.X, self.y)
        n = len(m.all); L = self.rows(e).double(); on = m.A[:L.shape[1]] != 0; s = L.pow(2).mean(0).sqrt() + 1e-9; Q = L / s; G, b = Q.T @ Q / len(Q), Q.T @ self.y.double() / len(Q); A = torch.zeros_like(m.A)
        for q in range(self.d):
            k = on[:, q].nonzero()[:, 0]
            if len(k): A[k, q] = (torch.linalg.solve(G[k][:, k] + 1e-7 * torch.eye(len(k), dtype=G.dtype, device=G.device), b[k, q]) / s[k]).to(A.dtype)
        m.put(m.kind, A, e, Sugeno(L.float() @ A[:L.shape[1]].float(), self.y, m.fuzzy.width) if m.fuzzy else None)

def fit(sensor, S, U, ok, names, seed, n_lab=300, steps=4000, batch=256, H=8, refit=250, warm=.15, search_at=(.5, .75), rows=12000, lr=1e-3, encoder="transformer", tree="auto", fuzzy=True, black_box=False, labels=None, pop=96, gens=60, action="u", hook=None):
    """S [n, T + HIST, .] is only used to draw observations, and as labels for n_lab rows. labels = (episode, step, value) replaces those labels. ok [n, T]: usable steps.
    search_at: when (share of training) the tree and the genetic algorithm run INSIDE training. () = only once, at the end.
    hook: optional extra training goal, with attach(model), refresh(encode rows) and loss(share of training, episodes). Used to hide or remove a signal"""
    dev = S.device; torch.manual_seed(seed); g = torch.Generator(dev).manual_seed(seed); m = TFBrain(sensor.shape, names, action, encoder, black_box).to(dev); hook and hook.attach(m); h8 = torch.arange(HIST, device=dev); T = U.shape[1]; H = min(H, T - 1); t0 = time.time()
    e, t = ok.nonzero().unbind(1); L = torch.randperm(len(e), device=dev, generator=torch.Generator(dev).manual_seed(55 + seed))[:n_lab]; O = lambda e, t: sensor(S[e[..., None], t[..., None] + h8], g); el, tl, y = (e[L], t[L], S[e[L], t[L] + HIST - 1][:, :len(names)]) if labels is None else labels
    n_lab = len(el); ul, ol = U[el, tl], O(el, tl); m.mu, m.sd = y.mean(0), y.std(0) + 1e-6; r = y.amax(0) - y.amin(0); m.lo, m.hi = y.amin(0) - .25 * r, y.amax(0) + .25 * r; m.set_library(y, ul); ys = (y - m.mu) / m.sd
    whole = ok.all(1).nonzero()[:, 0]; nv = min(160, max(len(whole) // 5, min(40, len(whole)))); held = whole[len(whole) - nv:]; mask = torch.ones(len(ok), dtype=torch.bool, device=dev); mask[held if len(whole) >= 80 else held[:0]] = False; k = mask[e]; er, tr = e[k], t[k]      # rules are judged on episodes that did not set their numbers (with under 80 episodes there are too few to split)
    assert nv >= 5 or black_box, "need at least 5 complete episodes to judge the rules"; win = ok.unfold(1, H, 1).all(-1).nonzero(); kk = torch.arange(H + 1, device=dev); par = [*m.enc.parameters(), *(m.dyn.parameters() if black_box else ())]; opt = torch.optim.AdamW(par, lr, weight_decay=1e-4); w0 = int(warm * steps); full = {w0 + refit * round((int(q * steps) - w0) / refit) for q in search_at}; m.history = []
    @torch.no_grad()
    def make(n):
        many = lambda e, t: torch.cat([m.encode(O(e[i:i + 2048], t[i:i + 2048])) for i in range(0, len(e), 2048)]); q = torch.randint(len(er), (n,), device=dev, generator=g); a, b = many(er[q], tr[q]), many(er[q], tr[q] + 1); zv = many(held.repeat_interleave(T + 1), torch.arange(T + 1, device=dev).repeat(nv)).view(nv, T + 1, -1); return Search(m, a, U[er[q], tr[q]], b - a, zv, U[held], pop, gens)
    def structure(n): s = make(n); c = s.run(tree, fuzzy); p = s.pick(c) if tree == "auto" else tree if tree in c else "none"; f, *v = c[p]; m.put(*v); m.history.append(dict(share=None, scores={k: v[0] for k, v in c.items()}, picked=p)); return c
    for i in range(steps):
        for p in opt.param_groups: p["lr"] = lr * min(1, (i + 1) / 200) * (.02 + .98 * .5 * (1 + math.cos(math.pi * i / steps)))
        b = torch.randint(n_lab, (min(n_lab, batch),), device=dev, generator=g); loss = F.mse_loss((m.encode(ol[b]) - m.mu) / m.sd, ys[b])
        if i >= w0:
            if hook and (i - w0) % refit == 0: hook.refresh(er, lambda k: O(er[k], tr[k]))
            if (i - w0) % refit == 0 and not black_box:
                if i in full: structure(rows); m.history[-1]["share"] = i / steps
                elif m.A is not None and any(h["share"] for h in m.history): make(rows).renumber()
                else: s = make(rows); A = torch.zeros(len(m.all), len(names), device=dev); A[:len(m.terms)] = torch.tensor(sparse_fit(s.B[:, :len(m.terms)], s.y)[0].T, dtype=torch.float32, device=dev); m.put("none", A)      # before the first search: plain L1, as a fast start
            a, c = win[torch.randint(len(win), (batch,), device=dev, generator=g)].unbind(1); z = m.encode(O(a[:, None].expand(-1, H + 1), c[:, None] + kk)); loss = loss + (hook.loss(i / steps, a) if hook else 0.); x = z[:, 0]; u = U[a[:, None], c[:, None] + kk[:H]]
            for j in range(H): x = m.predict(x, u[:, j]); loss = loss + F.mse_loss(x / m.sd, z[:, j + 1] / m.sd) / H
        opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(par, 5.); opt.step()
    m.eval(); [p.requires_grad_(False) for p in m.parameters()]; m.train_s = time.time() - t0
    if not black_box: m.candidates = structure(rows * 2); m.search = make
    return m
