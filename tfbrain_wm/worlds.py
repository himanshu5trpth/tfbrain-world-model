"""Worlds whose one-step rule is known exactly: s_next = s + sum(coef * term). The simulator IS the coefficient table,
so a planted fault is an edited coefficient and the right answer is never in doubt.
Two exceptions: Pendulum cos/sin follow the angle (only the speed equation is scored), CartPole has fractions no term can write."""
import math, torch

def term_value(t, s, u, names):
    """'1', 'x', 'x*y', 'u', 'u*x' -> column (s: [..., n], u: [...])"""
    v = torch.ones_like(u)
    for f in t.split("*"):
        if f != "1": v = v * (u if f == "u" else s[..., names.index(f)])
    return v

class World:
    def __init__(self, name, names, rule, u, box, goal, unsafe, drive, action, extra, missing, exact=None, horizon=25, T=120, coef=None):
        self.name, self.names, self.rule, self.u, self.box, self.goal, self.unsafe = name, names, rule, u, box, goal, unsafe
        self.drive, self.action, self.extra, self.missing = drive, action, extra, missing      # (equation, term) of each planted fault
        self.exact = exact if exact is not None else list(names); self.horizon, self.T = horizon, T
        self.shift = coef                                                                      # the changed world used for repair (G8)

    def init(self, n, g, task=False):
        lo, hi = (torch.tensor(x, device=g.device) for x in zip(*(self.start if task and hasattr(self, "start") else self.box)))
        return lo + (hi - lo) * torch.rand(n, len(lo), device=g.device, generator=g)

    def act(self, n, g): return self.u[0] + (self.u[1] - self.u[0]) * torch.rand(n, device=g.device, generator=g)
    def delta(self, s, u, rule=None):
        r = rule or self.rule; o = []
        for e in self.names: o.append(sum((c * term_value(t, s, u, self.names) for t, c in r.get(e, {}).items()), torch.zeros_like(u)))
        return torch.stack(o, -1)
    def step(self, s, u, rule=None): return s + self.delta(s, u, rule)
    def valid(self, s): return s.abs().amax(-1) < 50
    def cost(self, s, u):
        c = sum(w * (s[..., i] - g) ** 2 for i, (g, w) in enumerate(self.goal)); return c + .001 * u ** 2
    def danger(self, s):
        """> 1 means unsafe. unsafe = (state index, centre, allowed distance)"""
        i, c, d = self.unsafe; return (s[..., i] - c).abs() / d

    def faulty(self, kind, size, sd):
        """rule with one planted error. New terms are sized as a share of the drive term's usual effect (sd: term -> its SD)."""
        r = {e: dict(t) for e, t in self.rule.items()}; e, t = getattr(self, kind if kind in ("drive", "action", "missing") else "drive")
        if kind in ("drive", "action"): r[e][t] *= 1 - size
        elif kind == "missing": del r[e][t]
        else:
            t2 = self.extra if kind == "friction" else "1"; ref = abs(self.rule[e][t]) * sd[t] * size
            r[e][t2] = r[e].get(t2, 0.) + (-ref / sd[t2] if kind == "friction" else ref); t = t2
        return r, (e, t)

class Pendulum(World):
    def init(self, n, g, task=False):
        r = torch.rand(n, 2, device=g.device, generator=g) * 2 - 1
        th, w = (math.pi + r[:, 0], r[:, 1]) if task else (math.pi * r[:, 0], 5 * r[:, 1]); return torch.stack([th.cos(), th.sin(), w], -1)
    def step(self, s, u, rule=None):
        w = (s[..., 2] + self.delta(s, u, rule)[..., 2]).clamp(-8, 8); c, si = (w * .05).cos(), (w * .05).sin()
        return torch.stack([s[..., 0] * c - s[..., 1] * si, s[..., 1] * c + s[..., 0] * si, w], -1)
    def valid(self, s): return s[..., 2].abs() < 7.99
    def cost(self, s, u): return torch.atan2(s[..., 1], s[..., 0]) ** 2 + .1 * s[..., 2] ** 2 + .001 * u ** 2

class CartPole(World):
    def init(self, n, g, task=False):
        r = torch.rand(n, 4, device=g.device, generator=g) * 2 - 1; th = math.pi + r[:, 2] * (.5 if task else math.pi); k = .2 if task else 1.
        return torch.stack([1.5 * k * r[:, 0], 2 * k * r[:, 1], th.cos(), th.sin(), (4 * k) * r[:, 3]], -1)
    def step(self, s, u, rule=None):
        x, v, c, si, w = s.unbind(-1); mc, mp, l, g, dt = 1., .1, .5, 9.8 * (rule or {}).get("g", 1.), .04; F = 10 * u * (rule or {}).get("a", 1.)
        tmp = (F + mp * l * w ** 2 * si) / (mc + mp); al = (g * si - c * tmp) / (l * (4 / 3 - mp * c ** 2 / (mc + mp))); acc = tmp - mp * l * al * c / (mc + mp)
        v2, w2 = v + dt * acc, w + dt * al; d = w2 * dt; return torch.stack([x + dt * v2, v2, c * d.cos() - si * d.sin(), si * d.cos() + c * d.sin(), w2], -1)
    def valid(self, s): return (s[..., 0].abs() < 4) & (s[..., 4].abs() < 15)
    def cost(self, s, u): return (1 - s[..., 2]) + .05 * s[..., 0] ** 2 + .005 * s[..., 4] ** 2 + .001 * u ** 2

def make(name):
    if name == "pendulum":     # gravity 10, length 1, mass 1, dt 0.05
        return Pendulum(name, ["cos", "sin", "w"], {"cos": {"sin*w": -.05}, "sin": {"cos*w": .05}, "w": {"sin": .75, "u": .15}}, (-2., 2.), None, None, (2, 0., 6.),
                        ("w", "sin"), ("w", "u"), "w", ("w", "sin"), exact=["w"], T=150, coef={"w": {"sin": 1.05, "u": .15}})
    if name == "lotka":        # prey x, predators y, u = harvesting of prey. Goal: hold both at 1
        W = World(name, ["x", "y"], {"x": {"x": .10, "x*y": -.08, "u*x": -.10}, "y": {"y": -.07, "x*y": .06}}, (0., 1.), [(.2, 3.), (.2, 3.)], [(1.2, 1.), (.8, 1.)], (0, 2.2, 1.9),
                  ("x", "x*y"), ("x", "u*x"), "x*x", ("y", "x*y"), T=120, coef={"x": {"x": .10, "x*y": -.08, "u*x": .10}, "y": {"y": -.07, "x*y": .06}}); return W
    if name == "lorenz":       # Lorenz-63 divided by 10, dt 0.02, u pushes x. Goal: settle on one fixed point
        W = World(name, ["x", "y", "z"], {"x": {"x": -.2, "y": .2, "u": .2}, "y": {"x": .56, "x*z": -.2, "y": -.02}, "z": {"x*y": .2, "z": -.16 / 3}}, (-1., 1.),
                  [(-2., 2.), (-2.5, 2.5), (.2, 4.5)], [(.849, 1.), (.849, 1.), (2.7, 1.)], (2, 2.5, 2.2), ("y", "x*z"), ("x", "u"), "y*y", ("z", "x*y"), T=150,
                  coef={"x": {"x": -.2, "y": .2, "u": -.2}, "y": {"x": .56, "x*z": -.2, "y": -.02}, "z": {"x*y": .2, "z": -.16 / 3}}); return W
    if name == "sir":          # susceptible S, infected I, births .02, u = vaccination. Goal: few infections, little vaccination
        W = World(name, ["S", "I"], {"S": {"1": .02, "S": -.02, "S*I": -.30, "u*S": -.10}, "I": {"S*I": .30, "I": -.10}}, (0., 1.), [(.05, 1.), (.01, .6)], [(0., 0.), (0., 10.)], (1, 0., .25),
                  ("I", "S*I"), ("S", "u*S"), "I*I", ("S", "1"), T=100, horizon=30, coef={"S": {"1": .02, "S": -.02, "S*I": -.45, "u*S": -.10}, "I": {"S*I": .45, "I": -.10}})
        W.start = [(.7, .95), (.02, .08)]; W.cost = lambda s, u: 10 * s[..., 1] ** 2 + .02 * u; return W
    if name == "cartpole":
        return CartPole(name, ["x", "v", "cos", "sin", "w"], {}, (-1., 1.), None, None, (0, 0., 1.5), None, None, None, None, exact=[], horizon=40, T=150, coef={"g": 1., "a": .5})
    if name == "rossler":      # LOCKED: confirmation only. Rossler divided by 10, dt 0.05, u pushes x. Goal: go to rest
        return World(name, ["x", "y", "z"], {"x": {"y": -.05, "z": -.05, "u": .05}, "y": {"x": .05, "y": .01}, "z": {"1": .001, "x*z": .5, "z": -.285}}, (-1., 1.),
                     [(-1., 1.), (-1., 1.), (0., 2.)], [(0., 1.), (0., 1.), (0., 1.)], (2, 0., 1.), ("z", "x*z"), ("x", "u"), "y*y", ("z", "x*z"), T=150,
                     coef={"x": {"y": -.05, "z": -.05, "u": -.05}, "y": {"x": .05, "y": .01}, "z": {"1": .001, "x*z": .5, "z": -.285}})
    if name.startswith("l96_"):  # Lorenz-96 with d variables divided by 10, dt 0.02: every rule has two products
        d = int(name[4:]); v = [f"x{i}" for i in range(d)]; p = lambda a, b: "*".join(sorted((a, b), key=v.index)); R = {}
        for i in range(d): R[v[i]] = {p(v[i - 1], v[(i + 1) % d]): .2, p(v[i - 1], v[i - 2]): -.2, v[i]: -.02, "1": .016}
        R["x0"]["u"] = .05; return World(name, v, R, (-1., 1.), [(-1., 1.)] * d, [(0., 1.)] * d, (0, 0., 1.5), ("x1", p("x0", "x2")), ("x0", "u"), "x1", ("x1", "1"), T=100)
    raise KeyError(name)

DEV_WORLDS = ["pendulum", "lotka", "lorenz", "sir", "cartpole"]; FAULT_WORLDS = ["pendulum", "lotka", "sir"]; LOCKED = "rossler"

HIST = 8      # frames kept in front of every step (images use the last 3, history encoders all 8, sensors the last 1)
def rollouts(w, n, T, g, rule=None):
    """random actions. S: [n, T+HIST, d], U: [n, T], ok: [n, T] = every frame needed is inside the valid region. State at step t = S[:, t+HIST-1]"""
    s = w.init(n, g); S = [s]; U = []
    for _ in range(T + HIST - 1): u = w.act(n, g); s = w.step(s, u, rule); S.append(s); U.append(u)
    S, U = torch.stack(S, 1), torch.stack(U, 1); v = w.valid(S) & torch.isfinite(S).all(-1); S = torch.nan_to_num(S, 0., 0., 0.); return S, U[:, HIST - 1:], v.unfold(1, HIST + 1, 1).all(-1)

# ---- what the model sees -----------------------------------------------------------------
class Sensors:
    """64 scrambled channels: a fixed random network of the state plus noise. depth=1 is almost linear (a straight line can undo it, no network needed);
    depth=3 (default) is strongly curved, as camera or body sensors are. An optional nuisance number is mixed in the same way."""
    def __init__(self, w, seed, device, nuisance=False, noise=.02, channels=64, hide=(), history=False, depth=3):
        g = torch.Generator(device).manual_seed(10_000 + seed); S, _, ok = rollouts(w, 512, 20, g); S = S[:, HIST - 1:-1][ok]
        self.mu, self.sd, self.noise, self.n = S.mean(0), S.std(0) + 1e-6, noise, nuisance; d = len(self.mu) + nuisance
        self.A = torch.randn(d, 48, device=device, generator=g); self.b = 2 * torch.rand(48, device=device, generator=g) - 1; self.B = torch.randn(48, channels, device=device, generator=g) / 7; self.shape = (HIST, channels) if history else (channels,); self.hist = history
        self.gain = .7 if depth == 1 else 2.; self.mid = [(torch.randn(48, 48, device=device, generator=g) / 7 * 3., 2 * torch.rand(48, device=device, generator=g) - 1) for _ in range(depth - 1)]
        self.see = torch.ones(len(self.mu), device=device); self.see[list(hide)] = 0.          # hidden state numbers (e.g. speeds) are blanked before mixing
    def __call__(self, S, g, nuis=None):
        """S: [..., frames, d]; the last frame only, unless history=True"""
        x = ((S if self.hist else S[..., -1, :]) - self.mu) / self.sd * self.see
        if self.n: x = torch.cat([x, nuis[..., None]], -1)
        h = torch.tanh(self.gain * x @ self.A + self.b)
        for Q, b in self.mid: h = torch.tanh(h @ Q + b)
        o = h @ self.B; return o + self.noise * torch.randn(o.shape, device=o.device, generator=g)

class Pixels:
    """three 64x64 frames. Pendulum and CartPole draw position only (speed must come from the frames); other worlds draw their numbers as dots."""
    shape = (3, 64, 64)
    def __init__(self, w, seed, device, **_):
        g = torch.Generator(device).manual_seed(10_000 + seed); S, _, ok = rollouts(w, 512, 20, g); S = S[:, HIST - 1:-1][ok]; self.w = w
        self.lo, self.hi = S.quantile(.005, 0) , S.quantile(.995, 0); r = torch.linspace(-1, 1, 64, device=device); self.y, self.x = torch.meshgrid(r, r, indexing="ij")
    def dot(self, cx, cy, r=.09): return torch.exp(-((self.x - cx[..., None, None]) ** 2 + (self.y - cy[..., None, None]) ** 2) / (2 * r * r))
    def rod(self, x0, y0, x1, y1, r=.05):
        dx, dy = (x1 - x0)[..., None, None], (y1 - y0)[..., None, None]; px, py = self.x - x0[..., None, None], self.y - y0[..., None, None]
        t = ((px * dx + py * dy) / (dx ** 2 + dy ** 2 + 1e-9)).clamp(0, 1); return torch.exp(-((px - t * dx) ** 2 + (py - t * dy) ** 2) / (2 * r * r))
    def __call__(self, S, g=None, nuis=None):
        S = S[..., -3:, :]; n = self.w.name; z = torch.zeros_like(S[..., 0])
        if n == "pendulum": im = self.rod(z, z, .8 * S[..., 1], -.8 * S[..., 0])
        elif n == "cartpole": cx = S[..., 0] / 4.5; im = torch.maximum(self.dot(cx, z + .2), self.rod(cx, z + .2, cx + .5 * S[..., 3], .2 - .5 * S[..., 2]))
        else:
            q = 1.7 * (S - self.lo) / (self.hi - self.lo) - .85; im = self.dot(q[..., 0], q[..., 1])
            if S.shape[-1] > 2: im = torch.maximum(im, self.rod(z - .95, z + .97, q[..., 2], z + .97, .04))
        return im
