"""Experiments with the full TFBrain pipeline. One call = one job. stack.py starts them; by hand:   python pipeline.py compare --out DIR world=bumper seed=900 mode=joint
compare  train the full pipeline and our neural version. Test every version of the readable part on the same trained transformer (component analysis), long imagination, planning
choose   decides from the development runs whether the tree and the genetic algorithm also run INSIDE training. The rule is written in the function and was fixed before the runs
real     three real machines: seen situation and new situation        repair   the world changes, find and fix the one term that changed
combo    one of the 32 feature combinations of last.py, with the full pipeline"""
import glob, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path[:0] = [HERE, ROOT]
import numpy as np, torch
import blocks as B, final as FI, fit_map as FM, why as WH, last as LA
from blocks import W, DEV, R
from tfbrain_wm import full
H8 = W.HIST; MAIN = ("pendulum", "lotka", "lorenz", "sir", "cartpole", "rossler"); THRESHOLD = ("bumper", "thermostat", "overflow", "friction", "deadband")

# ---- five worlds whose rule changes at a threshold
relu = lambda x: x.clamp(min=0)
class Kink(W.World):
    def __init__(s, name, names, rule, u, box, kink, at): super().__init__(name, names, rule, u, box, [(0., 1.)] * 2, (0, 0., 9.), None, None, None, None); s.kink, s.at = kink, at      # at: (state, true thresholds)
    def delta(s, x, u, rule=None): return super().delta(x, u, rule) + torch.stack(s.kink(x[..., 0], x[..., 1]), -1)
NEW = dict(
 bumper=lambda: Kink("bumper", ["x", "v"], {"x": {"v": .1}, "v": {"x": -.1, "v": -.02, "u": .15}}, (-1., 1.), [(-1.5, 1.5)] * 2, lambda x, v: (0 * x, -.6 * relu(x - .5)), ("x", [.5])),                              # a spring that hits a stiff bumper
 thermostat=lambda: Kink("thermostat", ["T", "H"], {"T": {"H": .08, "T": -.08, "1": -.12, "u": .08}, "H": {"H": -.1}}, (-1., 1.), [(-2., 2.), (0., 3.)], lambda T, h: (0 * T, .3 * (T < 0).float()), ("T", [0.])),       # the heater switches on below 0
 overflow=lambda: Kink("overflow", ["a", "b"], {"a": {"u": .1, "a": -.04}, "b": {"b": -.08}}, (0., 1.), [(0., 2.), (0., 1.5)], lambda a, b: (-.3 * relu(a - 1), .3 * relu(a - 1)), ("a", [1.])),                       # tank a spills into tank b above level 1
 friction=lambda: Kink("friction", ["x", "v"], {"x": {"v": .1}, "v": {"x": -.08, "u": .15}}, (-1., 1.), [(-1.5, 1.5)] * 2, lambda x, v: (0 * x, -.05 * torch.sign(v)), ("v", [0.])),                                   # dry friction flips with the direction of motion
 deadband=lambda: Kink("deadband", ["x", "v"], {"x": {"v": .1}, "v": {"v": -.03, "u": .12}}, (-1., 1.), [(-1.5, 1.5)] * 2, lambda x, v: (0 * x, -.35 * (relu(x - .5) - relu(-x - .5))), ("x", [-.5, .5])))             # a loose gear: no spring force between -0.5 and 0.5
_make = W.make; W.make = lambda name: NEW[name]() if name in NEW else _make(name)
_Sensors = W.Sensors
def eight(*a, **k): return _Sensors(*a, **{"history": True, **k})      # sensors that hand over the last 8 frames, for the transformer

class Acted:
    """the same world, and every state also carries the action that led to it (last column). The rule, the episodes and the random numbers stay the same"""
    def __init__(s, w): s.w, s.d = w, len(w.names)
    def __getattr__(s, k): return getattr(s.__dict__["w"], k)
    def init(s, *a, **k): x = s.w.init(*a, **k); return torch.cat([x, 0 * x[:, :1]], -1)
    def step(s, x, u, rule=None): return torch.cat([s.w.step(x[..., :s.d], u, rule), u[..., None]], -1)
    def valid(s, x): return s.w.valid(x[..., :s.d])
    def cost(s, x, u): return s.w.cost(x[..., :s.d], u)
    def danger(s, x): return s.w.danger(x[..., :s.d])
class WithActions:
    """the last 8 sensor frames, each with the action that led to it (-1 to 1). The action chosen now is not shown"""
    def __init__(s, w, sensors): s.f = sensors; s.d = w.d; s.shape = (s.f.shape[0], s.f.shape[1] + 1); s.mid, s.half = (w.u[0] + w.u[1]) / 2, (w.u[1] - w.u[0]) / 2
    def __call__(s, S, g=None, nuis=None): return torch.cat([s.f(S[..., :s.d], g), (S[..., s.d:s.d + 1] - s.mid) / s.half], -1)
def with_actions(w, sensors, on=True): a = Acted(w); return (a, WithActions(a, sensors)) if on else (w, sensors)
def led_to(U): return torch.cat([torch.zeros_like(U[:, :1]), U], 1)      # recorded actions -> the action that led to every frame (0 for the first one, which has none)
def chosen(base, k, other=None): return json.load(open(os.path.join(base, "design.json"))).get(k, other)
def only(T, d): return dict(T, S=T["S"][..., :d], sd=T["sd"][:d])
def settings(c, mode, base): return dict(steps=c["tf_steps"], rows=min(12000, c["rows"]), n_lab=c["few"], search_at={"joint": (.5, .75), "after": (), "early": (.15, .4, .7)}[mode if mode != "chosen" else json.load(open(os.path.join(base, "design.json")))["mode"]], **(dict(pop=24, gens=3) if c["quick"] else {}))
size = lambda m: sum(p.numel() for p in m.parameters())
def ga_alone(s, K=12, pop=40, gens=25):
    """a plain genetic algorithm: random start, the numbers mutate, judged by one step"""
    L = s.B[::10].double(); q = L.std(0) + 1e-9; q[0] = 1; X, Y = (L / q).cpu().numpy(), s.y[::10].double().cpu().numpy(); rng = np.random.default_rng(0); out = np.zeros((X.shape[1], s.d))
    for e in range(s.d):
        ys = Y[:, e].std() + 1e-12; y = Y[:, e] / ys; cut = lambda v: np.where(np.abs(v) >= np.sort(np.abs(v))[-min(K, len(v))], v, 0); M = [cut(rng.normal(size=X.shape[1])) for _ in range(pop)]; fit = lambda v: ((y - X @ v) ** 2).mean()
        for _ in range(gens): M = sorted(M, key=fit)[:10]; M += [cut(np.where(rng.random(X.shape[1]) < .5, M[rng.integers(10)], M[rng.integers(10)]) + (rng.random(X.shape[1]) < .15) * rng.normal(0, .3, X.shape[1])) for _ in range(pop - 10)]
        out[:, e] = min(M, key=fit) * ys / q.cpu().numpy()
    return torch.tensor(out, dtype=torch.float32, device=s.y.device)
def versions(m, rows):
    """every version of the readable part on ONE trained transformer: name -> what TFBrain.put needs"""
    s = m.search(rows); n = len(m.terms); t = lambda A: torch.tensor(A.T, dtype=torch.float32, device=s.y.device); old = torch.zeros(len(m.all), s.d, device=s.y.device); old[:n] = t(R.sparse_fit(s.B[:, :n], s.y)[0]); names = {"none": "L1 + GA, no tree", "split, no fuzzy": "split tree, no fuzzy", "split": "split tree + fuzzy", "leaf, no fuzzy": "leaf tree, no fuzzy", "leaf": "leaf tree + fuzzy"}
    return {"L1 alone": ("none", old), "L1 alone, triple products": ("none", t(R.sparse_fit(s.B, s.y)[0])), "GA alone": ("none", ga_alone(s)), **{names[k]: v[1:] for k, v in m.candidates.items()}}
def imagine(m, tests): e = {h: B.roll_err(B.roll(m.predict, m.encode(q["o0"]), q["U"][:, H8 - 1:]), q) for h, q in tests.items()}; return dict(e, error=float(np.mean([v["mean"] for v in e.values()])))
def report(m, tests, rows):
    final = (m.kind, m.A, m.extra, m.fuzzy); picked = m.history[-1]; out = dict(tfbrain=dict(imagine(m, tests), **m.describe()), picked=picked["picked"], held_out_scores=picked["scores"], history=m.history, versions={}, train_s=m.train_s, params=size(m))
    for k, v in versions(m, rows).items(): m.put(*v); out["versions"][k] = dict(imagine(m, tests), terms=int((m.A != 0).sum()), leaves=m.extra.leaves if m.extra is not None else 0)
    m.put(*final); return out

def compare(c, base, world, seed, mode="chosen", encoder="transformer", n_ep=None, neural=True, plan=True, version="auto", actions=None):
    """version: auto | none | split | leaf | no fuzzy. Anything but auto trains that version from the start, for a fair component analysis"""
    w = W.make(world); d = len(w.names); sen = (_Sensors if encoder == "last" else eight)(w, seed, DEV)
    actions = (mode == "chosen" and encoder != "last" and chosen(base, "actions", False)) if actions is None else actions; w, sen = with_actions(w, sen, actions)      # a single frame needs no past actions
    (S, U, ok), _ = B.data(w, seed, c, None, n_ep); k = settings(c, mode, base); tests = {h: only(B.openloop(w, sen, c, seed, h == "held"), d) for h in ("same", "held")}; m = full.fit(sen, S, U, ok, w.names, seed, encoder=encoder, tree="auto" if version == "no fuzzy" else version, fuzzy=version != "no fuzzy", **k); out = report(m, tests, k["rows"]); q = tests["same"]; out["actions_shown"] = bool(actions); out["read_error"] = ((m.encode(q["o0"]) - q["S"][:, H8 - 1]).pow(2).mean(0).sqrt() / q["sd"]).tolist(); see = lambda m: (lambda o, _: m.encode(o))
    if world in MAIN and w.exact: out["rule_found"] = B.eq_score(m.coef(), w.rule, w.exact)
    if world in THRESHOLD: out["true_threshold"] = w.at
    if neural: b = full.fit(sen, S, U, ok, w.names, seed, encoder=encoder, black_box=True, **k); out["neural"] = dict(imagine(b, tests), train_s=b.train_s, params=size(b))
    if plan and world in MAIN: out["plan"] = dict(B.bounds(w, c, seed), tfbrain=B.plan(w, sen, c, seed, m.predict, see(m)), **({"neural": B.plan(w, sen, c, seed, b.predict, see(b))} if neural else {}))
    return out
def choose(c, base):
    """joint = tree and genetic algorithm also run inside training. It is taken only if its error is at least 2% lower on average (geometric mean over the worlds) and in no world more than 10% higher"""
    E = {}
    for p in glob.glob(os.path.join(base, "dev", "*", "metrics.json")): m = json.load(open(p)); a = m["args"]; E.setdefault(a["world"], {}).setdefault(a["mode"], {})[a["seed"]] = (m["tfbrain"]["error"], m.get("neural", {}).get("error"))
    r = {w: float(np.mean([v[0] for v in e["joint"].values()]) / np.mean([v[0] for v in e["after"].values()])) for w, e in E.items() if {"joint", "after"} <= e.keys()}; assert len(r) >= (2 if c["quick"] else 10), "development runs are missing"
    g = float(np.exp(np.mean(np.log(list(r.values()))))); o = dict(mode="joint" if g < .98 and max(r.values()) <= 1.10 else "after", joint_over_after=r, average=g, price_per_term=full.PRICE, margin=full.MARGIN, errors=E); json.dump(o, open(os.path.join(base, "design.json"), "w"), indent=1); return o
def choose_final(c, base):
    """Replaces the first rule. The timing is chosen like the tree: by the error of 25 imagined steps on held-out sequences, no labels and no test results. One timing for everything, the lowest average over the ten development worlds (geometric mean of the ratio to "after").
    A more involved timing (after < joint < early) must be at least 2% better. The first rule used test errors of the development runs and a hard limit of 10% per world, so a tiny change in the SIR world decided it. The change was made after seeing the development results"""
    H, E = {}, {}
    for p in glob.glob(os.path.join(base, "dev", "*", "metrics.json")) + glob.glob(os.path.join(base, "dev_early", "*", "metrics.json")): m = json.load(open(p)); a = m["args"]; k = a["world"], a["seed"]; H.setdefault(a["mode"], {})[k] = m["held_out_scores"][m["picked"]]; E.setdefault(a["mode"], {})[k] = m["tfbrain"]["error"]
    M = ("after", "joint", "early"); runs = sorted(H["after"]); assert len(runs) == 30 and all(sorted(H.get(k, {})) == runs for k in M), "development runs are missing"
    W_ = sorted({w for w, _ in runs}); ratio = lambda X, k: {w: float(np.mean([X[k][r] for r in runs if r[0] == w]) / np.mean([X["after"][r] for r in runs if r[0] == w])) for w in W_}; mean = lambda r: float(np.exp(np.mean(np.log(list(r.values()))))); score = {k: mean(ratio(H, k)) for k in M}; p = "after"
    for k in M[1:]: p = k if score[k] < score[p] * (1 - full.MARGIN) else p
    best = [min(M, key=lambda k: H[k][r]) for r in runs]; o = dict(mode=p, held_out_ratio={k: ratio(H, k) for k in M}, held_out_average=score, test_ratio={k: ratio(E, k) for k in M}, test_average={k: mean(ratio(E, k)) for k in M}, detector_within_5_percent=sum(E[b][r] <= 1.05 * min(E[k][r] for k in M) for b, r in zip(best, runs)), runs=len(runs), price_per_term=full.PRICE, margin=full.MARGIN); d = os.path.join(base, "design.json"); os.path.exists(d) and os.replace(d, os.path.join(base, "design_first_rule.json")); json.dump(o, open(d, "w"), indent=1); return o
def choose_encoder(c, base):
    """Does the transformer also see the past actions? Judged like everything else: held-out sequences of the ten development worlds, no test results, at least 2% better on average (geometric mean)"""
    H, E = {}, {}
    for p in glob.glob(os.path.join(base, "dev_early", "*", "metrics.json")) + glob.glob(os.path.join(base, "dev_encoder", "*", "metrics.json")) + glob.glob(os.path.join(base, "dev_single_frame", "*", "metrics.json")):
        m = json.load(open(p)); a = m["args"]
        if a["mode"] == "early": k = a.get("encoder", "transformer") + (" + actions" if a.get("actions") else ""); H.setdefault(k, {})[a["world"], a["seed"]] = m["held_out_scores"][m["picked"]]; E.setdefault(k, {})[a["world"], a["seed"]] = m["tfbrain"]["error"]
    A, Z, one = "transformer + actions", "transformer", "last"; runs = sorted(H[Z]); assert len(runs) == 30 and all(sorted(H.get(k, {})) == runs for k in (A, one)), "development runs are missing"
    ratio = lambda X, k: {w: float(np.mean([X[k][r] for r in runs if r[0] == w]) / np.mean([X[Z][r] for r in runs if r[0] == w])) for w in sorted({w for w, _ in runs})}; mean = lambda r: float(np.exp(np.mean(np.log(list(r.values()))))); d = os.path.join(base, "design.json"); o = json.load(open(d)); o["actions"] = mean(ratio(H, A)) < 1 - full.MARGIN
    o["encoder_test"] = {k: dict(held_out=mean(ratio(H, k)), test=mean(ratio(E, k)), test_per_world=ratio(E, k)) for k in (A, one)}; json.dump(o, open(d, "w"), indent=1); return o
def seeds_of(c, n): return list(range(100, 100 + (2 if c["quick"] else n)))
def real(c, base, name, change, seed):
    keep = WH.recordings
    def shown(n): A, N, k = keep(n); f = lambda R: [(torch.cat([o, u.view(-1, 1)], 1), y, u) for o, y, u in R]; return f(A), f(N), k      # the action recorded with a row is the one that led to it
    WH.recordings = shown if chosen(base, "actions", False) else keep
    try: names, sen, S, Y, U, ok, tests, _, info = WH.machine(name, change, seed, c)
    finally: WH.recordings = keep
    info.pop("repair"); e, t = ok.nonzero().unbind(1); q = torch.randperm(len(e), device=DEV, generator=torch.Generator(DEV).manual_seed(55 + seed))[:c["few"]]; k = dict(settings(c, "chosen", base), labels=(e[q], t[q], Y[e[q], t[q] + H8 - 1]))
    m = full.fit(sen, S, U, ok, names, seed, **k); out = dict(info, **report(m, tests, k["rows"]), split={h: WH.split(m, v) for h, v in tests.items()}); b = full.fit(sen, S, U, ok, names, seed, black_box=True, **k); return dict(out, neural=dict(imagine(b, tests), split={h: WH.split(b, v) for h, v in tests.items()}))
def repair(c, base, world, seed):
    k = settings(c, "chosen", base); keep = B.tf, W.Sensors, W.make, B.openloop; W.Sensors = eight
    if chosen(base, "actions", False): W.make = lambda n: Acted(keep[2](n)); W.Sensors = lambda w, s, *a: WithActions(w, eight(w.w, s, DEV)); B.openloop = lambda w, *a: only(keep[3](w, *a), w.d)
    B.tf = lambda w, sen, D, s, c_, n_lab=None, **q: full.fit(sen, *D, w.names, s, **{**k, **q})
    try: return FI.repair(world, seed, c)
    finally: B.tf, W.Sensors, W.make, B.openloop = keep
def combo(c, base, world, recipe, seed):
    x = LA.dataset(world, LA.RECIPES[recipe], seed, {**c, "n_cell": 200 if c["quick"] else 600}); d, n = x["dims"], x["noise"]; e, f, y = x["labels"]; chan = x["chan"]; T = x["T"]
    if chosen(base, "actions", False): a, z = W.make(world).u; col = lambda U: ((led_to(U) - (a + z) / 2) / ((z - a) / 2))[..., None]; x["frames"] = torch.cat([x["frames"], col(x["U"])], -1); T["O"] = torch.cat([T["O"], col(T["U"][:, :H8 - 1])], -1); chan = torch.cat([chan, 0 * chan[:1]])
    class See:
        shape = (H8, len(chan))
        def __call__(s, S, g=None): return S + n * torch.randn(S.shape, device=S.device, generator=g) * chan
    m = full.fit(See(), x["frames"], x["U"][:, H8 - 1:], torch.ones_like(x["U"][:, H8 - 1:], dtype=torch.bool), x["names"], seed, labels=(e, f - H8 + 1, y[:, :d]), **settings(c, "chosen", base)); z = m.encode(T["O"]); P = B.roll(m.predict, z, T["U"][:, H8 - 1:])
    return dict(recipe=dict(zip(LA.FEATURES, x["recipe"])), measured=x["measured"], error=LA.errors(torch.cat([P, torch.zeros(*P.shape[:2], LA.D - d, device=DEV)], -1), x), eyes=float(((z - T["S"][:, H8 - 1, :d]) / T["sd"][:d]).pow(2).mean(-1).sqrt().clamp(max=2.).mean()), picked=m.history[-1]["picked"], held_out_scores=m.history[-1]["scores"], **m.describe())

def save(d, r): os.makedirs(d, exist_ok=True); json.dump(r, open(os.path.join(d, "tmp.json"), "w"), indent=1, default=float); os.replace(os.path.join(d, "tmp.json"), os.path.join(d, "metrics.json"))
def value(s):
    try: return json.loads(s)
    except ValueError: return s
def main(blocks):
    A = sys.argv[1:]; quick = "--quick" in A; out = A[A.index("--out") + 1]; block = A[0]; a = {k: value(v) for k, v in (x.split("=", 1) for x in A if "=" in x and x != out)}; base = os.path.join(ROOT, "results_quick" if quick else "results", "pipe")
    if DEV.type != "cuda" and not quick: sys.exit("PyTorch cannot see your GPU.")
    torch.set_num_threads(max(1, (os.cpu_count() or 4) // 8)); c = {**B.CFG, **(B.QUICK if quick else {}), "quick": quick}; t0 = time.time(); r = blocks[block](c, base, **a); save(out, dict(r, block=block, args=a, seconds=time.time() - t0)); print(f"finished in {time.time() - t0:.0f}s")
if __name__ == "__main__": main(globals())
