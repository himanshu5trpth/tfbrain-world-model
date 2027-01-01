"""Wind tunnel data (data/fan.npz) and the five settings that the Transformer, LSTM and GRU are tuned over on the real machines."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path[:0] = [HERE, ROOT]
import numpy as np, torch
from blocks import W, DEV
H8 = W.HIST; KINDS = ("transformer", "lstm", "gru")
CONFIGS = [dict(), dict(steps=3.), dict(steps=3., d=256), dict(steps=3., d=256, lr=3e-4), dict(steps=2., J=8, lr=5e-4)]      # {} = what the main run used. steps: times the main run. J: how many steps it is trained to feed back

class Frames:                                                       # real data: the stored numbers ARE the sensors, 8 frames at a time
    def __init__(self, c): self.shape = (H8, c)
    def __call__(self, S, g=None): return S

def fan(seed, c, dev, n_ep):
    Z = np.load(os.path.join(ROOT, "data", "fan.npz")); part = lambda k: [torch.tensor(Z[f"{k}_{q}"], device=DEV) for q in "oyu"]; P = [part("dev_" * dev + k) for k in ("slow", "fast")]; T, H = c["T"], c["H"]; g = torch.Generator(DEV).manual_seed(seed); cut = int(.8 * len(P[0][0])); mu, sd = (f(torch.cat([p[0][:cut] for p in P]), 0) for f in (torch.mean, torch.std)); sd = sd + 1e-6; ys = torch.cat([p[1][:cut] for p in P]).std(0); S, Y, U = [], [], []
    for o, y, u in P:                                               # first 80% of each recording: training episodes that do not overlap. Last 20%: test
        s = torch.arange(0, cut - T - H8 - 1, T + H8, device=DEV); s = s[torch.randperm(len(s), device=DEV, generator=g)[:n_ep // 2]]; w = s[:, None] + torch.arange(T + H8, device=DEV); S.append(((o - mu) / sd)[w]); Y.append(y[w]); U.append(u[s[:, None] + H8 + torch.arange(T, device=DEV)])
    def test(R, lo):
        q = []
        for o, y, u in R: k = torch.randint(lo, len(o) - H - H8 - 1, (c["Eo"] // len(R),), device=DEV, generator=torch.Generator(DEV).manual_seed(500_000 + seed)); w = k[:, None] + torch.arange(H8 + H, device=DEV); q.append((((o - mu) / sd)[w[:, :H8]], y[w], u[w[:, :-1] + 1]))
        O, S, U = (torch.cat(x) for x in zip(*q)); return dict(O=O, o0=O, S=S, U=U, sd=ys)      # one yardstick: the spread in the training recordings
    tests = {"same": test(P, cut)} | ({} if dev else {"held": test([part("half")], 0)}); U = torch.cat(U); return ["w1", "w2"], Frames(len(mu)), torch.cat(S), torch.cat(Y), U, torch.ones_like(U, dtype=torch.bool), tests, dict(encoder="stack")
