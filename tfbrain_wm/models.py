"""Four small world models with one interface: encode(obs) -> z, predict(z, u) -> z_next. They are small re-implementations of
the training ideas ('-style'), not the published systems."""
import copy, torch, torch.nn as nn, torch.nn.functional as F
from .worlds import HIST
FAMILIES = ["ae", "lewm", "dreamer", "tdmpc"]

def mlp(a, b, h=256): return nn.Sequential(nn.Linear(a, h), nn.LayerNorm(h), nn.SiLU(), nn.Linear(h, h), nn.LayerNorm(h), nn.SiLU(), nn.Linear(h, b))
class Norm(nn.Module):                                          # TD-MPC2's SimNorm: softmax in groups of 8
    def forward(self, z): return z.view(*z.shape[:-1], -1, 8).softmax(-1).flatten(-2)

class HistoryEncoder(nn.Module):
    """encoders over the last 8 sensor frames. transformer = encoder-only (every frame sees every frame of the PAST window), causal = decoder-style mask."""
    def __init__(self, kind, c, out, d=96):
        super().__init__(); self.kind = kind; self.inp = nn.Linear(c, d); self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, out))
        if kind == "last": self.net = mlp(c, out)
        elif kind == "stack": self.net = mlp(c * HIST, out)
        elif kind == "lstm": self.net = nn.LSTM(d, d, 2, batch_first=True)
        else: self.pos = nn.Parameter(torch.randn(1, HIST, d) * .02); self.net = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 2 * d, 0., "gelu", batch_first=True, norm_first=True), 2, enable_nested_tensor=False)
    def forward(self, x):
        if self.kind == "last": return self.net(x[:, -1])
        if self.kind == "stack": return self.net(x.flatten(1))
        h = self.inp(x)
        if self.kind == "lstm": return self.out(self.net(h)[0][:, -1])
        m = nn.Transformer.generate_square_subsequent_mask(HIST, device=x.device) if self.kind == "causal" else None; return self.out(self.net(h + self.pos, mask=m)[:, -1])

class WorldModel(nn.Module):
    def __init__(self, family, obs_shape, zdim=64, encoder="last"):
        super().__init__(); self.family, self.shape = family, tuple(obs_shape); self.zdim = z = 64 if family == "tdmpc" else zdim; k = 2 if family == "dreamer" else 1
        img = len(obs_shape) == 3; self.act = Norm() if family == "tdmpc" else nn.Identity()
        self.enc = (nn.Sequential(nn.Conv2d(3, 32, 4, 2, 1), nn.SiLU(), nn.Conv2d(32, 64, 4, 2, 1), nn.SiLU(), nn.Conv2d(64, 64, 4, 2, 1), nn.SiLU(), nn.Conv2d(64, 64, 4, 2, 1), nn.SiLU(),
                                  nn.Flatten(), nn.Linear(1024, 256), nn.LayerNorm(256), nn.SiLU(), nn.Linear(256, z * k)) if img else HistoryEncoder(encoder, obs_shape[1], z * k) if len(obs_shape) == 2 else mlp(obs_shape[0], z * k))
        self.dyn = mlp(z + 1, z * k)
        if family in ("ae", "dreamer"):
            self.dec = (nn.Sequential(nn.Linear(z, 1024), nn.SiLU(), nn.Unflatten(1, (64, 4, 4)), nn.ConvTranspose2d(64, 64, 4, 2, 1), nn.SiLU(), nn.ConvTranspose2d(64, 64, 4, 2, 1), nn.SiLU(),
                                      nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.SiLU(), nn.ConvTranspose2d(32, 3, 4, 2, 1)) if img else mlp(z, obs_shape[-1]))
        if family == "tdmpc": self.rew = mlp(z + 1, 1)
    def _enc(self, o): return self.enc(o.flatten(0, o.dim() - len(self.shape) - 1)).view(*o.shape[:-len(self.shape)], -1)
    def _dyn(self, z, u): return self.dyn(torch.cat([z, u[..., None]], -1))
    def encode(self, o): return self.act(self._enc(o)[..., :self.zdim])
    def predict(self, z, u):
        d = self._dyn(z, u)[..., :self.zdim]; return self.act(d) if self.family == "tdmpc" else z + d

def sigreg(z, g, n=64):
    """LeJEPA/LeWM idea: random 1-D views of z should look standard normal (Epps-Pulley distance)."""
    a = F.normalize(torch.randn(z.shape[-1], n, device=z.device, generator=g), dim=0); p = z @ a; t = torch.linspace(-4, 4, 17, device=z.device); w = torch.exp(-t ** 2 / 2)
    x = p[..., None] * t; return (((x.cos().mean(0) - w) ** 2 + x.sin().mean(0) ** 2) * w).sum(-1).mean() * .5

def train(family, sensor, S, U, ok, cost, seed, steps=6000, batch=256, H=4, lr=1e-3, zdim=64, encoder="last"):
    """S: [n, T+HIST, d] states (only used to draw observations), U: [n, T]. cost is used by the TD-MPC2-style model alone, as its reward signal."""
    dev = S.device; torch.manual_seed(seed); g = torch.Generator(dev).manual_seed(seed); m = WorldModel(family, sensor.shape, zdim, encoder).to(dev)
    good = ok.unfold(1, H, 1).all(-1).nonzero(); opt = torch.optim.AdamW(m.parameters(), lr, weight_decay=1e-5); ema = copy.deepcopy(m) if family == "tdmpc" else None
    cs = cost(S[:, HIST - 1:-1], U); cs = (cs - cs[ok].mean()) / (cs[ok].std() + 1e-6); hist = []
    amp = torch.autocast(dev.type, torch.bfloat16, enabled=len(sensor.shape) == 3 and dev.type == "cuda")
    for i in range(steps):
        for q in opt.param_groups: q["lr"] = lr * min(1, (i + 1) / 200) * (.02 + .98 * .5 * (1 + __import__("math").cos(3.14159 * i / steps)))
        e, t = good[torch.randint(len(good), (batch,), device=dev, generator=g)].unbind(1); k = torch.arange(H + 1, device=dev)
        fr = t[:, None, None] + k[:, None] + torch.arange(HIST, device=dev); O = sensor(S[e[:, None, None], fr], g); u = U[e[:, None], t[:, None] + k[:H]]      # O: [b, H+1, obs]
        Y = O[..., -1, :] if len(sensor.shape) == 2 else O                                   # history encoders rebuild the newest frame only
        with amp:
            h = m._enc(O); z = m.act(h[..., :m.zdim]); loss = 0.
            if family == "dreamer": lv = h[..., m.zdim:].clamp(-8, 2); post = z; z = z + torch.randn_like(z) * (.5 * lv).exp()
            if ema is not None:
                with torch.no_grad(): tgt = ema.encode(O)
            if family in ("ae", "dreamer"): loss = loss + F.mse_loss(m.dec(z[:, 0]), Y[:, 0])
            if family == "lewm": loss = loss + .1 * sigreg(z.flatten(0, 1), g)
            x = z[:, 0]
            for j in range(H):
                if family == "tdmpc": loss = loss + .1 * F.mse_loss(m.rew(torch.cat([x, u[:, j, None]], -1))[:, 0], cs[e, t + j]) / H
                if family == "dreamer":
                    d = m._dyn(x, u[:, j]); pm, pv = x + d[..., :m.zdim], d[..., m.zdim:].clamp(-8, 2); q, v = post[:, j + 1], lv[:, j + 1]
                    kl = lambda q, v, pm, pv: .5 * (pv - v + (v.exp() + (q - pm) ** 2) / pv.exp() - 1).sum(-1).mean()
                    loss = loss + (.5 * kl(q.detach(), v.detach(), pm, pv) + .1 * kl(q, v, pm.detach(), pv.detach())) * 1e-2 / H; x = pm + torch.randn_like(pm) * (.5 * pv).exp()
                else: x = m.predict(x, u[:, j])
                if family in ("ae", "dreamer"): loss = loss + F.mse_loss(m.dec(x), Y[:, j + 1]) / H
                if family == "ae": loss = loss + .1 * F.mse_loss(x, z[:, j + 1]) / H
                if family == "lewm": loss = loss + F.mse_loss(x, z[:, j + 1]) / H
                if family == "tdmpc": loss = loss + 20 * F.mse_loss(x, tgt[:, j + 1]) / H
        opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 10.); opt.step()
        if ema is not None:
            with torch.no_grad(): [a.lerp_(b, .01) for a, b in zip(ema.parameters(), m.parameters())]
        if i % 250 == 0 or i == steps - 1: hist.append((i, float(loss.detach())))
    m.eval(); [p.requires_grad_(False) for p in m.parameters()]; m.history = hist
    if not torch.isfinite(loss): raise RuntimeError(f"training diverged ({family})")
    return m

def finetune(m, sensor_obs, u, obs2, steps=500, lr=3e-4, scale=1.):
    """update the predictor on a few new transitions (the black-box way to adapt)"""
    m = copy.deepcopy(m); [p.requires_grad_(True) for p in m.dyn.parameters()]; opt = torch.optim.AdamW(m.dyn.parameters(), lr, weight_decay=1e-4); z, z2 = m.encode(sensor_obs), m.encode(obs2); n = len(z)
    for i in range(steps):
        k = torch.randint(n, (min(n, 256),), device=z.device); l = F.mse_loss(m.predict(z[k], u[k]) / scale, z2[k] / scale); opt.zero_grad(); l.backward(); opt.step()
    [p.requires_grad_(False) for p in m.parameters()]; return m
