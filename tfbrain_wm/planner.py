"""One planner for every model (cross-entropy method), so only the model differs."""
import torch

@torch.no_grad()
def cem(step, readout, cost, s0, lo, hi, H, prev, g, n=256, iters=4, elite=24):
    """s0: [E, ...] model state; step(s, u); readout(s) -> named state; returns first action [E] and the plan [E, H]"""
    E = len(s0); mid, half = (lo + hi) / 2, (hi - lo) / 2; mu = prev; sd = torch.full_like(mu, .8 * half)
    for _ in range(iters):
        U = (mu[:, None] + sd[:, None] * torch.randn(E, n, H, device=mu.device, generator=g)).clamp(lo, hi); U[:, 0] = mu; s = s0[:, None].expand(E, n, *s0.shape[1:]); J = 0.
        for h in range(H): s = step(s, U[:, :, h]); J = J + cost(readout(s), U[:, :, h])
        k = torch.nan_to_num(J, 1e9, 1e9, 1e9).topk(min(elite, n // 2), 1, largest=False).indices; e = U.gather(1, k[..., None].expand(-1, -1, H)); mu, sd = e.mean(1), e.std(1) + .05 * half
    return mu[:, 0], torch.cat([mu[:, 1:], torch.full((E, 1), mid, device=mu.device)], 1)

@torch.no_grad()
def episode(w, sensor, model_state, step, readout, seed, E=32, rule=None, act=None, nuis=None, device="cpu", n=256, T=None):
    """run E episodes in the true world. model_state(obs, true state) -> planner state; act(plan action, named state) may change the action. Returns mean reward and share of unsafe steps."""
    g = torch.Generator(device).manual_seed(77_000 + seed); s = w.init(E, g, task=True); fr = s[:, None].repeat(1, 8, 1); plan = torch.full((E, w.horizon), sum(w.u) / 2, device=device); R = torch.zeros(E, device=device); bad = torch.zeros(E, device=device)
    T = T or w.T
    for t in range(T):
        if step is None: u = w.act(E, g)
        else:
            x = model_state(sensor(fr, g, nuis) if sensor is not None else None, s); u, plan = cem(step, readout, w.cost, x, *w.u, w.horizon, plan, g, n)
            if act is not None: u = act(u, readout(x)).clamp(*w.u)
        s = torch.nan_to_num(w.step(s, u, rule), 0., 0., 0.).clamp(-50, 50); fr = torch.cat([fr[:, 1:], s[:, None]], 1); R -= w.cost(s, u).clamp(max=100.); bad += w.danger(s) > 1
    return float(R.mean()), float((bad / T).mean())

def slider(step, w, caution, mode):
    """caution 0 (bold) .. 1 (careful). fuzzy: LOW danger rule = the plan, HIGH danger rule = the action the equation says is safest.
    scale: plain action scaling. blend: same safe action but ignoring danger. The last two are the simple rivals."""
    grid = torch.linspace(*w.u, 11)
    def act(u, s):
        if mode == "scale": return u * (1 - caution)
        G = grid.to(u.device); d = w.danger(step(s[:, None].expand(-1, 11, -1), G[None].expand(len(u), -1))); safe = G[d.argmin(1)]
        if mode == "blend": return (1 - caution) * u + caution * safe
        now = w.danger(s); hi = torch.sigmoid((now - (1 - .8 * caution)) / .08) * (caution > 0); return (1 - hi) * u + hi * safe
    return act
