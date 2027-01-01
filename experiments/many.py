"""Trains K sequence models (same kind, different seeds and data) at once on one GPU. Same maths as rivals.Seq, checked by check_final.py.
Two things make it fast: all K models share each GPU call, and fed-back steps continue from memory instead of re-reading the whole window."""
import math, torch, torch.nn as nn, torch.nn.functional as F
import rivals as V

class Many:
    def __init__(self, kind, c, d, q, seeds, dev, layers=3):
        self.kind, self.d, ms = kind, d, []
        for s in seeds: torch.manual_seed(s); m = V.Seq(kind, c, d); m.head = nn.Linear(d, q); ms.append(m)
        self.load(ms, dev)
    def load(self, ms, dev):
        self.P = {n: torch.stack([dict(m.named_parameters())[n].detach() for m in ms]).to(dev).requires_grad_(True) for n, _ in ms[0].named_parameters()}; self.K = len(ms); self.params = sum(p[0].numel() for p in self.P.values())
    # x: [K, B, T, .]
    def mul(self, x, W, b): return torch.baddbmm(b[:, None], x.flatten(1, 2), W.mT).view(*x.shape[:3], -1)      # flat, so the weights are never copied per episode
    def lin(self, n, x): return self.mul(x, self.P[n + ".weight"], self.P[n + ".bias"])
    def ln(self, n, x): return F.layer_norm(x, x.shape[-1:]) * self.P[n + ".weight"][:, None, None] + self.P[n + ".bias"][:, None, None]
    def out(self, h):
        for a, b in ((0, 1), (3, 4)): h = F.silu(self.ln(f"out.{b}", self.lin(f"out.{a}", h)))
        return self.lin("out.6", h)
    def run(self, o, u, mem=None):
        """o [K, B, T, c], u [K, B, T] -> hidden [K, B, T, d], memory. With mem it continues where the last call stopped"""
        h = self.lin("inp", torch.cat([o, u[..., None]], -1)); K, B, T, d = h.shape; new = []
        if self.kind == "transformer":
            p0 = mem[0][0].shape[3] if mem else 0; h = h + self.P["pos"][:, :, p0:p0 + T]
            for l in range(3):
                n = f"net.layers.{l}."; x = self.ln(n + "norm1", h); q = self.mul(x, self.P[n + "self_attn.in_proj_weight"], self.P[n + "self_attn.in_proj_bias"]); q, k, v = (a.view(K, B, T, 4, d // 4).transpose(2, 3) for a in q.chunk(3, -1))
                if mem: k, v = torch.cat([mem[l][0], k], 3), torch.cat([mem[l][1], v], 3)
                assert mem is None or T == 1; new.append((k, v)); a = F.scaled_dot_product_attention(q.flatten(0, 1), k.flatten(0, 1), v.flatten(0, 1), is_causal=mem is None).view(K, B, 4, T, d // 4).transpose(2, 3).reshape(K, B, T, d)
                h = h + self.lin(n + "self_attn.out_proj", a); h = h + self.lin(n + "linear2", F.gelu(self.lin(n + "linear1", self.ln(n + "norm2", h))))
            return h, new
        for l in range(2):
            wi, wh, bi, bh = (self.P[f"net.{a}_l{l}"] for a in ("weight_ih", "weight_hh", "bias_ih", "bias_hh")); X = self.mul(h, wi, bi); s, m = mem[l] if mem else (torch.zeros(K, B, d, device=h.device),) * 2; b = bh[:, None]; W = wh.mT; O = []
            for t in range(T):
                x = X[:, :, t]; y = torch.baddbmm(b, s, W)
                if self.kind == "lstm": i, f, g, o_ = (x + y).chunk(4, -1); m = f.sigmoid() * m + i.sigmoid() * g.tanh(); s = o_.sigmoid() * m.tanh()
                else: (r, z, n), (r2, z2, n2) = x.chunk(3, -1), y.chunk(3, -1); r, z = (r + r2).sigmoid(), (z + z2).sigmoid(); s = (1 - z) * (n + r * n2).tanh() + z * s
                O.append(s)
            h = torch.stack(O, 2); new.append((s, m))
        return h, new

def train(kind, frames, U, wins, labels, noise, seeds, steps, lr=1e-3, d=128, J=4, batch=128, L=16, chan=None):
    """frames [K, n, T8, c]: noise-free sensor values, fresh noise is added at every use, exactly as TFBrain gets it. U [K, n, T8 - 1]. wins: per model the (episode, start) of every valid window.
    labels: (episode, frame, value) [K, m(, q)], frame >= 7, so every label has its 8 frames and 7 actions of history."""
    K, dev = len(seeds), U.device; m = Many(kind, frames.shape[-1], d, labels[2].shape[-1], seeds, dev); le, lf, ly = labels; m.mu, m.sd = ly.mean(1), ly.std(1) + 1e-6; yn = (ly - m.mu[:, None]) / m.sd[:, None]; ps = list(m.P.values()); opt = torch.optim.AdamW(ps, lr, weight_decay=1e-5); kk = torch.arange(K, device=dev)[:, None, None]; q8 = torch.arange(-7, 1, device=dev); see = lambda e, f: (x := frames[kk, e, f]) + noise * torch.randn_like(x); m.trained = L + J - 1; rl = lambda n: torch.randint(n, (K, batch), device=dev)
    cw = 1. if chan is None else (chan * chan.shape[1] / chan.sum(1, keepdim=True))[:, None]      # [K, 1, c]: only real channels count
    cnt = torch.tensor([len(w) for w in wins], device=dev); wn = torch.stack([F.pad(w, (0, 0, 0, int(cnt.max()) - len(w))) for w in wins])
    for i in range(steps):
        for q in opt.param_groups: q["lr"] = lr * min(1, (i + 1) / 200) * (.02 + .98 * .5 * (1 + math.cos(math.pi * i / steps)))
        w = wn[kk[:, :, 0], (torch.rand(K, batch, device=dev) * cnt[:, None]).long()]; f = w[..., 1:] + torch.arange(L + J, device=dev); o, u = see(w[..., :1], f), U[kk, w[..., :1], f.clamp(max=U.shape[2] - 1)]
        h, mem = m.run(o[:, :, :L], u[:, :, :L]); p = o[:, :, :L] + m.out(h); loss = ((p - o[:, :, 1:L + 1]).pow(2) * (cw if chan is None else cw[:, None])).mean((1, 2, 3)); x = p[:, :, -1:]; loss = loss + ((x[:, :, 0] - o[:, :, L]).pow(2) * cw).mean((1, 2)) / J
        for j in range(1, J): h, mem = m.run(x, u[:, :, L + j - 1:L + j], mem); x = x + m.out(h); loss = loss + ((x[:, :, 0] - o[:, :, L + j]).pow(2) * cw).mean((1, 2)) / J
        k = rl(le.shape[1])[:, :min(batch, le.shape[1])]; r = kk[:, :, 0]; f = lf[r, k][..., None] + q8; h, _ = m.run(see(le[r, k][..., None], f), U[kk, le[r, k][..., None], f.clamp(max=U.shape[2] - 1)]); loss = loss + (m.lin("head", h[:, :, -1:])[:, :, 0] - yn[r, k]).pow(2).mean((1, 2))
        opt.zero_grad(set_to_none=True); loss.sum().backward(); g = torch.stack([p.grad.flatten(1).pow(2).sum(1) for p in ps]).sum(0).sqrt(); s = (1. / (g + 1e-6)).clamp(max=1.)
        for p in ps: p.grad.mul_(s.view(-1, *[1] * (p.dim() - 1)))
        opt.step()
    [p.requires_grad_(False) for p in ps]; return m

@torch.no_grad()
def predict(m, O, U):
    """O [K, B, 8, c] past frames, U [K, B, 7 + H] -> named states [K, B, H, q]. A Transformer re-reads at most the window length it was trained on"""
    H = U.shape[2] - O.shape[2] + 1; k = O.shape[2]; R = []; read = lambda h: m.lin("head", h[:, :, -1:])[:, :, 0] * m.sd[:, None] + m.mu[:, None]
    h, mem = m.run(O, U[:, :, :k]); x = O[:, :, -1:] + m.out(h[:, :, -1:]); S = torch.cat([O, x], 2)
    for j in range(1, H + 1):
        u = U[:, :, :k + j] if j < H else torch.cat([U, U[:, :, -1:]], 2)      # the state after the last action is read with that action repeated, as in the main run
        if m.kind == "transformer": w = min(m.trained, S.shape[2]); h, _ = m.run(S[:, :, -w:], u[:, :, -w:])
        else: h, mem = m.run(x, u[:, :, -1:], mem)
        R.append(read(h)); x = x + m.out(h[:, :, -1:]); S = torch.cat([S, x], 2)
    return torch.stack(R, 2)
