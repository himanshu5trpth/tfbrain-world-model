"""Look at a dataset BEFORE training: does it have a property that TFBrain is known to handle badly? Uses only what a user has: sensor values, actions and a few labels."""
import torch

def measure(obs, actions, labels, label_index, max_lag=10):
    """obs [episodes, T + 1, channels], actions [episodes, T], labels [m, states], label_index [m, 2] = (episode, step). Returns plain numbers"""
    o = obs[:400].double(); o = o[..., o.flatten(0, 1).std(0) > 1e-9]; u = actions[:400].double(); sd = o.flatten(0, 1).std(0); n, T1, c = o.shape; out = dict(states=labels.shape[1], sensors=c, sensors_per_state=c / labels.shape[1], labels=len(labels), episodes=len(obs))
    d2 = o[:, 1:-1] - .5 * (o[:, :-2] + o[:, 2:]); d3 = o[:, 3:] - 3 * o[:, 2:-1] + 3 * o[:, 1:-2] - o[:, :-3]; noise = torch.minimum(d2.pow(2).mean((0, 1)) / 1.5, d3.pow(2).mean((0, 1)) / 20).sqrt() / sd; out["noise"] = float(noise.median())      # what is left after removing smooth motion
    y = labels.double(); gap = []
    for i in range(y.shape[1]): s = y[:, i].sort().values; k = len(s) // 20; m = s[k:len(s) - k]; gap.append(float((m[2:] - m[:-2]).max() / (m[-1] - m[0] + 1e-12)))      # widest nearly empty stretch between the lowest and highest 5% of the labels, as a share of that range
    out["gap"] = max(gap); out["gap_state"] = int(torch.tensor(gap).argmax())
    z = (o - o.mean((0, 1))) / sd; q = torch.linalg.eigh(z.flatten(0, 1).T @ z.flatten(0, 1)).eigenvectors[:, -min(c, 2 * y.shape[1] + 2):]; z = z @ q; z = z / z.flatten(0, 1).std(0); p = z.shape[-1]; iu = torch.triu_indices(p, p, device=z.device); X = torch.cat([torch.ones_like(z[..., :1]), z, z[..., iu[0]] * z[..., iu[1]]], -1); L = min(max_lag, T1 // 3); X, dz = X[:, L:-1], z[:, L + 1:] - z[:, L:-1]; A = X.flatten(0, 1); half = len(X) // 2 * X.shape[1]
    def left(W): W = W.double(); G = W[:half].T @ W[:half]; b = torch.linalg.solve(G + 1e-4 * G.diagonal().mean() * torch.eye(len(G), device=G.device, dtype=G.dtype), W[:half].T @ dz.flatten(0, 1)[:half]); return dz.flatten(0, 1) - W @ b      # tested on the half not used to fit
    e = []
    for k in range(L + 1): v = u[:, L - k:u.shape[1] - k][:, :X.shape[1], None]; e.append(left(torch.cat([A, (v * torch.cat([torch.ones_like(z[:, L:-1, :1]), z[:, L:-1]], -1)).flatten(0, 1)], 1)))
    s = torch.stack([x[half:].pow(2).mean() for x in e]); k = int(s.argmin()); out["action_lag"] = k; out["action_lag_gain"] = float(1 - s[k] / s[0]); r = e[k].view(len(X), X.shape[1], p); a = r[len(X) // 2:]; out["rule_change"] = float((a[:, 3:] * a[:, :-3]).sum() / a.pow(2).sum())      # do leftovers three steps apart still agree? then something the model is not told about is changing
    return out
