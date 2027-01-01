"""python -m tfbrain_wm.demo   Self-check of the first version (about a minute): recover the pendulum rule from scrambled sensors with 300 labels, using only plain arrays."""
import torch
from . import make, fit_arrays
from .worlds import Sensors, rollouts, HIST

def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); w = make("pendulum"); g = torch.Generator(dev).manual_seed(0); S, U, ok = rollouts(w, 800, 25, g); good = ok.all(1); S, U = S[good], U[good]; see = Sensors(w, 0, dev)
    obs = torch.stack([see(S[:, t:t + HIST], g) for t in range(U.shape[1] + 1)], 1); idx = torch.stack([torch.randint(len(U), (300,), device=dev, generator=g), torch.randint(U.shape[1], (300,), device=dev, generator=g)], 1); y = S[idx[:, 0], idx[:, 1] + HIST - 1]
    m = fit_arrays(obs, U, y, idx, w.names, steps=1500, H=5, batch=128); print(m.equation()); c = m.coef()["w"]
    assert set(c) == {"sin", "u"} and abs(c["sin"] - .75) < .05 and abs(c["u"] - .15) < .02, f"wrong rule: {c}  (true: 0.75*sin + 0.15*u)"
    print("OK: the true rule is  change of w = 0.75*sin + 0.15*u")
if __name__ == "__main__": main()
