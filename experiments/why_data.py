"""Makes data/machines.npz: two more real machines (nonlinearbenchmark.org), next to the wind tunnel in data/fan.npz.   python why_data.py   (needs: pip install nonlinear-benchmarks)
emps: electric positioning drive (motor force -> position). silverbox: electronic circuit that behaves like a spring that gets stiffer (voltage -> displacement).
Named states: position and speed (speed = difference of two measured positions). Sensors: measured position and last command only, so speed must be worked out from the past."""
import os, numpy as np, nonlinear_benchmarks as nb
def pack(d, k):      # one model step = k samples. The command is averaged over the step
    u, y = np.asarray(d.u, float).ravel(), np.asarray(d.y, float).ravel(); cu = np.r_[0, np.cumsum(u)]; n = len(y); t = np.arange(k, n - k); return y[t], y[t] - y[t - k], (cu[t] - cu[t - k]) / k      # position, speed, command that led here
if __name__ == "__main__":
    out = {}; a, b = nb.EMPS(); s = nb.Silverbox(); tr, te = s; far = te[1]
    for name, (x, z, k) in dict(emps=(a, b, 20), silverbox=(tr, far, 1)).items():
        for part, d in (("train", x), ("new", z)): p, v, u = pack(d, k); out[f"{name}_{part}"] = np.stack([p, v, u], 1).astype("float32")
        out[name + "_k"] = k
    p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "machines.npz"); np.savez_compressed(p, **out); print({k: np.shape(v) for k, v in out.items()})
