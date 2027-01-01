"""self-checks of anytime.py:   python check_anytime.py"""
import torch, anytime as A
Z = torch.arange(5.)[None, :, None] ** 2
assert torch.allclose(A.blend(Z, .5, False)[0, 1, 0], torch.tensor(2.5)); assert torch.allclose(A.blend(Z, .25, True)[0, 1:3, 0], torch.tensor([1.5625, 5.0625]))      # exact for a steady bend
assert A.trend_helps(torch.sin(torch.arange(13.) * .4)[None, :, None], 1.)
w = A.P.W.make("lotka"); s, u = torch.tensor([[1., 1.]]), torch.tensor([.3]); assert torch.allclose(A.Skip(w, 4).step(s, u), A.path(w.step, s, u, 4)[:, -1])
b = A.P.W.make("bumper"); m = dict(splits=["x>0.500 (edge 0.001)"], equation={"x": {"v": .1}, "v": {"x": -.1, "v": -.02, "u": .15, "[x>0.50]*1": .3, "[x>0.50]*x": -.6}}); s = torch.tensor([[.9, .2], [.1, .2]]); u = torch.tensor([.3, .3]); assert torch.allclose(A.readable(m, b.names)(s, u), b.step(s, u), atol=1e-5)
print("all checks passed")
