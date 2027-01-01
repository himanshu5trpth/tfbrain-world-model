"""python check_final.py    the fast version must give the same numbers as the original networks"""
import torch, many, rivals as V
torch.manual_seed(0); dev = "cpu"
for kind in ("lstm", "gru", "transformer"):
    ms = [V.Seq(kind, 6, 32) for _ in range(3)]
    for a in ms: a.head = torch.nn.Linear(32, 2)
    M = many.Many(kind, 6, 32, 2, [0, 1, 2], dev); M.load(ms, dev); M.mu, M.sd, M.trained = torch.zeros(3, 2), torch.ones(3, 2), 32; o, u = torch.randn(3, 4, 14, 6), torch.randn(3, 4, 14)
    h, mem = M.run(o, u); ref = torch.stack([a.hidden(o[i], u[i]) for i, a in enumerate(ms)]); assert (h - ref).abs().max() < 1e-5, kind
    assert ((o + M.out(h)) - torch.stack([a(o[i], u[i]) for i, a in enumerate(ms)])).abs().max() < 1e-5
    h1, mem = M.run(o[:, :, :10], u[:, :, :10]); 
    for t in range(10, 14): h2, mem = M.run(o[:, :, t:t + 1], u[:, :, t:t + 1], mem); assert (h2[:, :, 0] - ref[:, :, t]).abs().max() < 1e-5, (kind, "memory")
    U = torch.randn(3, 4, 7 + 12); P = many.predict(M, o[:, :, :8], U); R = torch.stack([(lambda p: a.head(a.hidden(torch.cat([o[i, :, :8], p], 1), torch.cat([U[i], U[i][:, -1:]], 1))[:, 8:]))(a.rollout(o[i, :, :8], U[i])) for i, a in enumerate(ms)]); assert (P - R).abs().max() < 1e-4, (kind, "rollout", float((P - R).abs().max()))
    print(kind, "same as the original")
