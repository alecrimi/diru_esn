"""Compare explicitly separated compartments with the fused cell, including gradients."""

from bench import *


def split(m, X, c):
    def part(layer, a):
        return [
            nn.functional.linear(a, w, b)
            for w, b in zip(layer.weight.chunk(c), layer.bias.chunk(c))
        ]

    h = X.new_zeros(len(X), 64)
    for x in X.unbind(1):
        u = t.cat((x, h), 1)
        z = t.cat(
            [
                t.tanh(a + b) * g.sigmoid()
                for a, b, g in zip(part(m.x, x), part(m.h, h), part(m.g, u))
            ],
            1,
        )
        h = t.tanh(h + m.p(t.tanh(m.s(z)) * m.m(u).sigmoid()))
    return m.out(h)


rows = []
for d, o, T in [(3, 3, 50), (32, 1, 11), (40, 1, 11)]:
    t.manual_seed(42)
    m = Cell(d, o, "D4").double()
    X = t.randn(8, T, d, dtype=t.double)
    ref = m(X)
    grad = t.autograd.grad(ref.square().mean(), m.parameters())
    for c in [1, 2, 4, 8, 16]:
        v = split(m, X, c)
        g = t.autograd.grad(v.square().mean(), m.parameters())
        delta = (ref - v).abs().max().item()
        dg = max((a - b).abs().max().item() for a, b in zip(grad, g))
        assert max(delta, dg) < 1e-10
        rows.append(dict(input=d, count=c, output_error=delta, gradient_error=dg))
pd.DataFrame(rows).to_csv("equivalence.csv", index=False)
