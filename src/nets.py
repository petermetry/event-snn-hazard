"""Two networks with the same layers: a convolutional network with ReLU and a spiking network of leaky integrate-and-fire neurons."""

import torch, torch.nn as nn
from data import BINS

CH, ST = (16, 32, 48, 48), (2, 2, 2, 1)


class CNN(nn.Module):
    def __init__(self, cin):
        super().__init__()
        L, k = [], cin
        for c, s in zip(CH, ST):
            L += [nn.Conv2d(k, c, 3, s, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU()]
            k = c
        self.f = nn.Sequential(*L, nn.Conv2d(k, 1, 1))

    def forward(self, x):
        return self.f(x)[:, 0]


class Spike(torch.autograd.Function):
    """Step function; the backward pass uses the derivative of a fast sigmoid (surrogate gradient)."""

    @staticmethod
    def forward(ctx, v):
        ctx.save_for_backward(v)
        return (v > 0).float()

    @staticmethod
    def backward(ctx, g):
        (v,) = ctx.saved_tensors
        return g / (1 + 4 * v.abs()) ** 2


class SNN(nn.Module):
    """x: (batch, time, 2, 64, 64) event counts.  Returns the hazard logits after every time bin and the mean spike rate of each layer."""

    def __init__(self):
        super().__init__()
        k = 2
        self.c, self.b = nn.ModuleList(), nn.ModuleList()
        for c, s in zip(CH, ST):
            self.c.append(nn.Conv2d(k, c, 3, s, 1, bias=False))
            self.b.append(nn.BatchNorm2d(c))
            k = c
        self.o = nn.Conv2d(k, 1, 1)
        self.leak = nn.Parameter(torch.full((4,), 1.5))
        self.lo = nn.Parameter(torch.tensor(2.0))
        self.th = 1.0

    def forward(self, x):
        B, T = x.shape[:2]
        rate = []
        for i, (c, b) in enumerate(zip(self.c, self.b)):
            I = b(c(x.flatten(0, 1)))
            I = I.view(B, T, *I.shape[1:])
            v = torch.zeros_like(I[:, 0])
            S = []
            a = torch.sigmoid(self.leak[i])
            for t in range(T):
                v = a * v + I[:, t]
                s = Spike.apply(v - self.th)
                v = v - s * self.th
                S.append(s)  # reset by subtraction
            x = torch.stack(S, 1)
            rate.append(x.mean((0, 2, 3, 4)))
        y = self.o(x.flatten(0, 1)).view(B, T, 8, 8)
        u = torch.zeros_like(y[:, 0])
        a = torch.sigmoid(self.lo)
        out = []
        for t in range(T):
            u = a * u + y[:, t]
            out.append(u)
        return torch.stack(out, 1), torch.stack(rate)


def fanout():
    """Multiply-accumulates per input value and in total for one pass of each layer (64 x 64 input)."""
    n, k, M, F = 64, 2, [], []
    for c, s in zip(CH, ST):
        n2 = n // s
        M.append(n2 * n2 * k * c * 9)
        F.append(M[-1] / (n * n * k))
        n, k = n2, c
    M.append(n * n * k)
    F.append(1.0)
    return M, F
