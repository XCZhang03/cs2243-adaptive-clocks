"""Denoiser for Lorenz-96 windows with a per-variable noise level (EDM-style
preconditioning applied element-wise). Input: one clean context frame plus
W noisy frames; every cell carries its own sigma (0 = committed/clean)."""
import torch
import torch.nn as nn
import torch.nn.functional as Fn

MU, STD = 2.33, 3.64  # Lorenz-96 (F = 8) climatology, used for normalization
SIG_D, SIG_CAP = 1.0, 80.0


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, (3, 5))
        self.c2 = nn.Conv2d(c, c, (3, 5))
        self.n1 = nn.GroupNorm(8, c)
        self.n2 = nn.GroupNorm(8, c)

    @staticmethod
    def pad(h):  # zero pad in time, circular in space
        h = Fn.pad(h, (2, 2, 0, 0), mode="circular")
        return Fn.pad(h, (0, 0, 1, 1))

    def forward(self, h):
        y = self.c1(self.pad(Fn.silu(self.n1(h))))
        y = self.c2(self.pad(Fn.silu(self.n2(y))))
        return h + y


class Denoiser(nn.Module):
    def __init__(self, c=96, depth=8):
        super().__init__()
        self.inp = nn.Conv2d(3, c, 1)
        self.blocks = nn.ModuleList([Block(c) for _ in range(depth)])
        self.out = nn.Conv2d(c, 1, 1)

    def forward(self, z, sigma):
        """z, sigma: (B, T, K) normalized units; row 0 is the clean context.
        Returns the denoised estimate D(z) with the same shape."""
        s = sigma.clamp(max=SIG_CAP)
        c_in = 1 / torch.sqrt(s**2 + SIG_D**2)
        c_skip = SIG_D**2 / (s**2 + SIG_D**2)
        c_out = s * SIG_D / torch.sqrt(s**2 + SIG_D**2)
        zin = torch.where(sigma >= SIG_CAP, torch.zeros_like(z), z)  # no information
        feat = torch.stack([c_in * zin, torch.log(s.clamp(min=1e-3)) / 4, (sigma == 0).float()], 1)
        h = self.inp(feat)
        for b in self.blocks:
            h = b(h)
        Fz = self.out(h)[:, 0]
        return c_skip * zin + c_out * Fz
