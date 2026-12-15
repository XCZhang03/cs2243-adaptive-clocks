"""Space-time denoiser with a separate noise level for every cell of every frame.

Input: a window of L frames on the 16 x 8 grid (oldest first, newest last). Every
cell carries its own sigma: 0 = committed (clean context), BIG = no information
(empty), anything else = VE noise level. EDM preconditioning is applied per cell
with sigma_data = 1 (the anomalies are standardised). The network is a residual
3-D convolution stack (time x lon x lat) with dilations in time.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as Fn

SIG_D = 1.0
SIG_EMPTY = 100.0     # sigma at or above this means "no information"
L_WIN = 24            # 8 committed context frames + up to 16 live frames
NX, NY = 16, 8


class Block(nn.Module):
    def __init__(self, c, dil):
        super().__init__()
        self.n1, self.n2 = nn.GroupNorm(8, c), nn.GroupNorm(8, c)
        self.c1 = nn.Conv3d(c, c, 3, padding=(dil, 1, 1), dilation=(dil, 1, 1))
        self.c2 = nn.Conv3d(c, c, 3, padding=1)

    def forward(self, h):
        return h + self.c2(Fn.silu(self.n2(self.c1(Fn.silu(self.n1(h))))))


class Denoiser(nn.Module):
    N_IN = 11

    def __init__(self, c=96, depth=12, land=None, lats=None):
        super().__init__()
        self.inp = nn.Conv3d(self.N_IN, c, 1)
        self.blocks = nn.ModuleList([Block(c, [1, 2, 4, 8][i % 4]) for i in range(depth)])
        self.out = nn.Conv3d(c, 1, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        land = torch.zeros(NX * NY) if land is None else torch.as_tensor(land, dtype=torch.float32)
        lats = torch.zeros(NY) if lats is None else torch.as_tensor(lats, dtype=torch.float32)
        static = torch.stack([land.reshape(NX, NY),
                              (lats[None, :] / 50.0).expand(NX, NY),
                              torch.linspace(-1, 1, NX)[:, None].expand(NX, NY)], 0)
        self.register_buffer("static", static)          # (3, NX, NY)

    @staticmethod
    def time_feats(hours):
        """hours: (B, L) absolute hours -> (B, 4, L): day-of-year and hour-of-day phases."""
        doy = 2 * math.pi * ((hours / 24.0) % 365.2425) / 365.2425
        hod = 2 * math.pi * (hours % 24) / 24.0
        return torch.stack([doy.sin(), doy.cos(), hod.sin(), hod.cos()], 1)

    def forward(self, z, sigma, hours):
        """z, sigma: (B, L, N) with N = NX * NY; hours: (B, L). Returns D(z), (B, L, N)."""
        B, L, N = z.shape
        empty = sigma >= SIG_EMPTY
        s = sigma.clamp(max=SIG_EMPTY)
        c_in = 1 / torch.sqrt(s ** 2 + SIG_D ** 2)
        c_skip = torch.where(empty, torch.zeros_like(s), SIG_D ** 2 / (s ** 2 + SIG_D ** 2))
        c_out = torch.where(empty, torch.ones_like(s), s * SIG_D / torch.sqrt(s ** 2 + SIG_D ** 2))
        zin = torch.where(empty, torch.zeros_like(z), z)
        feat = torch.stack([c_in * zin, torch.log(s.clamp(min=1e-3)) / 4, (sigma == 0).float(),
                            empty.float()], 1).reshape(B, 4, L, NX, NY)
        tf = self.time_feats(hours)[:, :, :, None, None].expand(B, 4, L, NX, NY)
        st = self.static[None, :, None].expand(B, 3, L, NX, NY)
        h = self.inp(torch.cat([feat, tf, st], 1))
        for b in self.blocks:
            h = b(h)
        Fz = self.out(h)[:, 0].reshape(B, L, N).float()
        return c_skip * zin + c_out * Fz
