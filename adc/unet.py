"""Space-time denoiser for gridded fields with a separate noise level per cell.

Input: a window of L frames on an H x W grid. Every cell carries its own sigma:
0 = committed (clean context), >= SIG_EMPTY = no information, otherwise VE noise.
EDM preconditioning per cell with sigma_data = 1 (fields are standardised).
Network: 3-D U-Net, spatial down/up-sampling only (time keeps full length), residual
blocks with (time-dilated 3 x 3 x 3) convolutions, optional per-frame features
(e.g. calendar phases) and static maps (e.g. land mask), all as input channels.
"""
import torch
import torch.nn as nn
import torch.nn.functional as Fn

SIG_D = 1.0
SIG_EMPTY = 100.0


def gn(c):
    return nn.GroupNorm(min(8, c // 4), c)


class Res(nn.Module):
    def __init__(self, ci, co, dil=1):
        super().__init__()
        self.n1, self.n2 = gn(ci), gn(co)
        self.c1 = nn.Conv3d(ci, co, 3, padding=(dil, 1, 1), dilation=(dil, 1, 1))
        self.c2 = nn.Conv3d(co, co, 3, padding=1)
        self.skip = nn.Conv3d(ci, co, 1) if ci != co else nn.Identity()

    def forward(self, h):
        y = self.c1(Fn.silu(self.n1(h)))
        y = self.c2(Fn.silu(self.n2(y)))
        return self.skip(h) + y


class UNet(nn.Module):
    def __init__(self, n_static=0, n_frame=0, base=32, mults=(1, 2, 4, 8), blocks=2, periodic=False):
        super().__init__()
        self.periodic = periodic
        self.n_static, self.n_frame = n_static, n_frame
        cin = 4 + n_static + n_frame
        chs = [base * m for m in mults]
        self.inp = nn.Conv3d(cin, chs[0], 3, padding=1)
        self.down, self.pool = nn.ModuleList(), nn.ModuleList()
        c = chs[0]
        skips = []
        for i, co in enumerate(chs):
            lvl = nn.ModuleList()
            for b in range(blocks):
                lvl.append(Res(c, co, dil=[1, 2, 4, 8][(b + i) % 4]))
                c = co
            self.down.append(lvl)
            skips.append(c)
            if i < len(chs) - 1:
                self.pool.append(nn.Conv3d(c, c, (1, 2, 2), stride=(1, 2, 2)))
        self.mid = nn.ModuleList([Res(c, c, 1), Res(c, c, 2), Res(c, c, 4)])
        self.up, self.unpool = nn.ModuleList(), nn.ModuleList()
        for i in reversed(range(len(chs))):
            lvl = nn.ModuleList()
            for b in range(blocks):
                lvl.append(Res(c + (skips[i] if b == 0 else 0), chs[i], dil=[1, 2, 4, 8][b % 4]))
                c = chs[i]
            self.up.append(lvl)
            if i > 0:
                self.unpool.append(nn.ConvTranspose3d(c, chs[i - 1], (1, 2, 2), stride=(1, 2, 2)))
                c = chs[i - 1]
        self.out = nn.Conv3d(c, 1, 3, padding=1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def net(self, h):
        hs = []
        for i, lvl in enumerate(self.down):
            for blk in lvl:
                h = blk(h)
            hs.append(h)
            if i < len(self.pool):
                h = self.pool[i](h)
        for blk in self.mid:
            h = blk(h)
        for j, lvl in enumerate(self.up):
            i = len(self.down) - 1 - j
            h = torch.cat([h, hs[i]], 1)
            for blk in lvl:
                h = blk(h)
            if j < len(self.unpool):
                h = self.unpool[j](h)
        return self.out(Fn.silu(h))

    def forward(self, z, sigma, frame=None, static=None):
        """z, sigma: (B, L, H, W); frame: (B, n_frame, L) or None; static: (n_static, H, W), (B, n_static, H, W) or None."""
        B, L, Hh, Ww = z.shape
        empty = sigma >= SIG_EMPTY
        s = sigma.clamp(max=SIG_EMPTY)
        c_in = 1 / torch.sqrt(s ** 2 + SIG_D ** 2)
        c_skip = torch.where(empty, torch.zeros_like(s), SIG_D ** 2 / (s ** 2 + SIG_D ** 2))
        c_out = torch.where(empty, torch.ones_like(s), s * SIG_D / torch.sqrt(s ** 2 + SIG_D ** 2))
        zin = torch.where(empty, torch.zeros_like(z), z)
        feats = [torch.stack([c_in * zin, torch.log(s.clamp(min=1e-3)) / 4, (sigma == 0).float(), empty.float()], 1)]
        if self.n_frame:
            feats.append(frame[:, :, :, None, None].expand(B, self.n_frame, L, Hh, Ww).to(z.dtype))
        if self.n_static:
            st = static if static.dim() == 4 else static[None].expand(B, *static.shape)   # (B, n_static, H, W)
            feats.append(st[:, :, None].expand(B, self.n_static, L, Hh, Ww).to(z.dtype))
        h = self.inp(torch.cat(feats, 1))
        Fz = self.net(h)[:, 0].float()
        return c_skip * zin + c_out * Fz
