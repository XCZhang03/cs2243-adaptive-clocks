import os, sys, time, torch
sys.path.insert(0, os.environ["ADC_CODE"])
from model import Denoiser
torch.backends.cudnn.benchmark = True
dev = "cuda"
for B, L in ((768, 24), (384, 24), (768, 32)):
    for mode in ("plain", "cl3d", "fp16"):
        m = Denoiser().to(dev).eval()
        if mode == "cl3d": m = m.to(memory_format=torch.channels_last_3d)
        z = torch.randn(B, L, 128, device=dev); s = torch.rand(B, L, 128, device=dev); h = torch.rand(B, L, device=dev) * 1e5
        dt = torch.float16 if mode == "fp16" else torch.bfloat16
        with torch.no_grad():
            for _ in range(2):
                with torch.autocast("cuda", dtype=dt): m(z, s, h)
            torch.cuda.synchronize(); t0 = time.time()
            for _ in range(5):
                with torch.autocast("cuda", dtype=dt): m(z, s, h)
            torch.cuda.synchronize()
        print(B, L, mode, f"{(time.time() - t0) / 5:.3f}s/call", flush=True)
