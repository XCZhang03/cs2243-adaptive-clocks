"""Inline the figures into the talk: python artifacts/talk/build.py (from the repo root)."""
import base64
import re

src = open("artifacts/talk/talk_src.html").read()
out = re.sub(r"\{\{IMG:(\w+)\}\}",
             lambda m: "data:image/png;base64," + base64.b64encode(open(f"paper/figures/{m.group(1)}.png", "rb").read()).decode(),
             src)
open("artifacts/talk/adaptive_diffusion_clocks_talk.html", "w").write(out)
print("wrote artifacts/talk/adaptive_diffusion_clocks_talk.html", len(out) // 1024, "KB")
