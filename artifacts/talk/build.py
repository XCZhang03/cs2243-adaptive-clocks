"""Build the self-contained talk: python artifacts/talk/build.py (from the repo root).

Renders every $$...$$ and \\(...\\) in talk_src.html with KaTeX at build time, inlines the
KaTeX stylesheet with its woff2 fonts and the figures from paper/figures, and writes the
speaker script (the <aside class="notes"> blocks) to talk_script.md.
Needs node and the katex npm package: KATEX_NODE_MODULES=<dir containing node_modules/katex>.
"""
import base64
import html
import json
import os
import re
import subprocess

HERE = "artifacts/talk"
MODS = os.environ.get("KATEX_NODE_MODULES", "/tmp/katex_build/node_modules")
src = open(f"{HERE}/talk_src.html").read()

# 1. math
pat = re.compile(r"\$\$(.+?)\$\$|\\\((.+?)\\\)", re.S)
items = [[m.group(1) if m.group(1) is not None else m.group(2), m.group(1) is not None] for m in pat.finditer(src)]
res = subprocess.run(["node", f"{HERE}/katex_render.js"], input=json.dumps(items), stdout=subprocess.PIPE, universal_newlines=True,
                     env={**os.environ, "NODE_PATH": MODS}, check=True)
rendered = iter(json.loads(res.stdout))
src = pat.sub(lambda m: next(rendered), src)

# 2. KaTeX css with woff2 fonts inlined
dist = f"{MODS}/katex/dist"
css = open(f"{dist}/katex.min.css").read()
def font(m):
    files = re.findall(r"url\((fonts/[^)]+\.woff2)\)", m.group(0))
    b64 = base64.b64encode(open(f"{dist}/{files[0]}", "rb").read()).decode()
    return f'src:url(data:font/woff2;base64,{b64}) format("woff2")'
css = re.sub(r"src:url\(fonts/[^;}]+", font, css)
src = src.replace("{{KATEX_CSS}}", css)

# 3. figures
src = re.sub(r"\{\{IMG:(\w+)\}\}",
             lambda m: "data:image/png;base64," + base64.b64encode(open(f"paper/figures/{m.group(1)}.png", "rb").read()).decode(),
             src)
open(f"{HERE}/adaptive_diffusion_clocks_talk.html", "w").write(src)

# 4. speaker script from the source notes
raw = open(f"{HERE}/talk_src.html").read()
lines = ["# Adaptive Diffusion Clocks: speaker script", "",
         "About 20 minutes, 27 slides. Generated from the notes in `talk_src.html` (press `n` in the talk to show them).", ""]
for k, sec in enumerate(re.findall(r'<section class="slide">(.*?)</section>', raw, re.S), 1):
    title = re.search(r"<h1[^>]*>(.*?)</h1>", sec, re.S).group(1)
    title = re.sub(r"<br>", " ", title)
    title = re.sub(r"\\\((.+?)\\\)", r"$\1$", re.sub(r"<[^>]+>", "", title))
    note = re.search(r'<aside class="notes">(.*?)</aside>', sec, re.S)
    lines += [f"## {k}. {html.unescape(title).strip()}", "", " ".join(note.group(1).split()) if note else "", ""]
open(f"{HERE}/talk_script.md", "w").write("\n".join(lines))
print("wrote", f"{HERE}/adaptive_diffusion_clocks_talk.html", len(src) // 1024, "KB and talk_script.md")
