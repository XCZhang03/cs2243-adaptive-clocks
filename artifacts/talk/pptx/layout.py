"""Lay out the talk (talk_src.html) as a PowerPoint deck.

Parses the slides, renders display math with pdflatex, converts inline math to Unicode runs,
measures text with Arial-metric fonts, places every block, and writes deck_spec.json for
build.js plus a PNG preview of each slide.
Usage: python layout.py   (needs Pillow, pdflatex, pdftoppm)"""
import html
import json
import os
import re
import subprocess
import sys
from html.parser import HTMLParser
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
TALK = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(TALK))
SRC = os.path.join(TALK, "talk_src.html")
OUT = os.path.join(HERE, "build")
EQ_DIR = os.path.join(OUT, "eq")
PREV = os.path.join(OUT, "preview")
FIGS = {k: os.path.join(REPO, "paper", "figures", k + ".png") for k in ("curves_2x2", "kol_mechanism", "era5h_mechanism")}

W, H = 13.333, 7.5
MX = 0.65                       # side margin
CW = W - 2 * MX                 # content width
Y0, Y1 = 1.42, 6.95             # content area
GAP = 0.12                      # gap between blocks (in)
EQ_DPI = 600
FONT = "Arial"
MATH_FONT = "Times New Roman"

FD = "/usr/share/fonts/urw-base35/"
FONTFILES = {("s", 0, 0): "NimbusSans-Regular.otf", ("s", 1, 0): "NimbusSans-Bold.otf",
             ("s", 0, 1): "NimbusSans-Italic.otf", ("s", 1, 1): "NimbusSans-BoldItalic.otf",
             ("m", 0, 0): "NimbusRoman-Regular.otf", ("m", 1, 0): "NimbusRoman-Bold.otf",
             ("m", 0, 1): "NimbusRoman-Italic.otf", ("m", 1, 1): "NimbusRoman-BoldItalic.otf"}
_fc = {}


def font(math, bold, ital, size_px):
    key = ("m" if math else "s", int(bool(bold)), int(bool(ital)), size_px)
    if key not in _fc:
        _fc[key] = ImageFont.truetype(FD + FONTFILES[key[:3]], size_px)
    return _fc[key]


FALLBACK = ImageFont.truetype("/usr/share/texlive/texmf-dist/fonts/opentype/public/tex-gyre-math/texgyretermes-math.otf", 100)


def text_w(s, run, size_pt):
    """Width in inches of string s in the run's font at size_pt (measured at 100 px per pt)."""
    f = font(run.get("m"), run.get("b"), run.get("i"), 100)
    w = 0.0
    for ch in s:
        try:
            g = f.getmask(ch).getbbox()
            w1 = f.getlength(ch) if g is not None or ch == " " else FALLBACK.getlength(ch)
        except Exception:
            w1 = FALLBACK.getlength(ch)
        w += w1
    return w / 100.0 * size_pt / 72.0 * (0.72 if (run.get("sub") or run.get("sup")) else 1.0)


# ------------------------------------------------------------------ inline math -> runs
SYM = {"sigma": "σ", "varsigma": "ς", "varepsilon": "ε", "epsilon": "ϵ", "pi": "π", "tau": "τ", "ell": "ℓ",
       "theta": "θ", "kappa": "κ", "rho": "ρ", "mu": "μ", "lambda": "λ", "Delta": "Δ", "omega": "ω",
       "alpha": "α", "eta": "η", "xi": "ξ", "beta": "β", "gamma": "γ", "delta": "δ", "Sigma": "Σ",
       "infty": "∞", "in": "∈", "le": "≤", "leq": "≤", "ge": "≥", "geq": "≥", "neq": "≠", "approx": "≈",
       "times": "×", "to": "→", "leftarrow": "←", "rightarrow": "→", "dots": "…", "ldots": "…", "cdots": "⋯",
       "odot": "⊙", "succeq": "⪰", "star": "⋆", "cdot": "·", "nabla": "∇", "partial": "∂", "lceil": "⌈",
       "rceil": "⌉", "|": "‖", "top": "⊤", "sum": "Σ", "equiv": "≡", "mid": " | ", "prime": "′", "circ": "∘",
       "{": "{", "}": "}", "%": "%", "_": "_"}
WORDS = {"log", "exp", "min", "max", "Pr", "Var", "arg"}
DROP = {"big", "Big", "bigg", "Bigg", "left", "right", "bigl", "bigr", "Bigl", "Bigr", "textstyle", "displaystyle",
        "!", "limits", "nolimits"}
SPACE = {",": " ", ";": " ", " ": " ", "quad": "  ", "qquad": "   ", ":": " "}
COMB = {"hat": "\u0302", "bar": "\u0304", "tilde": "\u0303"}
CAL = {"E": "ℰ", "L": "ℒ", "N": "𝒩", "O": "𝒪"}
BB = {"R": "ℝ", "E": "𝔼", "1": "𝟙"}


class MathParser:
    def __init__(self, s):
        self.s, self.k = s, 0

    def peek(self):
        return self.s[self.k] if self.k < len(self.s) else None

    def group(self):
        """Parse one argument: {...}, \\cmd or a single character. Returns a list of (text, flags)."""
        while self.peek() == " ":
            self.k += 1
        if self.peek() == "{":
            self.k += 1
            out = self.seq(stop="}")
            self.k += 1
            return out
        return self.atom()

    def raw_group(self):
        while self.peek() == " ":
            self.k += 1
        if self.peek() == "{":
            depth, j = 0, self.k
            while True:
                if self.s[j] == "{":
                    depth += 1
                elif self.s[j] == "}":
                    depth -= 1
                    if depth == 0:
                        break
                j += 1
            r = self.s[self.k + 1:j]
            self.k = j + 1
            return r
        c = self.s[self.k]
        self.k += 1
        return c

    def atom(self):
        c = self.peek()
        if c is None:
            return []
        if c == "\\":
            self.k += 1
            m = re.match(r"[A-Za-z]+|.", self.s[self.k:])
            cmd = m.group(0)
            self.k += len(cmd)
            if cmd in DROP:
                return []
            if cmd in SPACE:
                return [(SPACE[cmd], {"rm": 1})]
            if cmd in ("text", "mathrm", "operatorname", "textrm"):
                return [(self.raw_group().replace("\\,", " "), {"rm": 1})]
            if cmd == "mathbf":
                return [(t, dict(f, b=1, rm=1)) for t, f in self.group()]
            if cmd == "mathcal":
                g = self.raw_group()
                return [(CAL.get(g, g), {"rm": 1})]
            if cmd == "mathbb":
                g = self.raw_group()
                return [(BB.get(g, g), {"rm": 1})]
            if cmd in COMB:
                g = self.group()
                if g:
                    t, f = g[-1]
                    g[-1] = (t + COMB[cmd], f)
                return g
            if cmd in ("frac", "tfrac", "dfrac"):
                a, b = self.group(), self.group()
                ta, tb = "".join(t for t, _ in a), "".join(t for t, _ in b)
                if ta == "1" and tb == "2":
                    return [("½", {"rm": 1})]
                wrap = lambda g, t: g if len(t) <= 1 or re.fullmatch(r"[\w′]+", t) else [("(", {"rm": 1})] + g + [(")", {"rm": 1})]
                return wrap(a, ta) + [("/", {"rm": 1})] + wrap(b, tb)
            if cmd == "sqrt":
                g = self.group()
                t = "".join(x for x, _ in g)
                return [("√", {"rm": 1})] + (g if len(t) <= 1 else [("(", {"rm": 1})] + g + [(")", {"rm": 1})])
            if cmd in WORDS:
                return [(cmd, {"rm": 1})]
            if cmd in SYM:
                v = SYM[cmd]
                return [(v, {} if v.isalpha() and v.islower() and v not in "∞" else {"rm": 1})]
            return [(cmd, {"rm": 1})]
        self.k += 1
        if c in "_^":
            g = self.group()
            key = "sub" if c == "_" else "sup"
            if c == "^" and [t for t, _ in g] == ["∘"]:
                return [("°", {"rm": 1})]
            return [(t, dict(f, **{key: 1})) for t, f in g]
        if c == "'":
            return [("′", {"rm": 1})]
        if c == "-":
            return [("−", {"rm": 1})]
        if c == "~":
            return [(" ", {"rm": 1})]
        if c.isalpha():
            return [(c, {})]
        return [(c, {"rm": 1})]

    def seq(self, stop=None):
        out = []
        while self.peek() is not None and self.peek() != stop:
            out += self.atom() if self.peek() != "{" else self.group()
        return out


TEX_SUB = {r"\varsigma_{\,1 + \lceil K (a+1)/(\ell+1) \rceil}":
           r"\varsigma_{k}\ \text{with}\ k = 1 + \lceil K (a+1)/(\ell+1) \rceil"}


def math_runs(tex, base):
    for a, b in TEX_SUB.items():
        tex = tex.replace(a, b)
    segs = MathParser(tex.strip()).seq()
    runs = []
    for t, f in segs:
        if not t:
            continue
        r = dict(base)
        r.update(t=t, m=1, i=0 if f.get("rm") else int(any(ch.isalpha() for ch in t)))
        if f.get("b"):
            r["b"] = 1
        if f.get("sub"):
            r["sub"] = 1
        if f.get("sup"):
            r["sup"] = 1
        if runs and all(runs[-1].get(k) == r.get(k) for k in ("m", "i", "b", "sub", "sup", "c")):
            runs[-1]["t"] += t
        else:
            runs.append(r)
    return runs


# ------------------------------------------------------------------ html -> tree
VOID = {"br", "img", "meta", "hr"}


class Node:
    def __init__(self, tag, attrs, parent=None):
        self.tag, self.attrs, self.parent, self.kids = tag, dict(attrs), parent, []

    def cls(self):
        return self.attrs.get("class", "").split()


class TreeBuilder(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = Node("root", {})
        self.cur = self.root

    def handle_starttag(self, tag, attrs):
        n = Node(tag, attrs, self.cur)
        self.cur.kids.append(n)
        if tag not in VOID:
            self.cur = n

    def handle_endtag(self, tag):
        n = self.cur
        while n is not None and n.tag != tag:
            n = n.parent
        if n is not None and n.parent is not None:
            self.cur = n.parent

    def handle_data(self, d):
        self.cur.kids.append(d)


def inline_runs(node, base=None):
    """Runs for the inline content of an element: text with \\(...\\) math, <b>, muted spans, <br>."""
    base = dict(base or {})
    runs = []
    kids = []
    for k in node.kids:                      # merge adjacent text chunks so \( ... \) never straddles two
        if isinstance(k, str) and kids and isinstance(kids[-1], str):
            kids[-1] += k
        else:
            kids.append(k)
    for k in kids:
        if isinstance(k, str):
            parts = re.split(r"\\\((.*?)\\\)", k, flags=re.S)
            for j, p in enumerate(parts):
                if j % 2:
                    runs += math_runs(p, base)
                else:
                    p = re.sub(r"\s+", " ", p)
                    if p:
                        runs.append(dict(base, t=p))
        elif k.tag == "br":
            runs.append(dict(base, t="", br=1))
        else:
            b2 = dict(base)
            if k.tag in ("b", "strong"):
                b2["b"] = 1
            if "muted" in k.cls():
                b2["c"] = "555555"
            runs += inline_runs(k, b2)
    # trim
    while runs and not runs[0].get("br") and not runs[0]["t"].strip():
        runs.pop(0)
    if runs and not runs[0].get("br"):
        runs[0]["t"] = runs[0]["t"].lstrip()
    while runs and not runs[-1].get("br") and not runs[-1]["t"].strip():
        runs.pop()
    if runs and not runs[-1].get("br"):
        runs[-1]["t"] = runs[-1]["t"].rstrip()
    return runs


def plain(node):
    return "".join(k if isinstance(k, str) else plain(k) for k in node.kids)


def blocks_of(node):
    out = []
    for k in node.kids:
        if isinstance(k, str):
            for m in re.finditer(r"\$\$(.*?)\$\$", k, flags=re.S):
                out.append({"type": "eq", "tex": m.group(1).strip()})
            continue
        c = k.cls()
        if k.tag == "p":
            small = "small" in c
            out.append({"type": "p", "small": small, "runs": inline_runs(k, {"c": "555555"} if "muted" in c else {})})
        elif k.tag in ("ul", "ol"):
            small = "small" in c
            items = [inline_runs(li) for li in k.kids if not isinstance(li, str) and li.tag == "li"]
            out.append({"type": "list", "ordered": k.tag == "ol", "small": small, "items": items})
        elif k.tag == "table":
            rows = []
            for tr in [x for x in k.kids if not isinstance(x, str) and x.tag in ("tr", "tbody", "thead")]:
                trs = [tr] if tr.tag == "tr" else [x for x in tr.kids if not isinstance(x, str) and x.tag == "tr"]
                for t in trs:
                    cells = []
                    for td in [x for x in t.kids if not isinstance(x, str) and x.tag in ("td", "th")]:
                        cells.append({"runs": inline_runs(td, {"b": 1} if (td.tag == "th" or "ours" in t.cls()) else {}),
                                      "num": "n" in td.cls(), "head": td.tag == "th"})
                    rows.append(cells)
            out.append({"type": "table", "small": "small" in c, "rows": rows})
        elif k.tag == "div" and "fig" in c:
            img = [x for x in k.kids if not isinstance(x, str) and x.tag == "img"][0]
            out.append({"type": "img", "key": re.search(r"IMG:(\w+)", img.attrs["src"]).group(1)})
        elif k.tag == "div" and "algo" in c:
            lines = [{"indent": "in" in d.cls(), "runs": inline_runs(d)} for d in k.kids
                     if not isinstance(d, str) and d.tag == "div"]
            out.append({"type": "algo", "lines": lines})
        elif k.tag == "div" and "two" in c:
            cols = [d for d in k.kids if not isinstance(d, str) and d.tag == "div"]
            flex = []
            for d in cols:
                m = re.search(r"flex:\s*([\d.]+)", d.attrs.get("style", ""))
                flex.append(float(m.group(1)) if m else 1.0)
            out.append({"type": "two", "flex": flex, "cols": [blocks_of(d) for d in cols]})
    return out


def parse_slides():
    tb = TreeBuilder()
    tb.feed(open(SRC).read())
    slides = []

    def walk(n):
        for k in n.kids:
            if isinstance(k, str):
                continue
            if k.tag == "section" and "slide" in k.cls():
                slides.append(k)
            else:
                walk(k)
    walk(tb.root)
    out = []
    for s in slides:
        sec = title = None
        subs, notes = [], ""
        big = False
        for k in s.kids:
            if isinstance(k, str):
                continue
            if k.tag == "div" and "sec" in k.cls():
                sec = plain(k).strip()
            elif k.tag == "h1":
                title = inline_runs(k)
                big = "big" in k.cls()
            elif k.tag == "div" and "sub" in k.cls():
                subs.append({"muted": "muted" in k.cls(), "text": html.unescape(plain(k)).strip()})
            elif k.tag == "aside":
                notes = re.sub(r"\s+", " ", plain(k)).strip()
        out.append({"sec": sec, "title": title, "big": big, "subs": subs, "notes": notes, "blocks": blocks_of(s)})
    return out


# ------------------------------------------------------------------ display math
PREAMBLE = r"""\documentclass[10pt]{article}
\usepackage[paperwidth=40cm,paperheight=8cm,margin=1cm]{geometry}
\usepackage{amsmath,amssymb,bm}
\pagestyle{empty}
\setlength{\parindent}{0pt}
\begin{document}
"""


def render_equations(texs):
    os.makedirs(EQ_DIR, exist_ok=True)
    body = "\n\\newpage\n".join("\\[\n%s\n\\]" % t for t in texs)
    src = PREAMBLE + body + "\n\\end{document}\n"
    tf = os.path.join(EQ_DIR, "eqs.tex")
    if os.path.exists(tf) and open(tf).read() == src and all(
            os.path.exists(os.path.join(EQ_DIR, "eq%02d.png" % i)) for i in range(len(texs))):
        return [os.path.join(EQ_DIR, "eq%02d.png" % i) for i in range(len(texs))]
    open(tf, "w").write(src)
    r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "eqs.tex"], cwd=EQ_DIR,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    if r.returncode:
        sys.exit(r.stdout[-3000:])
    for f in os.listdir(EQ_DIR):
        if f.startswith("raw-"):
            os.remove(os.path.join(EQ_DIR, f))
    subprocess.run(["pdftoppm", "-r", str(EQ_DPI), "-gray", "-png", "eqs.pdf", "raw"], cwd=EQ_DIR, check=True)
    raws = sorted(f for f in os.listdir(EQ_DIR) if f.startswith("raw-"))
    assert len(raws) == len(texs), (len(raws), len(texs))
    paths = []
    for i, f in enumerate(raws):
        im = Image.open(os.path.join(EQ_DIR, f)).convert("L")
        bbox = Image.eval(im, lambda v: 255 - v).getbbox()
        pad = 12
        im = im.crop((bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad))
        # black ink on transparent background
        rgba = Image.new("RGBA", im.size, (0, 0, 0, 0))
        rgba.putalpha(Image.eval(im, lambda v: 255 - v))
        p = os.path.join(EQ_DIR, "eq%02d.png" % i)
        rgba.save(p)
        os.remove(os.path.join(EQ_DIR, f))
        paths.append(p)
    return paths


# ------------------------------------------------------------------ text measurement
def words(runs):
    """Split runs into wrap units: list of words, each a list of (text, run); '\n' forces a break."""
    toks = []
    for r in runs:
        if r.get("br"):
            toks.append(("\n", r))
            continue
        for piece in re.split(r"( )", r["t"]):
            if piece:
                toks.append((piece, r))
    ws, cur = [], []
    for t, r in toks:
        if t == " " or t == "\n":
            if cur:
                ws.append(cur)
                cur = []
            if t == "\n":
                ws.append("\n")
        else:
            cur.append((t, r))
    if cur:
        ws.append(cur)
    return ws


def wrap(runs, width, size):
    """Greedy word wrap. Returns lines, each a list of (text, run) pieces including spaces."""
    lines, line, lw = [], [], 0.0
    sp = None
    width *= 0.97
    for w in words(runs):
        if w == "\n":
            lines.append(line)
            line, lw = [], 0.0
            continue
        ww = sum(text_w(t, r, size) for t, r in w)
        spw = text_w(" ", w[0][1], size) if line else 0.0
        if line and lw + spw + ww > width:
            lines.append(line)
            line, lw, spw = [], 0.0, 0.0
        if line:
            line.append((" ", w[0][1]))
        line += w
        lw += spw + ww
    if line or not lines:
        lines.append(line)
    return lines


LS = 1.2   # line spacing multiple


def text_h(nlines, size):
    return nlines * size * LS / 72.0


def natural_w(runs, size):
    return max(sum(text_w(t, r, size) for t, r in ln) for ln in wrap(runs, 1e9, size)) / 0.97


# ------------------------------------------------------------------ layout
class Fit(Exception):
    pass


def eq_size(path, scale, maxw):
    im = Image.open(path)
    w, h = im.size[0] / EQ_DPI * scale, im.size[1] / EQ_DPI * scale
    if w > maxw:
        h, w = h * maxw / w, maxw
    return w, h


def place_blocks(blocks, x, y, w, s, eqs, ymax, flex_img=True):
    """Place blocks top-down from y within width w at font scale s. Returns (elements, y_end, n_img)."""
    body, small = 16 * s, 13.5 * s
    els = []
    imgs = []
    for bi, b in enumerate(blocks):
        if bi:
            y += GAP * s
        t = b["type"]
        if t == "p":
            size = small if b["small"] else body
            ln = wrap(b["runs"], w, size)
            h = text_h(len(ln), size)
            els.append({"kind": "text", "x": x, "y": y, "w": w, "h": h, "size": size,
                        "paras": [{"runs": b["runs"], "lines": ln}]})
            y += h
        elif t == "eq":
            ew, eh = eq_size(eqs[b["tex"]], 1.6 * s, w)
            els.append({"kind": "image", "path": eqs[b["tex"]], "x": x + (w - ew) / 2, "y": y, "w": ew, "h": eh, "eq": 1, "alt": b["tex"]})
            y += eh
        elif t == "list":
            size = small if b["small"] else body
            ind = 0.32
            paras, h = [], 0.0
            for j, it in enumerate(b["items"]):
                ln = wrap(it, w - ind, size)
                paras.append({"runs": it, "lines": ln, "bullet": "num" if b["ordered"] else "dot", "n": j + 1})
                h += text_h(len(ln), size) + (5 * s / 72.0 if j < len(b["items"]) - 1 else 0)
            els.append({"kind": "text", "x": x, "y": y, "w": w, "h": h, "size": size, "paras": paras, "indent": ind,
                        "space_after": 5 * s})
            y += h
        elif t == "algo":
            size = 15 * s
            ind = 0.45
            y += 0.06
            els.append({"kind": "rule", "x": x, "y": y, "w": w, "pt": 1.5})
            y += 0.08
            paras, h = [], 0.0
            for ln_ in b["lines"]:
                ln = wrap(ln_["runs"], w - (ind if ln_["indent"] else 0), size)
                paras.append({"runs": ln_["runs"], "lines": ln, "indent_left": ind if ln_["indent"] else 0})
                h += text_h(len(ln), size) + 4 * s / 72.0
            els.append({"kind": "text", "x": x, "y": y, "w": w, "h": h, "size": size, "paras": paras, "space_after": 4 * s})
            y += h + 0.06
            els.append({"kind": "rule", "x": x, "y": y, "w": w, "pt": 1.5})
            y += 0.04
        elif t == "table":
            size = (13 if b["small"] else 14.5) * s
            el, h = layout_table(b["rows"], x, y, w, size)
            els.append(el)
            y += h
        elif t == "img":
            imgs.append((len(els), b["key"]))
            els.append({"kind": "figure", "key": b["key"], "y": y})
        elif t == "two":
            gapc = 0.45
            tot = sum(b["flex"])
            cx = x
            yend = y
            for f, col in zip(b["flex"], b["cols"]):
                cw = (w - gapc * (len(b["cols"]) - 1)) * f / tot
                e2, ye, _ = place_blocks(col, cx, y, cw, s, eqs, ymax)
                els += e2
                yend = max(yend, ye)
                cx += cw + gapc
            y = yend
    # figures take the remaining height
    if imgs:
        free = ymax - y
        if free < 2.5:
            raise Fit("no room for figure")
        per = free / len(imgs)
        for idx, key in imgs:
            im = Image.open(FIGS[key])
            ar = im.size[0] / im.size[1]
            fh = min(per, w / ar)
            fw = fh * ar
            el = els[idx]
            el.update(kind="image", path=FIGS[key], x=x + (w - fw) / 2, w=fw, h=fh, alt=key.replace("_", " "))
            for e in els[idx + 1:]:          # everything placed after the figure moves down
                e["y"] += fh
            y += fh
    return els, y, len(imgs)


def layout_table(rows, x, y, w, size):
    ncol = max(len(r) for r in rows)
    mlr, mtb = 0.1, 0.045
    nat = [0.0] * ncol
    minw = [0.0] * ncol
    for r in rows:
        for j, c in enumerate(r):
            nat[j] = max(nat[j], natural_w(c["runs"], size) + 2 * mlr)
            mw = max([sum(text_w(t, rr, size) for t, rr in wd) for wd in words(c["runs"]) if wd != "\n"] or [0])
            minw[j] = max(minw[j], mw / 0.97 + 2 * mlr)
    if sum(nat) <= w:
        cols = nat[:]
        extra = w - sum(nat)
        if sum(nat) > 0.55 * w:     # stretch to full width
            cols = [c + extra * c / sum(nat) for c in nat]
    else:
        # shrink wide columns, never below their longest word
        cols = nat[:]
        for _ in range(60):
            over = sum(cols) - w
            if over <= 1e-3:
                break
            slack = [max(0.0, cols[j] - max(minw[j], 1.0)) for j in range(ncol)]
            tot = sum(slack)
            if tot <= 0:
                raise Fit("table too wide")
            cols = [cols[j] - over * slack[j] / tot for j in range(ncol)]
    rh, cells = [], []
    for r in rows:
        hmax, crow = 0.0, []
        for j, c in enumerate(r):
            ln = wrap(c["runs"], cols[j] - 2 * mlr, size)
            hmax = max(hmax, text_h(len(ln), size) + 2 * mtb)
            crow.append({"runs": c["runs"], "lines": ln, "num": c["num"], "head": c["head"]})
        rh.append(hmax + 0.01)
        cells.append(crow)
    tw = sum(cols)
    return {"kind": "table", "x": x, "y": y, "w": tw, "colW": cols, "rowH": rh, "size": size, "cells": cells,
            "head": [i for i, r in enumerate(rows) if r and all(c["head"] for c in r)],
            "margin": [mtb, mlr, mtb, mlr]}, sum(rh)


def layout_slide(sl, eqs, n, total):
    els = []
    if sl["big"]:
        title_runs = sl["title"]
        ln = wrap(title_runs, CW, 40)
        y = 2.3
        h = text_h(len(ln), 40)
        els.append({"kind": "text", "x": MX, "y": y, "w": CW, "h": h, "size": 40, "bold": 1,
                    "paras": [{"runs": title_runs, "lines": ln}]})
        y += h + 0.35
        for sub in sl["subs"]:
            r = [{"t": sub["text"], "c": "555555" if sub["muted"] else "222222"}]
            size = 18 if sub["muted"] else 22
            els.append({"kind": "text", "x": MX, "y": y, "w": CW, "h": text_h(1, size), "size": size,
                        "paras": [{"runs": r, "lines": wrap(r, CW, size)}]})
            y += text_h(1, size) + 0.15
        return {"els": els, "notes": sl["notes"], "scale": 1.0}
    sec = [{"t": sl["sec"].upper(), "c": "6B6B6B"}]
    els.append({"kind": "text", "x": MX, "y": 0.42, "w": CW, "h": 0.25, "size": 12, "charSpacing": 1,
                "paras": [{"runs": sec, "lines": wrap(sec, CW, 12)}]})
    tl = wrap(sl["title"], CW, 28)
    if len(tl) > 1:
        raise SystemExit("title wraps: %r" % "".join(r["t"] for r in sl["title"]))
    els.append({"kind": "text", "x": MX, "y": 0.68, "w": CW, "h": text_h(1, 28), "size": 28, "bold": 1,
                "paras": [{"runs": sl["title"], "lines": tl}]})
    num = [{"t": "%d / %d" % (n, total), "c": "8A8A8A"}]
    els.append({"kind": "text", "x": W - MX - 1.5, "y": 7.08, "w": 1.5, "h": 0.22, "size": 10, "align": "right",
                "paras": [{"runs": num, "lines": [[(num[0]["t"], num[0])]]}]})
    for s in (1.15, 1.1, 1.05, 1.0, 0.96, 0.92, 0.88):
        try:
            body, yend, nimg = place_blocks(sl["blocks"], MX, Y0, CW, s, eqs, Y1)
        except Fit:
            continue
        if yend <= Y1 + 1e-6:
            # center vertically a little when there is lots of space left
            return {"els": els + body, "notes": sl["notes"], "scale": s, "free": Y1 - yend}
    raise SystemExit("slide %d does not fit (needs %.2f in)" % (n, yend - Y0))


# ------------------------------------------------------------------ preview
PX = 110


def draw_runs_line(d, x, y, line, size, align_w=None, align=None):
    xx = x
    if align == "right":
        tot = sum(text_w(t, r, size) for t, r in line)
        xx = x + align_w - tot
    for t, r in line:
        sz = size * (0.72 if (r.get("sub") or r.get("sup")) else 1.0)
        f = font(r.get("m"), r.get("b"), r.get("i"), max(1, int(round(sz / 72 * PX))))
        dy = (0.32 if r.get("sub") else (-0.08 if r.get("sup") else 0.0)) * size / 72
        col = "#" + r.get("c", "111111")
        d.text((xx * PX, (y + dy) * PX), t, font=f, fill=col)
        xx += text_w(t, r, size)


def preview(spec_slides, path_fmt):
    os.makedirs(PREV, exist_ok=True)
    for n, sl in enumerate(spec_slides, 1):
        im = Image.new("RGB", (int(W * PX), int(H * PX)), "white")
        d = ImageDraw.Draw(im)
        for e in sl["els"]:
            k = e["kind"]
            if k == "text":
                y = e["y"]
                for p in e["paras"]:
                    left = e["x"] + p.get("indent_left", 0)
                    if "bullet" in p:
                        mark = "%d." % p["n"] if p["bullet"] == "num" else "•"
                        draw_runs_line(d, e["x"], y, [(mark, {})], e["size"])
                        left = e["x"] + e["indent"]
                    for ln in p["lines"]:
                        if e.get("bold"):
                            ln = [(t, dict(r, b=1)) for t, r in ln]
                        draw_runs_line(d, left, y, ln, e["size"], e["w"], e.get("align"))
                        y += e["size"] * LS / 72
                    y += e.get("space_after", 0) / 72
            elif k == "image":
                pic = Image.open(e["path"]).convert("RGBA")
                pic = pic.resize((max(1, int(e["w"] * PX)), max(1, int(e["h"] * PX))), Image.LANCZOS)
                im.paste(pic, (int(e["x"] * PX), int(e["y"] * PX)), pic)
            elif k == "rule":
                d.line([(e["x"] * PX, e["y"] * PX), ((e["x"] + e["w"]) * PX, e["y"] * PX)], fill="#111111", width=2)
            elif k == "table":
                y = e["y"]
                for i, (row, h) in enumerate(zip(e["cells"], e["rowH"])):
                    if i in e["head"]:
                        d.line([(e["x"] * PX, y * PX), ((e["x"] + e["w"]) * PX, y * PX)], fill="#111111", width=2)
                    x = e["x"]
                    for c, cw in zip(row, e["colW"]):
                        yy = y + e["margin"][0]
                        for ln in c["lines"]:
                            lw = sum(text_w(t, r, e["size"]) for t, r in ln)
                            xx = x + cw - e["margin"][1] - lw if c["num"] else x + e["margin"][3]
                            draw_runs_line(d, xx, yy, ln, e["size"])
                            yy += e["size"] * LS / 72
                        x += cw
                    y += h
                    col, wd = ("#111111", 2) if i in e["head"] else ("#BBBBBB", 1)
                    d.line([(e["x"] * PX, y * PX), ((e["x"] + e["w"]) * PX, y * PX)], fill=col, width=wd)
        d.rectangle([0, 0, im.size[0] - 1, im.size[1] - 1], outline="#DDDDDD")
        im.save(path_fmt % n)


# ------------------------------------------------------------------ main
def serial_runs(runs):
    out = []
    for r in runs:
        o = {"t": r["t"]}
        for k in ("b", "i", "m", "sub", "sup", "c", "br"):
            if r.get(k):
                o[k] = r[k]
        out.append(o)
    return out


def main():
    slides = parse_slides()
    texs = []

    def collect(bl):
        for b in bl:
            if b["type"] == "eq" and b["tex"] not in texs:
                texs.append(b["tex"])
            if b["type"] == "two":
                for c in b["cols"]:
                    collect(c)
    for s in slides:
        collect(s["blocks"])
    paths = render_equations(texs)
    eqs = dict(zip(texs, paths))
    spec = []
    for n, s in enumerate(slides, 1):
        L = layout_slide(s, eqs, n, len(slides))
        spec.append(L)
        print("slide %2d scale %.2f free %.2f  %s" % (n, L["scale"], L.get("free", 0),
                                                     "".join(r["t"] for r in s["title"])[:60]))
    preview(spec, os.path.join(PREV, "slide-%02d.png"))
    # json for build.js
    js = []
    for L in spec:
        els = []
        for e in L["els"]:
            e = dict(e)
            if e["kind"] == "text":
                e["paras"] = [dict({k: (serial_runs(v) if k == "runs" else v) for k, v in p.items() if k != "lines"},
                                   nlines=len(p["lines"])) for p in e["paras"]]
            if e["kind"] == "table":
                e["cells"] = [[{"runs": serial_runs(c["runs"]), "num": c["num"], "head": c["head"]} for c in row]
                              for row in e["cells"]]
            els.append(e)
        js.append({"els": els, "notes": L["notes"]})
    json.dump({"W": W, "H": H, "font": FONT, "mathFont": MATH_FONT, "LS": LS, "slides": js},
              open(os.path.join(OUT, "deck_spec.json"), "w"), ensure_ascii=False, indent=0)
    print("wrote", os.path.join(OUT, "deck_spec.json"))


if __name__ == "__main__":
    main()
