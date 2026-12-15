// Build the .pptx from build/deck_spec.json (written by layout.py).
// Usage: NODE_PATH=/tmp/katex_build/node_modules node build.js <out.pptx>
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const spec = JSON.parse(fs.readFileSync(path.join(__dirname, "build", "deck_spec.json"), "utf8"));
const out = process.argv[2];
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.author = "Runhan Huang";
pres.title = "Adaptive Diffusion Clocks for Streaming Data Assimilation";
pres.theme = { headFontFace: spec.font, bodyFontFace: spec.font };

// glyphs Times New Roman lacks
const SPECIAL = /[ℝ𝔼ℰℒ𝒩𝒪⪰⋆⊙⊤⌈⌉‖𝟙∇∂≡⋯]/u;

function runOpts(r, base) {
  const o = Object.assign({}, base);
  if (r.b) o.bold = true;
  if (r.i) o.italic = true;
  if (r.sub) o.subscript = true;
  if (r.sup) o.superscript = true;
  if (r.c) o.color = r.c;
  if (r.m) o.fontFace = SPECIAL.test(r.t) ? "Cambria Math" : spec.mathFont;
  return o;
}

// one paragraph -> array of pptxgenjs text objects; paragraph-level options on every run
function paraRuns(runs, pOpts, last) {
  const arr = [];
  runs.forEach((r) => {
    if (r.br) { if (arr.length) arr[arr.length - 1].options.breakLine = true; return; }
    arr.push({ text: r.t, options: runOpts(r, pOpts) });
  });
  if (!arr.length) arr.push({ text: "", options: Object.assign({}, pOpts) });
  if (!last) arr[arr.length - 1].options.breakLine = true;
  return arr;
}

const SIZE = (s) => Math.round(s * 2) / 2;

spec.slides.forEach((sl, si) => {
  const slide = pres.addSlide();
  slide.background = { color: "FFFFFF" };
  sl.els.forEach((e, ei) => {
    if (e.kind === "text") {
      const allBold = !!e.bold;
      const algoLike = e.paras.some((p) => p.indent_left !== undefined);
      if (algoLike) {
        // algorithm lines: one text box per line so indentation is exact
        let y = e.y;
        e.paras.forEach((p, pi) => {
          const h = p.nlines * e.size * spec.LS / 72;
          const x = e.x + (p.indent_left || 0);
          slide.addText(paraRuns(p.runs, {}, true), {
            x, y, w: e.w - (p.indent_left || 0), h: h + 0.02, margin: 0, valign: "top", isTextBox: true,
            fontFace: spec.font, fontSize: SIZE(e.size), color: "111111", lineSpacingMultiple: spec.LS, fit: "none",
            objectName: `s${si + 1}-algo-${pi}`,
          });
          y += h + (e.space_after || 0) / 72;
        });
        return;
      }
      let arr = [];
      e.paras.forEach((p, pi) => {
        const pOpts = {};
        if (allBold) pOpts.bold = true;
        if (p.bullet) {
          pOpts.bullet = p.bullet === "num" ? { type: "number", indent: Math.round(e.indent * 72) }
                                            : { code: "2022", indent: Math.round(e.indent * 72) };
        }
        if (e.space_after && pi < e.paras.length - 1) pOpts.paraSpaceAfter = Math.round(e.space_after);
        arr = arr.concat(paraRuns(p.runs, pOpts, pi === e.paras.length - 1));
      });
      const opts = {
        x: e.x, y: e.y, w: e.w, h: Math.max(e.h, 0.2) + 0.03, margin: 0, valign: "top", isTextBox: true,
        fontFace: spec.font, fontSize: SIZE(e.size), color: "111111", lineSpacingMultiple: spec.LS, fit: "none",
        align: e.align || "left", objectName: `s${si + 1}-text-${ei}`,
      };
      if (e.charSpacing) opts.charSpacing = e.charSpacing;
      slide.addText(arr, opts);
    } else if (e.kind === "image") {
      slide.addImage({ path: e.path, x: e.x, y: e.y, w: e.w, h: e.h, altText: e.alt || "",
                       objectName: `s${si + 1}-${e.eq ? "eq" : "fig"}-${ei}` });
    } else if (e.kind === "rule") {
      slide.addShape(pres.shapes.LINE, { x: e.x, y: e.y, w: e.w, h: 0, line: { color: "111111", width: e.pt },
                                         objectName: `s${si + 1}-rule-${ei}` });
    } else if (e.kind === "table") {
      const BLACK = { type: "solid", pt: 1.5, color: "111111" };
      const GRAY = { type: "solid", pt: 0.75, color: "BBBBBB" };
      const NONE = { type: "none" };
      const n = e.cells.length;
      const rows = e.cells.map((row, ri) => row.map((c) => {
        const head = e.head.includes(ri);
        const top = head ? BLACK : NONE;
        const bottom = head ? BLACK : GRAY;
        return {
          text: paraRuns(c.runs, {}, true),
          options: { align: c.num ? "right" : "left", valign: head ? "bottom" : "top", border: [top, NONE, bottom, NONE],
                     margin: e.margin, fill: { color: "FFFFFF" } },
        };
      }));
      slide.addTable(rows, { x: e.x, y: e.y, w: e.w, colW: e.colW, rowH: e.rowH, fontFace: spec.font,
                             fontSize: SIZE(e.size), color: "111111", autoPage: false, lineSpacingMultiple: spec.LS,
                             objectName: `s${si + 1}-table-${ei}` });
    }
  });
  if (sl.notes) slide.addNotes(sl.notes);
});

pres.writeFile({ fileName: out }).then((f) => console.log("wrote", f));
