// Render TeX to HTML with KaTeX. stdin: JSON [[tex, displayMode], ...]; stdout: JSON [html, ...]
const katex = require("katex");
let buf = "";
process.stdin.on("data", d => (buf += d));
process.stdin.on("end", () => {
  const items = JSON.parse(buf);
  const out = items.map(([tex, display]) => katex.renderToString(tex, { displayMode: display, throwOnError: true, output: "html" }));
  process.stdout.write(JSON.stringify(out));
});
