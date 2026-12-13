// Draws the same shapes, text, pictures and charts that build.js puts on the PowerPoint slide onto an HTML page,
// and prints that page to PDF with Google Chrome (headless). Units are inches and points, as in pptxgenjs.
const fs = require("fs");
const os = require("os");
const path = require("path");
const { execFileSync } = require("child_process");
const { pathToFileURL } = require("url");

const CHROME = process.env.CHROME || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const FONTS = process.env.OFFICE_FONTS || "/Applications/Microsoft PowerPoint.app/Contents/Resources/DFonts";
const SCHEME = { tx1: "dk1", bg1: "lt1", tx2: "dk2", bg2: "lt2" };
const esc = (t) => String(t).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

class Page {
  constructor(slide, { w, h, theme, title, placeholders }) {
    Object.assign(this, { slide, w, h, theme, title, placeholders, html: [] });
  }
  color(c) { return "#" + (this.theme.colors[SCHEME[c] || c] || c); }
  pos(o) { return `left:${o.x}in;top:${o.y}in;width:${o.w}in;height:${o.h}in;`; }
  add(h) { this.html.push(h); }

  addShape(type, o) {
    this.slide.addShape(type, structuredClone(o));
    const ln = o.line || {};
    if (type !== "line") {
      return this.add(`<div style="${this.pos(o)}background:${this.color(o.fill.color)};border-radius:${o.rectRadius || 0}in;${ln.width ? `box-shadow:inset 0 0 0 ${ln.width}pt ${this.color(ln.color)};` : ""}"></div>`);
    }
    const a = 0.14, x1 = o.flipH ? o.w : 0, x2 = o.flipH ? 0 : o.w, y2 = o.h;
    const head = ln.endArrowType === "triangle";
    const dx = Math.sign(x2 - x1), dy = Math.sign(y2);
    const pts = [[x2, y2], [x2 - dx * a - dy * a / 2, y2 - dy * a - dx * a / 2], [x2 - dx * a + dy * a / 2, y2 - dy * a + dx * a / 2]];
    this.add(`<svg style="left:${o.x}in;top:${o.y}in;width:${o.w || 0.01}in;height:${o.h || 0.01}in;overflow:visible" viewBox="0 0 ${o.w || 0.01} ${o.h || 0.01}">`
      + `<line x1="${x1}" y1="0" x2="${x2 - (head ? dx * a * 0.8 : 0)}" y2="${y2 - (head ? dy * a * 0.8 : 0)}" stroke="${this.color(ln.color)}" stroke-width="${ln.width / 72}"${ln.dashType === "dash" ? ' stroke-dasharray=".09 .06"' : ""}/>`
      + (head ? `<polygon points="${pts.map((p) => p.join(",")).join(" ")}" fill="${this.color(ln.color)}"/>` : "") + "</svg>");
  }

  addImage(o) {
    this.slide.addImage(structuredClone(o));
    const src = o.data ? "data:" + o.data : pathToFileURL(o.path).href;
    this.add(`<img src="${src}" alt="${esc(o.altText || "")}" style="${this.pos(o)}${o.data ? "" : "image-rendering:pixelated;"}">`);
  }

  addText(t, o) {
    this.slide.addText(structuredClone(t), structuredClone(o));
    const b = o.placeholder ? { valign: "top", ...this.placeholders[o.placeholder] } : o;
    const runs = Array.isArray(t) ? t : [{ text: t, options: {} }];
    const paras = [[]];
    runs.forEach((r, i) => { paras[paras.length - 1].push(r); if (r.options && r.options.breakLine && i < runs.length - 1) paras.push([]); });
    const face = (f) => (f === "+mj-lt" ? this.theme.headFontFace : this.theme.bodyFontFace);
    const body = paras.map((p) => {
      const pick = (k) => p.map((r) => (r.options || {})[k]).find((v) => v !== undefined) ?? b[k];
      const bullet = pick("bullet");
      const inner = p.map((r) => {
        const q = { ...b, ...(r.options || {}) };
        return `<span style="font-size:${q.fontSize}pt;color:${this.color(q.color || "tx1")};font-family:'${face(q.fontFace)}';${q.bold ? "font-weight:700;" : ""}${q.italic ? "font-style:italic;" : ""}">${esc(r.text)}</span>`;
      }).join("");
      const ind = bullet ? bullet.indent || 20 : 0;
      const first = { ...b, ...(p[0].options || {}) };
      return `<p style="margin:0 0 ${pick("paraSpaceAfter") || 0}pt ${ind}pt;font-size:${first.fontSize}pt;text-align:${b.align || "left"}">${bullet ? `<i class="dot" style="margin-left:-${ind}pt;width:${ind}pt;color:${this.color(first.color || "tx1")}">•</i>` : ""}${inner}</p>`;
    }).join("");
    const v = { top: "flex-start", middle: "center", bottom: "flex-end" }[b.valign || "top"];
    this.add(`<div class="t" data-box="${esc(runs.map((r) => r.text).join("").slice(0, 40))}" style="${this.pos(b)}justify-content:${v};${b.charSpacing ? `letter-spacing:${b.charSpacing}pt;` : ""}"><div>${body}</div></div>`);
  }

  // clustered columns / bars and stacked bars, in the style set by the chart options
  addChart(type, data, o) {
    this.slide.addChart(type, structuredClone(data), structuredClone(o));
    const fs_ = (pt) => pt / 72, f = fs_(o.catAxisLabelFontSize), dl = fs_(o.dataLabelFontSize), n = data[0].labels.length, S = data.length;
    const out = [], txt = (x, y, t, a = "middle", size = f, extra = "") => out.push(`<text x="${x}" y="${y}" font-size="${size}" text-anchor="${a}" ${extra}>${esc(t)}</text>`);
    const bar = (x, y, w, h, c) => out.push(`<rect x="${x}" y="${y}" width="${Math.max(w, 0)}" height="${Math.max(h, 0)}" fill="#${c}"/>`);
    const signed = (v) => (Math.abs(v) < 0.05 ? "0.0" : (v > 0 ? "+" : "−") + Math.abs(v).toFixed(1));
    // legend
    const lw = data.map((d) => d.name.length * f * 0.5 + f * 1.9);
    let lx = (o.w - lw.reduce((a, b) => a + b, 0)) / 2;
    data.forEach((d, i) => { bar(lx, 0.16, f * 0.75, f * 0.75, o.chartColors[i]); txt(lx + f * 1.05, 0.16 + f * 0.68, d.name, "start"); lx += lw[i]; });
    const top = 0.16 + f * 1.9;
    if (o.barDir === "col") {
      const L = 0.6, B = o.h - f * 1.9, H = B - top, W = (o.w - L) / n, Y = (v) => B - (v - o.valAxisMinVal) / (o.valAxisMaxVal - o.valAxisMinVal) * H;
      for (let v = o.valAxisMinVal; v <= o.valAxisMaxVal + 1e-9; v += o.valAxisMajorUnit) {
        out.push(`<line x1="${L}" x2="${o.w}" y1="${Y(v)}" y2="${Y(v)}" stroke="#${o.valGridLine.color}" stroke-width=".014"/>`);
        txt(L - 0.1, Y(v) + f * 0.33, Math.round(v * 100) + "%", "end", fs_(o.valAxisLabelFontSize), `fill="#${o.valAxisLabelColor}"`);
      }
      const bw = W / (S + o.barGapWidthPct / 100);
      for (let i = 0; i < n; i++) {
        data.forEach((d, j) => {
          const x = L + i * W + (W - S * bw) / 2 + j * bw;
          bar(x, Y(d.values[i]), bw, B - Y(d.values[i]), o.chartColors[j]);
          txt(x + bw / 2, Y(d.values[i]) - 0.07, Math.round(d.values[i] * 100) + "%", "middle", dl);
        });
        txt(L + i * W + W / 2, B + f * 1.3, data[0].labels[i]);
      }
    } else {
      const L = Math.max(...data[0].labels.map((l) => l.length)) * f * 0.5 + 0.15, H = (o.h - top - 0.1) / n, stacked = o.barGrouping === "percentStacked";
      const lo = stacked ? 0 : o.valAxisMinVal, hi = stacked ? 1 : o.valAxisMaxVal, X = (v) => L + (v - lo) / (hi - lo) * (o.w - L - 0.1);
      const bh = H / ((stacked ? 1 : S) + o.barGapWidthPct / 100);
      for (let i = 0; i < n; i++) {
        const y0 = top + i * H + (H - (stacked ? 1 : S) * bh) / 2;
        txt(L - 0.12, top + i * H + H / 2 + f * 0.33, data[0].labels[i], "end");
        let acc = 0;
        data.forEach((d, j) => {
          const v = d.values[i];
          if (stacked) {
            bar(X(acc), y0, X(acc + v) - X(acc), bh, o.chartColors[j]);
            txt((X(acc) + X(acc + v)) / 2, y0 + bh / 2 + dl * 0.35, Math.round(v * 100) + "%", "middle", dl, `font-weight="700" fill="${j === 1 ? "#1D2433" : "#fff"}"`);
            acc += v;
          } else {
            bar(Math.min(X(0), X(v)), y0 + j * bh, Math.abs(X(v) - X(0)), bh, o.chartColors[j]);
            txt(v < -0.05 ? X(v) - 0.06 : X(Math.max(v, 0)) + 0.06, y0 + (j + 0.5) * bh + dl * 0.35, signed(v), v < -0.05 ? "end" : "start", dl);
          }
        });
      }
      if (!stacked) out.push(`<line x1="${X(0)}" x2="${X(0)}" y1="${top}" y2="${o.h - 0.1}" stroke="#8A92A0" stroke-width=".014"/>`);
    }
    this.add(`<svg role="img" aria-label="${esc(o.altText || "")}" style="${this.pos(o)}font-family:'${this.theme.bodyFontFace}';fill:#${o.catAxisLabelColor}" viewBox="0 0 ${o.w} ${o.h}">${out.join("")}</svg>`);
  }

  addNotes(t) { this.slide.addNotes(t); }

  print(pdf) {
    const font = (fam, file, w, st) => `@font-face{font-family:'${fam}';src:url('${pathToFileURL(path.join(FONTS, file)).href}');font-weight:${w};font-style:${st}}`;
    const css = [["Calibri", "Calibri.ttf", 400, "normal"], ["Calibri", "Calibrib.ttf", 700, "normal"], ["Calibri", "Calibrii.ttf", 400, "italic"], ["Cambria", "Cambria.ttc", 400, "normal"], ["Cambria", "Cambriab.ttf", 700, "normal"]].map((a) => font(...a)).join("");
    // a script marks every text box whose text is taller or wider than the box; build.js prints the list
    const check = `document.fonts.ready.then(()=>{const r=[...document.querySelectorAll('.t')].filter(e=>e.firstElementChild.scrollHeight>e.clientHeight+3||e.firstElementChild.scrollWidth>e.clientWidth+3).map(e=>e.dataset.box+' | '+(e.firstElementChild.scrollHeight/96).toFixed(2)+' > '+(e.clientHeight/96).toFixed(2));document.documentElement.dataset.over=JSON.stringify(r)})`;
    const html = `<!doctype html><html lang="en"><meta charset="utf-8"><title>${esc(this.title)}</title><style>${css}@page{size:${this.w}in ${this.h}in;margin:0}*{box-sizing:border-box}body{margin:0;position:relative;width:${this.w}in;height:${this.h - 0.01}in;overflow:hidden;-webkit-print-color-adjust:exact}body>*{position:absolute}.t{display:flex;flex-direction:column;line-height:1.2}.t span{white-space:pre-wrap}.dot{display:inline-block;font-style:normal}</style><body>${this.html.join("\n")}<script>${check}</script></body></html>`;
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "poster-"));
    const page = path.join(tmp, "poster.html");
    fs.writeFileSync(page, html);
    const run = (args) => execFileSync(CHROME, ["--headless=new", "--disable-gpu", "--no-first-run", "--allow-file-access-from-files", `--user-data-dir=${path.join(tmp, "profile")}`, "--virtual-time-budget=8000", ...args, pathToFileURL(page).href], { stdio: ["ignore", "pipe", "ignore"], maxBuffer: 1 << 28, timeout: 90000 }).toString();
    const over = JSON.parse(((run(["--dump-dom"]).match(/data-over="([^"]*)"/) || [])[1] || "[\"check did not run\"]").replace(/&quot;/g, '"').replace(/&gt;/g, ">").replace(/&amp;/g, "&"));
    console.log(over.length ? "TEXT OVERFLOW:\n  " + over.join("\n  ") : "all text fits its box");
    run([`--print-to-pdf=${pdf}`, "--no-pdf-header-footer"]);
    fs.rmSync(tmp, { recursive: true, force: true });
  }
}
module.exports = { Page };
