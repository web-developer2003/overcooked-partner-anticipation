// Build the exam poster (A1 portrait): node poster/build.js
//   → poster/Partner_Anticipation_Poster.pptx (editable) and .pdf (print; drawn by print.js through Google Chrome)
// Both files come from the same calls below, so their text and numbers cannot drift apart.
// Numbers: slides/data.json, results/error_analysis.json, poster/assets/examples.json. Uses the slide deck's packages.
const path = require("path");
const fs = require("fs");
const ROOT = path.join(__dirname, "..");
const req = require("module").createRequire(path.join(ROOT, "slides", "package.json"));
const pptxgen = req("pptxgenjs");
const React = req("react");
const ReactDOMServer = req("react-dom/server");
const sharp = req("sharp");
const Fa = req("react-icons/fa");
const { Page } = require("./print.js");
const { applyTheme } = require(path.join(ROOT, "slides", "apply_theme.js"));

const OUT = path.join(__dirname, "Partner_Anticipation_Poster.pptx");
const PDF = OUT.replace(/pptx$/, "pdf");
const read = (...p) => JSON.parse(fs.readFileSync(path.join(ROOT, ...p), "utf8"));
const D = read("slides", "data.json");
const ERR = read("results", "error_analysis.json");
const EX = read("poster", "assets", "examples.json");
const SA = (f) => path.join(ROOT, "slides", "assets", f);
const PA = (f) => path.join(__dirname, "assets", f);

const THEME = {
  name: "Kitchen Pass", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: {
    dk1: "1D2433", lt1: "FFFFFF", dk2: "4A5468", lt2: "F1F3F6",
    accent1: "E4572E", accent2: "E3A21A", accent3: "2E8B57", accent4: "2A78D6",
    accent5: "B4BAC4", accent6: "7A4E9E", hlink: "E4572E", folHlink: "7A4E9E",
  },
};
const H = THEME.colors;
const MUTED = "5C6475", NAVY2 = "2A3346", TINT = "FCE9E3";

const pres = new pptxgen();
const PW = 23.386, PH = 33.11; // A1 portrait, inches
pres.defineLayout({ name: "A1", width: PW, height: PH });
pres.layout = "A1";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Rule-conditioned next-subgoal anticipation in Overcooked";
pres.author = "Jamshid Vakhobov";
pres.subject = "Computer Vision final project poster 2026-27";
const C = pres.SchemeColor;
const M = 0.9, G = 0.5, VG = 0.38, CW = PW - 2 * M, PAD = 0.35;

pres.defineSlideMaster({
  title: "POSTER", background: { color: C.background1 },
  objects: [{ placeholder: { options: { name: "title", type: "title", x: M, y: 1.2, w: 13.4, h: 2.0, fontSize: 56, bold: true, color: C.background1, valign: "top", align: "left", margin: 0 }, text: "" } }],
});

async function icon(Comp, color = "FFFFFF") {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(Comp, { color: "#" + color, size: "256" }));
  return "image/png;base64," + (await sharp(Buffer.from(svg)).png().toBuffer()).toString("base64");
}
const pts = (v) => Math.round(v * 1000) / 10;
const sgn = (v) => (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v).toFixed(1);
const ci = (a) => `[${sgn(pts(a[0]))}, ${sgn(pts(a[1]))}]`;
const p0 = (v) => Math.round(v * 100) + "%";
const acc = (k, s) => D.main[`${k}|${s}`].acc;
const nice = (g) => g.replace(/_/g, " ");
const T = D.tests;

async function main() {
  const s = new Page(pres.addSlide({ masterName: "POSTER" }), { w: PW, h: PH, theme: THEME, title: pres.title, placeholders: { title: { x: M, y: 1.2, w: 13.4, h: 2.0, fontSize: 56, bold: true, color: C.background1, fontFace: "+mj-lt" } } });
  const rect = (x, y, w, h, color, name, r = 0.12) => s.addShape(r ? pres.shapes.ROUNDED_RECTANGLE : pres.shapes.RECTANGLE,
    { x, y, w, h, ...(r ? { rectRadius: r } : {}), fill: { color }, line: { color }, objectName: name });
  const text = (t, o) => s.addText(t, { isTextBox: true, margin: 0, valign: "top", color: C.text1, fontSize: 20, ...o });
  const bullets = (items, o = {}) => items.map((t, i) => ({ text: t, options: { bullet: { indent: 20 }, paraSpaceAfter: 8, breakLine: i < items.length - 1, ...o } }));
  // a section card: icon tile + heading; returns the inner content box
  const card = async (x, y, w, h, title, Icon, { color = C.background2, tile = C.accent1, ink = C.text1 } = {}) => {
    rect(x, y, w, h, color, title + " card");
    rect(x + PAD, y + 0.32, 0.62, 0.62, tile, title + " tile", 0.09);
    s.addImage({ data: await icon(Icon), x: x + PAD + 0.15, y: y + 0.47, w: 0.32, h: 0.32, altText: title, objectName: title + " icon" });
    text(title, { x: x + PAD + 0.82, y: y + 0.3, w: w - PAD * 2 - 0.82, h: 0.66, fontSize: 29, bold: true, fontFace: "+mj-lt", valign: "middle", color: ink });
    return { x: x + PAD, y: y + 1.2, w: w - 2 * PAD, h: h - 1.2 - PAD };
  };
  const chartBase = (fs = 16) => ({
    catAxisLabelColor: H.dk1, valAxisLabelColor: H.dk2, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
    catAxisLabelFontSize: fs, valAxisLabelFontSize: fs - 1, valGridLine: { color: "D9DDE4", size: 1 }, catGridLine: { style: "none" },
    catAxisLineShow: false, valAxisLineShow: false, dataLabelFontFace: "+mn-lt", dataLabelFontSize: fs, dataLabelColor: H.dk1,
    legendFontFace: "+mn-lt", legendFontSize: fs, legendColor: H.dk1, titleFontFace: "+mn-lt", titleFontSize: fs + 2, titleColor: H.dk1,
  });

  // ------------------------------------------------------------------ header
  rect(0, 0, PW, 5.65, C.text1, "header", 0);
  text("COMPUTER VISION  ·  4-COV-10-413  ·  FINAL PROJECT 2026–27", { x: M, y: 0.65, w: 13.4, h: 0.4, fontSize: 18, bold: true, color: C.accent1, charSpacing: 2 });
  s.addText("Rule-conditioned next-subgoal anticipation in Overcooked", { placeholder: "title" });
  text("Telling a vision model the recipe rules did not help it anticipate people in kitchens it had never seen. The model ignored the rules, most likely because the pixels already reveal which kitchen it is in.",
    { x: M, y: 3.28, w: 13.2, h: 1.4, fontSize: 26, color: C.background1 });
  text([
    { text: "Jamshid Vakhobov", options: { bold: true, color: C.background1 } },
    { text: "  ·  ID 230165  ·  group CS-1  ·  individual project  ·  Lecturer: Dr. Ibragim Atadjanov" },
  ], { x: M, y: 4.88, w: 13.4, h: 0.45, fontSize: 19, color: C.accent5 });
  const iw = 7.2, ih = iw / 1.8;
  s.addImage({ path: SA("kitchen_big.png"), x: PW - M - iw, y: 0.6, w: iw, h: ih, altText: "Overcooked kitchen counter_circuit with two chefs" });
  text("counter_circuit, one of the 8 kitchens: two people cook, the model watches", { x: PW - M - iw, y: 0.6 + ih + 0.12, w: iw, h: 0.35, fontSize: 16, color: C.accent5 });

  // ------------------------------------------------------------------ row A: question | task
  let y = 6.03, h = 5.4;
  const half = (CW - G) / 2;
  let b = await card(M, y, half, h, "Question and gap", Fa.FaQuestion);
  text("Does giving a visual-history model the kitchen’s recipe rules improve next-subgoal anticipation, and does it help more in kitchens never seen in training?",
    { x: b.x, y: b.y, w: b.w, h: 1.1, fontSize: 22, italic: true });
  text([
    ...bullets([
      "Overcooked partner models read the simulator’s state and predict single moves [3, 4].",
      "Video anticipation works from pixels, but for one actor, with goals learned from labels [1, 2].",
    ]).map((r) => ({ ...r, options: { ...r.options, breakLine: true } })),
    { text: "Open: ", options: { bold: true, bullet: { indent: 20 }, paraSpaceAfter: 14 } },
    { text: "a visual model of a human partner, given known rules, in a new kitchen.", options: { breakLine: true, paraSpaceAfter: 14 } },
    { text: "Hypothesis: ", options: { bold: true, color: C.accent1 } },
    { text: "rules do not depend on the layout, so they should help most in unseen kitchens." },
  ], { x: b.x, y: b.y + 1.2, w: b.w, h: 2.65, fontSize: 19 });

  b = await card(M + half + G, y, half, h, "Task", Fa.FaEye);
  const fw = 2.12, fh = fw / 2.6, fg = 0.1;
  text("See the last 8 frames (≈ 2.4 s)", { x: b.x, y: b.y - 0.08, w: 4.7, h: 0.35, fontSize: 18, bold: true });
  for (let i = 0; i < 8; i++) {
    const fx = b.x + (i % 2) * (fw + fg), fy = b.y + 0.34 + Math.floor(i / 2) * (fh + 0.075);
    s.addImage({ path: SA(`frame_${i}.png`), x: fx, y: fy, w: fw, h: fh, altText: `model input frame t-${7 - i}` });
    rect(fx + 0.06, fy + 0.06, 0.62, 0.28, C.text1, "frame label", 0.05);
    text(i === 7 ? "t" : `t−${7 - i}`, { x: fx + 0.06, y: fy + 0.06, w: 0.62, h: 0.28, fontSize: 13, bold: true, color: C.background1, align: "center", valign: "middle" });
  }
  const rx = b.x + 2 * fw + fg + 0.25;
  text("+ recipe list", { x: rx, y: b.y - 0.08, w: 2.3, h: 0.35, fontSize: 18, bold: true });
  rect(rx, b.y + 0.34, 2.2, 1.6, C.background1, "recipe list");
  text([
    { text: "1 onion + 1 tomato ★", options: { breakLine: true } }, { text: "1 onion + 2 tomatoes", options: { breakLine: true } },
    { text: "2 onions + 1 tomato", options: { breakLine: true } }, { text: "★ bonus order", options: { color: MUTED } },
  ], { x: rx + 0.12, y: b.y + 0.46, w: 2.05, h: 1.4, fontSize: 15, paraSpaceAfter: 3 });
  text([{ text: "Here ", options: {} }, { text: "blue holds a tomato", options: { bold: true, color: C.text1 } }, { text: " and adds it to the pot 2 s later.", options: { breakLine: true, paraSpaceAfter: 7 } }, { text: "Never the simulator state or the future." }],
    { x: rx, y: b.y + 2.1, w: 2.25, h: 1.75, fontSize: 16, color: C.text2 });
  const ox = rx + 2.5, ow = b.x + b.w - ox;
  text("→ next subgoal", { x: ox, y: b.y - 0.08, w: ow, h: 0.35, fontSize: 18, bold: true });
  D.subgoals.forEach((g, i) => {
    const hot = g === "add to pot", cy = b.y + 0.34 + i * 0.445;
    rect(ox, cy, ow, 0.38, hot ? C.accent1 : C.background1, "subgoal chip", 0.06);
    text(g, { x: ox + 0.14, y: cy, w: ow - 0.2, h: 0.38, fontSize: 16, valign: "middle", bold: hot, color: hot ? C.background1 : C.text1 });
  });

  // ------------------------------------------------------------------ row B: method
  y += h + VG; h = 4.6;
  b = await card(M, y, CW, h, "Method: one backbone, two ways to use the rules", Fa.FaProjectDiagram);
  const box = (x, yy, w, hh, t, sub, hot) => {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: yy, w, h: hh, rectRadius: 0.1, fill: { color: hot ? C.accent1 : C.background1 }, line: { color: hot ? C.accent1 : "CBD1DA", width: 1.25 }, objectName: t + " box" });
    text([{ text: t, options: { bold: true, fontSize: 19, breakLine: true } }, { text: sub, options: { fontSize: 15, color: hot ? C.background1 : MUTED } }],
      { x: x + 0.1, y: yy, w: w - 0.2, h: hh, align: "center", valign: "middle", color: hot ? C.background1 : C.text1 });
  };
  const line = (x, yy, w, hh, o = {}) => s.addShape(pres.shapes.LINE, { x, y: yy, w, h: hh, line: { color: C.text2, width: 2.25, endArrowType: "triangle", ...(o.line || {}) }, ...(o.flipH ? { flipH: true } : {}), objectName: "arrow" });
  const my = b.y + 0.98, mh = 0.98, ag = 0.42;
  let x = b.x; const X = {};
  for (const [k, w, t, sub, hot] of [["in", 1.85, "8 frames", "75 × 195 px"], ["cnn", 2.5, "ResNet-18", "ImageNet weights, up to layer3"], ["gru", 2.3, "GRU", "256 units over 8 frames"], ["film", 2.4, "FiLM  (C1)", "h′ = γ ⊙ h + β", true], ["out", 2.75, "2 × 8 probabilities", "next subgoal of each chef"]]) {
    X[k] = [x, w]; box(x, my, w, mh, t, sub, hot);
    x += w; if (k !== "out") { line(x, my + mh / 2, ag, 0); x += ag; }
  }
  box(X.film[0], b.y - 0.1, X.film[1], 0.74, "Recipe set", "DeepSets encoder"); line(X.film[0] + X.film[1] / 2, b.y + 0.64, 0, 0.34);
  const ly = my + mh + 0.34, lh = 0.8;
  line(X.gru[0] + X.gru[1] / 2, my + mh, 0, 0.34);
  box(X.gru[0], ly, X.gru[1], lh, "State head", "held objects, pots"); line(X.gru[0] + X.gru[1], ly + lh / 2, ag, 0);
  box(X.film[0], ly, 3.75, lh, "Consistency loss  (C2)", "penalise impossible subgoals", true);
  const dx = X.out[0] + X.out[1] - 0.55, lx = X.film[0] + 3.75;
  line(dx, my + mh, 0, 0.34 + lh / 2, { line: { dashType: "dash", endArrowType: "none" } });
  line(lx, ly + lh / 2, dx - lx, 0, { flipH: true, line: { dashType: "dash" } });
  const tx = X.out[0] + X.out[1] + 0.55;
  text([
    { text: "Baseline: vision-only. ", options: { bold: true } }, { text: "Same network, no rules anywhere.", options: { breakLine: true, paraSpaceAfter: 9 } },
    { text: "C1 ", options: { bold: true, color: C.accent1 } }, { text: "gives the recipe list to the model as an input, through FiLM [5].", options: { breakLine: true, paraSpaceAfter: 9 } },
    { text: "C2 ", options: { bold: true, color: C.accent1 } }, { text: "uses the rules only in the training loss.", options: { breakLine: true, paraSpaceAfter: 9 } },
    { text: "Controlled: ", options: { bold: true } }, { text: "every variant trains the state head, so variants differ only in how they use the rules." },
  ], { x: tx, y: b.y - 0.1, w: b.x + b.w - tx, h: 3.4, fontSize: 19 });

  // ------------------------------------------------------------------ row C: protocol | main result
  y += h + VG; h = 5.5;
  const cl = 8.1, cr = CW - G - cl;
  b = await card(M, y, cl, h, "A fair test", Fa.FaBalanceScale);
  text([
    { text: "287 human–human games", options: { bold: true } }, { text: ", 43 pairs, 8 kitchens, 103,611 labelled chef-frames [3]" },
  ], { x: b.x, y: b.y - 0.08, w: b.w, h: 0.7, fontSize: 18 });
  const c0 = 0.95, cw = (b.w - c0) / 8;
  D.folds.forEach((f, i) => {
    const ty = b.y + 0.72 + i * 0.38;
    text(`Fold ${i}`, { x: b.x, y: ty, w: c0, h: 0.33, fontSize: 15, bold: true, valign: "middle" });
    D.folds.flat().forEach((k, j) => {
      const un = f.includes(k);
      rect(b.x + c0 + j * cw, ty, cw - 0.05, 0.33, un ? C.accent1 : C.background1, un ? "unseen kitchen" : "training kitchen", 0.04);
      text(un ? "unseen" : "train", { x: b.x + c0 + j * cw, y: ty, w: cw - 0.05, h: 0.33, fontSize: 13, bold: un, align: "center", valign: "middle", color: un ? C.background1 : MUTED });
    });
  });
  text("Columns: the 8 kitchens. Each one is unseen exactly once.", { x: b.x, y: b.y + 2.26, w: b.w, h: 0.35, fontSize: 15, color: MUTED });
  text(bullets([
    "Test players never appear in training (11 test pairs)",
    "36 training runs; main comparison 3 seeds × 4 folds",
    "Paired bootstrap over the 63 test games, 95% CI",
  ], { paraSpaceAfter: 6 }), { x: b.x, y: b.y + 2.72, w: b.w, h: 1.35, fontSize: 18 });

  b = await card(M + cl + G, y, cr, h, "Result: no gain in unseen kitchens", Fa.FaChartBar);
  const keys = ["frequency", "markov", "symbolic", "vision", "rule"];
  const names = ["Most common class", "Markov prior", "Symbolic model*", "Vision-only", "Rule-conditioned"];
  s.addChart(pres.charts.BAR, ["seen", "unseen"].map((sp) => ({ name: sp === "seen" ? "Seen kitchens" : "Unseen kitchens", labels: names, values: keys.map((k) => acc(k, sp)) })), {
    ...chartBase(15), x: b.x - 0.1, y: b.y - 0.15, w: 8.5, h: 3.68, barDir: "col", barGrouping: "clustered", barGapWidthPct: 45, chartColors: [H.accent5, H.dk1],
    valAxisMinVal: 0, valAxisMaxVal: 0.85, valAxisMajorUnit: 0.2, valAxisLabelFormatCode: "0%", showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0%",
    showLegend: true, legendPos: "t", showTitle: false, altText: "Top-1 accuracy in seen and unseen kitchens for five models",
  });
  text("Top-1 accuracy, 8 classes. *Privileged: reads the simulator state, which a camera cannot see. The Markov prior is given the chef’s true previous subgoal.",
    { x: b.x, y: b.y + 3.56, w: 8.4, h: 0.5, fontSize: 14, color: MUTED });
  const calls = [
    [sgn(pts(T.rule_vs_vision_unseen.d_acc)), `unseen kitchens, rules vs vision-only  ${ci(T.rule_vs_vision_unseen.d_acc_ci)}`, C.accent1],
    [sgn(pts(T.rule_vs_vision_seen.d_acc)), `seen kitchens, rules vs vision-only  ${ci(T.rule_vs_vision_seen.d_acc_ci)}`, C.text1],
    [`${ERR.kitchens.runs_rule_better_of_12.unseen} of 12`, "unseen runs where the rule model wins (4 folds × 3 seeds)", C.text1],
  ];
  const kx = b.x + 8.65, kw = b.x + b.w - kx;
  calls.forEach(([n, t, col], i) => {
    const ky = b.y - 0.12 + i * 1.4;
    rect(kx, ky, kw, 1.3, C.background1, "result callout");
    text([{ text: n, options: { fontSize: 32, bold: true, fontFace: "+mj-lt", color: col } }, ...(i < 2 ? [{ text: " pts", options: { fontSize: 17, color: MUTED } }] : [])], { x: kx + 0.2, y: ky + 0.06, w: kw - 0.3, h: 0.56, valign: "middle" });
    text(t, { x: kx + 0.2, y: ky + 0.63, w: kw - 0.3, h: 0.62, fontSize: 15, color: C.text2 });
  });

  // ------------------------------------------------------------------ row D: ablation | why | failures
  y += h + VG; h = 5.95;
  const w1 = 6.4, w2 = 6.1, w3 = CW - 2 * G - w1 - w2;
  b = await card(M, y, w1, h, "What gives the gain", Fa.FaSlidersH);
  const abl = [["FiLM only (C1)", "film_vs_vision"], ["Loss only (C2)", "cons_vs_vision"], ["Both (C1 + C2)", "rule_vs_vision"], ["True vs shuffled rules", "rule_vs_shuffled"]];
  s.addChart(pres.charts.BAR, ["seen", "unseen"].map((sp) => ({ name: sp === "seen" ? "Seen" : "Unseen", labels: abl.map((a) => a[0]), values: abl.map((a) => pts(T[`${a[1]}_${sp}`].d_acc)) })), {
    ...chartBase(15), x: b.x - 0.1, y: b.y - 0.15, w: b.w + 0.2, h: 3.0, barDir: "bar", catAxisOrientation: "maxMin", barGrouping: "clustered", barGapWidthPct: 45, chartColors: [H.accent5, H.dk1],
    valAxisHidden: true, valGridLine: { style: "none" }, valAxisMinVal: -1, valAxisMaxVal: 3, catAxisLabelPos: "low",
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "+0.0;−0.0;0.0", showLegend: true, legendPos: "t", altText: "Accuracy change in points for each ablation",
  });
  text([
    { text: "Points of accuracy; first three vs vision-only.", options: { color: MUTED, fontSize: 14, breakLine: true, paraSpaceAfter: 6 } },
    { text: "Wrong rules change nothing, ", options: { bold: true } }, { text: "so the model does not read its rule input. The gain in seen kitchens comes from the loss, which uses the rules only during training." },
  ], { x: b.x, y: b.y + 2.92, w: b.w, h: 1.65, fontSize: 18 });

  b = await card(M + w1 + G, y, w2, h, "Why rules are ignored", Fa.FaSearch);
  const diag = Object.values(D.diag), rng = (a, f) => `${f(Math.min(...a))}–${f(Math.max(...a))}`;
  [
    [rng(diag.map((d) => d.kitchen_probe_acc), (v) => Math.round(v * 100)) + "%", `a linear probe names the kitchen from the GRU state (chance ${rng(diag.map((d) => d.kitchen_probe_chance), (v) => Math.round(v * 100))}%)`],
    ["1 list", "of recipes per kitchen, always the same. Knowing the kitchen means knowing the recipes."],
    [rng(diag.flatMap((d) => [d.rule_tv_seen, d.rule_tv_unseen]), (v) => (v * 100).toFixed(1)) + "%", "shift in the predictions when another kitchen’s rules are swapped in"],
  ].forEach(([n, t], i) => {
    const ky = b.y - 0.1 + i * 1.56;
    text(n, { x: b.x, y: ky, w: b.w, h: 0.6, fontSize: 34, bold: true, fontFace: "+mj-lt", valign: "middle" });
    text(t, { x: b.x, y: ky + 0.62, w: b.w, h: 0.85, fontSize: 17, color: C.text2 });
  });

  b = await card(M + w1 + w2 + 2 * G, y, w3, h, "Where it fails: new layouts", Fa.FaExclamationTriangle);
  const et = (sp) => ERR.error_types[`vision|${sp}`];
  s.addChart(pres.charts.BAR, [["Correct", "correct"], ["Wrong, but possible", "possible_but_wrong"], ["Impossible with what the chef holds", "impossible"]].map(([n, k]) => ({ name: n, labels: ["Seen", "Unseen"], values: [et("seen")[k], et("unseen")[k]] })), {
    ...chartBase(15), x: b.x - 0.1, y: b.y - 0.25, w: b.w + 0.2, h: 1.8, barDir: "bar", catAxisOrientation: "maxMin", barGrouping: "percentStacked", barGapWidthPct: 30, chartColors: [H.accent3, H.accent5, H.accent1],
    valAxisHidden: true, valGridLine: { style: "none" }, showValue: true, dataLabelPosition: "ctr", dataLabelFormatCode: "0%", dataLabelFontBold: true, showLegend: true, legendPos: "t", altText: "Error types of the vision-only model in seen and unseen kitchens",
  });
  const ew = (b.w - 0.35) / 2, pw = 1.82, ph = pw / 1.6;
  EX.forEach((e, i) => {
    const ex = b.x + i * (ew + 0.35), ey = b.y + 1.66;
    s.addImage({ path: PA(`fail_${i}.png`), x: ex, y: ey, w: pw, h: ph, altText: `failure example ${i + 1}` });
    text([
      { text: i === 0 ? "Hands misread" : "Wrong target", options: { bold: true, fontSize: 17, breakLine: true } },
      { text: `Blue ${e.held === "none" ? "has empty hands" : "holds " + e.held}`, options: { breakLine: true } },
      { text: `Did: ${nice(e.unseen.true)}`, options: {} },
    ], { x: ex + pw + 0.15, y: ey, w: ew - pw - 0.15, h: ph, fontSize: 15, valign: "middle" });
    text([
      { text: `New kitchen: ${nice(e.unseen.goal)}, ${p0(e.unseen.p)}`, options: { color: C.accent1, bold: true, breakLine: true } },
      { text: `Trained on it: ${nice(e.seen.goal)}, ${p0(e.seen.p)}`, options: { color: C.accent3, bold: true } },
    ], { x: ex, y: ey + ph + 0.08, w: ew, h: 0.6, fontSize: 15 });
  });
  text([
    { text: `Pixels lose ${Math.round(pts(acc("vision", "seen") - acc("vision", "unseen")))} points on a new layout; `, options: { bold: true } },
    { text: `the state-based model loses ${Math.round(pts(acc("symbolic", "seen") - acc("symbolic", "unseen")))}. In 3 of the 8 kitchens, vision-only does worse than always guessing the most common subgoal.` },
  ], { x: b.x, y: b.y + 3.5, w: b.w, h: 0.92, fontSize: 18 });

  // ------------------------------------------------------------------ row E: conclusion
  y += h + VG; h = 2.25;
  rect(M, y, CW, h, C.text1, "conclusion band");
  const c3 = (CW - 2 * PAD - 2 * 0.6) / 3;
  [
    ["What the evidence supports", ["Hypothesis not supported, by the proposal’s own test", "The rule input goes unused, likely because it is redundant", "Reading a new layout is the bottleneck"]],
    ["Limits", ["8 kitchens, one recipe list each; synthetic, clean frames", "Ablations use one seed; 2019 → 2020 test not done", "Prediction only, no claim about better teamwork"]],
    ["Next", ["Same layout, different recipes, so rules carry new information", "Object-centric features that survive a new layout", "Add the previous subgoal, which the Markov prior exploits"]],
  ].forEach(([t, items], i) => {
    const cx = M + PAD + i * (c3 + 0.6);
    text(t, { x: cx, y: y + 0.25, w: c3, h: 0.5, fontSize: 25, bold: true, fontFace: "+mj-lt", color: C.background1 });
    text(bullets(items, { paraSpaceAfter: 5 }), { x: cx, y: y + 0.82, w: c3, h: 1.8, fontSize: 17, color: C.background2 });
  });

  // ------------------------------------------------------------------ footer
  y += h + 0.25;
  const fw2 = (CW - G) / 2;
  text([
    { text: "References  ", options: { bold: true } },
    { text: "[1] Wasim et al., MixANT, ICCV 2025.  [2] Zatsarynna & Gall, Action Anticipation with Goal Consistency, ICIP 2023.  [3] Carroll et al., On the Utility of Learning about Humans, NeurIPS 2019.  [4] Wang et al., External Agent Intention Predictor, AAMAS 2024.  [5] Perez et al., FiLM, AAAI 2018." },
  ], { x: M, y, w: fw2, h: 0.95, fontSize: 14, color: C.text2 });
  text([
    { text: "Code  ", options: { bold: true } }, { text: "github.com/web-developer2003/overcooked-partner-anticipation", options: { breakLine: true } },
    { text: "Reused  ", options: { bold: true } }, { text: "Overcooked-AI simulator and 2020 human data (MIT), ResNet-18 ImageNet weights (torchvision, BSD-3).", options: { breakLine: true } },
    { text: "AI assistance  ", options: { bold: true } }, { text: "Claude (Anthropic) helped write the code, run the experiments and prepare this poster." },
  ], { x: M + fw2 + G, y, w: fw2, h: 0.95, fontSize: 14, color: C.text2 });
  console.log("content ends at", (y + 0.95).toFixed(2), "of", PH);

  s.addNotes("Two-minute walk: (1) Question. (2) Task: 8 frames in, next subgoal out. (3) Method: same network, rules as input (C1) or in the loss (C2). (4) Fair test: unseen kitchens, unseen players. (5) Result: minus 0.5 points in unseen kitchens, interval includes zero. (6) Shuffled rules change nothing, so the model does not read them. (7) Why: the pixels already name the kitchen. (8) Failures: in a new layout 28 percent of predictions are impossible for what the chef holds. (9) Next: kitchens that share a layout but change recipes.");
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  s.print(PDF);
  console.log("wrote", OUT, "and", PDF);
}
main().catch((e) => { console.error(e); process.exit(1); });
