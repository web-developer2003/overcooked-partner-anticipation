// Build the presentation deck: node slides/build.js  →  slides/Partner_Anticipation_Presentation.pptx
// Numbers come from slides/data.json (python slides/make_assets.py), pictures from slides/assets/.
const path = require("path");
const fs = require("fs");
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const Fa = require("react-icons/fa");
const { applyTheme } = require("./apply_theme.js");

const DIR = __dirname;
const OUT = path.join(DIR, "Partner_Anticipation_Presentation.pptx");
const D = JSON.parse(fs.readFileSync(path.join(DIR, "data.json"), "utf8"));
const A = (f) => path.join(DIR, "assets", f);

const THEME = {
  name: "Kitchen Pass",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1D2433", lt1: "FFFFFF", dk2: "4A5468", lt2: "F1F3F6",
    accent1: "E4572E", accent2: "E3A21A", accent3: "2E8B57", accent4: "2A78D6",
    accent5: "B4BAC4", accent6: "7A4E9E", hlink: "E4572E", folHlink: "7A4E9E",
  },
};
const H = THEME.colors; // hex, for chart options that take hex only
const MODEL = { frequency: H.accent5, markov: H.accent2, symbolic: H.accent3, vision: H.accent4, rule: H.accent1 };
const MUTED = "6B7385";

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Rule-conditioned partner anticipation";
pres.author = "Jamshid Vakhobov";
pres.subject = "Computer Vision research project 2026-27";
const C = pres.SchemeColor;
const W = 13.333;
const M = 0.6; // side margin
const CW = W - 2 * M; // content width

// ---------------------------------------------------------------- layouts
pres.defineSlideMaster({
  title: "TITLE",
  background: { color: C.text1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.7, y: 1.95, w: 6.5, h: 1.9, fontSize: 40, bold: true, color: C.background1, valign: "top", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.7, y: 3.95, w: 6.3, h: 1.1, fontSize: 18, color: C.background2, valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.background1 },
  margin: [0.4, M, 0.6, M],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.38, w: CW, h: 0.85, fontSize: 36, bold: true, color: C.text1, valign: "middle", align: "left", margin: 0 }, text: "" } },
    { text: { text: "Rule-conditioned partner anticipation  ·  J. Vakhobov  ·  Computer Vision 2026–27", options: { x: M, y: 7.0, w: 9, h: 0.3, fontSize: 10, color: C.text2, margin: 0 } } },
  ],
  slideNumber: { x: W - M - 0.6, y: 7.0, w: 0.6, h: 0.3, fontSize: 10, color: C.text2, align: "right", margin: 0 },
});
pres.defineSlideMaster({
  title: "DARK",
  background: { color: C.text1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.38, w: CW, h: 0.85, fontSize: 36, bold: true, color: C.background1, valign: "middle", align: "left", margin: 0 }, text: "" } },
  ],
  slideNumber: { x: W - M - 0.6, y: 7.0, w: 0.6, h: 0.3, fontSize: 10, color: C.accent5, align: "right", margin: 0 },
});

// ---------------------------------------------------------------- helpers
async function iconData(Comp, color = "FFFFFF", size = 256) {
  if (!Comp) throw new Error("missing icon");
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(Comp, { color: "#" + color, size: String(size) }));
  const buf = await sharp(Buffer.from(svg)).png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}

// The deck's motif: an icon on a rounded square "kitchen tile".
async function tile(slide, Comp, x, y, color, s = 0.55, name = "icon tile") {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: s, h: s, rectRadius: 0.08, fill: { color }, line: { color }, objectName: name });
  slide.addImage({ data: await iconData(Comp), x: x + s * 0.24, y: y + s * 0.24, w: s * 0.52, h: s * 0.52, objectName: name + " icon", altText: name });
}

function card(slide, x, y, w, h, name, color = C.background2) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.1, fill: { color }, line: { color }, objectName: name });
}

function text(slide, t, opts) {
  slide.addText(t, { isTextBox: true, margin: 0, valign: "top", color: C.text1, fontSize: 14, ...opts });
}

function bullets(items, opts = {}) {
  return items.map((t, i) => ({ text: t, options: { bullet: { indent: 16 }, paraSpaceAfter: 8, breakLine: i < items.length - 1, ...opts } }));
}

function chartBase() {
  return {
    catAxisLabelColor: H.dk2, valAxisLabelColor: H.dk2,
    catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
    catAxisLabelFontSize: 12, valAxisLabelFontSize: 11,
    valGridLine: { color: "E3E6EB", size: 0.75 }, catGridLine: { style: "none" },
    catAxisLineShow: false, valAxisLineShow: false,
    dataLabelFontFace: "+mn-lt", dataLabelFontSize: 11, dataLabelColor: H.dk1,
    legendFontFace: "+mn-lt", legendFontSize: 12, legendColor: H.dk1,
    titleFontFace: "+mn-lt", titleFontSize: 14, titleColor: H.dk1,
  };
}

const pct = (v) => Math.round(v * 1000) / 10; // fraction → % with one decimal
const pts = (v) => Math.round(v * 1000) / 10; // fraction difference → percentage points
const sgn = (v) => (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v).toFixed(1);
const ci = (t) => `[${sgn(pts(t.d_acc_ci[0]))}, ${sgn(pts(t.d_acc_ci[1]))}]`;
const mainAcc = (k, s) => D.main[`${k}|${s}`].acc;
const T = D.tests;
{ // the seen-vs-unseen gap test has its own field names; give it the same shape as the paired tests
  const g = T.rule_gain_unseen_vs_seen;
  T.rule_gain_unseen_vs_seen = { d_acc: g.gain_unseen_minus_seen, d_acc_ci: g.ci };
}
const diag = Object.values(D.diag);
const NICE = { asym_adv: "Asymmetric advantages", marsh_coord: "Marshmallow coordination", counter_circ: "Counter circuit",
  marsh: "Marshmallow", cramped_corr: "Cramped corridor", inv_marsh: "Inverse marshmallow", soup_coord: "Soup coordination", ysnp: "You shall not pass" };
const range = (xs, f = (v) => v) => `${f(Math.min(...xs))}–${f(Math.max(...xs))}`;

async function main() {
  // ============================================================ 1. title
  pres.addSection({ title: "Introduction" });
  let s = pres.addSlide({ masterName: "TITLE", sectionTitle: "Introduction" });
  text(s, "COMPUTER VISION  ·  RESEARCH PROJECT", { x: 0.7, y: 1.45, w: 6.3, h: 0.35, fontSize: 12, bold: true, color: C.accent1, charSpacing: 2 });
  s.addText("Rule-conditioned partner anticipation", { placeholder: "title" });
  s.addText("Predicting a human teammate’s next subgoal from visual history in Overcooked-AI", { placeholder: "body" });
  text(s, [
    { text: "Jamshid Vakhobov  ·  ID 230165  ·  group CS-1", options: { breakLine: true } },
    { text: "Lecturer: Ibragim Atadjanov  ·  December 2026" },
  ], { x: 0.7, y: 5.75, w: 6.3, h: 0.8, fontSize: 14, color: C.accent5, paraSpaceAfter: 4 });
  card(s, 7.45, 1.55, 5.4, 3.33, "kitchen frame", "2A3346");
  s.addImage({ path: A("kitchen_big.png"), x: 7.6, y: 1.7, w: 5.1, h: 5.1 / 1.8, altText: "Overcooked kitchen counter_circuit with two chefs" });
  text(s, "counter_circuit, one of the 8 kitchens, as the built-in StateVisualizer draws it", { x: 7.45, y: 5.05, w: 5.4, h: 0.5, fontSize: 11, color: C.accent5 });
  s.addNotes("This project asks whether a vision model that anticipates what a human teammate will do next gets better when it is told the kitchen's recipe rules — especially in kitchens it has never seen. The setting is Overcooked-AI: a two-player cooking game with real recordings of people playing together.");

  // ============================================================ 2. task
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Introduction" });
  s.addText("Anticipate the partner’s next step", { placeholder: "title" });
  text(s, "Input: the last 8 rendered frames (≈ 2.4 s)", { x: M, y: 1.45, w: 5.6, h: 0.35, fontSize: 15, bold: true });
  const fw = 2.72, fh = fw / 2.6, fg = 0.14;
  for (let i = 0; i < 8; i++) {
    const x = M + (i % 2) * (fw + fg), y = 1.95 + Math.floor(i / 2) * (fh + fg);
    s.addImage({ path: A(`frame_${i}.png`), x, y, w: fw, h: fh, altText: `model input frame t-${7 - i}` });
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: x + 0.07, y: y + 0.07, w: 0.52, h: 0.26, rectRadius: 0.05, fill: { color: C.text1 }, line: { color: C.text1 }, objectName: "frame label" });
    text(s, i === 7 ? "t" : `t−${7 - i}`, { x: x + 0.07, y: y + 0.07, w: 0.52, h: 0.26, fontSize: 10, bold: true, color: C.background1, align: "center", valign: "middle" });
  }
  // recipe card
  card(s, 6.45, 1.95, 2.6, 2.1, "recipe card");
  text(s, [
    { text: "+ the recipe list", options: { bold: true, fontSize: 15, breakLine: true } },
    { text: "known before the game", options: { fontSize: 12, color: MUTED, breakLine: true } },
    { text: " ", options: { fontSize: 6, breakLine: true } },
    { text: "1 onion + 1 tomato ★", options: { breakLine: true } },
    { text: "1 onion + 2 tomatoes", options: { breakLine: true } },
    { text: "2 onions + 1 tomato", options: { breakLine: true } },
    { text: "★ bonus order", options: { fontSize: 11, color: MUTED } },
  ], { x: 6.65, y: 2.12, w: 2.25, h: 2.25, fontSize: 13, paraSpaceAfter: 3 });
  s.addShape(pres.shapes.RIGHT_ARROW, { x: 9.3, y: 3.05, w: 0.55, h: 0.4, fill: { color: C.accent1 }, line: { color: C.accent1 }, objectName: "arrow to output" });
  text(s, "The model never sees the simulator state or anything after t.", { x: 6.45, y: 4.35, w: 2.6, h: 1.0, fontSize: 13, color: MUTED });
  // outputs
  text(s, "Output: next subgoal", { x: 10.1, y: 1.45, w: 2.65, h: 0.35, fontSize: 15, bold: true });
  D.subgoals.forEach((g, i) => {
    const y = 1.95 + i * 0.56;
    const hot = g === "add to pot";
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 10.1, y, w: 2.63, h: 0.44, rectRadius: 0.06, fill: { color: hot ? C.accent1 : C.background2 }, line: { color: hot ? C.accent1 : C.background2 }, objectName: "subgoal chip" });
    text(s, g, { x: 10.25, y, w: 2.4, h: 0.44, fontSize: 14, valign: "middle", bold: hot, color: hot ? C.background1 : C.text1 });
  });
  text(s, "A probability for each of the 8 subgoals, for both chefs, at every frame", { x: 10.1, y: 6.45, w: 2.65, h: 0.5, fontSize: 11, color: MUTED });
  s.addNotes("The model sees exactly what a camera above the kitchen would see: the last 8 rendered frames, one every second game step, so about 2.4 seconds of history. The rule-conditioned version also gets the kitchen's recipe list, which is known before the game starts. It outputs, for each chef, a probability over 8 subgoals such as fetch onion, add to pot or serve. It never sees the simulator state or the future. In the frames shown, the blue chef has just picked up a tomato and adds it to the pot about 2 seconds after the last frame, so the highlighted answer is add to pot.");

  // ============================================================ 3. question
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Introduction" });
  s.addText("Do known rules help in new kitchens?", { placeholder: "title" });
  text(s, "Does conditioning a visual-history model on the kitchen’s recipe rules improve next-subgoal anticipation, and is the gain larger in kitchens never seen in training?",
    { x: M, y: 1.5, w: CW, h: 1.0, fontSize: 21, italic: true, color: C.text1 });
  text(s, [
    { text: "Hypothesis: ", options: { bold: true } },
    { text: "recipe rules do not depend on the layout, so they should help most where layout-specific habits fail: in unseen kitchens." },
  ], { x: M, y: 2.75, w: CW, h: 0.7, fontSize: 16, color: C.text2 });
  const crit = [
    { t: "Support if", Icon: Fa.FaCheck, col: C.accent3, items: ["Rule model beats vision-only in unseen kitchens, beyond seed and fold noise", "Its gain is larger in unseen than in seen kitchens", "Shuffled rules remove the gain"] },
    { t: "Against if", Icon: Fa.FaTimes, col: C.accent1, items: ["No gain in unseen kitchens", "Equal gains in seen and unseen kitchens", "No drop with shuffled rules: the rules are not used"] },
  ];
  for (let i = 0; i < 2; i++) {
    const x = M + i * (5.9 + 0.33), c = crit[i];
    card(s, x, 3.75, 5.9, 2.75, c.t + " card");
    await tile(s, c.Icon, x + 0.3, 4.0, c.col, 0.55, c.t);
    text(s, c.t, { x: x + 1.05, y: 4.0, w: 4.5, h: 0.55, fontSize: 20, bold: true, valign: "middle" });
    text(s, bullets(c.items), { x: x + 0.3, y: 4.8, w: 5.35, h: 1.6, fontSize: 15 });
  }
  text(s, "Decision criterion as written in the proposal", { x: M, y: 6.6, w: CW, h: 0.3, fontSize: 11, color: MUTED });
  s.addNotes("This is the research question from the proposal. The hypothesis was that rules are layout-independent knowledge, so they should matter most exactly where a vision model's layout-specific habits break: in kitchens it has never seen. The proposal also fixed what would count as evidence for or against, including a shuffled-rules control that tells us whether the model reads the rules at all.");

  // ============================================================ 4. data
  pres.addSection({ title: "Method" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Method" });
  s.addText("Real human play, labelled from events", { placeholder: "title" });
  const stats = [
    [D.counts.games.toLocaleString("en-US"), "recorded games", Fa.FaGamepad],
    [String(D.counts.pairs), "pairs of players", Fa.FaUserFriends],
    [String(D.counts.kitchens), "kitchen layouts", Fa.FaBorderAll],
    [D.counts.chef_frames.toLocaleString("en-US"), "labelled chef-frames", Fa.FaTags],
  ];
  for (let i = 0; i < 4; i++) {
    const x = M + (i % 2) * 2.95, y = 1.5 + Math.floor(i / 2) * 1.6;
    card(s, x, y, 2.8, 1.45, "stat card");
    await tile(s, stats[i][2], x + 0.25, y + 0.25, C.text2, 0.45, stats[i][1]);
    text(s, stats[i][0], { x: x + 0.85, y: y + 0.18, w: 1.85, h: 0.65, fontSize: 30, bold: true, fontFace: "+mj-lt", valign: "middle" });
    text(s, stats[i][1], { x: x + 0.25, y: y + 0.88, w: 2.4, h: 0.4, fontSize: 13, color: MUTED });
  }
  text(s, bullets([
    "Overcooked-AI 2020 human–human data, onion and tomato recipes",
    "Rendered with the game’s own visualiser at native 15\u00A0px tiles: 75\u00A0×\u00A0195\u00A0px, every 2nd step",
    "Label = the chef’s next interaction event, with how many steps ahead it happens",
  ]), { x: M, y: 4.85, w: 5.75, h: 1.9, fontSize: 14 });
  const order = D.balance.map((v, i) => [D.subgoals[i], v]).sort((a, b) => b[1] - a[1]);
  s.addChart(pres.charts.BAR, [{ name: "Share of labels", labels: order.map((o) => o[0]), values: order.map((o) => o[1]) }], {
    ...chartBase(), x: 6.85, y: 1.45, w: 5.9, h: 5.3, barDir: "bar", catAxisOrientation: "maxMin",
    valAxisHidden: true, valGridLine: { style: "none" }, chartColors: [H.dk2], barGapWidthPct: 45,
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0%", showLegend: false,
    showTitle: true, title: "Next-subgoal classes (share of labels)", catAxisLabelFontSize: 13,
  });
  s.addNotes("The data are the Overcooked-AI 2020 human–human games: 287 games by 43 pairs of people in 8 kitchens. I render every second state with the game's own visualiser, so the frames look exactly like the game. Labels come from interaction events: for each chef and frame, the label is the next thing that chef actually does, and we also keep how far ahead it happens. Adding ingredients to the pot is the most common subgoal; the most frequent class alone gives about 20 percent.");

  // ============================================================ 5. model
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Method" });
  s.addText("One backbone, two ways to use the rules", { placeholder: "title" });
  const box = (x, y, w, h, title, sub, name, hot = false) => {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.1, fill: { color: hot ? C.accent1 : C.background2 }, line: { color: hot ? C.accent1 : "D5DAE1", width: 1 }, objectName: name });
    text(s, [
      { text: title, options: { bold: true, fontSize: 15, breakLine: true } },
      { text: sub, options: { fontSize: 12, color: hot ? C.background1 : MUTED } },
    ], { x: x + 0.1, y, w: w - 0.2, h, align: "center", valign: "middle", color: hot ? C.background1 : C.text1 });
  };
  const arrow = (x, y, w, h, name) => s.addShape(pres.shapes.LINE, { x, y, w, h, line: { color: C.text2, width: 1.75, endArrowType: "triangle" }, objectName: name });
  const rowY = 2.75, rowH = 1.15;
  box(0.6, rowY, 1.75, rowH, "8 frames", "75 × 195 px each", "frames box");
  arrow(2.35, rowY + rowH / 2, 0.4, 0, "arrow");
  box(2.75, rowY, 2.25, rowH, "ResNet-18", "ImageNet weights, up to layer3", "cnn box");
  arrow(5.0, rowY + rowH / 2, 0.4, 0, "arrow");
  box(5.4, rowY, 1.9, rowH, "GRU", "256 units over the 8 frames", "gru box");
  arrow(7.3, rowY + rowH / 2, 0.4, 0, "arrow");
  box(7.7, rowY, 1.9, rowH, "FiLM  (C1)", "γ ⊙ h + β", "film box", true);
  arrow(9.6, rowY + rowH / 2, 0.4, 0, "arrow");
  box(10.0, rowY, 2.73, rowH, "2 × 8 probabilities", "next subgoal of each chef", "output box");
  // recipe encoder above FiLM
  box(7.7, 1.45, 1.9, 0.9, "Recipe set", "DeepSets encoder", "recipe box");
  arrow(8.65, 2.35, 0, 0.4, "arrow");
  // state head + consistency loss below
  arrow(6.35, rowY + rowH, 0, 0.55, "arrow");
  box(5.4, 4.45, 1.9, 1.05, "State head", "held objects, pots", "state head box");
  arrow(7.3, 4.975, 0.4, 0, "arrow");
  box(7.7, 4.45, 3.2, 1.05, "Consistency loss  (C2)", "penalise subgoals the rules make impossible", "loss box", true);
  s.addShape(pres.shapes.LINE, { x: 11.37, y: rowY + rowH, w: 0, h: 1.0, line: { color: C.text2, width: 1.75, dashType: "dash" }, objectName: "probs to loss" });
  s.addShape(pres.shapes.LINE, { x: 10.9, y: 4.9, w: 0.47, h: 0, flipH: true, line: { color: C.text2, width: 1.75, dashType: "dash", endArrowType: "triangle" }, objectName: "probs to loss" });
  text(s, [
    { text: "Four variants: ", options: { bold: true } },
    { text: "vision-only (neither)  ·  FiLM only (C1)  ·  consistency only (C2)  ·  rule-conditioned (C1 + C2)" },
  ], { x: M, y: 5.85, w: CW, h: 0.4, fontSize: 15 });
  text(s, "Every variant trains the state head, so they differ only in how the rules are used.", { x: M, y: 6.3, w: CW, h: 0.4, fontSize: 13, color: MUTED });
  s.addNotes("All variants share the same backbone: ResNet-18 with ImageNet weights, cut after layer3 so each kitchen tile is one feature cell, then a GRU over the 8 frames. Contribution C1: the recipe set is encoded with a DeepSets encoder and modulates the GRU state through FiLM. Contribution C2: a state head reads held objects and pot contents from the pixels; together with the rules this marks which subgoals are impossible, and the consistency loss penalises probability on them. The state head is trained in every variant, so the comparison isolates the rules.");

  // ============================================================ 6. protocol
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Method" });
  s.addText("Tested on kitchens never seen in training", { placeholder: "title" });
  const ks = D.folds.flat();
  const head = [{ text: "", options: { fill: { color: C.background1 } } }].concat(ks.map((k) => ({ text: NICE[k], options: { bold: true, color: C.text1, fill: { color: C.background1 }, fontSize: 10, valign: "bottom" } })));
  const rows = [head];
  D.folds.forEach((f, i) => {
    rows.push([{ text: `Fold ${i}`, options: { bold: true, color: C.text1, fill: { color: C.background1 }, align: "left" } }].concat(
      ks.map((k) => f.includes(k)
        ? { text: "unseen", options: { fill: { color: C.accent1 }, color: C.background1, bold: true } }
        : { text: "train", options: { fill: { color: C.background2 }, color: MUTED } })));
  });
  s.addTable(rows, { x: M, y: 1.5, w: 8.1, colW: [0.74].concat(Array(8).fill(0.92)), rowH: [0.72, 0.48, 0.48, 0.48, 0.48], fontSize: 12, align: "center", valign: "middle", border: { type: "solid", color: "FFFFFF", pt: 3 }, margin: 0.02 });
  const prot = [
    [Fa.FaUsers, "Pair-disjoint", "11 test pairs and 4 validation pairs never appear in training"],
    [Fa.FaLayerGroup, "36 training runs", "Main comparison: 3 seeds × 4 folds. Ablations: 1 seed × 4 folds"],
    [Fa.FaEquals, "Paired tests", "Every difference is bootstrapped over the 63 test games"],
  ];
  for (let i = 0; i < 3; i++) {
    const y = 4.5 + i * 0.75;
    await tile(s, prot[i][0], M, y, C.text2, 0.5, prot[i][1]);
    text(s, [
      { text: prot[i][1] + "  ", options: { bold: true } },
      { text: prot[i][2], options: { color: C.text2 } },
    ], { x: M + 0.7, y, w: 7.4, h: 0.5, fontSize: 15, valign: "middle" });
  }
  card(s, 9.15, 1.5, 3.58, 5.2, "baselines card");
  text(s, "Baselines", { x: 9.4, y: 1.7, w: 3.1, h: 0.45, fontSize: 18, bold: true });
  text(s, [
    { text: "Frequency prior", options: { bold: true, breakLine: true } },
    { text: "always the most common subgoal", options: { color: MUTED, fontSize: 13, breakLine: true } },
    { text: " ", options: { fontSize: 8, breakLine: true } },
    { text: "Markov prior", options: { bold: true, breakLine: true } },
    { text: "next subgoal given the previous one", options: { color: MUTED, fontSize: 13, breakLine: true } },
    { text: " ", options: { fontSize: 8, breakLine: true } },
    { text: "Symbolic BC (privileged)", options: { bold: true, breakLine: true } },
    { text: "reads 96 features of the simulator state, which a camera cannot see", options: { color: MUTED, fontSize: 13, breakLine: true } },
    { text: " ", options: { fontSize: 8, breakLine: true } },
    { text: "Metrics", options: { bold: true, breakLine: true } },
    { text: "top-1 accuracy, macro-F1, NLL, calibration error, lead-time curves", options: { color: MUTED, fontSize: 13 } },
  ], { x: 9.4, y: 2.25, w: 3.15, h: 4.3, fontSize: 15 });
  s.addNotes("To test unseen kitchens I hold out two kitchens at a time: four folds, so every kitchen is unseen exactly once. Within the kitchens used for training, splits are also pair-disjoint: the test players never appear in training. The main comparison uses three seeds per fold, as proposed. All differences are paired bootstraps over test games. Baselines go from a frequency prior to a privileged symbolic model that reads the simulator state directly.");

  // ============================================================ 7. main result
  pres.addSection({ title: "Results" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
  s.addText("Rules don’t help in unseen kitchens", { placeholder: "title" });
  const keys = ["frequency", "markov", "symbolic", "vision", "rule"];
  const kname = ["Frequency prior", "Markov prior", "Symbolic BC (privileged)", "Vision-only", "Rule-conditioned"];
  s.addChart(pres.charts.BAR, [
    { name: "Seen kitchens", labels: kname, values: keys.map((k) => mainAcc(k, "seen")) },
    { name: "Unseen kitchens", labels: kname, values: keys.map((k) => mainAcc(k, "unseen")) },
  ], {
    ...chartBase(), x: M, y: 1.45, w: 7.9, h: 5.3, barDir: "col", barGrouping: "clustered", barGapWidthPct: 60,
    chartColors: [H.accent5, H.dk1], valAxisMinVal: 0, valAxisMaxVal: 1, valAxisMajorUnit: 0.2, valAxisLabelFormatCode: "0%",
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0%", dataLabelFontSize: 11,
    showLegend: true, legendPos: "t", showTitle: true, title: "Top-1 accuracy, 8 classes (mean over folds × seeds)",
  });
  const call = [
    [sgn(pts(T.rule_vs_vision_seen.d_acc)), "pts", `Rule − vision, seen kitchens  ${ci(T.rule_vs_vision_seen)}`, C.text1],
    [sgn(pts(T.rule_vs_vision_unseen.d_acc)), "pts", `Rule − vision, unseen kitchens  ${ci(T.rule_vs_vision_unseen)}`, C.accent1],
    [sgn(pts(T.rule_gain_unseen_vs_seen.d_acc)), "pts", `Unseen gain − seen gain  ${ci(T.rule_gain_unseen_vs_seen)}: larger on seen, the opposite of the hypothesis`, C.accent1],
  ];
  for (let i = 0; i < 3; i++) {
    const y = 1.5 + i * 1.75;
    card(s, 8.9, y, 3.83, 1.6, "result callout");
    text(s, [
      { text: call[i][0], options: { fontSize: 36, bold: true, fontFace: "+mj-lt", color: call[i][3] } },
      { text: " " + call[i][1], options: { fontSize: 16, color: MUTED } },
    ], { x: 9.15, y: y + 0.12, w: 3.4, h: 0.65, valign: "middle" });
    text(s, call[i][2], { x: 9.15, y: y + 0.8, w: 3.4, h: 0.72, fontSize: 12, color: C.text2 });
  }
  s.addNotes(`Main result. In seen kitchens the rule-conditioned model is a little better than vision-only: ${pct(mainAcc("rule", "seen"))} versus ${pct(mainAcc("vision", "seen"))} percent. In unseen kitchens both drop to about 35 percent and the rule model is not better: minus half a point, with a confidence interval that includes zero. The gain is significantly larger on seen kitchens, which is the opposite of the hypothesis. Note the Markov prior: it stays at 60 percent in every kitchen, while both pixel models fall far below it in unseen kitchens.`);

  // ============================================================ 8. ablations
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
  s.addText("The gain comes from the loss, not the rules", { placeholder: "title" });
  const abl = [
    ["FiLM only (C1)", "film_vs_vision"], ["Consistency only (C2)", "cons_vs_vision"],
    ["FiLM + consistency", "rule_vs_vision"], ["Correct vs shuffled rules", "rule_vs_shuffled"],
  ];
  s.addChart(pres.charts.BAR, [
    { name: "Seen kitchens", labels: abl.map((a) => a[0]), values: abl.map((a) => pts(T[a[1] + "_seen"].d_acc)) },
    { name: "Unseen kitchens", labels: abl.map((a) => a[0]), values: abl.map((a) => pts(T[a[1] + "_unseen"].d_acc)) },
  ], {
    ...chartBase(), x: M, y: 1.45, w: 7.6, h: 5.3, barDir: "col", barGrouping: "clustered", barGapWidthPct: 60,
    chartColors: [H.accent5, H.dk1], valAxisMinVal: -1, valAxisMaxVal: 3, valAxisMajorUnit: 1, valAxisLabelFormatCode: "+0;-0;0",
    showValue: false, showLegend: true, legendPos: "t",
    showTitle: true, title: "Accuracy difference vs vision-only (percentage points)",
  });
  card(s, 8.6, 1.5, 4.13, 5.2, "ablation takeaways");
  const take = [
    ["FiLM alone: no change", `${sgn(pts(T.film_vs_vision_seen.d_acc))} pts seen, ${sgn(pts(T.film_vs_vision_unseen.d_acc))} unseen`],
    ["Consistency loss alone: the seen gain", `${sgn(pts(T.cons_vs_vision_seen.d_acc))} pts seen ${ci(T.cons_vs_vision_seen)}`],
    ["Shuffled rules: no effect", `${sgn(pts(T.rule_vs_shuffled_seen.d_acc))} pts seen, ${sgn(pts(T.rule_vs_shuffled_unseen.d_acc))} unseen, so the rule input is not used`],
    ["History helps", `8 frames beat 1 frame by ${sgn(pts(T.rule_T8_vs_T1_seen.d_acc))} pts in seen kitchens`],
  ];
  text(s, take.flatMap((t, i) => [
    { text: t[0], options: { bold: true, fontSize: 17, breakLine: true } },
    { text: t[1], options: { fontSize: 14, color: C.text2, breakLine: i < take.length - 1, paraSpaceAfter: 16 } },
  ]), { x: 8.85, y: 1.75, w: 3.65, h: 4.2 });
  text(s, "Ablations: seed 0, 4 folds. Paired bootstrap over test games.", { x: 8.85, y: 6.05, w: 3.65, h: 0.5, fontSize: 11, color: MUTED });
  s.addNotes("The ablations show where the small seen-kitchen gain comes from. FiLM alone, the part that actually reads the rules, changes nothing. The consistency loss alone gives the whole gain, about two points — it is extra supervision during training, not rule use at test time. And shuffling the rules, giving each kitchen the wrong recipe list, changes accuracy by less than a tenth of a point. So the model does not use the rule input.");

  // ============================================================ 9. why
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
  s.addText("The model reads the kitchen from pixels", { placeholder: "title" });
  const probe = diag.map((d) => d.kitchen_probe_acc), chance = diag.map((d) => d.kitchen_probe_chance);
  const tv = diag.flatMap((d) => [d.rule_tv_seen, d.rule_tv_unseen]);
  const why = [
    [Fa.FaEye, range(probe, (v) => Math.round(v * 100)) + "%", `of frames: a linear probe names the kitchen from the vision model’s GRU state (chance ${range(chance, (v) => Math.round(v * 100))}%)`],
    [Fa.FaRandom, range(tv, (v) => (v * 100).toFixed(1)) + "%", "change in the predicted distribution when another kitchen’s rules are swapped in"],
    [Fa.FaBorderAll, "1 list", "of recipes per kitchen, always the same (8 kitchens, 7 different lists), so knowing the kitchen means knowing the recipes"],
  ];
  for (let i = 0; i < 3; i++) {
    const x = M + i * (3.9 + 0.2);
    card(s, x, 1.5, 3.9, 3.0, "why card");
    await tile(s, why[i][0], x + 0.3, 1.8, C.accent1, 0.55, "why icon");
    text(s, why[i][1], { x: x + 0.3, y: 2.5, w: 3.4, h: 0.8, fontSize: 40, bold: true, fontFace: "+mj-lt", valign: "middle" });
    text(s, why[i][2], { x: x + 0.3, y: 3.35, w: 3.35, h: 1.05, fontSize: 13, color: C.text2 });
  }
  text(s, [
    { text: "So in training the recipe list is redundant: ", options: { bold: true } },
    { text: "the pixels already identify the kitchen, and with it the recipes. Most likely that is why the network learns to ignore the rules, and in a new kitchen it has nothing it learned to use them for." },
  ], { x: M, y: 4.85, w: CW, h: 0.9, fontSize: 16 });
  card(s, M, 5.9, CW, 0.75, "test callout", "FCE9E3");
  text(s, [
    { text: "What would test the rule pathway: ", options: { bold: true, color: C.accent1 } },
    { text: "training kitchens that share a layout but differ in recipes, so the rules carry information the image does not." },
  ], { x: M + 0.25, y: 5.9, w: CW - 0.5, h: 0.75, fontSize: 15, valign: "middle" });
  s.addNotes("Why are the rules ignored? Three diagnostics. A linear probe on the vision model's hidden state names the kitchen 93 to 98 percent of the time, so the network knows where it is from the pixels. Swapping in another kitchen's rules moves the predictions by about one percent. And in this dataset each layout has exactly one recipe list, so the rules carry no information the image does not already give. A proper test would need kitchens that share a layout but change recipes.");

  // ============================================================ 10. bottleneck
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
  s.addText("New layouts are the real bottleneck", { placeholder: "title" });
  const full = Object.keys(D.kitchens).sort((a, b) => ks.indexOf(D.kitchens[a]) - ks.indexOf(D.kitchens[b]));
  const pk = (m) => full.map((k) => D.per_kitchen[`${m}|${k}`]);
  s.addChart(pres.charts.BAR, [
    { name: "Symbolic BC (privileged)", labels: ks.map((k) => NICE[k]), values: pk("symbolic") },
    { name: "Vision-only", labels: ks.map((k) => NICE[k]), values: pk("vision") },
    { name: "Rule-conditioned", labels: ks.map((k) => NICE[k]), values: pk("rule") },
  ], {
    ...chartBase(), x: M, y: 1.45, w: 8.4, h: 5.3, barDir: "col", barGrouping: "clustered", barGapWidthPct: 50,
    chartColors: [MODEL.symbolic, MODEL.vision, MODEL.rule], valAxisMinVal: 0, valAxisMaxVal: 0.8, valAxisMajorUnit: 0.2, valAxisLabelFormatCode: "0%",
    catAxisLabelFontSize: 11, showLegend: true, legendPos: "t", showTitle: true, title: "Accuracy on each kitchen when it is held out",
  });
  const gap = (k) => pts(mainAcc(k, "seen") - mainAcc(k, "unseen"));
  const bn = [
    ["−" + Math.round(gap("vision")) + " pts", "vision-only, seen → unseen kitchens", MODEL.vision],
    ["−" + Math.round(gap("symbolic")) + " pts", "symbolic model (reads the simulator state), seen → unseen", MODEL.symbolic],
    [Math.round(pct(mainAcc("markov", "unseen"))) + "%", "Markov prior, in seen and unseen kitchens alike. Pixel models fall below it when the layout is new.", MODEL.markov],
  ];
  for (let i = 0; i < 3; i++) {
    const y = 1.5 + i * 1.75;
    card(s, 9.3, y, 3.43, 1.6, "bottleneck callout");
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 9.55, y: y + 0.3, w: 0.22, h: 0.22, rectRadius: 0.04, fill: { color: bn[i][2] }, line: { color: bn[i][2] }, objectName: "series key" });
    text(s, bn[i][0], { x: 9.9, y: y + 0.12, w: 2.7, h: 0.6, fontSize: 32, bold: true, fontFace: "+mj-lt", valign: "middle" });
    text(s, bn[i][1], { x: 9.55, y: y + 0.8, w: 3.0, h: 0.72, fontSize: 12, color: C.text2 });
  }
  s.addNotes("The bigger story is generalisation to new layouts. The pixel models lose about 31 points going from seen to unseen kitchens; the symbolic model, which reads the state directly, loses only 16. In three kitchens (you_shall_not_pass, cramped_corridor and counter_circuit) vision-only does worse than always guessing the most common subgoal of that kitchen. Rule conditioning does not address this: the hard part is reading a new layout from pixels.");

  // ============================================================ 10b. failure cases
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
  s.addText("In a new kitchen it misreads the chefs", { placeholder: "title" });
  const E = JSON.parse(fs.readFileSync(path.join(DIR, "..", "results", "error_analysis.json"), "utf8")).error_types;
  const split = ["Seen kitchens", "Unseen kitchens"], ev = [E["vision|seen"], E["vision|unseen"]];
  s.addChart(pres.charts.BAR, [
    { name: "Correct", labels: split, values: ev.map((e) => e.correct) },
    { name: "Wrong, but possible", labels: split, values: ev.map((e) => e.possible_but_wrong) },
    { name: "Impossible with what the chef holds", labels: split, values: ev.map((e) => e.impossible) },
  ], {
    ...chartBase(), x: M, y: 1.4, w: 6.0, h: 3.2, barDir: "bar", barGrouping: "stacked", barGapWidthPct: 45, catAxisOrientation: "maxMin",
    chartColors: [H.accent3, H.accent5, H.accent1], showTitle: true, title: "Vision-only predictions by type", valAxisHidden: true,
    valAxisMinVal: 0, valAxisMaxVal: 1, valGridLine: { style: "none" }, showValue: true, dataLabelPosition: "ctr", dataLabelFormatCode: "0%",
    dataLabelFontSize: 14, dataLabelFontBold: true, catAxisLabelFontSize: 13, showLegend: true, legendPos: "b", objectName: "error type chart", altText: "Share of correct, possible but wrong, and impossible predictions",
  });
  text(s, [
    { text: "Impossible answers triple in new kitchens, ", options: { bold: true } },
    { text: `from ${Math.round(100 * ev[0].impossible)}% to ${Math.round(100 * ev[1].impossible)}%: the model often misreads what the chef is carrying.` },
  ], { x: M, y: 4.95, w: 6.0, h: 0.85, fontSize: 16 });
  text(s, "Impossible = the game does not allow it, for example adding to a pot while carrying a finished soup.", { x: M, y: 5.95, w: 6.0, h: 0.6, fontSize: 13, color: C.text2 });
  const F = JSON.parse(fs.readFileSync(path.join(DIR, "..", "poster", "assets", "examples.json"), "utf8"));
  const gname = (g) => g.replace(/_/g, " "), pc = (v) => Math.round(100 * v) + "%";
  [["Hands misread", "Blue carries a soup"], ["Wrong target", "Blue has empty hands"]].forEach(([head, held], j) => {
    const y = 1.4 + j * 2.65, x = 7.0, cw = W - M - x;
    card(s, x, y, cw, 2.45, head + " card");
    s.addImage({ path: path.join(DIR, "..", "poster", "assets", `fail_${j}.png`), x: x + 0.22, y: y + 0.62, w: 2.9, h: 2.9 * 75 / 195, altText: `Frame where the model is wrong: ${held}`, objectName: "failure frame" });
    text(s, head, { x: x + 0.22, y: y + 0.17, w: 2.9, h: 0.35, fontSize: 16, bold: true });
    text(s, `${held}; next: ${gname(F[j].unseen.true)}`, { x: x + 0.22, y: y + 1.88, w: 5.2, h: 0.35, fontSize: 14, color: C.text2 });
    text(s, [
      { text: "New to this kitchen", options: { fontSize: 13, color: C.text2, breakLine: true } },
      { text: `${gname(F[j].unseen.goal)}, ${pc(F[j].unseen.p)}`, options: { fontSize: 15, bold: true, color: C.accent1, breakLine: true, paraSpaceAfter: 6 } },
      { text: "Trained on it", options: { fontSize: 13, color: C.text2, breakLine: true } },
      { text: `${gname(F[j].seen.goal)}, ${pc(F[j].seen.p)}`, options: { fontSize: 15, bold: true, color: C.accent3 } },
    ], { x: x + 3.32, y: y + 0.55, w: cw - 3.5, h: 1.3 });
  });
  s.addNotes("Where does it go wrong? I sorted the vision-only predictions into correct, wrong but possible, and impossible given what the chef is holding. In seen kitchens 9 percent are impossible; in unseen kitchens 28 percent. Two real frames from counter_circuit. Top: the blue chef carries a finished soup and serves it next, but the model that never saw this kitchen says add to pot with 85 percent confidence, which is impossible. The model trained on this kitchen says serve, 99 percent. Bottom: the hands are read correctly, but the target is wrong, a dish instead of an onion.");

  // ============================================================ 11. lead time
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
  s.addText("Anticipation fades with lead time", { placeholder: "title" });
  const lk = [["markov", "Markov prior"], ["symbolic", "Symbolic BC"], ["vision", "Vision-only"], ["rule", "Rule-conditioned"]];
  ["seen", "unseen"].forEach((split, j) => {
    s.addChart(pres.charts.LINE, lk.map(([k, n]) => ({ name: n, labels: D.leads, values: D.main[`${k}|${split}`].lead })), {
      ...chartBase(), x: M + j * 6.13, y: 1.45, w: 6.0, h: 4.75,
      chartColors: lk.map(([k]) => MODEL[k]), lineSize: 2.5, lineDataSymbol: "circle", lineDataSymbolSize: 7,
      valAxisMinVal: 0, valAxisMaxVal: 1, valAxisMajorUnit: 0.2, valAxisLabelFormatCode: "0%",
      showLegend: true, legendPos: "b", showTitle: true, title: split === "seen" ? "Seen kitchens" : "Unseen kitchens",
      showCatAxisTitle: true, catAxisTitle: "Steps until the subgoal happens (1 step ≈ 0.15 s)", catAxisTitleFontSize: 11, catAxisTitleColor: H.dk2, catAxisTitleFontFace: "+mn-lt",
    });
  });
  text(s, [
    { text: "Seen kitchens: ", options: { bold: true } },
    { text: "pixel models beat the Markov prior up to about 40 steps (6 s) ahead.   " },
    { text: "Unseen kitchens: ", options: { bold: true } },
    { text: "they trail it at every lead time." },
  ], { x: M, y: 6.35, w: CW, h: 0.45, fontSize: 15 });
  s.addNotes("Lead-time curves, the third part of the protocol: accuracy as a function of how far ahead the subgoal happens. Everything gets harder further ahead. In seen kitchens the pixel models beat the Markov prior for several seconds. In unseen kitchens they are below it at every lead time, and the rule model's curve lies on top of the vision model's.");

  // ============================================================ 12. demo
  pres.addSection({ title: "Demo" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Demo" });
  s.addText("Live demo: the model runs in real time", { placeholder: "title" });
  const dw = 5.95, dh = dw / (956 / 600);
  [["demo_unseen.png", "Unseen kitchen: fold 1 models never trained on counter_circuit"], ["demo_seen.png", "Seen kitchen: fold 2 models trained on other pairs playing it"]].forEach(([f, cap], j) => {
    const x = M + j * (dw + 0.23);
    s.addImage({ path: A(f), x, y: 1.45, w: dw, h: dh, altText: cap });
    text(s, cap, { x, y: 1.45 + dh + 0.1, w: dw, h: 0.35, fontSize: 12, color: C.text2 });
  });
  const facts = [
    [Fa.FaStopwatch, "Usually under 60 ms per step", "the game steps every 150 ms"],
    [Fa.FaEquals, "Same as the evaluation", "live and offline predictions agree within 2·10⁻⁵"],
    [Fa.FaPlay, "Watch or play", "a recorded test game, or two people at the keyboard"],
  ];
  for (let i = 0; i < 3; i++) {
    const x = M + i * 4.1;
    await tile(s, facts[i][0], x, 5.75, C.accent1, 0.5, facts[i][1]);
    text(s, [
      { text: facts[i][1], options: { bold: true, fontSize: 14, breakLine: true } },
      { text: facts[i][2], options: { fontSize: 12, color: C.text2 } },
    ], { x: x + 0.65, y: 5.72, w: 3.3, h: 0.75 });
  }
  s.addNotes("Now the live demo. Commands:\n  python demo/live.py --watch --kitchen counter_circuit\n  python demo/live.py --watch --seen --kitchen counter_circuit\n  python demo/live.py --kitchen counter_circuit   (play: blue W A S D + Space, green arrows + Enter)\nThe trained model runs on every rendered frame. Yellow marks what the chef actually did next. Watch the same game first with models that never saw this kitchen, then with models that trained on it: the difference is the generalisation gap from the results. Space pauses, N loads the next game.");

  // ============================================================ 13. conclusion
  pres.addSection({ title: "Conclusion" });
  s = pres.addSlide({ masterName: "DARK", sectionTitle: "Conclusion" });
  s.addText("What we learned", { placeholder: "title" });
  const lessons = [
    ["No: rules did not help in new kitchens.", `${sgn(pts(T.rule_vs_vision_unseen.d_acc))} pts in unseen kitchens, and shuffled rules changed nothing.`],
    ["The small seen gain is the loss, not the rules.", `${sgn(pts(T.rule_vs_vision_seen.d_acc))} pts in seen kitchens, all of it from the consistency loss.`],
    ["The bottleneck is seeing new layouts.", `Pixel models lose ~${Math.round(gap("vision"))} pts on unseen kitchens and fall below a Markov prior.`],
  ];
  for (let i = 0; i < 3; i++) {
    const y = 1.6 + i * 1.45;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: M, y, w: 0.6, h: 0.6, rectRadius: 0.08, fill: { color: C.accent1 }, line: { color: C.accent1 }, objectName: "number tile" });
    text(s, String(i + 1), { x: M, y, w: 0.6, h: 0.6, fontSize: 22, bold: true, color: C.background1, align: "center", valign: "middle", fontFace: "+mj-lt" });
    text(s, [
      { text: lessons[i][0], options: { bold: true, fontSize: 19, color: C.background1, breakLine: true } },
      { text: lessons[i][1], options: { fontSize: 15, color: C.accent5 } },
    ], { x: M + 0.85, y: y - 0.05, w: 6.6, h: 1.2 });
  }
  card(s, 8.5, 1.6, 4.23, 3.75, "next steps card", "2A3346");
  text(s, "Next steps", { x: 8.8, y: 1.85, w: 3.7, h: 0.45, fontSize: 18, bold: true, color: C.background1 });
  text(s, bullets([
    "Kitchens that share a layout but change recipes, so rules carry new information",
    "Layout-invariant visual features: object-centric encoders, layout augmentation",
    "The cross-year 2019 → 2020 test from the proposal (not done)",
  ]), { x: 8.8, y: 2.45, w: 3.7, h: 2.8, fontSize: 16, color: C.background2 });
  text(s, "Thank you. Questions?", { x: M, y: 5.95, w: 7, h: 0.55, fontSize: 24, bold: true, color: C.background1, fontFace: "+mj-lt" });
  text(s, "Code: github.com/web-developer2003/overcooked-partner-anticipation  ·  AI assistance: Claude (Anthropic) helped with code, experiments and slides", { x: M, y: 6.75, w: 11.2, h: 0.3, fontSize: 12, color: C.accent5 });
  s.addNotes("To sum up. The answer to the research question is no: telling the model the recipe rules did not help in new kitchens, and the shuffled-rules control shows it does not read them. The small gain in seen kitchens comes from the consistency loss. The real problem is visual generalisation to new layouts. This is the outcome the proposal listed as evidence against the hypothesis, and the diagnostics explain why. Thank you.");

  // ============================================================ backup: tools
  pres.addSection({ title: "Backup" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Backup" });
  s.addText("Backup: tools and libraries", { placeholder: "title" });
  const tools = [
    [Fa.FaPython, "Language", "Python 3.10, in its own virtual environment (uv)"],
    [Fa.FaBrain, "Model", "PyTorch 2.14 and torchvision (ResNet-18); trained on the Mac's GPU through MPS"],
    [Fa.FaUtensils, "Game and data", "Overcooked-AI simulator and its 2020 human–human recordings"],
    [Fa.FaTable, "Data handling", "NumPy, pandas and Parquet files (pyarrow)"],
    [Fa.FaChartBar, "Evaluation", "scikit-learn for macro-F1 and the linear probe; own code for the bootstrap; Matplotlib"],
    [Fa.FaGamepad, "Live demo", "pygame draws the kitchen and the forecast; FFmpeg made the backup video"],
  ];
  for (let i = 0; i < tools.length; i++) {
    const gw = (CW - 0.6) / 3, x = M + (i % 3) * (gw + 0.3), y = 1.5 + Math.floor(i / 3) * 2.65;
    card(s, x, y, gw, 2.35, tools[i][1] + " card");
    await tile(s, tools[i][0], x + 0.28, y + 0.28, C.accent1, 0.55, tools[i][1]);
    text(s, tools[i][1], { x: x + 1.0, y: y + 0.28, w: gw - 1.2, h: 0.55, fontSize: 18, bold: true, valign: "middle" });
    text(s, tools[i][2], { x: x + 0.28, y: y + 1.05, w: gw - 0.56, h: 1.1, fontSize: 15, color: C.text2 });
  }
  s.addNotes("Backup slide, only if asked what was used. Everything is open source. Exact versions are in requirements.txt and 38 automatic tests check the pipeline. AI assistance: Claude (Anthropic) helped write the code, run the experiments and prepare the slides.");

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
}

main().catch((e) => { console.error(e); process.exit(1); });
