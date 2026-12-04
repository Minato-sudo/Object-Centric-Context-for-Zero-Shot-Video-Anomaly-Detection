// Builds report/slides.pptx.  cd report/slides_src && node build.js
// Numbers for the result charts come from results/comparison.json (python -m tools.compare).
const path = require("path");
const fs = require("fs");
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const fa = require("react-icons/fa");
const { applyTheme } = require("./apply_theme.js");

const ROOT = path.resolve(__dirname, "../..");
const FIG = (f) => path.join(ROOT, "report/figures", f);
const CMP = JSON.parse(fs.readFileSync(path.join(ROOT, "results/comparison.json")));
const row = (name) => CMP.find((r) => r.name === name);

const THEME = {
  name: "G22 Charcoal",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "232427", lt1: "FFFFFF", dk2: "2E3035", lt2: "F2F2F1",
    accent1: "2A6FC9", accent2: "C4501C", accent3: "6B6E74", accent4: "8FB8EE",
    accent5: "D9D9D6", accent6: "4B4D52", hlink: "2A6FC9", folHlink: "6B6E74",
  },
};
const HEX = THEME.colors;
const BLUE = HEX.accent1, ORANGE = HEX.accent2, MUTED = "6B6E74", RULE = "D9D9D6";

async function icon(Comp, color = "FFFFFF") {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(Comp, { color: "#" + color, size: 256 }));
  const png = await sharp(Buffer.from(svg)).png().toBuffer();
  return "image/png;base64," + png.toString("base64");
}

(async () => {
  const pres = new pptxgen();
  pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5
  pres.author = "Muhammad Talha Arshad, Zain Shahid, Sanaullah Farooqi";
  pres.title = "Object-Centric Context for Zero-Shot Video Anomaly Detection";
  pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
  const C = pres.SchemeColor;

  const footer = [
    { text: { text: "AnyAnomaly + object-centric context  ·  Group G-22", options: { x: 0.6, y: 7.02, w: 8, h: 0.3, fontSize: 10, color: C.accent3 } } },
  ];
  pres.defineSlideMaster({
    title: "TITLE_DARK", background: { color: C.text2 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.0, w: 11.7, h: 1.9, fontSize: 40, bold: true, color: C.background1, valign: "bottom", fontFace: "Cambria" }, text: "" } },
      { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 4.1, w: 11.7, h: 1.6, fontSize: 20, color: C.accent5, valign: "top" }, text: "" } },
    ],
  });
  pres.defineSlideMaster({
    title: "CONTENT", background: { color: C.background1 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.95, fontSize: 28, bold: true, color: C.text1, valign: "top", align: "left", fontFace: "Cambria" }, text: "" } },
      ...footer,
    ],
    slideNumber: { x: 12.1, y: 7.02, w: 0.6, h: 0.3, fontSize: 10, color: C.accent3, align: "right" },
  });
  pres.defineSlideMaster({
    title: "CONTENT_DARK", background: { color: C.text2 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.95, fontSize: 28, bold: true, color: C.background1, valign: "top", align: "left", fontFace: "Cambria" }, text: "" } },
    ],
    slideNumber: { x: 12.1, y: 7.02, w: 0.6, h: 0.3, fontSize: 10, color: C.accent5, align: "right" },
  });

  const card = (s, x, y, w, h, name, fill = C.background2) =>
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: fill }, line: { color: fill }, rectRadius: 0.08, objectName: name });
  const text = (s, t, o) => s.addText(t, { isTextBox: true, margin: 0, fontSize: 15, color: C.text1, valign: "top", ...o });
  const iconCircle = async (s, Comp, x, y, d, fill = C.text2, name = "icon") => {
    s.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { color: fill }, objectName: name + " circle" });
    s.addImage({ data: await icon(Comp), x: x + d * 0.24, y: y + d * 0.24, w: d * 0.52, h: d * 0.52, objectName: name, altText: "" });
  };
  const chartBase = (title) => ({
    showTitle: false, barDir: "col", barGrouping: "clustered", barGapWidthPct: 60,
    chartColors: [ORANGE, BLUE], showLegend: true, legendPos: "t", legendFontSize: 12, legendFontFace: "+mn-lt", legendColor: HEX.dk1,
    showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 11, dataLabelFontFace: "+mn-lt", dataLabelColor: HEX.dk1, dataLabelFormatCode: "0.0",
    catAxisLabelColor: HEX.dk1, catAxisLabelFontSize: 12, catAxisLabelFontFace: "+mn-lt",
    valAxisLabelColor: MUTED, valAxisLabelFontSize: 11, valAxisLabelFontFace: "+mn-lt",
    valAxisMinVal: 40, valAxisMaxVal: 100, valAxisMajorUnit: 10,
    valGridLine: { color: RULE, size: 0.75 }, catGridLine: { style: "none" },
    valAxisTitle: "micro AUROC (%)", showValAxisTitle: true, valAxisTitleFontSize: 11, valAxisTitleColor: MUTED, valAxisTitleFontFace: "+mn-lt",
  });

  // 1 ------------------------------------------------------------------------------------------
  pres.addSection({ title: "Problem and baseline" });
  let s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Problem and baseline" });
  s.addText("Object-Centric Context for Zero-Shot Video Anomaly Detection", { placeholder: "title" });
  s.addText([
    { text: "Where AnyAnomaly (WACV 2026) fails, and how to fix it without training", options: { breakLine: true } },
    { text: " ", options: { breakLine: true, fontSize: 10 } },
    { text: "Muhammad Talha Arshad (i232548)  ·  Zain Shahid (i232582)  ·  Sanaullah Farooqi (i232594)", options: { fontSize: 16, color: C.accent4, breakLine: true } },
    { text: "Group G-22  ·  Computer Vision, Fall 2026  ·  FAST-NUCES", options: { fontSize: 14, color: C.accent5 } },
  ], { placeholder: "body" });
  s.addNotes("Introduce the project. The base paper is AnyAnomaly, WACV 2026: zero-shot, customizable video anomaly detection with a vision-language model. Plan of the talk: the problem, the baseline, where it fails and why, our fix, results on standard and failure cases, and a live demo.");

  // 2 ------------------------------------------------------------------------------------------
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Problem and baseline" });
  s.addText("The problem: many cameras, few operators, events that change by site", { placeholder: "title" });
  const probs = [
    [fa.FaVideo, "Too much footage", "A campus or factory has dozens of CCTV cameras. Operators miss the rare moments that matter."],
    [fa.FaMapMarkerAlt, "Abnormal depends on the place", "A bicycle is normal on a road and abnormal on a footpath. Tomorrow the team may watch for a new event."],
    [fa.FaCogs, "Retraining is not practical", "Classical detectors learn one scene from hours of video and need ML experts, data and GPUs for every change."],
  ];
  for (let i = 0; i < 3; i++) {
    const x = 0.6 + i * 4.1;
    card(s, x, 1.6, 3.8, 3.4, "problem card " + (i + 1));
    await iconCircle(s, probs[i][0], x + 0.35, 1.9, 0.75, C.text2, "problem icon " + (i + 1));
    text(s, probs[i][1], { x: x + 0.35, y: 2.85, w: 3.1, h: 0.75, fontSize: 19, bold: true, fontFace: "Cambria" });
    text(s, probs[i][2], { x: x + 0.35, y: 3.65, w: 3.1, h: 1.2, fontSize: 15, color: C.accent6 });
  }
  card(s, 0.6, 5.25, 12.1, 1.3, "goal", C.text2);
  text(s, [
    { text: "Goal (customizable VAD): ", options: { bold: true, color: C.background1 } },
    { text: "the user types the event (“bicycle”, “person falling”); the system scores every frame. No training, any camera, modest hardware.", options: { color: C.accent5 } },
  ], { x: 0.95, y: 5.5, w: 11.4, h: 0.8, fontSize: 18, valign: "middle" });
  s.addNotes("Real-world motivation: security teams cannot watch every screen, and what counts as abnormal changes per site and over time. Learned anomaly detectors need retraining for each new scene and each new definition. Customizable VAD lets a user type the event and get the frames, with no training.");

  // 3 ------------------------------------------------------------------------------------------
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Problem and baseline" });
  s.addText("Baseline: AnyAnomaly asks a vision-language model about every segment", { placeholder: "title" });
  const steps = [
    ["1", "Segments", "Video cut into 24-frame segments"],
    ["2", "Key frame", "CLIP picks the frame closest to the event text"],
    ["3", "Position context", "WinCLIP mask on the key frame shrunk to 240×240"],
    ["4", "Temporal context", "Same window from 4 frames, 2×2 grid"],
    ["5", "Ask and fuse", "Qwen2.5-VL scores 3 images 0–1; fused 0.6 / 0.3 / 0.1"],
  ];
  for (let i = 0; i < 5; i++) {
    const x = 0.6 + i * 2.46;
    card(s, x, 1.7, 2.2, 2.75, "step " + steps[i][0], i === 2 || i === 3 ? "FBEDE6" : C.background2);
    s.addShape(pres.shapes.OVAL, { x: x + 0.25, y: 1.95, w: 0.55, h: 0.55, fill: { color: C.text2 }, line: { color: C.text2 }, objectName: "step number " + steps[i][0] });
    text(s, steps[i][0], { x: x + 0.25, y: 1.95, w: 0.55, h: 0.55, fontSize: 16, bold: true, color: C.background1, align: "center", valign: "middle" });
    text(s, steps[i][1], { x: x + 0.25, y: 2.7, w: 1.8, h: 0.6, fontSize: 16, bold: true, fontFace: "Cambria" });
    text(s, steps[i][2], { x: x + 0.25, y: 3.35, w: 1.8, h: 1.0, fontSize: 13, color: C.accent6 });
    if (i < 4) text(s, "›", { x: x + 2.2, y: 2.6, w: 0.26, h: 0.6, fontSize: 28, color: C.accent3, align: "center" });
  }
  text(s, "Context images (orange) are what we will change", { x: 0.6, y: 4.6, w: 12, h: 0.35, fontSize: 13, italic: true, color: C.accent2 });
  const facts = [["87.0 / 90.2", "Paper: C-Avenue / C-ShT micro AUROC (Qwen2.5-VL-3B)"], ["24 GB, 16-bit", "Paper's GPU and precision"], ["8 GB, 4/8-bit", "Ours: laptop RTX 5050, authors' code unchanged"]];
  for (let i = 0; i < 3; i++) {
    const x = 0.6 + i * 4.1;
    text(s, facts[i][0], { x, y: 5.1, w: 3.8, h: 0.7, fontSize: 30, bold: true, fontFace: "Cambria", color: i === 2 ? C.accent1 : C.text1 });
    text(s, facts[i][1], { x, y: 5.85, w: 3.8, h: 0.6, fontSize: 13, color: C.accent6 });
  }
  s.addNotes("Walk through the five steps. Three images per segment: the key frame and two context images, each scored by the model, then fused and smoothed. Both context images are built from the key frame shrunk to 240 by 240; remember this, it is the root cause later. We run the authors' code unchanged, only the model backend is swapped so it fits 8 GB.");

  // 4 ------------------------------------------------------------------------------------------
  pres.addSection({ title: "Failure analysis" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Failure analysis" });
  s.addText("Test plan: standard benchmarks, a new dataset and curated failure cases", { placeholder: "title" });
  const hdr = (t) => ({ text: t, options: { bold: true, color: HEX.lt1, fill: { color: HEX.dk2 } } });
  s.addTable([
    [hdr("Set"), hdr("Content"), hdr("Why")],
    ["C-ShT", "107 videos, 11 events, 856×480", "paper's benchmark"],
    ["C-Avenue", "21 videos, 5 events", "paper's benchmark"],
    ["UCSD Ped2", "12 videos, grayscale 360×240", "new dataset (domain shift)"],
    ["Ped2 stress", "low light · noise · low resolution", "degraded cameras"],
  ], { x: 0.6, y: 1.6, w: 6.6, colW: [1.5, 3.1, 2.0], fontSize: 13, fontFace: "Calibri", color: HEX.dk1, border: { type: "solid", pt: 0.75, color: RULE }, rowH: 0.5, margin: 0.08 });
  const subsets = [
    ["Small objects", "car, bicycle, motorcycle, skateboarding"],
    ["Motion events", "running, loitering, fighting"],
    ["Control group", "falling, jumping, throwing, hand truck"],
    ["Low precision", "Ped2 with the 4-bit model"],
  ];
  text(s, "Failure-case subsets (data/splits.json)", { x: 7.6, y: 1.6, w: 5.1, h: 0.4, fontSize: 16, bold: true, fontFace: "Cambria" });
  for (let i = 0; i < 4; i++) {
    card(s, 7.6, 2.15 + i * 0.95, 5.1, 0.8, "subset " + (i + 1));
    text(s, subsets[i][0], { x: 7.85, y: 2.25 + i * 0.95, w: 4.7, h: 0.3, fontSize: 15, bold: true });
    text(s, subsets[i][1], { x: 7.85, y: 2.58 + i * 0.95, w: 4.7, h: 0.3, fontSize: 13, color: C.accent6 });
  }
  text(s, "Metric: frame-level micro AUROC. Main protocol: the paper's fixed weights 0.6 / 0.3 / 0.1 (no tuning on test labels).", { x: 0.6, y: 4.5, w: 6.6, h: 0.9, fontSize: 13, color: C.accent6 });
  s.addNotes("We test on the paper's two benchmarks, on UCSD Ped2 which the paper never uses, and on three degraded copies of Ped2 that imitate night-time, noisy and low-resolution cameras. Within C-ShT we group events into small objects, motion events and a control group. Everything is evaluated with the paper's fixed weights, so nothing is tuned on test labels.");

  // 5 ------------------------------------------------------------------------------------------
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Failure analysis" });
  s.addText("Reproduction: the key frame works, the context images do not deliver", { placeholder: "title" });
  s.addChart(pres.charts.BAR, [
    { name: "Paper (16-bit)", labels: ["C-Avenue\nkey frame", "C-Avenue\nfull method", "C-ShT\nkey frame", "C-ShT\nfull method"], values: [78.0, 87.0, 89.0, 90.2] },
    { name: "Ours (8-bit Avenue, 4-bit C-ShT)", labels: ["C-Avenue\nkey frame", "C-Avenue\nfull method", "C-ShT\nkey frame", "C-ShT\nfull method"], values: [78.6, 81.4, 74.8, 76.9] },
  ], { x: 0.6, y: 1.5, w: 7.6, h: 5.2, ...chartBase(), chartColors: ["9A9DA3", BLUE], objectName: "reproduction chart" });
  const rp = [["78.6 vs 78.0", "C-Avenue key frame alone: reproduces"], ["+3 vs +9", "what the context images add, ours vs paper"], ["74.8 vs 89.0", "C-ShT key frame: 4-bit precision gap"]];
  for (let i = 0; i < 3; i++) {
    text(s, rp[i][0], { x: 8.7, y: 1.7 + i * 1.65, w: 4.0, h: 0.7, fontSize: 30, bold: true, fontFace: "Cambria", color: i === 1 ? C.accent2 : C.text1 });
    text(s, rp[i][1], { x: 8.7, y: 2.4 + i * 1.65, w: 4.0, h: 0.6, fontSize: 14, color: C.accent6 });
  }
  s.addNotes("Full method uses the authors' default evaluation here, to compare with the paper. On C-Avenue the key frame alone matches the paper. The gap is in the context step: plus 3 for us against plus 9 in the paper. On C-ShT we only ran 4-bit (11 hours per system), and the key frame itself is lower; 8-bit gave +2.3 on Avenue and +19.7 on Ped2, so precision is the likely cause there.");

  // 6 ------------------------------------------------------------------------------------------
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Failure analysis" });
  s.addText("Where the baseline fails", { placeholder: "title" });
  const small = row("C-ShT small objects"), motion = row("C-ShT motion events"), ll = row("Ped2 low light"), lr = row("Ped2 low resolution"), nz = row("Ped2 noise");
  const stressMin = [ll, nz, lr].filter((r) => r).sort((a, b) => a.baseline - b.baseline)[0];
  const fails = [
    [small.baseline.toFixed(1), "small / distant objects (C-ShT)", "skateboarding: 0 on all 36,288 frames"],
    [motion.baseline.toFixed(1), "events defined by motion", "running, loitering, fighting near chance"],
    ["+0.0", "context gain on Ped2", "new dataset: 87.6 with and without context"],
    ["67.9", "Ped2 key frame at 4-bit", "precision: position crop never above 0"],
    [ll ? ll.baseline_key.toFixed(1) : "n/a", "key frame in low light (Ped2)", "from 87.6 on clean footage; fused 84.4 to 82.1"],
    ["0.0%", "authors' position context fires", "on 0.0% of frames for 7 of 11 C-ShT events"],
  ];
  for (let i = 0; i < 6; i++) {
    const x = 0.6 + (i % 3) * 4.1, y = 1.6 + Math.floor(i / 3) * 2.65;
    card(s, x, y, 3.8, 2.35, "failure " + (i + 1));
    text(s, fails[i][0], { x: x + 0.3, y: y + 0.25, w: 3.2, h: 0.85, fontSize: 40, bold: true, fontFace: "Cambria", color: C.accent2 });
    text(s, fails[i][1], { x: x + 0.3, y: y + 1.1, w: 3.2, h: 0.6, fontSize: 15, bold: true });
    text(s, fails[i][2], { x: x + 0.3, y: y + 1.72, w: 3.2, h: 0.5, fontSize: 13, color: C.accent6 });
  }
  s.addNotes("Micro AUROC, fixed weights. Small objects average " + small.baseline.toFixed(1) + "; skateboarding is never detected. Motion events are near chance. On Ped2 the method transfers but the context images add nothing. At 4-bit the key frame collapses. The degraded cameras hurt further. And the authors' position context almost never fires at all.");

  // 7 ------------------------------------------------------------------------------------------
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Failure analysis" });
  s.addText("Root cause: context images are cut from a frame shrunk to 240×240", { placeholder: "title" });
  s.addImage({ path: FIG("context.png"), x: 0.6, y: 1.5, w: 8.4, h: 3.75, sizing: { type: "contain", w: 8.4, h: 3.75 }, objectName: "context comparison", altText: "Context images for two C-ShT segments. Top, a car: the authors' images miss it and score 0; ours show it and score 0.9. Bottom, a skateboarder: our crops show him but the 4-bit model still scores 0." });
  text(s, "Real outputs of the authors' code and ours; model score in brackets. Bottom row: a remaining failure.", { x: 0.6, y: 5.3, w: 8.4, h: 0.35, fontSize: 11, color: C.accent3 });
  text(s, "Median object size in the 240×240 image", { x: 9.4, y: 1.5, w: 3.4, h: 0.4, fontSize: 15, bold: true });
  const sizes = [["car", "9 × 16 px"], ["bicycle", "10 × 23 px"], ["skateboard", "7 × 6 px"], ["person", "9 × 40 px"]];
  for (let i = 0; i < 4; i++) {
    text(s, sizes[i][0], { x: 9.4, y: 2.05 + i * 0.6, w: 1.6, h: 0.45, fontSize: 15, color: C.accent6 });
    text(s, sizes[i][1], { x: 11.0, y: 2.0 + i * 0.6, w: 1.8, h: 0.5, fontSize: 20, bold: true, fontFace: "Cambria" });
  }
  card(s, 9.4, 4.6, 3.3, 2.0, "diagnosis", C.text2);
  text(s, "The key frame works. The images built from it do not show the model what matters.", { x: 9.65, y: 4.8, w: 2.85, h: 1.6, fontSize: 15, color: C.background1, valign: "middle" });
  s.addNotes("Root cause. Measured over all YOLO detections in C-ShT, in the 240 by 240 image a car is 9 by 16 pixels and a skateboard 7 by 6. The WinCLIP mask highlights a blurred region and the fixed grid window often shows empty pavement, so the model answers 0. Top row: the car is missed by the authors' images and found by ours. Bottom row: an honest failure, our crop is clear but the 4-bit model still says 0.");

  // 8 ------------------------------------------------------------------------------------------
  pres.addSection({ title: "Our solution" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Our solution" });
  s.addText("Our fix: rebuild the context images around tracked objects", { placeholder: "title" });
  const fix = [
    [fa.FaCrosshairs, "Track", "YOLO11m + ByteTrack follow every object through the video; cached once per video"],
    [fa.FaSearch, "Choose", "Objects of the class the keyword names, else all; CLIP picks the best match; riders kept with bikes"],
    [fa.FaExpand, "Position", "Full-resolution crop at twice the object's size, 448 × 448"],
    [fa.FaFilm, "Temporal", "The same object in the 4 key frames at one zoom, as a 2 × 2 grid, so movement shows"],
  ];
  for (let i = 0; i < 4; i++) {
    const x = 0.6 + i * 3.08;
    card(s, x, 1.6, 2.85, 3.0, "fix step " + (i + 1), "E6EEF8");
    await iconCircle(s, fix[i][0], x + 0.3, 1.85, 0.7, C.accent1, "fix icon " + (i + 1));
    text(s, fix[i][1], { x: x + 0.3, y: 2.7, w: 2.3, h: 0.45, fontSize: 18, bold: true, fontFace: "Cambria" });
    text(s, fix[i][2], { x: x + 0.3, y: 3.2, w: 2.3, h: 1.3, fontSize: 13, color: C.accent6 });
  }
  text(s, [
    { text: "Why not fine-tuning or adapters? ", options: { bold: true } },
    { text: "They need labelled anomaly videos and remove the zero-shot property. The diagnosis points at the input, so we change only what the frozen model sees. Model, prompts, key frames, fusion and evaluation are unchanged; about 220 lines; fallback to the authors' images when nothing is detected (2.6% of segments).", options: { color: C.accent6 } },
  ], { x: 0.6, y: 4.95, w: 12.1, h: 1.5, fontSize: 15 });
  s.addNotes("The fix follows from the diagnosis. Object-centric anomaly detection (Ionescu et al., CVPR 2019) showed anomalies are usually tied to one object; we use a pretrained detector and tracker to decide what the frozen model sees. No training, so the user still only types the event. Because everything else is identical, any difference in results is due to the context images.");

  // 9 ------------------------------------------------------------------------------------------
  pres.addSection({ title: "Results" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
  s.addText("Results: the largest gains are exactly on the failure cases", { placeholder: "title" });
  const sets = ["C-ShT (all 11 events)", "UCSD Ped2 (new dataset)", "C-ShT small objects", "C-ShT motion events", "C-ShT other events", "UCSD Ped2, 4-bit"];
  const labels = ["C-ShT\nall", "Ped2\n(new)", "small\nobjects", "motion\nevents", "control\ngroup", "Ped2\n4-bit"];
  const rs = sets.map(row);
  s.addChart(pres.charts.BAR, [
    { name: "Baseline (authors' context)", labels, values: rs.map((r) => r.baseline) },
    { name: "Improved (object-centric)", labels, values: rs.map((r) => r.improved) },
  ], { x: 0.6, y: 1.5, w: 8.6, h: 5.2, ...chartBase(), objectName: "main results chart" });
  const cs = row("C-ShT (all 11 events)"), pd = row("UCSD Ped2 (new dataset)");
  const gains = [
    [`${cs.baseline.toFixed(1)} → ${cs.improved.toFixed(1)}`, "C-ShT mean, fixed weights"],
    [`+${(small.improved - small.baseline).toFixed(1)} / +${(motion.improved - motion.baseline).toFixed(1)}`, "small objects / motion events"],
    [`${pd.baseline.toFixed(1)} → ${pd.improved.toFixed(1)}`, "UCSD Ped2 (new dataset), 8-bit"],
  ];
  for (let i = 0; i < 3; i++) {
    text(s, gains[i][0], { x: 9.6, y: 1.7 + i * 1.65, w: 3.2, h: 0.7, fontSize: 28, bold: true, fontFace: "Cambria", color: C.accent1 });
    text(s, gains[i][1], { x: 9.6, y: 2.4 + i * 1.65, w: 3.2, h: 0.6, fontSize: 14, color: C.accent6 });
  }
  s.addNotes("Fixed weights, full end-to-end runs of both systems, from tools/compare.py. C-ShT goes from 74.2 to 84.6. The gain is largest on the failure subsets: small objects and motion events, and smallest on the control group where the baseline was already strong. Ped2 goes from 84.4 to 91.2. At 4-bit on Ped2 the gain is small: when the model cannot recognise the object, better crops help little. With the authors' own evaluation C-ShT reaches 87.6, close to the paper's 90.2 at 16-bit.");

  // 10 -----------------------------------------------------------------------------------------
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
  s.addText("Per event on C-ShT: the context images alone make the difference", { placeholder: "title" });
  const ev = ["car", "bicycle", "motorcycle", "skateboard", "running", "loitering", "fighting", "falling", "jumping", "throwing", "hand truck"];
  s.addChart(pres.charts.BAR, [
    { name: "Baseline", labels: ev, values: [72.6, 80.6, 77.1, 49.8, 58.0, 42.3, 66.5, 86.9, 92.0, 90.7, 99.9] },
    { name: "Improved", labels: ev, values: [91.0, 93.0, 94.8, 61.7, 69.8, 64.1, 67.9, 97.7, 91.9, 99.4, 100.0] },
  ], { x: 0.6, y: 1.5, w: 12.1, h: 4.4, ...chartBase(), dataLabelFontSize: 9, valAxisMinVal: 30, objectName: "per-event chart" });
  text(s, [
    { text: "Key-frame scores are bit-identical in both runs, ", options: { bold: true } },
    { text: "so every difference is due to the context images. Per video, the improved system wins on 26 of 32 bicycle videos, 10 of 12 running and 5 of 6 motorcycle; it loses on some (3 of 7 car videos, Ped2 Test004).", options: { color: C.accent6 } },
  ], { x: 0.6, y: 6.05, w: 12.1, h: 0.8, fontSize: 14 });
  s.addNotes("Per event, fixed weights. Biggest gains: car +18.4, motorcycle +17.7, bicycle +12.4, running +11.8, falling +10.8. Fighting and jumping unchanged; skateboarding improves but stays weak. This is a clean comparison: the key-frame scores are bit-identical. Not every video improves, and we report that.");

  // 11 -----------------------------------------------------------------------------------------
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
  s.addText("Stress tests: the improvement holds under degraded cameras", { placeholder: "title" });
  const st = [ll, nz, lr].filter((r) => r);
  if (st.length === 3) {
    s.addChart(pres.charts.BAR, [
      { name: "Baseline", labels: ["clean", "low light", "noise", "low resolution"], values: [pd.baseline, ll.baseline, nz.baseline, lr.baseline] },
      { name: "Improved", labels: ["clean", "low light", "noise", "low resolution"], values: [pd.improved, ll.improved, nz.improved, lr.improved] },
    ], { x: 0.6, y: 1.5, w: 6.4, h: 5.1, ...chartBase(), objectName: "stress chart" });
  }
  if (fs.existsSync(FIG("stress.png"))) {
    s.addImage({ path: FIG("stress.png"), x: 7.3, y: 1.5, w: 5.4, h: 4.3, sizing: { type: "contain", w: 5.4, h: 4.3 }, objectName: "stress examples", altText: "One Ped2 frame under each stress condition, with the authors' position context and ours." });
  }
  text(s, "Low light: gamma 2.0, half brightness · noise: Gaussian σ = 25 · low resolution: 3× downscaled (120 × 80). 8-bit model, fixed weights.", { x: 7.3, y: 5.95, w: 5.4, h: 0.7, fontSize: 11, color: C.accent3 });
  s.addNotes(st.length === 3 ? `Same 12 Ped2 videos and labels, degraded like a night-time, noisy and distant camera. Baseline vs improved: low light ${ll.baseline.toFixed(1)} vs ${ll.improved.toFixed(1)}, noise ${nz.baseline.toFixed(1)} vs ${nz.improved.toFixed(1)}, low resolution ${lr.baseline.toFixed(1)} vs ${lr.improved.toFixed(1)}. Low light hurts the baseline most; the improved system stays ahead in every condition. Low resolution did not hurt the baseline (88.2 against 84.4 clean), so we report it but do not count it as a failure case. Right: the same cyclist segment in each condition, both systems run live; our crop scores 0.5 to 0.8 in every condition, the authors' image 0.` : "Stress tests still running.");

  // 12 -----------------------------------------------------------------------------------------
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
  s.addText("Ablation: is it just the detector?", { placeholder: "title" });
  const H = (t) => ({ text: t, options: { bold: true, color: HEX.lt1, fill: { color: HEX.dk2 }, align: t === "Event" ? "left" : "right" } });
  const R = (a) => a.map((v, i) => ({ text: v, options: { align: i === 0 ? "left" : "right" } }));
  s.addTable([
    [H("Event"), H("Detector only"), H("Baseline"), H("Ours")],
    R(["bicycle · motorcycle", "96.7 · 97.2", "80.6 · 77.1", "93.0 · 94.8"]),
    R(["skateboarding", "78.7", "49.8", "61.7"]),
    R(["car", "85.9", "72.6", "91.0"]),
    R(["UCSD Ped2 (8-bit)", "88.3", "84.4", "91.2"]),
    R(["hand truck (no class)", "48.4", "99.9", "100.0"]),
    R(["falling · running (no class)", "–", "86.9 · 58.0", "97.7 · 69.8"]),
  ], { x: 0.6, y: 1.6, w: 7.4, colW: [2.9, 1.5, 1.5, 1.5], fontSize: 14, fontFace: "Calibri", color: HEX.dk1, border: { type: "solid", pt: 0.75, color: RULE }, rowH: 0.55, margin: 0.08 });
  card(s, 8.4, 1.6, 4.3, 4.6, "ablation answer");
  text(s, "Partly, and that is the honest answer", { x: 8.7, y: 1.85, w: 3.8, h: 0.8, fontSize: 18, bold: true, fontFace: "Cambria" });
  text(s, [
    { text: "When the event is a detector class, YOLO alone is strong (and beats us on skateboarding).", options: { breakLine: true } },
    { text: " ", options: { breakLine: true, fontSize: 6 } },
    { text: "The language model handles events with no class: there our context scores fire 4–80× more often on anomalous frames than the base rate.", options: { breakLine: true } },
    { text: " ", options: { breakLine: true, fontSize: 6 } },
    { text: "The two are complementary.", options: { bold: true, color: C.accent1 } },
  ], { x: 8.7, y: 2.75, w: 3.8, h: 3.3, fontSize: 14, color: C.accent6 });
  s.addNotes("Detector only means YOLO's confidence for the class the keyword names, same smoothing and AUROC, no language model. It ties us on bicycle and motorcycle and beats us on skateboarding. We win on car and Ped2. For hand truck, falling and running there is no detector class, which is where the language model earns its place.");

  // 13 -----------------------------------------------------------------------------------------
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
  s.addText("Live demo: both systems side by side on failure cases", { placeholder: "title" });
  if (fs.existsSync(FIG("demo.png"))) {
    s.addImage({ path: FIG("demo.png"), x: 0.6, y: 1.5, w: 7.9, h: 5.2, sizing: { type: "contain", w: 7.9, h: 5.2 }, objectName: "demo screenshot", altText: "The demo app: baseline and improved anomaly score curves over a ground-truth band, with the images each system showed the model." });
  }
  const demo = [
    [fa.FaPlay, "Live", "Pick a failure-case clip or upload a video, type the events; both systems run on the GPU"],
    [fa.FaChartLine, "See", "Score curves vs ground truth, per-segment scores, the model's reasons and the exact images it saw"],
    [fa.FaHistory, "Replay", "Any full test video from the saved scores, instantly"],
  ];
  for (let i = 0; i < 3; i++) {
    await iconCircle(s, demo[i][0], 8.9, 1.6 + i * 1.65, 0.6, C.text2, "demo icon " + (i + 1));
    text(s, demo[i][1], { x: 9.7, y: 1.6 + i * 1.65, w: 3.0, h: 0.4, fontSize: 17, bold: true, fontFace: "Cambria" });
    text(s, demo[i][2], { x: 9.7, y: 2.0 + i * 1.65, w: 3.0, h: 1.1, fontSize: 13, color: C.accent6 });
  }
  text(s, "Car clip (01_0136): AUROC 50.0 → 91.4", { x: 8.9, y: 5.95, w: 3.8, h: 0.5, fontSize: 14, bold: true, color: C.accent1 });
  text(s, "python -m demo.app", { x: 8.9, y: 6.55, w: 3.8, h: 0.35, fontSize: 13, fontFace: "Courier New", color: C.accent3 });
  s.addNotes("Switch to the demo (python -m demo.app, about a minute per clip). 1) Live, C-ShT 01_0136 car: baseline 50.0, ours 91.4; open the segment where they differ most and show the images. 2) Live, running 01_0028: 50.0 to 99.0. 3) Replay, Ped2 low light, Test006: 21.8 to 87.3 (8-bit stress test). 4) Live, skateboarding 01_0015: an honest failure, the crop is clear but the 4-bit model says 0. If the GPU is slow, use Replay for everything.");

  // 14 -----------------------------------------------------------------------------------------
  pres.addSection({ title: "Conclusion" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Conclusion" });
  s.addText("Trade-offs and remaining limitations", { placeholder: "title" });
  const cols = [
    ["Trade-offs", [
      "Detector + tracker at 44 FPS, cached per video: about 10% more time per segment (2.2 to 2.4 s)",
      "Depends on the detector: 2.6% of segments fall back to the authors' images",
      "Some videos get worse when a normal object is cropped (e.g. Ped2 Test004)",
    ]],
    ["Remaining limitations", [
      "Loitering: weak evidence (48.1 → 56.6 without smoothing); needs minutes of history",
      "Fighting unchanged: two people, we crop one track",
      "Skateboarding weak at 4-bit; paper's 16-bit model does not fit 8 GB",
    ]],
  ];
  for (let c = 0; c < 2; c++) {
    const x = 0.6 + c * 6.2;
    card(s, x, 1.6, 5.9, 4.4, cols[c][0]);
    text(s, cols[c][0], { x: x + 0.35, y: 1.85, w: 5.2, h: 0.5, fontSize: 20, bold: true, fontFace: "Cambria", color: c === 0 ? C.accent1 : C.accent2 });
    text(s, cols[c][1].map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < cols[c][1].length - 1 } })),
      { x: x + 0.35, y: 2.55, w: 5.2, h: 3.3, fontSize: 18, color: C.accent6, paraSpaceAfter: 14 });
  }
  s.addNotes("Be upfront about costs and failures: they are part of the result. The detector pass is cached and reused for every later query. Not every video improves. Loitering and fighting need a different kind of context.");

  // 15 -----------------------------------------------------------------------------------------
  s = pres.addSlide({ masterName: "CONTENT_DARK", sectionTitle: "Conclusion" });
  s.addText("Key insights and contributions", { placeholder: "title" });
  const ins = [
    ["Reproduced", "AnyAnomaly on an 8 GB GPU; the key frame matches the paper on C-Avenue"],
    ["Diagnosed", "Failures on small objects, motion, new data, low precision and degraded cameras trace to one cause: context images from a shrunken frame"],
    ["Fixed, without training", `Object-centric context: C-ShT ${cs.baseline.toFixed(1)} → ${cs.improved.toFixed(1)}, Ped2 ${pd.baseline.toFixed(1)} → ${pd.improved.toFixed(1)}; ahead under low light, noise and low resolution too`],
    ["Insight", "A detector names objects; the language model judges events a detector cannot name. Together they cover both"],
  ];
  for (let i = 0; i < 4; i++) {
    const y = 1.55 + i * 1.25;
    text(s, ins[i][0], { x: 0.6, y, w: 3.4, h: 1.0, fontSize: 20, bold: true, fontFace: "Cambria", color: C.accent4 });
    text(s, ins[i][1], { x: 4.1, y, w: 8.6, h: 1.0, fontSize: 17, color: C.background1 });
  }
  text(s, "Thank you · Questions?", { x: 0.6, y: 6.55, w: 8, h: 0.5, fontSize: 18, bold: true, color: C.accent5 });
  s.addNotes("Summarise the four points, then take questions. Likely questions: why not fine-tune (needs labels, loses zero-shot); is it just YOLO (see ablation); why 4-bit (8 GB GPU); why do some videos get worse (wrong object cropped).");

  const out = path.join(ROOT, "report/slides.pptx");
  await pres.writeFile({ fileName: out });
  await applyTheme(out, THEME);
  try { require("child_process").execFileSync("zip", ["-dq", out, "*/"], { stdio: "ignore" }); } catch (e) {}  // folder entries break some cloud viewers; exit 12 = none
  console.log("wrote", out);
})();
