// Drawing. Results look the same as in patchcore/visualize.py: the photo keeps its colours, an orange glow marks what
// looks unusual, and a red line surrounds what is farther from normal than 99 % of the good pictures get anywhere.
"use strict";

const GLOW = [[255, 190, 0], [255, 120, 0], [225, 20, 40]]; // at 0, 50 and 100 % of the way to the red line
const FOUND = "rgb(205 20 30)", TRUTH = "rgb(20 100 220)";

/** Match the canvas to its size on the screen, and return its context and its size in real pixels. */
function prepare(canvas) {
  const density = Math.min(2, window.devicePixelRatio);
  canvas.width = Math.round(canvas.clientWidth * density); // also clears it
  canvas.height = Math.round(canvas.clientHeight * density);
  const context = canvas.getContext("2d");
  context.imageSmoothingQuality = "high";
  return { context, width: canvas.width, height: canvas.height };
}

/**
 * `map` and `truth` are square pictures { side, data } with one number per pixel. In `map`, 0 is a typical normal
 * pixel and 1 lies on the red line; in `truth`, 1 is defective.
 */
function drawResult(canvas, photo, { map, truth, glow = true, line = true }) {
  const { context, width } = prepare(canvas);
  context.drawImage(photo, 0, 0, width, width);
  if (map && glow) context.drawImage(glowOf(map), 0, 0, width, width);
  if (truth) drawLine(context, contour(truth, 0.5, width), TRUTH, width);
  if (map && line) drawLine(context, contour(map, 1, width), FOUND, width);
}

function glowOf({ side, data }) {
  const image = new ImageData(side, side);
  for (let i = 0; i < data.length; i++) {
    const level = Math.min(1, Math.max(0, data[i])), step = Math.min(1, Math.floor(2 * level));
    const from = GLOW[step], to = GLOW[step + 1];
    for (let c = 0; c < 3; c++) image.data[4 * i + c] = from[c] + (2 * level - step) * (to[c] - from[c]);
    image.data[4 * i + 3] = 255 * (data[i] >= 1 ? 0.28 : 0.55 * level ** 2); // weaker inside the line
  }
  const canvas = element("canvas", { width: side, height: side });
  canvas.getContext("2d").putImageData(image, 0, 0);
  return canvas;
}

function drawLine(context, path, colour, width) {
  const thickness = Math.max(1.3, width / 220);
  context.lineCap = "round";
  for (const [style, factor] of [["rgb(255 255 255 / 0.7)", 2.2], [colour, 1]]) {
    context.strokeStyle = style;
    context.lineWidth = factor * thickness;
    context.stroke(path);
  }
}

/** The line where the numbers cross `level` (marching squares), scaled to a drawing of the given width. */
function contour({ side, data }, level, width) {
  const path = new Path2D(), scale = width / side;
  const crossing = (a, b) => (level - a) / (b - a), differ = (a, b) => (a >= level) !== (b >= level);
  for (let y = 0; y < side - 1; y++) {
    for (let x = 0; x < side - 1; x++) {
      const i = y * side + x, a = data[i], b = data[i + 1], c = data[i + side + 1], d = data[i + side];
      const points = []; // where the line enters and leaves the square between four neighbouring pixels
      if (differ(a, b)) points.push([x + crossing(a, b), y]);
      if (differ(b, c)) points.push([x + 1, y + crossing(b, c)]);
      if (differ(d, c)) points.push([x + crossing(d, c), y + 1]);
      if (differ(a, d)) points.push([x, y + crossing(a, d)]);
      points.forEach(([px, py], n) => path[n % 2 ? "lineTo" : "moveTo"]((px + 0.5) * scale, (py + 0.5) * scale));
    }
  }
  return path;
}

/** Lines of the visitor's pen: { ink, points: [[x, y], ...] }, where x and y go from 0 to 1. */
function drawLines(context, lines, width) {
  context.lineCap = context.lineJoin = "round";
  context.lineWidth = 0.02 * width;
  for (const { ink, points } of lines) {
    context.strokeStyle = ink;
    context.beginPath();
    for (const [x, y] of points) context.lineTo(x * width, y * width);
    context.stroke();
  }
}

/** A grey picture as numbers; `unit` is the grey value that stands for 1. */
function greyValues(image, unit) {
  const side = image.width, context = element("canvas", { width: side, height: side }).getContext("2d");
  context.drawImage(image, 0, 0);
  const rgba = context.getImageData(0, 0, side, side).data;
  return { side, data: Float32Array.from({ length: side * side }, (_, i) => rgba[4 * i] / unit) };
}

/** A colour for a number from 0 (nearly white) to 1 (nearly the red of the line). */
function heat(level) {
  const stops = [[246, 247, 248], ...GLOW], step = Math.min(2, Math.floor(3 * level));
  return `rgb(${stops[step].map((from, c) => from + (3 * level - step) * (stops[step + 1][c] - from)).join(" ")})`;
}

/** The photo with its patches, one of them framed. */
function drawGrid(canvas, photo, side, column, row) {
  const { context, width } = prepare(canvas), cell = width / side;
  context.drawImage(photo, 0, 0, width, width);
  context.fillStyle = "rgb(255 255 255 / 0.45)";
  for (let i = 1; i < side; i++) {
    context.fillRect(Math.round(i * cell), 0, 1, width);
    context.fillRect(0, Math.round(i * cell), width, 1);
  }
  frame(context, column * cell, row * cell, cell);
}

/** A square cut-out; left, top and size are fractions of the width of the source. */
function drawPart(canvas, source, left, top, size) {
  const { context, width } = prepare(canvas), n = source.width;
  context.drawImage(source, left * n, top * n, size * n, size * n, 0, 0, width, width);
}

/** Frame a cell of a grid. Around a tiny cell the frame is larger than the cell, but it never leaves the canvas. */
function frame(context, x, y, cell) {
  const { width, height } = context.canvas, size = Math.max(cell, width / 24), edge = width / 100;
  const inside = (v, end) => Math.min(end - size - edge, Math.max(edge, v - (size - cell) / 2));
  for (const [colour, thickness] of [["white", width / 60], ["rgb(20 30 40)", width / 150]]) {
    context.strokeStyle = colour;
    context.lineWidth = thickness;
    context.strokeRect(inside(x, width), inside(y, height), size, size);
  }
}
