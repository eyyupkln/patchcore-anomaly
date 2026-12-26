// The pen: visitors draw a defect on a part. The lines go into the picture itself, so for the model they are real.
"use strict";

let stroke; // the line that is being drawn: { ink, points }, see drawLines

const penIsOn = () => $("draw").getAttribute("aria-pressed") === "true";

function connectPen() {
  for (const ink of document.getElementsByName("ink")) ink.style.background = ink.value;
  $("draw").onclick = () => {
    const on = !penIsOn();
    $("draw").setAttribute("aria-pressed", on);
    $("inks").hidden = !on;
    $("stage").classList.toggle("drawing", on);
  };
  $("undo").onclick = undo;
  $("stage").onpointerup = $("stage").onpointercancel = finishLine;
}

/** Draw with the pointer. Returns whether the pen is on. */
function usePen(event) {
  if (!penIsOn()) return false;
  const box = $("stage").getBoundingClientRect();
  const x = (event.clientX - box.left) / box.width, y = (event.clientY - box.top) / box.height;
  if (event.type === "pointerdown" && event.button === 0 && part?.large && !$("draw").disabled) {
    $("stage").setPointerCapture(event.pointerId);
    const ink = document.querySelector("[name=ink]:checked").value;
    stroke = { ink, points: [[x - 0.001, y]] }; // not quite where the next point is, so that a click gives a dot
  }
  stroke?.points.push([x, y]);
  showPen();
  return true;
}

/** Show the line while it is being drawn; the model gets it when the pen is lifted. */
function showPen() {
  if (stroke) drawLines($("picture").getContext("2d"), [stroke], $("picture").width);
}

/** The first line on a part makes a copy of it, a new part with a defect. */
function finishLine() {
  if (!stroke) return;
  const drawn = part.lines ? part
    : { base: part, lines: [], condition: "your drawing", shows: product.name, sure: part.sure };
  drawn.lines.push(stroke);
  stroke = undefined;
  paint(drawn);
  if (drawn !== part) {
    drawn.loaded = Promise.resolve();
    product.tray.push(drawn);
    $("parts").append(tileOf(drawn));
  }
  choosePart(drawn);
}

function undo() {
  const { base, lines, tile } = part;
  lines.pop();
  if (lines.length) {
    paint(part);
    choosePart(part);
    return;
  }
  product.tray.splice(product.tray.indexOf(part), 1);
  tile.remove();
  choosePart(base);
  showTile(base);
}

function paint(p) {
  const mask = element("canvas", { width: info.size, height: info.size });
  drawLines(mask.getContext("2d"), p.lines.map(({ points }) => ({ ink: "white", points })), info.size);
  p.truth = greyValues(mask, 255);
  p.small = withLines(p.base.small, p.lines);
  p.large = withLines(p.base.large, p.lines);
  p.picture = toCanvas(p.small).toDataURL("image/jpeg");
  if (p.tile) p.tile.firstChild.src = p.picture;
  p.version = p.photographed = undefined; // inspect and show it again
}
