// How the model got to its score, in four pictures that follow the spot the visitor points at.
"use strict";

/**
 * `patch` is the number of the patch to explain, `side` the number of patches per side of the picture. `sheet` shows
 * all remembered patches row by row, each with its surroundings, `tile` patches wide.
 */
function explain({ photo, result, product, sheet, tile, side, patch }) {
  const column = patch % side, row = Math.floor(patch / side);
  $("step-patches").textContent = `The picture is cut into ${side * side} patches`;
  drawGrid($("patches"), photo, side, column, row);

  const remembered = product.bank[0], entry = result.nearest[patch];
  const across = Math.ceil(Math.sqrt(remembered)), x = entry % across, y = Math.floor(entry / across);
  $("step-memory").textContent =
    `Each is compared with ${remembered.toLocaleString("en")} remembered patches of good parts`;
  drawMemory($("memory"), sheet, across, x, y);

  const margin = (tile - 1) / 2;
  drawPart($("this-patch"), photo, (column - margin) / side, (row - margin) / side, tile / side);
  drawPart($("closest-patch"), sheet, x / across, y / across, 1 / across);
  $("closest-from").textContent = `from good part ${product.memory_from[entry]} of ${product.n_train}`;
  $("distance").textContent = `Distance ${result.distances[patch].toFixed(2)}`;

  drawDistances($("distances"), result.distances, side, column, row);
  $("largest").textContent = `Largest distance ${result.distances[result.worst].toFixed(2)}. ` +
    `Weighted by how common the match is in memory, it gives the score ${result.raw.toFixed(2)}.` +
    (result.corrected ? ` Less what the missing detail adds everywhere, it is ${result.score.toFixed(2)}.` : "");
}

function drawMemory(canvas, sheet, across, x, y) {
  canvas.style.aspectRatio = `${sheet.width} / ${sheet.height}`;
  const { context, width, height } = prepare(canvas), cell = width / across;
  context.drawImage(sheet, 0, 0, width, height);
  frame(context, x * cell, y * cell, cell);
}

function drawDistances(canvas, distances, side, column, row) {
  const { context, width } = prepare(canvas), cell = width / side;
  const smallest = Math.min(...distances), largest = Math.max(...distances);
  distances.forEach((distance, i) => {
    context.fillStyle = heat((distance - smallest) / (largest - smallest));
    const x = Math.floor(i % side * cell), y = Math.floor(Math.floor(i / side) * cell);
    context.fillRect(x, y, Math.ceil(cell), Math.ceil(cell));
  });
  frame(context, column * cell, row * cell, cell);
}
