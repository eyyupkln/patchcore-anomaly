// The recorded results of the full model: a sortable table of the products, and test pictures of the selected one.
"use strict";

const columns = { name: (p) => p.name, auroc: (p) => p.image_auroc, caught: (p) => p.recall, alarms: (p) => p.fpr };

let tested; // the products of results/results.json, each with its row of the table
let selected; // the one whose pictures are shown
let order = { column: "caught", down: true };

function showTable() {
  const value = columns[order.column], compare = (a, b) => (value(a) > value(b)) - (value(a) < value(b));
  const sorted = [...tested].sort((a, b) => order.down ? compare(b, a) : compare(a, b));
  $("product-table").tBodies[0].replaceChildren(...sorted.map((p) => p.row));
  for (const head of $("product-table").tHead.rows[0].cells) {
    const active = head.dataset.column === order.column;
    head.setAttribute("aria-sort", active ? order.down ? "descending" : "ascending" : "none");
  }
}

function rowOf(p) {
  const photo = `results/${p.name}/${p.examples.find((e) => e.condition === "good").file}.jpg`;
  const bar = element("i");
  bar.style.setProperty("--share", p.recall);
  const button = element("button", { type: "button" }, element("img", { src: photo, alt: "" }), title(p.name));
  return element("tr", { onclick: () => showGallery(p) },
    element("th", { scope: "row" }, button),
    element("td", {}, `${(100 * p.image_auroc).toFixed(1)}\u00a0%`),
    element("td", {}, bar, element("span", {}, `${p.tp} of ${p.tp + p.fn}`)),
    element("td", {}, `${p.fp} of ${p.fp + p.tn}`));
}

function showGallery(p) {
  selected = p;
  for (const other of tested) other.row.setAttribute("aria-current", other === p);
  $("gallery-title").textContent = `${title(p.name)}, limit ${p.threshold.toFixed(2)}`;
  for (const group of ["clear", "hard"])
    $(group).replaceChildren(...p.examples.filter((e) => e.group === group).map((e) => cardOf(p, e)));
  drawGallery();
}

function cardOf(p, example) {
  const good = example.condition === "good", reject = example.score >= p.threshold;
  const outcome = good ? reject ? "False alarm" : "Passed" : reject ? "Caught" : "Missed";
  example.canvas = element("canvas");
  example.canvas.setAttribute("role", "img");
  example.canvas.setAttribute("aria-label", `${title(example.condition)}, ${outcome.toLowerCase()}`);
  return element("figure", {}, example.canvas, element("figcaption", {}, title(example.condition),
    element("span", { className: `outcome ${good === reject ? "wrong" : "right"}` }, outcome),
    element("br"), `Score ${example.score.toFixed(2)}`));
}

/** The results of one product in a sentence, with a link to its pictures; nothing for products without results. */
function recordOf(name) {
  const p = tested?.find((other) => other.name === name);
  return p ? { [`The full model on ${words(name)}`]: [
    `In the benchmark, not on this picture: ${p.tp} of ${p.tp + p.fn} defects caught, ` +
    `${p.fp} of ${p.fp + p.tn} good parts rejected. `,
    element("a", { href: "#results", onclick: () => showGallery(p) }, "See its pictures")] } : {};
}

/** Draw the pictures of the selected product, with the layers that are switched on. */
function drawGallery() {
  for (const example of selected.examples) {
    const file = `results/${selected.name}/${example.file}`;
    once(example, "pictures", () => Promise.all([
      loadImage(`${file}.jpg`),
      loadImage(`${file}_map.png`).then((image) => greyValues(image, 100)), // 100: on the red line, see export_web.py
      example.condition !== "good" && loadImage(`${file}_truth.png`).then((image) => greyValues(image, 255)),
    ])).then(([photo, map, truth]) => drawResult(example.canvas, photo, {
      map: $("gallery-model").checked && map,
      truth: $("gallery-truth").checked && truth,
    })).catch(console.error);
  }
}

async function startResults() {
  tested = await recorded;
  for (const p of tested) p.row = rowOf(p);
  for (const head of $("product-table").tHead.rows[0].cells) {
    head.onclick = () => { // a second click on the same column turns the order round
      const { column } = head.dataset;
      order = { column, down: column === order.column ? !order.down : column !== "name" };
      showTable();
    };
  }
  $("gallery-model").onchange = $("gallery-truth").onchange = drawGallery;
  showTable();
  showGallery(tested.find((p) => p.name === "metal_nut") ?? tested[0]);
}

startResults().catch((error) => {
  console.error(error);
  $("gallery-title").textContent = "The results could not be loaded. Check your connection and reload the page.";
});
