// The inspection station: choose a part, change the camera, see the verdict and how the model got there.
"use strict";

let info; // model/products.json; info.served: the full models of the API, or null without it
let product; // the selected entry of info.products
// The selected part, { url or blob or lines, condition, shows, sure, small, large, truth, photo, result, version,
// tile }; undefined if there is no picture of the product yet. Recorded parts come with the verdict of the benchmark.
let part;
let spot; // number of the patch under the pointer; undefined: the most unusual one
let version = 0; // goes up when camera or product change: results of an older version are out of date
let working = false;
let smallModel = "loading"; // then "ready" or "failed"; it inspects in the browser, and it recognises products
let waiting = ["Loading the model", "Starting"]; // shown instead of a verdict while the small model is needed

const camera = () => ({ blur: Number($("blur").value), light: Number($("light").value) });
const patchesPerSide = () => info.size / 8;
const isLive = (item) => Boolean(item.bank); // it has a model here; the others only have recorded results
const canExplain = (item) => isLive(item) && !item.served; // only the small models tell the distance of every patch

/** Did the picture have fewer pixels than the model needs? Then it is soft everywhere. */
const isEnlarged = (picture) => picture?.seen < picture?.side;

/** Does the picture show something that the model at hand has never seen? */
const isForeign = ({ recorded: known, shows }) =>
  !known && shows !== undefined && (shows !== product.name || !isLive(product));

// ------------------------------------------------------------------------------------------ inspecting

const canInspect = (p) => Boolean(p.recorded) || smallModel === "ready" ||
  Boolean(product.served) && (p.shows !== undefined || smallModel === "failed");

/** Inspect the selected part first and then the rest of the tray, until all have a result for the present camera. */
async function work() {
  if (working) return;
  working = true;
  for (let next; (next = [part, ...product.tray].find((p) => p && p.version !== version && canInspect(p)));) {
    const now = version, { name } = product;
    try {
      await loadPart(next);
      const { small } = next;
      // The signatures come from the small model, and your own products are not among them.
      if (next.shows === undefined)
        Object.assign(next, smallModel === "ready" && name in info.signatures ? await recognise(next.blob, name)
          : { shows: name });
      const relative = isEnlarged(small) && Boolean(next.sure); // without knowing the product, anything could pass
      const result = next.recorded ? next.result
        : isForeign(next) ? undefined : await inspectWith(product, throughCamera(small, camera()), relative);
      if (now !== version || small !== next.small) continue; // something changed meanwhile
      const home = info.products.find((item) => item.name === next.shows);
      if (next === part && home && home !== product) {
        product.tray.splice(product.tray.indexOf(next), 1);
        chooseProduct(home, next);
        continue;
      }
      next.result = result;
      next.error = undefined;
    } catch (error) {
      if (now !== version) continue;
      console.error(error);
      next.result = undefined;
      next.error = "The part could not be loaded. Check your connection and choose it again.";
    }
    next.version = now;
    showTile(next);
    if (next === part) show();
  }
  working = false;
}

async function inspectWith(item, picture, relative) {
  if (item.served) return judgeServed(await askServer(item.name, picture, relative));
  return judge(await inspect(picture, await once(item, "memory", () => loadBank(`model/${item.name}.bin`, item.bank))));
}

/** Prepare the pictures of a part: `small` is what the model gets, `large` is for the screen. */
function loadPart(p) {
  const { served, inside = 1 } = product, side = info.size, share = p.recorded ? 1 : inside; // those are cut already
  const read = async (ending, ...sides) =>
    readPicture(p.blob ?? await (await fetchFile(p.url + ending)).blob(), share, ...sides);
  return once(p, "loaded", async () => {
    if (p.masked ?? (p.url && p.condition !== "good"))
      p.truth = greyValues(toCanvas((await read("_truth.png", side))[0]), 255);
    if (p.recorded) {
      const level = greyValues(await loadImage(`${p.url}_map.png`), 100); // 100: on the red line, see export_web.py
      p.result = { score: p.score, reject: p.score >= p.limit, level };
    }
    // The small models have a copy of their own, without JPEG artefacts. The full ones see a smaller part of the
    // picture, and more of its details: that comes from the large copy.
    if (p.blob || p.recorded || served) [p.small, p.large] = await read(".jpg", side, 2 * side);
    else [[p.small], [p.large]] = await Promise.all([read(".png", side), read(".jpg", 2 * side)]);
  });
}

/**
 * The product in a picture: surely the one with the nearest signature, if that is clearly nearer than the second one.
 * Otherwise, if one of these two is the product that the visitor has selected, that one is meant.
 */
async function recognise(blob, selected) {
  const known = Object.entries(info.signatures), [whole] = await readPicture(blob, 1, info.size);
  const signature = await signatureOf(whole, known[0][1].length);
  const distance = (other) => Math.hypot(...other.map((v, i) => v - signature[i]));
  const ranked = known.map(([name, other]) => ({ name, far: distance(other) })).sort((a, b) => a.far - b.far);
  const [first, second] = ranked;
  if (!second || first.far < info.clearly * second.far) return { shows: first.name, sure: true };
  return { shows: [first.name, second.name].includes(selected) ? selected : "" };
}

/** What the numbers of the model mean for this product. */
function judge(answer) {
  const { threshold, drift_limit, map_min, map_max } = product, sorted = answer.distances.slice().sort();
  return {
    ...answer,
    reject: answer.score >= threshold,
    unfamiliar: sorted[(sorted.length - 1) >> 1] > drift_limit, // even the median patch is far from the memory
    worst: answer.distances.indexOf(sorted.at(-1)),
    level: { side: info.size, data: answer.map.map((v) => (v - map_min) / (map_max - map_min)) },
  };
}

/** The same for an answer of the API, which applies the limits itself. */
function judgeServed({ score, raw_score, is_defect, drift_warning, inference_ms, level }) {
  const highest = Math.max(...level.data), peak = [...level.data.keys()].filter((i) => level.data[i] === highest);
  const middle = peak[peak.length >> 1];
  const row = Math.floor(middle / level.side / 8), column = Math.floor(middle % level.side / 8);
  return { score, level, corrected: raw_score > score, reject: is_defect, unfamiliar: drift_warning,
    seconds: inference_ms / 1000,
    worst: row * patchesPerSide() + column };
}

// -------------------------------------------------------------------------------------------- choosing

const NETWORKS = { wide_resnet50_2: "WideResNet-50", resnet18: "ResNet-18" };

/** Go to a product and select one of its parts, or else the picture `own` of a visitor. */
function chooseProduct(item, own) {
  product = item;
  product.tray ??= item.parts.map((p) => {
    const url = `${p.recorded ? "results" : "samples"}/${item.name}/${p.file}`;
    return { ...p, shows: item.name, url, picture: `${url}.jpg` };
  });
  if (own) {
    own.loaded = undefined; // the model of this product may see another part of the picture
    product.tray.push(own);
  }
  for (const tab of $("products").children) tab.setAttribute("aria-pressed", tab.textContent === title(item.name));
  const patches = item.bank?.[0].toLocaleString("en"), { tp, fn, fp, tn } = item.test_set ?? {};
  const small = canExplain(item);
  $("model-facts").textContent = !isLive(item) ? "Recorded results of the full model"
    : small ? `Small model for the browser: ResNet-18, ${patches} patches remembered from ${item.n_train} good parts`
      : `Full model, run by the API: ${NETWORKS[item.backbone] ?? item.backbone}, ${patches} remembered patches`;
  $("live-note").textContent = !item.test_set ? "" :
    `On all test pictures of this product, the ${small ? "small model catches" : "full model caught"} ` +
    `${tp} of ${tp + fn} defective parts and ${small ? "rejects" : "rejected"} ${fp} of ${fp + tn} good ones.`;
  $("tray-result").textContent = "";
  $("hint").hidden = !item.parts.length; // it speaks of the pictures above
  $("hint").textContent = isLive(item) ? "For a useful verdict, the part must be photographed like those above, " +
    "sharp and with at least 256 pixels per side."
    : `These are recorded results. ${wayToInspect(item.name)}`;
  $("parts").replaceChildren(...product.tray.map(tileOf));
  version++;
  choosePart(own ?? product.tray.find((p) => p.condition !== "good") ?? product.tray[0]);
}

const wayToInspect = (name) => info.served
  ? `To inspect your own pictures, copy ${name}.pt into the folder models and reload the page.`
  : "This product has no live model yet, so your own pictures of it cannot be inspected.";

function choosePart(p) {
  if (p?.recorded && !$("reset").disabled) resetCamera(); // a recorded picture was taken with the camera as it was
  part = p;
  spot = undefined;
  $("open-message").textContent = "";
  $("undo").disabled = !p?.lines;
  if (p?.error) p.version = undefined; // try again
  for (const { tile } of product.tray) tile.setAttribute("aria-pressed", tile === p.tile);
  show();
  if (!p) return;
  loadPart(p).then(show, () => {}); // the photo need not wait for the verdict; work() reports errors
  work();
}

async function openPicture(file) {
  if (!file || !product) return;
  const own = { blob: file, picture: URL.createObjectURL(file) }, { tray } = product;
  try {
    await loadPart(own);
  } catch {
    $("open-message").textContent = `${file.name} is not a picture. Choose a PNG, JPEG or WebP file.`;
    return;
  }
  tray.push(own);
  if (tray !== product.tray) return; // another product has been chosen meanwhile
  $("parts").append(tileOf(own));
  choosePart(own);
}

function tileOf(p) {
  p.tile = element("button", { type: "button", onclick: () => choosePart(p) },
    element("img", { src: p.picture, alt: "" }), title(p.condition ?? "your picture"));
  showTile(p);
  return p.tile;
}

function resetCamera() {
  $("blur").value = 0;
  $("light").value = 1;
  changeCamera();
}

function changeCamera() {
  const { blur, light } = camera();
  $("blur-value").textContent = blur ? `${blur.toFixed(1)} px` : "Sharp";
  $("light-value").textContent = `${Math.round(100 * light)}\u00a0%`;
  $("reset").disabled = !blur && light === 1;
  if (!product) return;
  version++;
  product.tray.forEach(showTile);
  show();
  work();
}

// --------------------------------------------------------------------------------------------- showing

/** The verdict on a tile of the tray, and the count below the tray. */
function showTile(p) {
  const verdict = p.version !== version ? "" : p.result ? p.result.reject ? "reject" : "pass" : "none";
  p.tile.dataset.verdict = verdict;
  p.tile.title = { reject: "Rejected", pass: "Passed", none: "Not inspected" }[verdict] ?? "";
  const known = product.tray.filter((q) => q.condition);
  const count = (good) => {
    const group = known.filter((q) => q.result && (q.condition === "good") === good);
    return `${group.filter((q) => q.result.reject).length} of ${group.length}`;
  };
  $("tray-result").textContent = !known.length ? "" : known.every((q) => q.version === version)
    ? `Defects caught: ${count(false)}. Good parts rejected: ${count(true)}.`
    : known.every(canInspect) ? "Inspecting the tray" : "";
}

function show() {
  const [headline, text] = part ? verdictOn(part)
    : ["No picture yet", "Open a picture of this product to inspect it."];
  $("verdict").dataset.verdict = headline.toLowerCase(); // sets the colour
  $("verdict-title").textContent = headline;
  $("verdict-text").textContent = text;
  $("facts").replaceChildren(...Object.entries(part ? factsOn(part) : {}).flatMap(([term, fact]) =>
    [element("dt", {}, term), element("dd", {}, ...[fact].flat())]));
  $("facts").classList.toggle("doubtful", Boolean(part?.result && doubtAbout(part)));
  $("explanation").hidden = !canExplain(product) || !part || isForeign(part);
  $("progress").hidden = smallModel !== "loading" || !part || canInspect(part);
  $("camera").disabled = Boolean(part?.recorded);
  $("draw").disabled = !part || Boolean(part.recorded) || isForeign(part);
  $("inks").hidden = $("draw").disabled || !penIsOn();
  $("layer-truth").disabled = !part?.truth;
  showScores();
  showPicture();
  showSpot();
}

function verdictOn(p) {
  const { result, error, shows } = p;
  if (error) return ["Not inspected", error];
  if (shows === "")
    return ["Not inspected",
      `This is none of the ${Object.keys(info.signatures).length} products that the page knows.`];
  if (isForeign(p))
    return ["Not inspected", `This was recognised as ${words(shows)}. ` + (info.served
      ? `Copy ${shows}.pt into the folder models and reload the page to inspect it.`
      : "There is no live model for it, so the part may be good or defective.")];
  if (!result) return canInspect(p) ? ["Inspecting", ""] : waiting;
  const score = result.score.toFixed(2), limit = (p.limit ?? product.threshold).toFixed(2);
  return result.reject ? ["Reject", `Score ${score}, above the limit of ${limit}`]
    : ["Pass", `Score ${score}, below the limit of ${limit}`];
}

/** Why the verdict may be wrong; empty if nothing speaks against it. */
function doubtAbout({ small, result }) {
  if (isEnlarged(small))
    return `Enlarged from ${small.seen} to ${small.side} pixels, the picture lacks detail. ` + (result.corrected
      ? "Only what stands out from the rest of it counts, so a small defect can be missed."
      : "The verdict may be wrong.");
  return result.unfamiliar
    ? "Nearly the whole picture looks unfamiliar. Check focus, light and product before you trust the verdict." : "";
}

function factsOn(p) {
  const { result, condition, shows } = p;
  if (isForeign(p)) return recordOf(shows);
  if (!result) return {};
  const verdictIs = (condition === "good") !== result.reject ? "right."
    : result.reject ? "wrong, a false alarm." : "wrong, the defect was missed.";
  const check = doubtAbout(p) || // models of older versions cannot tell whether a picture looks unfamiliar
    (result.unfamiliar === false ? "The picture as a whole looks like the training pictures." : "");
  return {
    "Actual condition": condition ? `${title(condition)}. The verdict is ${verdictIs}`
      : `Only you know: this is your picture. It was inspected as ${words(shows)}.`,
    ...(check && { "Picture check": check }),
    ...(p.recorded
      ? { "Source": "Recorded in the benchmark: the full model judged the original picture. You see a small copy." }
      : { "Time": `${result.seconds.toFixed(2)} s ${product.served ? "in the API" : "in this browser"}` }),
  };
}

function showPicture() {
  if (!part) prepare($("picture")); // clears it
  if (!part?.large) return;
  if (part.photographed !== version) part.photo = toCanvas(throughCamera(part.large, camera()));
  part.photographed = version;
  drawResult($("picture"), part.photo, {
    map: part.result?.level,
    truth: $("layer-truth").checked && part.truth,
    glow: $("layer-glow").checked,
    line: $("layer-line").checked,
  });
  showPen();
}

/** Histogram of the good training parts, with the limit and this part. */
function showScores() {
  const { normal_scores: scores, threshold: limit } = product, result = part?.result, bins = 24;
  $("scores").hidden = !scores.length;
  if (!scores.length) return; // a full model from before version 1.3
  const all = [...scores, limit, ...(result ? [result.score] : [])], first = Math.min(...all), last = Math.max(...all);
  const from = first - 0.06 * (last - first), to = last + 0.08 * (last - first);
  const place = (value) => (value - from) / (to - from);
  const counts = new Array(bins).fill(0);
  for (const score of scores) counts[Math.floor(place(score) * bins)]++;

  const mark = (className, left, text = "", more = {}) => {
    const created = element("i", { className }, text);
    Object.assign(created.style, { left: `${100 * left}%`, ...more });
    return created;
  };
  const bar = (n, i) => mark("bar", i / bins, "", // the highest bar leaves room for the two labels
    { width: `${100 / bins}%`, height: `${60 * n / Math.max(...counts)}%` });
  const line = (className, value, text) =>
    mark(`${className} ${place(value) > 0.75 ? "flip" : ""}`, place(value), text);
  $("score-chart").replaceChildren(
    ...counts.map(bar),
    line("limit", limit, "Limit"),
    ...(result ? [line(`this ${result.reject ? "reject" : "pass"}`, result.score, "This part")] : []));
  $("score-chart").setAttribute("aria-label", `Scores of ${scores.length} good parts ` +
    `from ${scores[0].toFixed(2)} to ${scores.at(-1).toFixed(2)}; limit ${limit.toFixed(2)}` +
    (result ? `; this part ${result.score.toFixed(2)}` : ""));
  $("score-caption").textContent = `Scores of the ${scores.length} good training parts, ` +
    "each given by a model that had not seen the part. The limit is their 99th percentile.";
}

/** Explain the patch under the pointer, or else the one that decided. */
async function showSpot() {
  const { result, photo } = part ?? {}, side = patchesPerSide(), { name } = product;
  $("marker").hidden = result?.worst === undefined; // recorded results do not tell
  if ($("marker").hidden || !photo) return;
  const patch = spot ?? result.worst, percent = (n) => `${100 * n / side}%`;
  const left = percent(patch % side), top = percent(Math.floor(patch / side));
  Object.assign($("marker").style, { left, top, width: percent(1) });
  if (!canExplain(product)) return;
  const sheet = await once(product, "sheet", () => loadImage(`model/${name}.webp`)).catch(console.error);
  if (sheet && part.result === result && patch === (spot ?? result.worst))
    explain({ photo, result, product, sheet, tile: info.tile, side, patch });
}

function lookAt(patch) {
  if (patch === spot || !part?.result || !canExplain(product)) return;
  spot = patch;
  showSpot();
}

function followPointer(event) {
  const box = $("stage").getBoundingClientRect(), side = info && patchesPerSide();
  const column = Math.floor((event.clientX - box.left) / box.width * side);
  const row = Math.floor((event.clientY - box.top) / box.height * side);
  if (column >= 0 && column < side && row >= 0 && row < side) lookAt(row * side + column);
}

function followKeys(event) {
  const step = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[event.key];
  if (event.key === "Escape") lookAt(undefined);
  if (!step || !part?.result) return;
  event.preventDefault();
  const side = patchesPerSide(), patch = spot ?? part.result.worst, clip = (n) => Math.min(side - 1, Math.max(0, n));
  lookAt(clip(Math.floor(patch / side) + step[1]) * side + clip(patch % side + step[0]));
}

// -------------------------------------------------------------------------------------------- start-up

function connectControls() {
  $("blur").oninput = $("light").oninput = changeCamera;
  $("reset").onclick = resetCamera;
  for (const layer of ["layer-glow", "layer-line", "layer-truth"]) $(layer).onchange = () => part && showPicture();
  connectPen();
  $("stage").onpointermove = $("stage").onpointerdown = (event) => usePen(event) || followPointer(event);
  $("stage").onpointerleave = (event) => event.pointerType === "mouse" && lookAt(undefined);
  $("stage").onkeydown = followKeys;
  $("open").onclick = () => $("file").click();
  $("file").onchange = ({ target }) => {
    openPicture(target.files[0]);
    target.value = ""; // so that the same file can be chosen again
  };
  $("inspection").ondragover = (event) => event.preventDefault();
  $("inspection").ondrop = (event) => {
    event.preventDefault();
    openPicture(event.dataTransfer.files[0]);
  };
}

async function loadProducts() {
  const json = async (url) => (await fetchFile(url)).json();
  const [small, served, records] =
    await Promise.all([json("model/products.json"), json("server.json"), recorded.catch(() => [])]);
  const usable = (served ?? []).filter((model) => model.threshold !== null && model.size === small.size);
  // The recorded results only count for the model that achieved them; its threshold gives it away.
  const recordFor = (model) => records.find((p) => p.name === model.name && p.threshold === model.threshold);
  // Every product appears once: with its full model, or else its small one, or else with recorded results alone.
  const products = new Map([
    ...records.map((p) => ({ name: p.name, normal_scores: [], test_set: p })),
    ...small.products,
    ...usable.map((model) => ({ ...model, served: true, test_set: recordFor(model) })),
  ].map((item) => [item.name, item]));
  for (const item of products.values())
    if (!item.parts?.length) item.parts = recordedParts(records.find(({ name }) => name === item.name));
  return { ...small, served, products: [...products.values()].sort((a, b) => a.name.localeCompare(b.name)) };
}

/** The test pictures in the recorded results of a product, good parts first. */
function recordedParts(record) {
  const isGood = (p) => p.condition === "good";
  return (record?.examples ?? []).map((p) => ({ ...p, recorded: true, limit: record.threshold }))
    .sort((a, b) => isGood(b) - isGood(a));
}

async function startInspection() {
  connectControls();
  try {
    info = await loadProducts();
    if (info.products.some((p) => p.served))
      $("where").textContent = "The API that serves this page runs the full models; pictures go only there.";
    const tabOf = (item) => element("button", { type: "button", onclick: () => chooseProduct(item),
      className: isLive(item) ? "live" : "" }, title(item.name));
    $("products").append(...info.products.map(tabOf));
    $("products").classList.toggle("mixed", !info.products.every(isLive)); // then a dot tells which ones are live
    $("legend").hidden = info.products.every(isLive);
    chooseProduct(info.products.find(isLive) ?? info.products[0]);
    changeCamera();
    $("open").disabled = false; // from here on it does something
    new ResizeObserver(show).observe($("stage"));
    const megabytes = (bytes) => (bytes / 2 ** 20).toFixed(1);
    await loadModel("model/model.onnx", (bytes) => {
      $("progress").value = bytes / info.model_bytes;
      if (bytes < info.model_bytes) waiting[1] = `${megabytes(bytes)} of ${megabytes(info.model_bytes)} MB`;
      if (part && !canInspect(part)) $("verdict-text").textContent = waiting[1];
    });
    smallModel = "ready";
  } catch (error) {
    console.error(error);
    smallModel = "failed";
    waiting = ["The model could not be loaded",
      "Check your connection and reload the page. The results below work without it."];
    [$("verdict-title").textContent, $("verdict-text").textContent] = waiting;
    $("progress").hidden = true;
  }
  if (!part) return;
  show();
  work();
}

startInspection();
