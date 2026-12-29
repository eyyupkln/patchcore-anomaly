// The models. The small ones run here: model/model.onnx holds everything from the picture to the score (see
// patchcore/export.py), this file only feeds it and hands out what it returns. `ort` is ONNX Runtime Web, loaded in
// index.html. The full ones run in api.py, if that serves this page.
"use strict";

const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225]; // ImageNet normalisation, see patchcore/data.py

let session;

/** Download a file and tell on the way how many bytes are here. */
async function download(url, onProgress) {
  const chunks = [];
  let loaded = 0;
  for (const reader = (await fetchFile(url)).body.getReader(); ;) {
    const { done, value } = await reader.read();
    if (done) return new Blob(chunks).arrayBuffer();
    chunks.push(value);
    onProgress(loaded += value.length);
  }
}

async function loadModel(url, onProgress) {
  ort.env.wasm.numThreads = 1; // more threads need HTTP headers that GitHub Pages cannot send
  ort.env.wasm.proxy = true; // compute in a worker, so that the page stays responsive
  session = await ort.InferenceSession.create(await download(url, onProgress));
}

/** The memory bank of a product: `shape` = [patches, numbers per patch], 16 bits per number. */
async function loadBank(url, shape, onProgress) {
  return { shape, data: new Uint16Array(await download(url, onProgress)) };
}

/** Inspect one picture. Every patch gets its distance to the most similar remembered patch, and that one's number. */
async function inspect({ side, rgb }, bank) {
  const input = new Float32Array(3 * side * side);
  for (let i = 0; i < side * side; i++)
    for (let c = 0; c < 3; c++) input[c * side * side + i] = (rgb[3 * i + c] / 255 - MEAN[c]) / STD[c];
  const start = performance.now();
  const output = await session.run({ // both arrays move to the worker, so the bank goes as a copy
    picture: new ort.Tensor("float32", input, [1, 3, side, side]),
    bank: new ort.Tensor("float16", bank.data.slice(), bank.shape),
  });
  return {
    score: output.score.data[0],
    map: output.anomaly_map.data,
    distances: output.distances.data,
    nearest: output.nearest.data,
    signature: output.signature.data,
    seconds: (performance.now() - start) / 1000,
  };
}

/** The mean patch feature sums up a picture and tells the products apart. No memory is needed for it. */
async function signatureOf(picture, length) {
  return (await inspect(picture, { shape: [16, length], data: new Uint16Array(16 * length) })).signature;
}

/**
 * Inspect one picture with the full model of a product, in the API. With `relative`, only what stands out from the rest
 * of the picture counts, see overall_distance in patchcore/inference.py.
 */
async function askServer(name, picture, relative) {
  const form = new FormData();
  form.append("file", await new Promise((done) => toCanvas(picture).toBlob(done)), "part.png");
  const query = `grey_map=true&cropped=true&relative=${relative}`;
  const response = await fetch(`predict/${name}?${query}`, { method: "POST", body: form });
  if (!response.ok) throw new Error(`predict/${name}: HTTP ${response.status}`);
  const answer = await response.json();
  const map = await loadImage(`data:image/png;base64,${answer.grey_map_png_base64}`);
  return { ...answer, level: greyValues(map, 100) }; // 100: on the red line
}
