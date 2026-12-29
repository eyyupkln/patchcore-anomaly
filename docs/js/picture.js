// Pictures as plain RGB values: { side, rgb } is a square picture with 3 numbers per pixel, row by row. Pictures from a
// file also tell how many pixels per side they had there: `seen`. If that is less than `side`, they were enlarged.
// The model must see the same numbers as in training, so nothing here is left to the browser's own scaling.
"use strict";

/**
 * Any picture file, as squares of the given sides. `inside` is what the model gets to see (compare model_view in
 * patchcore/data.py): 1 for the whole picture, squeezed; or else a central square, this share of the shorter side.
 */
async function readPicture(blob, inside, ...sides) {
  const bitmap = await createImageBitmap(blob, { colorSpaceConversion: "none" });
  const square = Math.round(inside * Math.min(bitmap.width, bitmap.height));
  const [seenWidth, seenHeight] = inside < 1 ? [square, square] : [bitmap.width, bitmap.height];
  const left = Math.round((bitmap.width - seenWidth) / 2), top = Math.round((bitmap.height - seenHeight) / 2);
  const shrink = Math.min(1, 4000 / Math.max(seenWidth, seenHeight)); // phones limit the size of a canvas
  const width = Math.round(seenWidth * shrink), height = Math.round(seenHeight * shrink);
  const canvas = element("canvas", { width, height });
  canvas.getContext("2d").drawImage(bitmap, left, top, seenWidth, seenHeight, 0, 0, width, height);
  const rgb = valuesOf(canvas), seen = Math.min(seenWidth, seenHeight);
  return sides.map((side) => ({ side, seen, rgb: side === width && side === height ? rgb
    : resizeRows(resizeRows(rgb, width, height, side), height, side, side) }));
}

/**
 * A visitor's picture without the frame that a screenshot of a photo often has: a line, or a strip of the page around
 * it. Nothing like that was in the training pictures, so the model would mark it. Without a frame, the file itself.
 */
async function withoutFrame(file) {
  const bitmap = await createImageBitmap(file, { colorSpaceConversion: "none" }), { width, height } = bitmap;
  if (Math.max(width, height) > 4000) return file; // too large for the canvas of a phone, and for a screenshot
  const canvas = element("canvas", { width, height });
  canvas.getContext("2d").drawImage(bitmap, 0, 0);
  const widths = frameOf(valuesOf(canvas), width, height);
  if (!Math.max(...widths)) return file;
  const more = Math.round(0.02 * Math.min(width, height)); // where its corners are round, a frame reaches further in
  const [left, right, top, bottom] = widths.map((found) => found + more);
  const photo = element("canvas", { width: width - left - right, height: height - top - bottom });
  photo.getContext("2d").drawImage(canvas, -left, -top);
  return new Promise((done) => photo.toBlob(done));
}

/**
 * The width of the frame at the left, right, top and bottom. The line next to the photo has one colour and differs from
 * the photo along the whole side. In the test pictures, no edge does that so close to the border.
 */
function frameOf(rgb, width, height) {
  const differ = (a, b) =>
    Math.max(Math.abs(rgb[a] - rgb[b]), Math.abs(rgb[a + 1] - rgb[b + 1]), Math.abs(rgb[a + 2] - rgb[b + 2]));
  const cut = (depth, length, at) => { // at(i, p): the pixel i steps from the border, p steps along it
    const from = Math.round(0.1 * length), to = length - from; // the corners may be round
    let found = 0;
    for (let i = 0; i < 0.06 * depth; i++) {
      let edge = 0;
      for (let p = from; p < to; p++)
        edge += differ(at(i, p), at(i, length >> 1)) <= 16 && differ(at(i, p), at(i + 2, p)) > 24;
      if (edge >= 0.9 * (to - from)) found = i + 2;
    }
    return found;
  };
  return [
    cut(width, height, (i, p) => 3 * (p * width + i)),
    cut(width, height, (i, p) => 3 * (p * width + width - 1 - i)),
    cut(height, width, (i, p) => 3 * (i * width + p)),
    cut(height, width, (i, p) => 3 * ((height - 1 - i) * width + p)),
  ];
}

function valuesOf(canvas) {
  const { width, height } = canvas, rgba = canvas.getContext("2d").getImageData(0, 0, width, height).data;
  const rgb = new Uint8ClampedArray(3 * width * height);
  for (let i = 0; i < width * height; i++) for (let c = 0; c < 3; c++) rgb[3 * i + c] = rgba[4 * i + c];
  return rgb;
}

/**
 * Scale every row to `side` pixels and return the picture transposed, so that a second call does the columns.
 * Same triangle filter as Pillow, which prepared the training pictures: a picture that is a little sharper or softer
 * than those in training gets a different score.
 */
function resizeRows(source, width, height, side) {
  const scale = width / side, reach = Math.max(scale, 1);
  const result = new Uint8ClampedArray(side * height * 3);
  for (let x = 0; x < side; x++) {
    const centre = (x + 0.5) * scale;
    const first = Math.max(0, Math.floor(centre - reach + 0.5));
    const last = Math.min(width, Math.floor(centre + reach + 0.5));
    const weights = [];
    for (let i = first; i < last; i++) weights.push(Math.max(0, 1 - Math.abs(i + 0.5 - centre) / reach));
    const total = weights.reduce((a, b) => a + b);
    for (let y = 0; y < height; y++) {
      for (let c = 0; c < 3; c++) {
        let sum = 0;
        for (let i = first; i < last; i++) sum += weights[i - first] * source[(y * width + i) * 3 + c];
        result[(x * height + y) * 3 + c] = Math.round(sum / total);
      }
    }
  }
  return result;
}

/** What a camera with other light or a wrong focus would have seen. `blur` is in pixels of a 224 x 224 picture. */
function throughCamera({ side, rgb }, { light, blur }) {
  if (light !== 1) rgb = Uint8ClampedArray.from(rgb, (value) => value * light);
  if (blur > 0) rgb = blurRows(blurRows(rgb, side, blur * side / 224), side, blur * side / 224);
  return { side, rgb };
}

/** Gaussian blur along the rows; transposes like resizeRows. */
function blurRows(source, side, sigma) {
  const reach = Math.ceil(3 * sigma), weights = [];
  for (let i = -reach; i <= reach; i++) weights.push(Math.exp(-(i * i) / (2 * sigma * sigma)));
  const total = weights.reduce((a, b) => a + b);
  const result = new Uint8ClampedArray(source.length);
  for (let y = 0; y < side; y++) {
    for (let x = 0; x < side; x++) {
      for (let c = 0; c < 3; c++) {
        let sum = 0;
        for (let i = -reach; i <= reach; i++) {
          const column = Math.min(side - 1, Math.max(0, x + i));
          sum += weights[i + reach] * source[(y * side + column) * 3 + c];
        }
        result[(x * side + y) * 3 + c] = sum / total;
      }
    }
  }
  return result;
}

/** The same picture with lines on it, see drawLines. */
function withLines(picture, lines) {
  const canvas = toCanvas(picture);
  drawLines(canvas.getContext("2d"), lines, picture.side);
  return { ...picture, rgb: valuesOf(canvas) };
}

/** The picture on a canvas of its own, ready to be drawn at any size. */
function toCanvas({ side, rgb }) {
  const image = new ImageData(side, side);
  for (let i = 0; i < side * side; i++) {
    for (let c = 0; c < 3; c++) image.data[4 * i + c] = rgb[3 * i + c];
    image.data[4 * i + 3] = 255;
  }
  const canvas = element("canvas", { width: side, height: side });
  canvas.getContext("2d").putImageData(image, 0, 0);
  return canvas;
}
