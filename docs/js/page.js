// Small helpers for the page.
"use strict";

const $ = (id) => document.getElementById(id);

/** "metal_nut" -> "metal nut" and "Metal nut". Some words are wider than the picture above them, so they may break. */
const words = (name) => name.replaceAll("_", " ").replace(/(tami|nipu)(?=nation|lated)/, "$1\u00ad");
const title = (name) => name[0].toUpperCase() + words(name.slice(1));

/** The product that the page starts with: metal nuts, whose defects are easy to see. */
const firstOf = (products) => products.find(({ name }) => name === "metal_nut") ?? products[0];

/** element("button", { type: "button" }, "Open") */
function element(tag, properties = {}, ...children) {
  const created = Object.assign(document.createElement(tag), properties);
  created.append(...children);
  return created;
}

async function fetchFile(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
  return response;
}

async function loadImage(url) {
  const image = element("img", { src: url });
  await image.decode();
  return image;
}

/** The recorded results of the full models; both parts of the page use them. */
const recorded = fetchFile("results/results.json").then((response) => response.json()).then(({ products }) => products);

/** Start a download only once and keep it as owner[name]; after a failure the next call tries again. */
function once(owner, name, start) {
  owner[name] ??= start().catch((error) => {
    owner[name] = undefined;
    throw error;
  });
  return owner[name];
}
