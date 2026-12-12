// Small helpers shared by the image and text pages.

export const $ = (id) => document.getElementById(id);

export async function api(path, body) {
  const opts = body === undefined ? {} : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
  const r = await fetch(path, opts);
  const data = await r.json();
  if (!r.ok) throw new Error(data.error || r.statusText);
  return data;
}

/** tiny DOM builder: h("div", {class: "x"}, "text", child, …) */
export function h(tag, props = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === "class") el.className = v;
    else if (k === "style") el.style.cssText = v;
    else el.setAttribute(k, v);
  }
  el.append(...children.flat().filter((c) => c != null && c !== false));
  return el;
}

/** explanation texts are generated locally from numbers + fixed labels */
export function setRichText(el, html) {
  const doc = new DOMParser().parseFromString(`<div>${html}</div>`, "text/html");
  el.replaceChildren(...doc.body.firstChild.childNodes);
}

export const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
export const fmt = (v, d = 3) => (v == null || !Number.isFinite(v) ? "–" : v.toFixed(d));
export const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
export const nextFrame = () => new Promise((r) => requestAnimationFrame(r));

/** decode {s, v} compact arrays from the server */
export const denorm = (o) => (o && o.v ? o.v.map((r) => (Array.isArray(r) ? r.map((x) => x * o.s) : r * o.s)) : null);
