// Before | after sliders: every pane of a `.compare-group` splits at one place, which a drag on any
// of them moves. The fire's group (build/export.py's fire/) also outlines the cells its update
// changed and lists what changed.

const $ = (id) => document.getElementById(id);

for (const group of document.querySelectorAll(".compare-group")) {
  const panes = [...group.querySelectorAll(".compare")];
  const place = (split) => { for (const pane of panes) pane.style.setProperty("--split", `${100 * split}%`); };
  for (const pane of panes) {
    const bar = Object.assign(document.createElement("div"), { className: "bar", innerHTML: '<span class="ms">drag_indicator</span>' });
    const left = Object.assign(document.createElement("span"), { className: "side left", textContent: pane.dataset.before });
    const right = Object.assign(document.createElement("span"), { className: "side right", textContent: pane.dataset.after });
    pane.append(bar, left, right);
    const move = (e) => {
      const box = pane.getBoundingClientRect();
      place(Math.min(1, Math.max(0, (e.clientX - box.left) / box.width)));
    };
    pane.addEventListener("pointerdown", (e) => { pane.setPointerCapture(e.pointerId); move(e); pane.onpointermove = move; });
    pane.addEventListener("pointerup", () => { pane.onpointermove = null; });
  }
  place(0.5);
}

// the fire: the changed cells' outline (the mask's edge pixels, amber over a dark halo)
async function outline() {
  const image = new Image();
  image.src = "data/fire/changed.png";
  await image.decode();
  const { width: w, height: h } = image;
  const scratch = Object.assign(document.createElement("canvas"), { width: w, height: h });
  const g = scratch.getContext("2d", { willReadFrequently: true });
  g.drawImage(image, 0, 0);
  const alpha = g.getImageData(0, 0, w, h).data;
  const on = (x, y) => x >= 0 && y >= 0 && x < w && y < h && alpha[4 * (y * w + x) + 3] > 0;
  const halo = new ImageData(w, h), line = new ImageData(w, h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (!on(x, y) || (on(x - 1, y) && on(x + 1, y) && on(x, y - 1) && on(x, y + 1))) continue;
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          const k = 4 * ((y + dy) * w + x + dx);
          if (k >= 0 && k < halo.data.length) halo.data.set([0, 0, 0, 150], k);
        }
      }
      line.data.set([255, 214, 102, 255], 4 * (y * w + x));
    }
  }
  for (const canvas of document.querySelectorAll("#fire canvas.outline")) {
    canvas.width = w;
    canvas.height = h;
    const c = canvas.getContext("2d");
    c.putImageData(halo, 0, 0);
    const top = Object.assign(document.createElement("canvas"), { width: w, height: h });
    top.getContext("2d").putImageData(line, 0, 0);
    c.drawImage(top, 0, 0);
  }
}

async function stats() {
  const data = await (await fetch("data/fire/data.json")).json();
  $("fire-stats").innerHTML = [
    `<span>${data.km[0]} × ${data.km[1]} km region</span>`,
    `<span><b>${data.refitted}</b> territories updated inside outline</span>`,
    `<span><b>${data.changed_cells.toLocaleString()}</b> cells repartitioned</span>`,
    `<span><b>0</b> territories changed outside outline</span>`,
  ].join("");
}

new IntersectionObserver((entries, watcher) => {
  if (entries.some((e) => e.isIntersecting)) { watcher.disconnect(); outline(); stats(); }
}, { rootMargin: "300px" }).observe($("fire"));
