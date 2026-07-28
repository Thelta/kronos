"""Static HTML report generation for thumbnail roster debug runs."""

from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import quote


def write_thumbnail_roster_report(
    summary: Mapping[str, Any],
    output_path: Path,
) -> Path:
    """Write a dependency-free report that can be opened directly from disk."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = _make_browser_payload(summary, output_path.parent)
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    encoded = (
        encoded.replace("</", "<\\/")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )
    output_path.write_text(
        _REPORT_TEMPLATE.replace("__REPORT_DATA__", encoded),
        encoding="utf-8",
    )
    return output_path


def _make_browser_payload(
    summary: Mapping[str, Any],
    report_dir: Path,
) -> dict[str, Any]:
    payload = deepcopy(dict(summary))
    for image in payload.get("images", []):
        if not isinstance(image, dict):
            continue
        _relativize_path(image, "image", report_dir)
        _relativize_path(image, "overlay_path", report_dir)
        _relativize_path(image, "candidates_overlay_path", report_dir)
        _relativize_path(image, "result_path", report_dir)
        for team in image.get("teams", []):
            for slot in team.get("slots", []):
                _relativize_path(slot, "crop_path", report_dir)
                _relativize_path(slot, "reference_path", report_dir)
                _relativize_path(slot, "comparison_path", report_dir)
    return payload


def _relativize_path(
    container: dict[str, Any],
    key: str,
    report_dir: Path,
) -> None:
    value = container.get(key)
    if not value:
        return
    path = Path(str(value))
    try:
        relative = os.path.relpath(path.resolve(), report_dir.resolve())
        container[key] = quote(relative.replace("\\", "/"), safe="/:._-")
    except ValueError:
        container[key] = path.resolve().as_uri()


_REPORT_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Thumbnail roster debug</title>
<style>
:root {
  color-scheme: dark;
  --bg: #121212;
  --rail: #181818;
  --surface: #1e1e1e;
  --surface-2: #262626;
  --border: #393936;
  --text: #e8e7e2;
  --muted: #aaa9a2;
  --accent: #d1a34a;
  --good: #70b596;
  --warn: #d18a4e;
  --bad: #cc6860;
}
* { box-sizing: border-box; }
html, body { min-height: 100%; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--text);
  font-family: "Aptos", "Helvetica Neue", sans-serif;
  font-size: 14px;
}
button, input { font: inherit; }
button { color: inherit; }
.app { min-height: 100vh; display: grid; grid-template-columns: 252px minmax(0, 1fr); }
.rail {
  position: sticky;
  top: 0;
  height: 100vh;
  overflow: hidden;
  display: flex;
  flex-direction: column;
  background: var(--rail);
  border-right: 1px solid var(--border);
}
.rail-head { padding: 18px 16px 14px; border-bottom: 1px solid var(--border); }
.rail-head h1 { margin: 0 0 4px; font-size: 17px; font-weight: 650; }
.rail-head p { margin: 0; color: var(--muted); font-size: 12px; }
.search {
  width: 100%;
  margin-top: 14px;
  padding: 8px 10px;
  color: var(--text);
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 6px;
  outline: none;
}
.search:focus { border-color: var(--accent); box-shadow: 0 0 0 2px #d1a34a26; }
.image-list { padding: 8px; overflow: auto; }
.nav-item {
  width: 100%;
  padding: 9px 8px;
  border: 0;
  border-left: 2px solid transparent;
  background: transparent;
  text-align: left;
  cursor: pointer;
}
.nav-item:hover { background: var(--surface); }
.nav-item.active { background: var(--surface-2); border-left-color: var(--accent); }
.nav-name {
  display: block;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 12px;
}
.nav-meta { display: block; margin-top: 3px; color: var(--muted); font-size: 11px; }
main { min-width: 0; padding: 22px 26px 48px; }
.content { max-width: 1480px; margin: 0 auto; }
.title-row {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 20px;
  margin-bottom: 16px;
}
.title-row h2 {
  margin: 0 0 5px;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 19px;
  font-weight: 650;
}
.title-row p { margin: 0; color: var(--muted); font-size: 12px; }
.pager { display: flex; gap: 6px; }
.pager button, .view-tabs button {
  padding: 7px 10px;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 6px;
  cursor: pointer;
}
.pager button:hover, .view-tabs button:hover { border-color: #62615b; }
.pager button:disabled { opacity: .4; cursor: default; }
.stats {
  display: flex;
  flex-wrap: wrap;
  gap: 0;
  margin-bottom: 16px;
  border: 1px solid var(--border);
  background: var(--surface);
}
.stat { min-width: 112px; padding: 9px 13px; border-right: 1px solid var(--border); }
.stat:last-child { border-right: 0; }
.stat strong {
  display: block;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 16px;
}
.stat span { color: var(--muted); font-size: 11px; }
.viewer { margin-bottom: 24px; }
.view-tabs { display: flex; gap: 6px; margin-bottom: 10px; }
.view-tabs button.active { color: #18140b; background: var(--accent); border-color: var(--accent); }
.stage {
  min-height: 280px;
  display: grid;
  place-items: center;
  overflow: hidden;
  background: #0b0b0b;
  border: 1px solid var(--border);
}
.stage img { display: block; max-width: 100%; max-height: 70vh; cursor: zoom-in; }
.section-title { margin: 24px 0 10px; font-size: 16px; }
.team {
  margin-bottom: 14px;
  overflow: hidden;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 7px;
}
.team-head {
  display: flex;
  gap: 18px;
  padding: 9px 12px;
  background: var(--surface-2);
  border-bottom: 1px solid var(--border);
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 12px;
}
.slots { display: grid; grid-template-columns: repeat(6, minmax(145px, 1fr)); }
.slot { min-width: 0; padding: 10px; border-right: 1px solid var(--border); }
.slot:last-child { border-right: 0; }
.slot-images {
  height: 112px;
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 4px;
  margin-bottom: 9px;
  background: #111;
}
.slot-images.one { grid-template-columns: 1fr; }
.slot-images img { width: 100%; height: 112px; object-fit: contain; cursor: zoom-in; }
.empty-image {
  display: grid;
  place-items: center;
  height: 112px;
  color: #77766f;
  border: 1px dashed #45443f;
}
.identity {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-weight: 650;
}
.student { min-height: 17px; margin-top: 2px; color: var(--muted); font-size: 12px; }
.star-yellow { color: #e0b84f; }
.star-blue { color: #72a9d1; }
.state { margin-top: 7px; font-size: 12px; }
.state.good { color: var(--good); }
.state.warn { color: var(--warn); }
.state.bad { color: var(--bad); }
.scores {
  display: grid;
  grid-template-columns: auto 1fr;
  gap: 3px 8px;
  margin: 8px 0 0;
  color: var(--muted);
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 11px;
}
.scores dd, .scores dt { margin: 0; }
.scores dd { color: var(--text); text-align: right; }
details { margin-top: 8px; color: var(--muted); font-size: 11px; }
summary { cursor: pointer; }
.matches { margin: 5px 0 0; padding-left: 18px; line-height: 1.55; }
.compare-link {
  display: inline-block;
  margin-top: 8px;
  color: var(--accent);
  font-size: 11px;
  text-decoration: none;
}
.compare-link:hover { text-decoration: underline; }
.empty-results { padding: 24px; color: var(--muted); }
.modal {
  position: fixed;
  inset: 0;
  z-index: 20;
  display: none;
  place-items: center;
  padding: 28px;
  background: #000d;
}
.modal.open { display: grid; }
.modal img { max-width: 96vw; max-height: 92vh; object-fit: contain; }
.modal button {
  position: fixed;
  top: 14px;
  right: 16px;
  padding: 7px 10px;
  background: #252525;
  border: 1px solid #555;
  border-radius: 6px;
  cursor: pointer;
}
@media (max-width: 1050px) {
  .slots { overflow-x: auto; grid-template-columns: repeat(6, 170px); }
}
@media (max-width: 720px) {
  .app { display: block; }
  .rail { position: static; width: auto; height: auto; max-height: 250px; border-right: 0; border-bottom: 1px solid var(--border); }
  main { padding: 16px 12px 36px; }
  .title-row { align-items: center; }
}
</style>
</head>
<body>
<div class="app">
  <aside class="rail">
    <div class="rail-head">
      <h1>Roster debug</h1>
      <p id="run-meta"></p>
      <input class="search" id="search" type="search" placeholder="Filter images" autocomplete="off">
    </div>
    <nav class="image-list" id="image-list" aria-label="Images"></nav>
  </aside>
  <main>
    <div class="content" id="content"></div>
  </main>
</div>
<div class="modal" id="modal" role="dialog" aria-modal="true" aria-label="Image preview">
  <button id="modal-close" type="button">Close</button>
  <img id="modal-image" alt="Expanded debug image">
</div>
<script id="report-data" type="application/json">__REPORT_DATA__</script>
<script>
const report = JSON.parse(document.getElementById("report-data").textContent);
const images = report.images || [];
let visible = images.map((_, index) => index);
let selected = visible[0] ?? -1;
let view = "overlay";

const esc = value => String(value ?? "").replace(/[&<>"']/g, c => ({
  "&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"
}[c]));
const fmt = value => value == null ? "—" : Number(value).toFixed(3);
const basename = value => decodeURIComponent(String(value || "").split("/").pop() || "");
const allSlots = image => (image.teams || []).flatMap(team => team.slots || []);
const countState = (image, state) => allSlots(image).filter(slot => slot.state === state).length;
const countStrength = (image, strength) => allSlots(image).filter(slot => slot.detection_strength === strength).length;

function navMeta(image) {
  const retry = image.yolo_fallback_attempted ? " · canvas retry" : "";
  return `${(image.teams || []).length} teams · ${allSlots(image).length} slots · ${countStrength(image, "recovered")} recovered${retry}`;
}

function renderNav() {
  document.getElementById("run-meta").textContent =
    `${images.length} images · input ${report.input_size || "?"} · ${report.provider || "?"}`;
  const list = document.getElementById("image-list");
  if (!visible.length) {
    list.innerHTML = '<div class="empty-results">No matching images</div>';
    return;
  }
  list.innerHTML = visible.map(index => {
    const image = images[index];
    return `<button class="nav-item ${index === selected ? "active" : ""}" data-index="${index}" type="button">
      <span class="nav-name">${esc(basename(image.image))}</span>
      <span class="nav-meta">${esc(navMeta(image))}</span>
    </button>`;
  }).join("");
  list.querySelectorAll(".nav-item").forEach(button => {
    button.addEventListener("click", () => {
      selected = Number(button.dataset.index);
      render();
    });
  });
}

function slotClass(slot) {
  if (slot.state === "recognized" && slot.detection_strength !== "recovered") return "good";
  if (slot.state === "unresolved" || slot.detection_strength === "recovered") return "warn";
  if (slot.state === "missing") return "bad";
  return "";
}

function slotHtml(slot) {
  const student = slot.student || {};
  const refs = [slot.crop_path, slot.reference_path].filter(Boolean);
  const imagesHtml = refs.length
    ? `<div class="slot-images ${refs.length === 1 ? "one" : ""}">${refs.map((src, i) =>
        `<img class="zoomable" src="${esc(src)}" alt="${i ? "Reference portrait" : "Detected crop"}" loading="lazy">`
      ).join("")}</div>`
    : `<div class="empty-image">${esc(slot.state)}</div>`;
  const matches = (slot.top_matches || []).map(match => {
    const name = match.character_id ?? match.identity ?? match.dev_name ?? "?";
    const score = match.similarity ?? match.score;
    return `<li>${esc(name)} <span>${fmt(score)}</span></li>`;
  }).join("");
  const comparison = slot.comparison_path
    ? `<a class="compare-link zoom-link" href="${esc(slot.comparison_path)}">Open side-by-side comparison</a>`
    : "";
  const reason = slot.rejection_reason ? ` · ${slot.rejection_reason}` : "";
  const starState = slot.star_value == null
    ? "—"
    : `<span class="star-${esc(slot.star_color)}">${esc(slot.star_value)}★ ${esc(slot.star_color)}</span>`;
  const starPredictions = (slot.star_predictions || []).map(prediction =>
    `<li>${esc(prediction.state)} <span>${fmt(prediction.probability)}</span></li>`
  ).join("");
  return `<article class="slot">
    ${imagesHtml}
    <div class="identity">${esc(slot.character_id || slot.state)}</div>
    <div class="student">${student.student_id ? `${esc(student.student_id)} · ${esc(student.display_name || "")}` : "&nbsp;"}</div>
    <div class="state ${slotClass(slot)}">${esc(slot.detection_strength || slot.state)}${esc(reason)}</div>
    <dl class="scores">
      <dt>YOLO</dt><dd>${fmt(slot.yolo_confidence)}</dd>
      <dt>similarity</dt><dd>${fmt(slot.similarity)}</dd>
      <dt>margin</dt><dd>${fmt(slot.similarity_margin)}</dd>
      <dt>empty</dt><dd>${fmt(slot.empty_probability)}</dd>
      <dt>stars</dt><dd>${starState}</dd>
      <dt>star conf.</dt><dd>${fmt(slot.star_confidence)}</dd>
      <dt>star margin</dt><dd>${fmt(slot.star_margin)}</dd>
    </dl>
    ${matches ? `<details><summary>Top matches</summary><ol class="matches">${matches}</ol></details>` : ""}
    ${starPredictions ? `<details><summary>Star probabilities</summary><ol class="matches">${starPredictions}</ol></details>` : ""}
    ${comparison}
  </article>`;
}

function teamHtml(team, index) {
  return `<section class="team">
    <div class="team-head">
      <span>Team ${index + 1}</span>
      <span>row ${team.row_index}</span>
      <span>column ${team.column_index}</span>
    </div>
    <div class="slots">${(team.slots || []).map(slotHtml).join("")}</div>
  </section>`;
}

function renderContent() {
  const content = document.getElementById("content");
  if (selected < 0 || !images[selected]) {
    content.innerHTML = '<div class="empty-results">No image selected</div>';
    return;
  }
  const image = images[selected];
  const current = visible.indexOf(selected);
  const src = view === "original" ? image.image :
    view === "candidates" ? image.candidates_overlay_path : image.overlay_path;
  const stats = [
    ["teams", (image.teams || []).length],
    ["slots", allSlots(image).length],
    ["recognized", countState(image, "recognized")],
    ["recovered", countStrength(image, "recovered")],
    ["unresolved", countState(image, "unresolved")],
    ["missing", countState(image, "missing")],
    ["YOLO pass", image.yolo_fallback_attempted
      ? `${report.config?.fallback_canvas_width || "?"}×${report.config?.fallback_canvas_height || "?"} retry`
      : "normal"],
    ["proposals", image.proposal_count ?? (image.proposals || []).length],
    ["after NMS", image.nms_count ?? (image.nms_candidates || []).length],
  ];
  content.innerHTML = `
    <div class="title-row">
      <div>
        <h2>${esc(basename(image.image))}</h2>
        <p>${esc(image.image_width)} × ${esc(image.image_height)} · ${esc(image.image)}</p>
      </div>
      <div class="pager">
        <button id="previous" type="button" ${current <= 0 ? "disabled" : ""}>Previous</button>
        <button id="next" type="button" ${current < 0 || current >= visible.length - 1 ? "disabled" : ""}>Next</button>
      </div>
    </div>
    <div class="stats">${stats.map(([label, value]) =>
      `<div class="stat"><strong>${esc(value)}</strong><span>${esc(label)}</span></div>`
    ).join("")}</div>
    <section class="viewer">
      <div class="view-tabs">
        ${["original", "candidates", "overlay"].map(name =>
          `<button type="button" data-view="${name}" class="${view === name ? "active" : ""}">${name === "overlay" ? "Final overlay" : name[0].toUpperCase() + name.slice(1)}</button>`
        ).join("")}
      </div>
      <div class="stage"><img class="zoomable" src="${esc(src)}" alt="${esc(view)} image"></div>
    </section>
    <h3 class="section-title">Teams</h3>
    ${(image.teams || []).map(teamHtml).join("") || '<div class="empty-results">No teams reconstructed</div>'}`;
  document.getElementById("previous")?.addEventListener("click", () => move(-1));
  document.getElementById("next")?.addEventListener("click", () => move(1));
  content.querySelectorAll("[data-view]").forEach(button => {
    button.addEventListener("click", () => {
      view = button.dataset.view;
      renderContent();
    });
  });
  content.querySelectorAll(".zoomable").forEach(node => {
    node.addEventListener("click", () => openModal(node.src));
  });
  content.querySelectorAll(".zoom-link").forEach(node => {
    node.addEventListener("click", event => {
      event.preventDefault();
      openModal(node.href);
    });
  });
}

function move(delta) {
  const current = visible.indexOf(selected);
  const next = current + delta;
  if (next < 0 || next >= visible.length) return;
  selected = visible[next];
  render();
}

function render() {
  renderNav();
  renderContent();
}

function openModal(src) {
  document.getElementById("modal-image").src = src;
  document.getElementById("modal").classList.add("open");
}
function closeModal() {
  document.getElementById("modal").classList.remove("open");
  document.getElementById("modal-image").removeAttribute("src");
}

document.getElementById("search").addEventListener("input", event => {
  const needle = event.target.value.trim().toLowerCase();
  visible = images.map((image, index) => ({image, index}))
    .filter(({image}) => basename(image.image).toLowerCase().includes(needle))
    .map(({index}) => index);
  if (!visible.includes(selected)) selected = visible[0] ?? -1;
  render();
});
document.getElementById("modal-close").addEventListener("click", closeModal);
document.getElementById("modal").addEventListener("click", event => {
  if (event.target.id === "modal") closeModal();
});
document.addEventListener("keydown", event => {
  if (event.key === "Escape") closeModal();
  if (event.target.matches("input")) return;
  if (event.key === "ArrowLeft") move(-1);
  if (event.key === "ArrowRight") move(1);
});
render();
</script>
</body>
</html>
"""
