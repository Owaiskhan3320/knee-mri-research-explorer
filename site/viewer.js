"use strict";

const $ = id => document.getElementById(id);
const icons = {
  panels: '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M14 4v16M14 10h7"/>',
  chart: '<path d="M4 20V4m0 16h17M9 15v-4m5 4V5m5 10V8"/>',
  github: '<path fill="currentColor" stroke="none" d="M12 .9a11.2 11.2 0 0 0-3.54 21.83c.56.11.77-.24.77-.54v-2.1c-3.13.68-3.79-1.33-3.79-1.33-.51-1.29-1.25-1.64-1.25-1.64-1.02-.7.08-.69.08-.69 1.13.08 1.72 1.16 1.72 1.16 1 1.71 2.62 1.22 3.26.93.1-.72.39-1.22.71-1.5-2.5-.29-5.12-1.25-5.12-5.56 0-1.23.44-2.23 1.16-3.02-.11-.28-.5-1.43.11-2.98 0 0 .94-.3 3.09 1.15a10.68 10.68 0 0 1 5.64 0c2.14-1.45 3.08-1.15 3.08-1.15.62 1.55.23 2.7.12 2.98.72.79 1.15 1.79 1.15 3.02 0 4.32-2.63 5.27-5.13 5.55.41.35.76 1.04.76 2.1v3.08c0 .3.21.65.78.54A11.2 11.2 0 0 0 12 .9Z"/>',
  out: '<path d="M6 18 18 6M6 6h12v12"/>',
  down: '<path d="m6 9 6 6 6-6"/>',
  spark: '<path d="m10 4 2.6 7L19 13l-6.4 2.1L10 22l-2.5-6.9L1 13l6.5-2zM19 2v6m-3-3h6"/>',
  help: '<circle cx="12" cy="12" r="9.4"/><path d="M9.4 9a2.7 2.7 0 1 1 4.1 2.3Q12 12.3 12 14m0 2.8v.2"/>',
  info: '<circle cx="12" cy="12" r="9.4"/><path d="M12 11v5m0-9v.35"/>',
  download: '<path d="M12 3v12m-5-5 5 5 5-5M4 15v4q0 2 2 2h12q2 0 2-2v-4"/>',
  sun: '<circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5"/>',
  zoom: '<circle cx="10.5" cy="10.5" r="7"/><path d="m16 16 5 5M7 10.5h7m-3.5-3.5v7"/>',
  shrink: '<circle cx="10.5" cy="10.5" r="7"/><path d="m16 16 5 5M7 10.5h7"/>',
  expand: '<path d="M4 9V4h5m6 0h5v5m0 6v5h-5m-6 0H4v-5"/>',
  collapse: '<path d="M9 4v5H4m11-5v5h5m-5 11v-5h5m-11 5v-5H4"/>',
  play: '<path fill="currentColor" d="M6 4v16l13-8z"/>',
  pause: '<path stroke-width="4" d="M8 5v14m8-14v14"/>',
  left: '<path d="m15 5-7 7 7 7"/>',
  right: '<path d="m9 5 7 7-7 7"/>',
  sort: '<path d="M3 6h12M3 11h8M3 16h4M18 5v14m-4-4 4 4 4-4"/>',
  pointer: '<path d="M9 11V4a2 2 0 0 1 4 0v7-3a2 2 0 0 1 4 0v4-2a2 2 0 0 1 4 0v5q0 7-7 7h-1q-3 0-5-2l-5-6a2 2 0 0 1 3-3l3 3z"/>',
  close: '<path d="M5 5l14 14M5 19 19 5"/>'
};
function icon(name) {
  return `<svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">${icons[name]}</svg>`;
}
document.querySelectorAll("[data-i]").forEach(el => el.replaceWith(
  document.createRange().createContextualFragment(icon(el.dataset.i))
));

const findings = [
  ["ACL injury", "Injury to the anterior cruciate ligament, which helps stabilize the knee."],
  ["MCL injury", "Injury to the ligament along the inner side of the knee."],
  ["Medial meniscus", "Damage to the cartilage pad on the inner side of the joint."],
  ["Lateral meniscus", "Damage to the cartilage pad on the outer side of the joint."],
  ["Medial OA", "Osteoarthritis in the inner part of the knee joint."],
  ["Lateral OA", "Osteoarthritis in the outer part of the knee joint."],
  ["Patellofemoral OA", "Osteoarthritis where the kneecap meets the thigh bone."],
  ["Joint effusion", "Extra fluid inside the knee joint."],
  ["Synovitis", "Inflammation of the lining of the joint."],
  ["Baker’s cyst", "A fluid-filled sac behind the knee."],
  ["Bone contusion", "A bruise within the bone."],
  ["Fracture", "A crack or break in a bone."]
];
const planes = {sagittal:"Sagittal", coronal:"Coronal", axial:"Axial", single:"Sagittal"};
const two = n => String(n).padStart(2, "0");
let study, data, plane, slice, timer, peak;
let useAll = true;

function toggle(el, active) {
  el.setAttribute("aria-pressed", String(active));
}
function tile(el, view, number) {
  const i = number - 1;
  el.style.backgroundImage = `url("assets/${view}.webp")`;
  el.style.backgroundPosition = `${(i % 4) * 100 / 3}% ${Math.floor(i / 4) * 100}%`;
}
function showSlice(n) {
  slice = ((n - 1 + 8) % 8) + 1;
  tile($("scan"), plane, slice);
  $("scan").ariaLabel = `Simulated ${planes[plane]} knee MRI, slice ${slice} of 8`;
  $("planeLabel").textContent = planes[plane];
  $("sliceLabel").textContent = "Slice " + two(slice) + " / 08";
  $("position").value = slice;
  $("position").style.setProperty("--fill", ((slice-1)/7*100) + "%");
  $("counter").textContent = two(slice) + " / 08";
  [...$("strip").children].forEach((btn, i) => {
    toggle(btn, i + 1 === slice);
    btn.classList.toggle("group", Boolean(peak) && Math.abs(i + 1 - peak.slice) <= 1);
  });
  $("peakLabel").hidden = !peak;
  if (peak) $("peakLabel").textContent = peak.name + " · Slices " + (peak.slice-1) + "–" + (peak.slice+1);
}
function stop() {
  clearInterval(timer);
  timer = null;
  $("play").innerHTML = icon("play");
  $("play").ariaLabel = $("play").title = "Play slices";
}
function move(n) {
  stop();
  peak = null;
  showSlice(n);
}
function setPlane(view, number=4, highlight=null) {
  stop();
  plane = view;
  peak = highlight;
  [...$("planes").children].forEach(btn => toggle(btn, btn.dataset.view === plane));
  [...$("strip").children].forEach((btn, i) => tile(btn.firstChild, plane, i+1));
  showSlice(number);
  renderScores();
}
function setStudy() {
  study = $("sample").value;
  const single = study === "single";
  $("studyName").textContent = single ? "Sample study 02" : "Sample study 01";
  $("counts").textContent = single ? "1 plane · 8 slices" : "3 planes · 24 slices";
  $("scope").hidden = single;
  $("singleMessage").hidden = !single;
  useAll = !single;
  $("planes").replaceChildren();
  for (const view of single ? ["single"] : ["sagittal", "coronal", "axial"]) {
    const btn = document.createElement("button");
    btn.dataset.view = view;
    btn.textContent = planes[view];
    btn.onclick = () => setPlane(view, slice);
    $("planes").append(btn);
  }
  setZoom(false);
  resetLight();
  setPlane(single ? "single" : "sagittal", single ? 4 : 2);
}
const scoreKey = () => useAll ? "all" : plane;
function scores() {
  return data.examples[scoreKey()].map((entry,i) => ({...entry, name:findings[i][0], meaning:findings[i][1]}));
}
function renderScores() {
  toggle($("all"), useAll);
  toggle($("current"), !useAll);
  $("orderLabel").textContent = $("order").selectedOptions[0].textContent;
  const list = scores();
  if ($("order").value === "high") list.sort((a,b) => b.score - a.score);
  if ($("order").value === "alpha") list.sort((a,b) => a.name.localeCompare(b.name));
  $("rows").replaceChildren();
  for (const item of list) {
    const row = document.createElement("button");
    row.className = "row";
    row.innerHTML = `<span>${item.name}</span><span class="bar"><span style="width:${item.score*100}%"></span></span><strong>${item.score.toFixed(3)}</strong>${icon("right")}`;
    row.onclick = () => findingDetail(item);
    $("rows").append(row);
  }
}
function dialog(title, content) {
  stop();
  $("dialogTitle").textContent = title;
  $("dialogBody").innerHTML = content;
  $("dialog").showModal();
}
function findingDetail(item) {
  dialog(item.name, `<p>${item.meaning}</p>
    <div class="scoreLine">Precomputed score <strong>${item.score.toFixed(3)}</strong></div>
    <h3>Highest-weighted group</h3>
    <p>${planes[item.plane]} plane · Slices ${item.slice-1}–${item.slice+1}</p>
    <div class="triplet"><div class="tile"></div><div class="tile"></div><div class="tile"></div></div>
    <p>The model gave this group the most weight for this finding. Attention cannot locate an injury. These images are synthetic.</p>
    <button class="primary" id="jump">Show in viewer ${icon("right")}</button>`);
  document.querySelectorAll(".triplet .tile").forEach((el,i) => tile(el,item.plane,item.slice+i-1));
  $("jump").onclick = () => {
    $("dialog").close();
    setPlane(item.plane,item.slice,item);
    setZoom(false);
    $("screen").focus({preventScroll:true});
    $("scanner").scrollIntoView({block:"nearest"});
  };
}
function setZoom(zoom) {
  toggle($("zoom"), zoom);
  $("screen").classList.toggle("zoomed",zoom);
  $("factor").textContent = zoom ? "1.6×" : "1.0×";
  $("zoom").innerHTML = icon(zoom ? "shrink" : "zoom");
}
function expand(active) {
  document.body.classList.toggle("expanded", active);
  $("scanner").classList.toggle("big",active);
  $("expand").ariaLabel = $("expand").title = active ? "Exit expanded view" : "Expand viewer";
  toggle($("expand"),active);
  $("expand").innerHTML = icon(active ? "collapse" : "expand");
  for (const el of document.querySelectorAll("header, footer, .toolbar, .predictions, .notice")) el.inert = active;
}
function resetLight() {
  $("level").value = 100;
  $("scan").style.filter = "";
}
function light(open) {
  $("light").hidden = !open;
  $("brightness").setAttribute("aria-expanded", String(open));
}
function page() {
  stop();
  expand(false);
  light(false);
  $("dialog").close();
  const results = location.hash === "#results";
  $("results").hidden = !results;
  $("viewer").hidden = results;
  $("resultLink").setAttribute("aria-current", results ? "page" : "false");
  $("viewLink").setAttribute("aria-current", results ? "false" : "page");
  window.scrollTo(0,0);
}
function init() {
  data.validation.forEach((row,i) => {
    $("metrics").insertAdjacentHTML("beforeend",`<tr><th>${findings[i][0]}</th><td>${row.positives}</td><td>${row.known-row.positives}</td><td>${row.auc.toFixed(3)}</td></tr>`);
  });
  for (let i=1; i<=8; i++) {
    const button = document.createElement("button");
    button.ariaLabel = "Slice " + i;
    button.innerHTML = '<span class="tile"></span>';
    button.onclick = () => move(i);
    $("strip").append(button);
  }
  $("sample").onchange = setStudy;
  $("order").onchange = renderScores;
  for (const id of ["all","current"]) {
    $(id).onclick = () => {
      useAll = id === "all";
      move(slice);
      renderScores();
    };
  }
  $("prev").onclick = () => move(slice-1);
  $("next").onclick = () => move(slice+1);
  $("position").oninput = e => move(Number(e.target.value));
  $("play").onclick = () => {
    if (timer) return stop();
    peak = null;
    showSlice(slice+1);
    $("play").innerHTML = icon("pause");
    $("play").ariaLabel = $("play").title = "Pause slices";
    timer = setInterval(() => showSlice(slice+1), 650);
  };
  document.addEventListener("visibilitychange", stop);
  $("zoom").onclick = () => setZoom(!$("screen").classList.contains("zoomed"));
  $("screen").onclick = $("zoom").onclick;
  $("expand").onclick = () => expand(!$("scanner").classList.contains("big"));
  $("brightness").onclick = () => light($("light").hidden);
  $("normal").onclick = resetLight;
  $("level").oninput = e => $("scan").style.filter = "brightness(" + e.target.value + "%)";
  document.addEventListener("click", e => {
    if (!e.target.closest("#brightness, #light")) light(false);
  });
  document.addEventListener("keydown", e => {
    if ($("viewer").hidden || $("dialog").open) return;
    if (e.key === "Escape") {
      if (!$("light").hidden) light(false);
      else expand(false);
    }
    if (e.target.matches("input,select") || e.altKey || e.ctrlKey || e.metaKey) return;
    if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
      e.preventDefault();
      move(slice+(e.key === "ArrowRight" ? 1 : -1));
    }
  });
  $("close").onclick = () => $("dialog").close();
  $("dialog").onclick = e => { if (e.target === $("dialog")) $("dialog").close(); };
  $("help").onclick = () => dialog("How to use the viewer",`
    <h3>Browse the images</h3><p>Choose a sample from the title. Sagittal shows a side view, coronal a front view and axial a cross-section. Use the thumbnails, slider, play button or ← and → keys to move through slices.</p>
    <h3>Compare model inputs</h3><p>Study 01 combines three simulated planes. Select Current plane and switch views to compare scores using one plane at a time. Study 02 has just one plane.</p>
    <h3>Explore a finding</h3><p>Select a row to inspect the three slices that received the most attention. Export scores saves the current set as a CSV file.</p>
    <p>These AI-generated images illustrate the workflow. They are not anatomically matched patient scans. The scores were computed offline using the project’s trained model.</p>`);
  $("about").onclick = () => dialog("About model scores",`
    <p>Each score ranges from 0 to 1. A higher number means a stronger model signal for that finding. It is not a calibrated probability or a diagnosis.</p>
    <p>Scores are precomputed for each set of views. Moving the slice slider changes the displayed image while the model still considers the entire selected set.</p>
    <p>These examples use artificial images and have no medical meaning. The Kaggle results come from a separate evaluation.</p>
    <a href="#results">See model &amp; results ${icon("right")}</a>`);
  $("export").onclick = () => {
    const lines = ["synthetic_study,model,inputs,finding,uncalibrated_score,highest_weight_plane,center_slice"];
    for (const item of scores()) lines.push([study,data.model,scoreKey(),item.name,item.score.toFixed(6),item.plane,item.slice].join(","));
    const a = document.createElement("a");
    a.download = "synthetic-" + study + "-" + scoreKey() + ".csv";
    a.href = URL.createObjectURL(new Blob(["\uFEFF"+lines.join("\r\n")+"\r\n"], {type:"text/csv;charset=utf-8"}));
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 2000);
  };
  window.addEventListener("hashchange",page);
  $("sample").value = "multi";
  setStudy();
  page();
  $("loading").hidden = true;
}
fetch("scores.json").then(response => {
  if (!response.ok) throw Error("Score file unavailable");
  return response.json();
}).then(json => {
  data = json;
  init();
}).catch(error => {
  console.error(error);
  $("loading").textContent = "The viewer could not load. Refresh to retry.";
});
