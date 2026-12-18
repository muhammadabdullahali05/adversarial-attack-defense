const $ = (s) => document.querySelector(s);
const state = { mode: "attack", file: null, attack: "fgsm", eps: 8, defense: "none", res: null, cam: "normal", seq: 0 };
const NAMES = { normal: "Normal model", robust: "Robust model" };

// ---------- upload
const drop = $("#drop"), input = $("#file");
drop.addEventListener("click", () => input.click());
drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") input.click(); });
["dragover", "dragenter"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((t) => drop.addEventListener(t, () => drop.classList.remove("over")));
drop.addEventListener("drop", (e) => { e.preventDefault(); if (e.dataTransfer.files[0]) setFile(e.dataTransfer.files[0]); });
input.addEventListener("change", () => input.files[0] && setFile(input.files[0]));

function setFile(f) {
  if (!f.type.startsWith("image/")) return showErr("Please choose an image file.");
  state.file = f;
  $("#preview").src = URL.createObjectURL(f);
  drop.classList.add("has");
  $("#run").disabled = $("#pdf").disabled = false;
  run();
}

// ---------- controls
document.querySelectorAll("#mode button").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll("#mode button").forEach((x) => x.classList.toggle("on", x === b));
  state.mode = b.dataset.v;
  const test = state.mode === "test";
  $("#attackControls").hidden = test; $("#testNote").hidden = !test;
  $("#runLabel").textContent = test ? "Check image" : "Run attack";
  run();
}));
document.querySelectorAll("#attack button").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll("#attack button").forEach((x) => x.classList.toggle("on", x === b));
  state.attack = b.dataset.v; run();
}));
const epsHints = (e) => e === 0 ? "no attack" : e <= 4 ? "invisible" : e <= 8 ? "barely visible" : e <= 12 ? "faintly visible" : "visible";
let t;
$("#eps").addEventListener("input", (e) => {
  state.eps = +e.target.value; $("#epsv").textContent = state.eps; $("#epsHint").textContent = epsHints(state.eps);
  clearTimeout(t); t = setTimeout(run, 350);
});
$("#epsHint").textContent = epsHints(8);
$("#defense").addEventListener("change", (e) => { state.defense = e.target.value; run(); });
$("#run").addEventListener("click", run);
$("#pdf").addEventListener("click", downloadPdf);
document.querySelectorAll("#camTabs button").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll("#camTabs button").forEach((x) => x.classList.toggle("on", x === b));
  state.cam = b.dataset.v; renderCam();
}));

function form() {
  const fd = new FormData();
  fd.append("image", state.file); fd.append("attack", state.attack);
  const test = state.mode === "test";
  fd.append("eps", test ? 0 : state.eps); fd.append("defense", test ? "none" : state.defense);
  return fd;
}
function showErr(m) { const e = $("#err"); e.textContent = m; e.style.display = m ? "block" : "none"; }
async function post(url) {
  const r = await fetch(url, { method: "POST", body: form() });
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || `Server error (${r.status})`);
  return r;
}

// ---------- run
async function run() {
  if (!state.file) return;
  const seq = ++state.seq;
  showErr(""); $("#run").classList.add("busy"); drop.classList.add("scanning"); $("#results").classList.add("loading");
  try {
    const res = await (await post("/api/analyze")).json();
    if (seq !== state.seq) return;
    state.res = res; render(res);
    $("#chart").innerHTML = '<p class="hint">Calculating…</p>';
    const sw = await (await post("/api/sweep")).json();
    if (seq === state.seq) drawChart(sw);
  } catch (e) { if (seq === state.seq) showErr(e.message); }
  finally { if (seq === state.seq) { $("#run").classList.remove("busy"); drop.classList.remove("scanning"); $("#results").classList.remove("loading"); } }
}

function render(r) {
  $("#empty").hidden = true; const out = $("#out"); out.hidden = false;
  out.classList.remove("show"); void out.offsetWidth; out.classList.add("show");
  const I = r.images;
  $("#i-orig").src = I.original; $("#i-noise").src = I.normal_noise;
  $("#i-nadv").src = I.normal_adv; $("#i-radv").src = I.robust_adv;
  const n = r.models.normal, b = r.models.robust;
  const test = state.mode === "test";
  $("#f-noise").hidden = $("#f-nadv").hidden = $("#f-radv").hidden = $("#f-cafter").hidden = test;
  $("#imgsSub").textContent = test ? "Your picture, shrunk to 32×32 like the models see it."
    : "The noise is amplified ×10 so you can see it. In the real attacked image it is almost invisible.";
  const v = (m) => m.flipped ? '<b class="bad">fooled</b>' : '<b class="ok">held its answer</b>';
  $("#summary").innerHTML = test
    ? (n.clean_label === b.clean_label
      ? `Both models say <b>${n.clean_label}</b>. If this picture was attacked, the attack did not change the answer, or it fooled both models the same way.`
      : `The models disagree: normal says <b>${n.clean_label}</b>, robust says <b>${b.clean_label}</b>. If this picture was attacked, the normal model was probably fooled and the robust model resisted.`)
    : r.eps === 0
    ? `No attack applied (ε = 0). Both models just classify your image: normal says <b>${n.clean_label}</b>, robust says <b>${b.clean_label}</b>.`
    : `With <b>${r.attack_name}</b> at ε = ${r.eps}/255${r.defense !== "none" ? ` and ${r.defense_name.toLowerCase()} as a defense` : ""}, the normal model was ${v(n)} and the robust model ${v(b)}.`;
  for (const k of ["normal", "robust"]) $("#m-" + k).innerHTML = test ? testCard(k, r.models[k]) : modelCard(k, r.models[k]);
  requestAnimationFrame(() => requestAnimationFrame(() =>
    document.querySelectorAll("#out .fill[data-w]").forEach((f) => { f.style.width = f.dataset.w + "%"; })));
  renderCam();
}

function modelCard(k, m) {
  const pct = (x) => (x * 100).toFixed(1) + "%";
  const bars = m.attacked.map((p) =>
    `<div class="bar"><span>${p.label}</span><div class="track"><div class="fill" style="width:0" data-w="${p.prob * 100}"></div></div><span class="v">${pct(p.prob)}</span></div>`).join("");
  return `<div class="model-head"><h3>${NAMES[k]}</h3><span class="badge ${m.flipped ? "bad" : "ok"}">${m.flipped ? "Fooled" : "Held"}</span></div>
    <div class="flow"><span class="pill">${m.clean_label} · ${pct(m.clean_conf)}</span><span class="arrow">→</span><span class="pill">${m.attacked_label} · ${pct(m.attacked_conf)}</span></div>
    <p class="sub" style="margin:0 0 8px">Top 5 after the attack</p><div class="bars">${bars}</div>`;
}

function testCard(k, m) {
  const pct = (x) => (x * 100).toFixed(1) + "%";
  const bars = m.clean.map((p) =>
    `<div class="bar"><span>${p.label}</span><div class="track"><div class="fill" style="width:0" data-w="${p.prob * 100}"></div></div><span class="v">${pct(p.prob)}</span></div>`).join("");
  return `<div class="model-head"><h3>${NAMES[k]}</h3></div>
    <div class="flow"><span class="pill">${m.clean_label} · ${pct(m.clean_conf)}</span></div>
    <p class="sub" style="margin:0 0 8px">Top 5 predictions</p><div class="bars">${bars}</div>`;
}

function renderCam() {
  if (!state.res) return;
  const I = state.res.images, k = state.cam;
  $("#c-before").src = I[k + "_cam_clean"]; $("#c-after").src = I[k + "_cam_adv"];
}

// ---------- chart (plain SVG, no library)
function drawChart(sw) {
  const W = 640, H = 260, L = 44, R = 16, T = 14, B = 36;
  const xs = (e) => L + (e / 16) * (W - L - R), ys = (v) => T + (1 - v) * (H - T - B);
  let g = "";
  for (let v = 0; v <= 1.001; v += 0.25)
    g += `<line x1="${L}" x2="${W - R}" y1="${ys(v)}" y2="${ys(v)}" stroke="#e2e8f0"/><text x="${L - 8}" y="${ys(v) + 4}" font-size="11" fill="#64748b" text-anchor="end">${v * 100}%</text>`;
  sw.eps.forEach((e) => g += `<text x="${xs(e)}" y="${H - 14}" font-size="11" fill="#64748b" text-anchor="middle">${e}</text>`);
  g += `<text x="${(W + L) / 2}" y="${H}" font-size="11" fill="#64748b" text-anchor="middle">ε (×1/255)</text>`;
  g += `<line x1="${xs(state.eps)}" x2="${xs(state.eps)}" y1="${T}" y2="${H - B}" stroke="#4f46e5" stroke-dasharray="3 3" opacity=".5"/>`;
  for (const [k, c] of [["normal", "#e11d48"], ["robust", "#2563eb"]]) {
    const pts = sw.eps.map((e, i) => [xs(e), ys(sw[k].conf[i])]);
    g += `<polyline class="line" pathLength="1" fill="none" stroke="${c}" stroke-width="2.5" stroke-linejoin="round" points="${pts.map((p) => p.join(",")).join(" ")}"/>`;
    pts.forEach((p, i) => g += `<circle class="dot" cx="${p[0]}" cy="${p[1]}" r="${sw[k].flipped[i] ? 4.5 : 3.5}" fill="${sw[k].flipped[i] ? "#fff" : c}" stroke="${c}" stroke-width="2"${sw[k].flipped[i] ? ' stroke-dasharray="2 1.5"' : ""}><title>${NAMES[k]}, ε=${sw.eps[i]}: ${(sw[k].conf[i] * 100).toFixed(1)}%${sw[k].flipped[i] ? " (answer flipped)" : ""}</title></circle>`);
  }
  $("#chart").innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Confidence vs attack strength chart">${g}</svg>`;
}

// ---------- pdf
async function downloadPdf() {
  if (!state.file) return;
  const btn = $("#pdf"); const old = btn.innerHTML; btn.disabled = true; btn.innerHTML = "Building report…";
  try {
    const blob = await (await post("/api/report")).blob();
    const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "adversarial-report.pdf"; a.click();
  } catch (e) { showErr(e.message); }
  finally { btn.disabled = false; btn.innerHTML = old; }
}
