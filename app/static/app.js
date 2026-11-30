// ActiFlow Live : interface (sans framework). État reçu par SSE (/events), images par MJPEG.
"use strict";

const ACT = {
  walking:      { fr: "marcher",      c: "#c4a7f5", c2: "#a7c7f7" },
  jogging:      { fr: "jogger",       c: "#f7a8c8", c2: "#c4a7f5" },
  running:      { fr: "courir",       c: "#ffc29a", c2: "#f7a8c8" },
  boxing:       { fr: "boxer",        c: "#a8e6cf", c2: "#a7c7f7" },
  handwaving:   { fr: "faire coucou", c: "#a7c7f7", c2: "#c4a7f5" },
  handclapping: { fr: "applaudir",    c: "#ffe9a8", c2: "#ffc29a" },
};
const CLASSES = Object.keys(ACT);
const IDLE = "#c4a7f5";
const ARROWS = { E: "→", SE: "↘", S: "↓", SO: "↙", O: "←", NO: "↖", N: "↑", NE: "↗" };
const DIRS = ["E", "SE", "S", "SO", "O", "NO", "N", "NE"];   // sens horaire à l'écran (y vers le bas)
const $ = (id) => document.getElementById(id);

let mirror = null;              // null : choisi automatiquement au premier état (webcam -> miroir)
let last = null;                // dernier état reçu
let connected = false;
const samples = [];             // frise : { t, key }
const TL_SPAN = 60000;

// ---------------------------------------------------------------- utilitaires
function mix(hex, other, w) {
  const a = parseInt(hex.slice(1), 16), b = parseInt(other.slice(1), 16);
  const ch = (x, s) => (x >> s) & 255;
  const m = (s) => Math.round(ch(a, s) * (1 - w) + ch(b, s) * w);
  return `rgb(${m(16)},${m(8)},${m(0)})`;
}
function fitCanvas(cv) {
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(1, Math.round(cv.clientWidth * dpr)), h = Math.max(1, Math.round(cv.clientHeight * dpr));
  if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
  const ctx = cv.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return [ctx, cv.clientWidth, cv.clientHeight];
}
function roundRect(ctx, x, y, w, h, r) {
  r = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
}
const hhmmss = (t) => new Date(t).toLocaleTimeString("fr-FR", { hour12: false });
function post(action) { call("/control", { action }); }

// ---------------------------------------------------------------- construction
function build() {
  $("probs").innerHTML = CLASSES.map((c) => `
    <li data-c="${c}"><span class="name">${c}<em>${ACT[c].fr}</em></span><span class="val">0.0 %</span>
    <span class="track"><span class="fill" style="background:linear-gradient(90deg, ${ACT[c].c}, ${mix(ACT[c].c, "#ffffff", .45)})"></span></span></li>`).join("");
  $("legend").innerHTML = CLASSES.map((c) => `<li><i style="background:${ACT[c].c}"></i>${ACT[c].fr}</li>`).join("")
    + `<li><i style="background:rgba(255,255,255,.16)"></i>aucun / attente</li>`;
  $("cells").innerHTML = "<i></i>".repeat(20);
  buildRadar(); drawWheel();
}

function buildRadar() {
  const R = 84, svg = $("radar");
  let s = `<defs><linearGradient id="rad-grad" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" id="rad-s0" stop-color="#c4a7f5" stop-opacity=".75"/><stop offset="1" id="rad-s1" stop-color="#f7a8c8" stop-opacity=".45"/></linearGradient></defs>`;
  for (const f of [.25, .5, .75, 1]) {
    s += `<polygon class="grid-l" points="${DIRS.map((_, k) => pt(k, R * f).join(",")).join(" ")}"/>`;
  }
  DIRS.forEach((d, k) => {
    const [x, y] = pt(k, R), [lx, ly] = pt(k, R + 20);
    s += `<line class="spoke" x1="0" y1="0" x2="${x}" y2="${y}"/><text class="lbl" id="lbl-${k}" x="${lx}" y="${ly}">${ARROWS[d]} ${d}</text>`;
  });
  s += `<polygon class="poly" id="rad-poly" fill="url(#rad-grad)" stroke="#c4a7f5" points="0,0"/>`;
  s += DIRS.map((_, k) => `<circle class="pt" id="rad-pt-${k}" cx="0" cy="0" fill="#f5ecf7"/>`).join("");
  svg.innerHTML = s;
}
function pt(k, r) { const a = k * Math.PI / 4; return [+(r * Math.cos(a)).toFixed(2), +(r * Math.sin(a)).toFixed(2)]; }

function drawWheel() {
  // même convention que le flux affiché : teinte = direction (y vers le bas), luminosité = magnitude
  const cv = $("wheel"), ctx = cv.getContext("2d"), N = cv.width, R = N / 2, img = ctx.createImageData(N, N);
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    const dx = x - R + .5, dy = y - R + .5, r = Math.hypot(dx, dy) / R, i = (y * N + x) * 4;
    if (r > 1) { img.data[i + 3] = 0; continue; }
    let h = Math.atan2(dy, dx); if (h < 0) h += 2 * Math.PI;
    const [cr, cg, cb] = hsv(h / (2 * Math.PI) * 6, 200 / 255, Math.min(1, r * 1.05));
    img.data[i] = cr; img.data[i + 1] = cg; img.data[i + 2] = cb; img.data[i + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}
function hsv(h6, s, v) {
  const i = Math.floor(h6) % 6, f = h6 - Math.floor(h6), p = v * (1 - s), q = v * (1 - f * s), t = v * (1 - (1 - f) * s);
  const [r, g, b] = [[v, t, p], [q, v, p], [p, v, t], [p, q, v], [t, p, v], [v, p, q]][i];
  return [r * 255, g * 255, b * 255];
}

// ---------------------------------------------------------------- rendu
let lastKind = null, uploadMsg = null, apiWarned = false;
const API = 4;                                       // doit valoir API_VERSION de actiflow_live.py
function render(s) {
  last = s;
  if (s.api !== API && !apiWarned) {
    apiWarned = true;
    addLog({ level: "error", msg: "le serveur n'est pas à jour : arrête-le (Ctrl+C) et relance start_live.bat", t: nowS() });
  }
  if (s.source.kind !== lastKind) {                  // nouvelle source : miroir par défaut (webcam oui, vidéo non)
    lastKind = s.source.kind; mirror = s.source.kind === "camera"; applyMirror(); return;
  }
  $("btn-cam").classList.toggle("on", s.source.kind === "camera");
  $("btn-video").classList.toggle("on", s.source.kind === "video");
  if (document.activeElement !== $("cam-idx")) $("cam-idx").value = String(s.source.cam);
  $("nosignal-txt").textContent = uploadMsg || (!s.source.ok
    ? (s.source.kind === "camera" ? `ouverture de la webcam ${s.source.cam}…` : "ouverture de la vidéo…")
    : "waiting for signal");
  renderLearn(s);
  const ok = s.status === "ok", a = ok ? ACT[s.action] : null, color = a ? a.c : IDLE;
  document.documentElement.style.setProperty("--accent", color);

  // caméra
  $("nosignal").hidden = s.source.ok && s.frames > 0;
  $("cam-meta").textContent = `${s.source.name}${s.source.kind === "video" ? " · boucle" : ""}${mirror ? " · miroir" : ""}`;
  renderBox(s, a, color);

  // prédiction
  const unk = s.status === "unknown";
  const why = s.reject === "ood" ? "hors de KTH" : "confiance faible";
  $("act-en").textContent = ok ? s.action : unk ? "unknown" : (s.status === "no_motion" ? "no motion" : "warming up");
  $("act-fr").textContent = ok ? a.fr : unk ? "geste non reconnu"
    : (s.status === "no_motion" ? "aucun mouvement" : `fenêtre ${s.window.length} / ${s.clip_len}`);
  const st = $("status");
  st.className = "status " + (ok ? "ok" : "warn");
  st.textContent = s.paused ? "⏸ pause" : ok ? "● reconnaissance"
    : unk ? `? ${why} (${s.action} ${Math.round(s.confidence * 100)} %)`
    : s.status === "no_motion" ? "○ bougez devant la caméra" : "◌ remplissage de la fenêtre";
  const conf = ok ? s.confidence : 0;
  $("conf").textContent = Math.round(conf * 100);
  $("ring-fg").style.strokeDashoffset = (314.16 * (1 - conf)).toFixed(1);
  $("ring-s0").setAttribute("stop-color", color);
  $("ring-s1").setAttribute("stop-color", a ? a.c2 : "#f7a8c8");
  $("pred-meta").textContent = s.mode === "DEMO" ? "demo · lissage 8"
    : `${s.model_kind === "perso" ? "perso" : "réf. KTH"} · ${s.reject_cfg ? "rejet" : "sans rejet"}`;
  $("demo-banner").hidden = s.mode !== "DEMO";

  // probabilités
  let best = null, bestP = 0;
  for (const c of CLASSES) { const p = s.probabilities[c] || 0; if (p > bestP) { bestP = p; best = c; } }
  for (const li of $("probs").children) {
    const c = li.dataset.c, p = s.probabilities[c] || 0;
    li.querySelector(".fill").style.width = (p * 100).toFixed(1) + "%";
    li.querySelector(".val").textContent = (p * 100).toFixed(1) + " %";
    li.classList.toggle("top", ok && c === best);
  }

  // flux optique et signature
  const m = s.motion, sx = mirror ? -1 : 1;
  $("kv-moving").textContent = m ? (m.frac_moving * 100).toFixed(1) + " %" : "—";
  $("kv-vx").textContent = m && m.valid ? (sx * m.vx).toFixed(2) : "—";
  $("kv-vy").textContent = m && m.valid ? m.vy.toFixed(2) : "—";
  $("kv-mag").textContent = m && m.valid ? m.mag_mean.toFixed(2) + " px" : "—";
  renderRadar(m, color, a);

  // fenêtre temporelle
  const cells = $("cells").children;
  for (let i = 0; i < cells.length; i++) {
    cells[i].className = i < s.window.length ? (s.window[i] ? "valid" : "idle") : "";
  }
  $("win-meta").textContent = `${s.window.length} / ${s.clip_len} · ${s.window.filter(Boolean).length} en mouvement`;
  $("energy-val").textContent = s.energy.length ? `· ${s.energy[s.energy.length - 1].toFixed(2)} px` : "";
  drawEnergy(s.energy, color);

  // frise
  if (!s.paused) samples.push({ t: Date.now(), key: ok ? s.action : null });
  while (samples.length && samples[0].t < Date.now() - TL_SPAN - 2000) samples.shift();
  drawTimeline();

  // barre d'état
  $("sb-fps").textContent = s.fps.toFixed(1);
  $("sb-fpsm").textContent = (s.fps_model ?? 0).toFixed(1);
  $("sb-fpsm").style.color = s.fps_model && s.fps_model < 0.8 * s.model_fps_target ? "var(--butter)" : "";
  $("sb-lat").textContent = s.latency_ms.toFixed(1);
  $("sb-frames").textContent = s.frames.toLocaleString("fr-FR");
  const mode = $("sb-mode");
  mode.textContent = (s.mode === "MODEL" ? (s.model_kind === "perso" ? "MODÈLE PERSO" : "MODÈLE KTH") : s.mode)
    + (s.recording_features ? " · REC FEATURES" : "") + (s.paused ? " · PAUSE" : "");
  mode.className = "sb mode" + (s.mode === "DEMO" ? " demo" : s.paused ? " paused" : "");
}

function renderBox(s, a, color) {
  const box = $("box"), lbl = $("cam-label"), b = s.motion && s.motion.bbox;
  if (b && $("nosignal").hidden) {
    let [x0, y0, x1, y1] = b;
    if (mirror) [x0, x1] = [1 - x1, 1 - x0];
    const pad = .015;
    x0 = Math.max(0, x0 - pad); y0 = Math.max(0, y0 - pad); x1 = Math.min(1, x1 + pad); y1 = Math.min(1, y1 + pad);
    Object.assign(box.style, { left: x0 * 100 + "%", top: y0 * 100 + "%", width: (x1 - x0) * 100 + "%", height: (y1 - y0) * 100 + "%" });
    box.classList.toggle("top", y0 < .12);
    $("box-tag").textContent = a ? `${s.action} · ${Math.round(s.confidence * 100)} %`
      : s.status === "unknown" ? "geste non reconnu" : "mouvement";
    box.hidden = false;
  } else {
    box.hidden = true;
  }
  if (uploadMsg) lbl.textContent = uploadMsg;
  else if (s.paused) lbl.textContent = "⏸ pause";
  else if (s.status === "ok" && box.hidden) lbl.textContent = `${s.action} · ${Math.round(s.confidence * 100)} %`;
  else if (s.status === "unknown" && box.hidden) lbl.textContent = "? geste non reconnu";
  else if (s.status === "warming") lbl.textContent = `◌ warming ${s.window.length}/${s.clip_len}`;
  else if (s.status === "no_motion") lbl.textContent = "○ aucun mouvement";
  else lbl.textContent = "";
}

function renderRadar(m, color, a) {
  const R = 84, valid = m && m.valid && m.hof.reduce((x, y) => x + y, 0) > 0;
  // en miroir, la direction θ devient 180° − θ : la branche k affiche la valeur de (4 − k) mod 8
  const v = DIRS.map((_, k) => (valid ? m.hof[mirror ? (12 - k) % 8 : k] : 0));
  const vmax = Math.max(.25, ...v);
  const pts = v.map((x, k) => pt(k, R * Math.min(1, x / vmax)));
  $("rad-poly").setAttribute("points", pts.map((p) => p.join(",")).join(" "));
  $("rad-poly").setAttribute("stroke", color);
  $("rad-s0").setAttribute("stop-color", color);
  $("rad-s1").setAttribute("stop-color", a ? a.c2 : "#f7a8c8");
  pts.forEach((p, k) => { const c = $("rad-pt-" + k); c.setAttribute("cx", p[0]); c.setAttribute("cy", p[1]); });
  const k = valid ? v.indexOf(Math.max(...v)) : -1;
  DIRS.forEach((_, i) => $("lbl-" + i).classList.toggle("dom", i === k));
  $("dom").textContent = k >= 0 ? `${ARROWS[DIRS[k]]} ${DIRS[k]}` : "—";
  $("dom-share").textContent = k >= 0 ? `${(v[k] * 100).toFixed(0)} % de l'énergie` : "pas de mouvement";
}

function drawEnergy(e, color) {
  const [ctx, W, H] = fitCanvas($("energy"));
  ctx.clearRect(0, 0, W, H);
  roundRect(ctx, 0, 0, W, H, 10); ctx.fillStyle = "rgba(255,255,255,.035)"; ctx.fill();
  if (e.length < 2) return;
  const N = 120, top = Math.max(2, ...e) * 1.15, xs = (i) => W - (e.length - 1 - i) * (W / (N - 1)), ys = (v) => H - 4 - (v / top) * (H - 10);
  ctx.save(); roundRect(ctx, 0, 0, W, H, 10); ctx.clip();
  ctx.beginPath(); ctx.moveTo(xs(0), H);
  e.forEach((v, i) => ctx.lineTo(xs(i), ys(v)));
  ctx.lineTo(xs(e.length - 1), H); ctx.closePath();
  const g = ctx.createLinearGradient(0, 0, 0, H); g.addColorStop(0, color + "88"); g.addColorStop(1, color + "00");
  ctx.fillStyle = g; ctx.fill();
  ctx.beginPath(); e.forEach((v, i) => (i ? ctx.lineTo(xs(i), ys(v)) : ctx.moveTo(xs(i), ys(v))));
  ctx.strokeStyle = color; ctx.lineWidth = 1.8; ctx.lineJoin = "round"; ctx.stroke();
  ctx.restore();
}

function drawTimeline() {
  const [ctx, W, H] = fitCanvas($("timeline"));
  ctx.clearRect(0, 0, W, H);
  const labH = 16, trackH = Math.max(14, H - labH - 6), now = Date.now(), x = (t) => (1 - (now - t) / TL_SPAN) * W;
  ctx.save(); roundRect(ctx, 0, 0, W, trackH, 10); ctx.fillStyle = "rgba(255,255,255,.05)"; ctx.fill(); ctx.clip();
  for (let i = 0; i < samples.length - 1; i++) {
    const s0 = samples[i], s1 = samples[i + 1];
    if (s1.t - s0.t > 1000) continue;                                   // trou (pause, déconnexion)
    ctx.fillStyle = s0.key ? ACT[s0.key].c : "rgba(255,255,255,.13)";
    ctx.fillRect(x(s0.t), 0, x(s1.t) - x(s0.t) + .6, trackH);
  }
  ctx.restore();
  ctx.fillStyle = "#6f6279"; ctx.font = "10.5px 'JetBrains Mono', Consolas, monospace"; ctx.textBaseline = "top";
  for (const sec of [60, 45, 30, 15, 0]) {
    const tx = (1 - sec / 60) * W;
    ctx.textAlign = sec === 60 ? "left" : sec === 0 ? "right" : "center";
    ctx.fillText(sec ? `−${sec} s` : "maintenant", tx, trackH + 6);
  }
}

// ---------------------------------------------------------------- journal
const MAX_LOGS = 160;
function addLog(e) {
  const box = $("logs"), cur = $("log-cursor"), stick = box.scrollTop + box.clientHeight >= box.scrollHeight - 8;
  const d = document.createElement("div");
  d.className = "l " + (e.level || "info");
  d.innerHTML = `<span class="prompt">❯</span><span class="t">${hhmmss(e.t * 1000)}</span>`;
  d.appendChild(document.createTextNode(e.msg));
  box.insertBefore(d, cur);
  while (box.children.length > MAX_LOGS + 1) box.removeChild(box.firstChild);
  if (stick) box.scrollTop = box.scrollHeight;
}
function initLogs() {
  $("logs").innerHTML = `<div class="l" id="log-cursor"><span class="prompt">❯</span><span class="cursor"></span></div>`;
}

// ---------------------------------------------------------------- miroir, clavier
function applyMirror() {
  $("stage").classList.toggle("mirror", !!mirror);
  document.querySelector(".flow-body").classList.toggle("mirror", !!mirror);
  if (last) render(last);
}
document.addEventListener("keydown", (ev) => {
  if (ev.ctrlKey || ev.altKey || ev.metaKey) return;
  const k = ev.key.toLowerCase(), now = Date.now() / 1000;
  if (k === "w") useCamera();
  else if (k === "v") $("file").click();
  else if (k === "m") { mirror = !mirror; applyMirror(); addLog({ level: "info", msg: `miroir ${mirror ? "activé" : "désactivé"} (affichage uniquement)`, t: now }); }
  else if (k === "p") post(last && last.paused ? "resume" : "pause");
  else if (k === "r") post("reset");
  else if (k === "f") {
    if (document.fullscreenElement) document.exitFullscreen(); else document.documentElement.requestFullscreen().catch(() => {});
  } else return;
  ev.preventDefault();
});
// ---------------------------------------------------------------- exemples perso
function renderLearn(s) {
  const r = s.record, custom = s.custom || {}, sel = $("rec-action").value;
  const total = Object.values(custom).reduce((x, y) => x + y, 0);
  $("learn-count").textContent = `${custom[sel] || 0} ex. · ${total} au total`;
  $("btn-rec").classList.toggle("live", !!r);
  $("btn-rec").textContent = r ? "■ annuler" : "● rec 5 s";
  $("btn-retrain").disabled = s.retraining;
  $("btn-retrain").textContent = s.retraining ? "⟳ en cours…" : "⟳ réentraîner";
  const pill = $("rec-pill"), cnt = $("rec-count");
  if (r && r.phase === "countdown") {
    cnt.hidden = false; pill.hidden = true;
    cnt.innerHTML = `<b>${Math.ceil(r.remaining)}</b><span>prépare-toi : ${r.action} (${ACT[r.action].fr})</span>`;
  } else if (r) {
    cnt.hidden = true; pill.hidden = false;
    pill.textContent = `● REC ${r.action} · ${r.remaining.toFixed(1)} s`;
  } else { cnt.hidden = true; pill.hidden = true; }
}
$("rec-action").innerHTML = CLASSES.map((c) => `<option value="${c}" title="${c}">${ACT[c].fr}</option>`).join("");
$("rec-action").value = "handwaving";
$("rec-action").addEventListener("change", () => last && renderLearn(last));
$("btn-rec").addEventListener("click", () => {
  if (last && last.record) call("/record", { cancel: true });
  else call("/record", { action: $("rec-action").value });
});
$("btn-undo").addEventListener("click", () => call("/record/undo", {}));
$("btn-retrain").addEventListener("click", () => call("/retrain", {}));

// ---------------------------------------------------------------- choix de la source
const nowS = () => Date.now() / 1000;
async function call(url, body) {
  // requête de commande : toute erreur est affichée dans la console de l'interface
  try {
    const res = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    if (res.status === 404) throw new Error(`${url} inconnu du serveur : arrête-le (Ctrl+C) et relance start_live.bat`);
    const r = await res.json().catch(() => ({}));
    if (!res.ok || r.ok === false) throw new Error(r.error || `HTTP ${res.status}`);
    return r;
  } catch (e) {
    addLog({ level: "error", msg: `${url} : ${e.message === "Failed to fetch" ? "serveur injoignable" : e.message}`, t: nowS() });
    return null;
  }
}
function useCamera() {
  const cam = +$("cam-idx").value;
  addLog({ level: "info", msg: `demande d'ouverture de la webcam ${cam}…`, t: nowS() });
  call("/source", { kind: "camera", cam });
}
function uploadVideo(file) {
  if (!file) return;
  const xhr = new XMLHttpRequest(), fd = new FormData();
  fd.append("file", file);
  const busy = (b) => { $("btn-video").disabled = b; $("btn-cam").disabled = b; };
  busy(true); uploadMsg = `⇪ envoi de ${file.name}… 0 %`;
  addLog({ level: "info", msg: `import de ${file.name} (${(file.size / 1e6).toFixed(1)} Mo)…`, t: nowS() });
  xhr.upload.onprogress = (e) => { if (e.lengthComputable) uploadMsg = `⇪ envoi de ${file.name}… ${Math.round(e.loaded / e.total * 100)} %`; };
  xhr.onload = () => {
    busy(false); uploadMsg = null;
    let r = {}; try { r = JSON.parse(xhr.responseText); } catch (_) {}
    if (xhr.status === 404) addLog({ level: "error", msg: "/upload inconnu du serveur : arrête-le (Ctrl+C) et relance start_live.bat", t: nowS() });
    else if (xhr.status === 413) addLog({ level: "error", msg: "import refusé : fichier trop gros (1 Go max)", t: nowS() });
    else if (xhr.status !== 200) addLog({ level: "error", msg: `import refusé : ${r.error || "HTTP " + xhr.status}`, t: nowS() });
  };
  xhr.onerror = () => { busy(false); uploadMsg = null; addLog({ level: "error", msg: "import impossible : serveur injoignable", t: nowS() }); };
  xhr.open("POST", "/upload"); xhr.send(fd);
}
$("btn-cam").addEventListener("click", useCamera);
$("cam-idx").addEventListener("change", useCamera);
$("btn-video").addEventListener("click", () => $("file").click());
$("file").addEventListener("change", (e) => { uploadVideo(e.target.files[0]); e.target.value = ""; });
// glisser-déposer d'une vidéo n'importe où sur la page
let dragDepth = 0;
const hasFiles = (e) => e.dataTransfer && [...e.dataTransfer.types].includes("Files");
document.addEventListener("dragenter", (e) => { if (!hasFiles(e)) return; dragDepth++; $("drop").hidden = false; });
document.addEventListener("dragleave", (e) => { if (!hasFiles(e)) return; if (--dragDepth <= 0) { dragDepth = 0; $("drop").hidden = true; } });
document.addEventListener("dragover", (e) => { if (hasFiles(e)) e.preventDefault(); });
document.addEventListener("drop", (e) => {
  if (!hasFiles(e)) return;
  e.preventDefault(); dragDepth = 0; $("drop").hidden = true;
  uploadVideo(e.dataTransfer.files[0]);
});

// la taille de l'image réelle fixe le rapport largeur / hauteur de la zone caméra (boîte bien alignée)
$("video").addEventListener("load", function () {
  if (this.naturalWidth && this.naturalHeight) $("stage").style.setProperty("--ar", this.naturalWidth / this.naturalHeight);
});

// ---------------------------------------------------------------- démarrage
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let firstState = null;
const gotState = new Promise((res) => { firstState = res; });
async function type(el, html, speed = 16) {
  const tmp = document.createElement("span"); el.appendChild(tmp);
  const plain = html.replace(/<[^>]+>/g, "");
  for (let i = 1; i <= plain.length; i++) { tmp.textContent = plain.slice(0, i); await sleep(speed); }
  tmp.innerHTML = html;
}
async function boot() {
  const el = $("boot-text");
  if (new URLSearchParams(location.search).get("boot") === "0") { $("boot").classList.add("done"); return; }
  await type(el, `<span class="p">❯</span> actiflow live --start\n`);
  await type(el, `<span class="p">❯</span> loading model… `);
  const s = await Promise.race([gotState, sleep(8000).then(() => null)]);
  if (!s) { el.insertAdjacentHTML("beforeend", `<span class="ko">✗ serveur injoignable</span>\n`); await sleep(1500); }
  else {
    el.insertAdjacentHTML("beforeend", s.mode === "MODEL" ? `<span class="ok">✓ ${s.model.toLowerCase()}</span>\n` : `<span class="ko">✗ mode demo</span>\n`);
    await type(el, `<span class="p">❯</span> opening ${s.source.kind === "camera" ? "camera" : "video"}… `);
    for (let i = 0; i < 40 && !(last && last.source.ok); i++) await sleep(150);
    el.insertAdjacentHTML("beforeend", last && last.source.ok ? `<span class="ok">✓ ${last.source.name}</span>\n` : `<span class="ko">✗ en attente</span>\n`);
    await type(el, `<span class="p">❯</span> streaming on ${location.host} <span class="ok">✓</span>\n`);
    await sleep(500);
  }
  $("boot").classList.add("done");
}

let lastLogId = 0, lastUptime = 0;
function connect() {
  const es = new EventSource("/events");
  es.onopen = () => { connected = true; };
  es.onmessage = (ev) => {
    const s = JSON.parse(ev.data);
    if (s.uptime < lastUptime) lastLogId = 0;          // serveur redémarré : nouveaux identifiants de journal
    lastUptime = s.uptime;
    render(s);
    if (firstState) { firstState(s); firstState = null; }
  };
  es.addEventListener("log", (ev) => {                 // après une reconnexion, le serveur renvoie tout le journal
    const e = JSON.parse(ev.data);
    if (e.id <= lastLogId) return;
    lastLogId = e.id; addLog(e);
  });
  es.onerror = () => {
    if (connected) addLog({ level: "error", msg: "connexion au serveur perdue : reconnexion…", t: Date.now() / 1000 });
    connected = false;
    const mode = $("sb-mode"); mode.textContent = "HORS LIGNE"; mode.className = "sb mode demo";
  };
}

build(); initLogs(); boot();
// flux MJPEG et SSE ouverts après le chargement : un flux sans fin ne bloque pas l'événement « load »
window.addEventListener("load", () => {
  for (const img of document.querySelectorAll("img[data-src]")) img.src = img.dataset.src;
  connect();
});
window.addEventListener("resize", () => { if (last) render(last); });
