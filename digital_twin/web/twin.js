// Digital twin front end, laid out like the RTJ bench GUI.
// The server owns the motors. This page draws, and sends requests.
import * as THREE from "three";
import { OrbitControls } from "./vendor/OrbitControls.js";
import { STLLoader } from "./vendor/STLLoader.js";

const $ = (id) => document.getElementById(id);
const D2R = Math.PI / 180;
const C = { orange: "#F26B21", amber: "#F7A541", red: "#D7262E", oxblood: "#7A1515", black: "#000000",
  graphite: "#6E6862", line: "#E2DDD7", grid: "#EFEBE6", green: "#2E7D4F" };
const JOINT_COLORS = [C.orange, C.oxblood, C.black, C.graphite];
const JOINT_NAMES = ["Base", "Shoulder", "Elbow", "Wrist"];

let S = null;               // last state from the server
let preview = null;         // motor angles shown by the ghost arm
let slidersTouched = false;
let mode = "hop";
let cubePick = "cube";      // Cube mode click sets: "cube" or "goal"
let cubePolicy = "rl";       // Cube mode: "rl" (PPO policy) or "scripted" (IK fallback)
let waypoints = [];
let runStart = null;        // performance.now() when the last move started
let history = [];           // measured samples since runStart: [t, q1..q4, x, y, z]
let plan = [];              // planned timeline from the server
const trail = [];           // measured blade path near the table, for the top view

// ---------- server ----------
function showError(msg) { $("error").textContent = msg || ""; }
async function post(route, body = {}) {
  const r = await fetch("/api/" + route, {
    method: "POST", headers: { "Content-Type": "application/json", "X-Twin": "1" }, body: JSON.stringify(body),
  });
  const data = await r.json().catch(() => ({ error: "bad reply" }));
  if (!r.ok) { showError(data.error || "Request failed."); throw new Error(data.error); }
  showError("");
  return data;
}
const guard = (fn) => async (...a) => { try { await fn(...a); } catch (e) { /* shown in Events */ } };
function started() { runStart = performance.now(); history = []; preview = null; slidersTouched = false; }

// ---------- 3D scene ----------
const view = $("view");
const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(window.devicePixelRatio);
renderer.shadowMap.enabled = true;
view.appendChild(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x2a2522);
const camera = new THREE.PerspectiveCamera(36, 1, 1, 6000);
camera.up.set(0, 0, 1);
const controls = new OrbitControls(camera, renderer.domElement);
const VIEWS = {
  tabCad: { pos: [520, -470, 380], target: [110, 0, 80] },
  tabTop: { pos: [120, -1, 900], target: [120, 0, 0] },
  tabSide: { pos: [130, -720, 110], target: [130, 0, 100] },
  calib: { pos: [560, -620, 330], target: [20, 0, 150] },
};
let lastView = "tabCad", calWasOn = false;
function setView(id) {
  const v = VIEWS[id]; camera.position.set(...v.pos); controls.target.set(...v.target); controls.update();
  document.querySelectorAll(".tabs button").forEach((b) => b.classList.toggle("sel", b.id === id));
  lastView = id;
}
Object.keys(VIEWS).filter((id) => id.startsWith("tab")).forEach((id) => { $(id).onclick = () => setView(id); });
setView("tabCad");

scene.add(new THREE.HemisphereLight(0xfff4ea, 0x2a2522, 1.05));
const sun = new THREE.DirectionalLight(0xffffff, 1.8);
sun.position.set(260, -260, 620); sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048);
Object.assign(sun.shadow.camera, { left: -320, right: 320, top: 320, bottom: -320, near: 10, far: 1600 });
scene.add(sun);

// Table top, z = 0 in the twin frame. Clicks land here.
const table = new THREE.Mesh(new THREE.PlaneGeometry(900, 900),
  new THREE.MeshStandardMaterial({ color: 0x3a3430, roughness: 1, transparent: true, opacity: 0.35, depthWrite: false }));
table.position.set(100, 0, -0.05); table.receiveShadow = true;
scene.add(table);
const grid = new THREE.GridHelper(900, 36, 0x6e6862, 0x4a433e);
grid.rotation.x = Math.PI / 2; grid.position.set(100, 0, 0.02);
scene.add(grid);
const reachMesh = new THREE.Mesh(new THREE.BufferGeometry(),
  new THREE.MeshBasicMaterial({ color: 0xf26b21, transparent: true, opacity: 0.16, side: THREE.DoubleSide, depthWrite: false }));
reachMesh.position.z = 0.3; scene.add(reachMesh);
let reachKey = "";
function updateReach(reach) {
  const key = JSON.stringify(reach); if (key === reachKey) return; reachKey = key;
  reachMesh.visible = !!reach; if (!reach) return;
  reachMesh.geometry.dispose();
  reachMesh.geometry = new THREE.RingGeometry(reach.r[0], reach.r[1], 120, 1, reach.theta[0] * D2R, (reach.theta[1] - reach.theta[0]) * D2R);
}

// CAD meshes: group k rides after joint k and turns about it by (q - CAD pose).
let cad = null;
const cadReal = new THREE.Group(), cadGhost = new THREE.Group();
scene.add(cadReal, cadGhost);
const gReal = [], gGhost = [];
for (let k = 0; k < 5; k++) { const a = new THREE.Group(), b = new THREE.Group(); gReal.push(a); gGhost.push(b); cadReal.add(a); cadGhost.add(b); }
cadGhost.visible = false;
function colorFor(name) {
  if (/blade/i.test(name)) return 0xf26b21;
  if (/clamp|cap|holder/i.test(name)) return 0xf7a541;
  if (/breadboard|tablePlate/i.test(name)) return 0xb9b2ab;
  if (/Dynamixel/i.test(name)) return 0x1c1a19;
  return 0xd9d4ce;
}
async function loadCad() {
  cad = await (await fetch("/api/cad")).json();
  if (!cad.files.length) return;
  const loader = new STLLoader();
  await Promise.all(cad.files.map(async (f) => {
    const geo = loader.parse(await (await fetch("/mesh/" + encodeURIComponent(f.file))).arrayBuffer());
    geo.computeVertexNormals();
    const m = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ color: colorFor(f.file), roughness: 0.6, metalness: 0.05 }));
    m.castShadow = m.receiveShadow = true; gReal[f.link].add(m);
    gGhost[f.link].add(new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ color: 0xf26b21, transparent: true, opacity: 0.25, depthWrite: false })));
  }));
  cadReal.position.z = cadGhost.position.z = -cad.table_z_mm;
  $("headTag").textContent = `MAE 263A squeegee arm, ${cad.files.length} CAD bodies`;
}
function poseCad(groups, q) {           // q in motor degrees, 0 = straight up
  const dh = [q[0], q[1] + 90, q[2], q[3]];
  let M = new THREE.Matrix4();
  for (let k = 1; k <= 4; k++) {
    const d = (dh[k - 1] - cad.pose_dh_deg[k - 1]) * D2R, R = new THREE.Matrix4();
    if (k === 1) R.makeRotationZ(d);
    else if (k === 4 && cad.wrist === "lateral") {
      // Original arm. Joint 4 axis is perpendicular to joints 2 and 3, in the arm plane and
      // normal to link 3. Line the tool up with link 3 first (joint 4 = 0), then swing it
      // sideways. Positive joint 4 moves the tool to the arm's right (-y).
      const p = cad.joints_mm["4"], f = (cad.pose_dh_deg[1] + cad.pose_dh_deg[2]) * D2R;
      const n = new THREE.Vector3(Math.sin(f), 0, -Math.cos(f));
      R.makeTranslation(p[0], p[1], p[2])
        .multiply(new THREE.Matrix4().makeRotationAxis(n, dh[3] * D2R))
        .multiply(new THREE.Matrix4().makeRotationAxis(new THREE.Vector3(0, -1, 0), -cad.pose_dh_deg[3] * D2R))
        .multiply(new THREE.Matrix4().makeTranslation(-p[0], -p[1], -p[2]));
    } else {
      const p = cad.joints_mm[String(k)];
      R.makeTranslation(p[0], p[1], p[2]).multiply(new THREE.Matrix4().makeRotationAxis(new THREE.Vector3(0, -1, 0), d))
        .multiply(new THREE.Matrix4().makeTranslation(-p[0], -p[1], -p[2]));
    }
    M = M.clone().multiply(R);
    groups[k].matrixAutoUpdate = false; groups[k].matrix.copy(M);
  }
}

// Planned path, blade trail, waypoint markers
const traceGeo = new THREE.BufferGeometry();
scene.add(new THREE.Line(traceGeo, new THREE.LineBasicMaterial({ color: 0xf7a541 })));
const TRAIL_MAX = 6000, trailPos = new Float32Array(TRAIL_MAX * 6), trailGeo = new THREE.BufferGeometry();
trailGeo.setAttribute("position", new THREE.BufferAttribute(trailPos, 3)); trailGeo.setDrawRange(0, 0);
scene.add(new THREE.LineSegments(trailGeo, new THREE.LineBasicMaterial({ color: 0xffffff })));
let trailN = 0, lastTip = null;
function addTrail(tip) {
  const low = tip.z < 4;
  if (lastTip && low && lastTip.z < 4 && lastTip.distanceTo(tip) > 0.3) {
    trailPos.set([lastTip.x, lastTip.y, 0.4, tip.x, tip.y, 0.4], (trailN % TRAIL_MAX) * 6); trailN++;
    trailGeo.setDrawRange(0, Math.min(trailN, TRAIL_MAX) * 2); trailGeo.attributes.position.needsUpdate = true;
    trail.push([tip.x, tip.y]); if (trail.length > 3000) trail.shift();
  } else if (!low && trail.length && trail[trail.length - 1] !== null) trail.push(null);
  if (!lastTip || !low || lastTip.distanceTo(tip) > 0.3) lastTip = tip.clone();
}
const markers = new THREE.Group(); scene.add(markers);
// Cube for the sweep demo: solid = where the model says it is now, the line = its predicted path
const cubeMesh = new THREE.Mesh(new THREE.BoxGeometry(25, 25, 25), new THREE.MeshStandardMaterial({ color: 0xd7262e, roughness: 0.6 }));
cubeMesh.castShadow = true; cubeMesh.visible = false; scene.add(cubeMesh);
const cubeGhost = new THREE.Mesh(new THREE.BoxGeometry(25, 25, 25), new THREE.MeshBasicMaterial({ color: 0xd7262e, transparent: true, opacity: 0.25, depthWrite: false }));
cubeGhost.visible = false; scene.add(cubeGhost);
const cubeLineGeo = new THREE.BufferGeometry();
const cubeLine = new THREE.Line(cubeLineGeo, new THREE.LineDashedMaterial({ color: 0xd7262e, dashSize: 4, gapSize: 3 })); scene.add(cubeLine);
// The server's cube (from the last cube move) is shown only while it belongs to the cube
// the person placed. A new placement, or leaving Cube mode, hides it.
let cubeRunKey = null;   // start and end of the last cube run started from this page
const cubeKey = () => JSON.stringify(waypoints.slice(0, 2).map((p) => p.map((v) => Math.round(v))));
function activeCube(c) {
  if (!c || mode !== "cube" || !waypoints.length || cubeRunKey !== cubeKey()) return null;
  return Math.hypot(c.start[0] - waypoints[0][0], c.start[1] - waypoints[0][1]) < 0.5 ? c : null;
}
function drawCube(c) {
  c = activeCube(c);
  const show = !!c || (mode === "cube" && waypoints.length > 0);
  cubeMesh.visible = show; cubeGhost.visible = !!c; cubeLine.visible = !!c;
  if (!show) return;
  const now = c ? c.now : waypoints[0];
  cubeMesh.position.set(now[0], now[1], 12.5);
  if (c) {
    cubeGhost.position.set(c.end[0], c.end[1], 12.5);
    cubeLineGeo.setFromPoints(c.track.map((p) => new THREE.Vector3(p[0], p[1], 0.8))); cubeLine.computeLineDistances();
  }
}
// Can the blade push the cube from c to g? The blade face always points at the base, so it
// pushes toward the base along the cube's radial line, give or take 15 deg.
function cubeCheck(c, g) {
  if (!c) return { ok: false, why: "" };
  const rc = Math.hypot(c[0], c[1]), az = Math.atan2(c[1], c[0]) * 180 / Math.PI;
  if (rc < 130 || rc > 220 || Math.abs(az) > 55)
    return { ok: false, why: `The cube must be 130 to 220 mm from the base and within 55° of straight ahead (it is at ${rc.toFixed(0)} mm, ${az.toFixed(0)}°).` };
  if (!g) return { ok: true, why: "" };
  const d = [g[0] - c[0], g[1] - c[1]], L = Math.hypot(d[0], d[1]);
  if (L < 20) return { ok: false, why: "Put the end point at least 20 mm from the cube." };
  const s = -(d[0] * c[0] + d[1] * c[1]) / rc;          // distance moved toward the base
  if (s <= 0) return { ok: false, why: "The blade can only push the cube toward the base. Put the end point between the cube and the robot." };
  const off = Math.acos(Math.min(1, s / L)) * 180 / Math.PI;
  if (off > 15) return { ok: false, why: `That line is ${off.toFixed(0)}° off the line to the base. The blade pushes only within 15° of it.` };
  if (Math.hypot(g[0], g[1]) < 100) return { ok: false, why: "The end point must be at least 100 mm from the base." };
  return { ok: true, why: "" };
}
function drawMarkers() {
  markers.clear();
  waypoints.forEach((p, i) => {
    const m = new THREE.Mesh(new THREE.CylinderGeometry(4, 4, 1, 24), new THREE.MeshBasicMaterial({ color: i === waypoints.length - 1 ? 0xf26b21 : 0xf7a541 }));
    m.rotation.x = Math.PI / 2; m.position.set(p[0], p[1], 0.7); markers.add(m);
  });
  if (mode === "cube") {
    const c = waypoints[0], g = waypoints[1];
    $("cx").value = c ? c[0].toFixed(0) : ""; $("cy").value = c ? c[1].toFixed(0) : "";
    $("gx").value = g ? g[0].toFixed(0) : ""; $("gy").value = g ? g[1].toFixed(0) : "";
    markers.clear();
    if (c) { const m = new THREE.Mesh(new THREE.CylinderGeometry(6, 6, 1, 24), new THREE.MeshBasicMaterial({ color: 0xd7262e })); m.rotation.x = Math.PI / 2; m.position.set(c[0], c[1], 0.7); markers.add(m); }
    const chk = cubeCheck(c, g), col = chk.ok ? 0x1f9d55 : 0xd7262e;
    if (g) {
      const m = new THREE.Mesh(new THREE.TorusGeometry(10, 2, 8, 32), new THREE.MeshBasicMaterial({ color: col })); m.position.set(g[0], g[1], 0.8); markers.add(m);
      if (c) markers.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(c[0], c[1], 0.9), new THREE.Vector3(g[0], g[1], 0.9)]), new THREE.LineBasicMaterial({ color: col })));
    }
    $("wps").style.color = chk.ok ? "" : "#d7262e";
    $("wps").textContent = !waypoints.length ? "Press Set cube and click where the cube is. Then Set goal and click where it should end (or No goal to sweep it home). You can also type x, y. Then Run (Enter)."
      : !chk.ok ? chk.why
      : `cube (${c[0].toFixed(0)}, ${c[1].toFixed(0)})` + (g ? `  to  (${g[0].toFixed(0)}, ${g[1].toFixed(0)})` : ", sweep home") + ". Run or Enter.";
    return;
  }
  $("wps").style.color = "";
  $("wps").textContent = waypoints.length ? waypoints.map((p, i) => `${i + 1}  (${p[0].toFixed(0)}, ${p[1].toFixed(0)})`).join("    ") : "Click the table, or the top view plot.";
}

// ---------- clicks: on the 3D table or on the top-view plot ----------
const ray = new THREE.Raycaster(), mouse = new THREE.Vector2();
let down = null;
renderer.domElement.addEventListener("pointerdown", (e) => { down = [e.clientX, e.clientY]; });
renderer.domElement.addEventListener("pointerup", (e) => {
  if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 4) return;
  const r = renderer.domElement.getBoundingClientRect();
  mouse.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
  ray.setFromCamera(mouse, camera);
  const hit = ray.intersectObject(table)[0];
  if (hit) target([hit.point.x, hit.point.y], e.shiftKey);
});
$("pTop").addEventListener("click", (e) => {
  const m = $("pTop")._map; if (!m) return;
  const r = $("pTop").getBoundingClientRect();
  target(m.inv(e.clientX - r.left, e.clientY - r.top), e.shiftKey);
});
async function target(p, add) {
  if (!S || S.busy) return;
  p = [Math.round(p[0] * 10) / 10, Math.round(p[1] * 10) / 10];
  if (mode === "cube") {   // click = cube, shift-click = end point; Run or Enter starts
    if ((add || cubePick === "goal") && waypoints.length) waypoints = [waypoints[0], p];
    else { waypoints = waypoints[1] ? [p, waypoints[1]] : [p]; setPick("goal"); }
    drawMarkers(); return;
  }
  waypoints = add ? waypoints.concat([p]) : [p];
  drawMarkers();
  await planNow(!add && $("auto").checked);
}
async function planNow(andRun) {
  if (!waypoints.length) return;
  if (mode === "cube") { if (andRun) await sweepCube(); return; }
  try {
    const r = await post("plan", { mode, z: +$("tz").value, points: waypoints });
    preview = r.motor;
    if (andRun) await runNow();
  } catch (e) { preview = null; }
}
const sweepCube = guard(async () => {
  const p = waypoints[0]; if (!p) return;
  if (!cubeCheck(p, waypoints[1]).ok) { drawMarkers(); return; }   // the red line and reason are already shown
  const body = { kind: "cube", x: p[0], y: p[1], policy: cubePolicy };
  if (waypoints.length > 1) { body.gx = waypoints[1][0]; body.gy = waypoints[1][1]; }
  cubeRunKey = cubeKey();
  await post("move", body); started();
});
const runNow = guard(async () => { if (mode === "cube") return sweepCube(); await post("run"); started(); });

// ---------- joint cards ----------
const sliders = [];
JOINT_NAMES.forEach((name, i) => {
  const card = document.createElement("div"); card.className = "frame card";
  card.innerHTML = `<h3>${name}</h3><div class="v" id="jv${i}">-</div><div class="s" id="js${i}">q${i + 1}</div>
    <input type="range" step="0.5" min="-90" max="90" value="0"><div class="lim"><span id="jlo${i}"></span><span id="jlim${i}"></span><span id="jhi${i}"></span></div>`;
  $("cards").appendChild(card);
  const range = card.querySelector("input");
  range.addEventListener("input", () => { slidersTouched = true; $("jlim" + i).textContent = (+range.value).toFixed(1) + "°"; ghostFromSliders(); });
  sliders.push({ range, set: (v) => { range.value = v; $("jlim" + i).textContent = ""; }, get: () => +range.value });
});
function ghostFromSliders() { const q = sliders.map((s) => s.get()); preview = [q[0], q[1], q[2], q[3] - (S ? S.tool_offset : 0)]; }
function setSliders(q) { q.forEach((v, i) => sliders[i].set(v)); }

// ---------- controls ----------
document.querySelectorAll("#modeSeg button").forEach((b) => b.onclick = () => {
  const wasCube = mode === "cube";
  mode = b.dataset.m; document.querySelectorAll("#modeSeg button").forEach((x) => x.classList.toggle("sel", x === b));
  $("cubeSeg").style.display = $("cubeBox").style.display = mode === "cube" ? "" : "none";
  if (mode === "cube") { waypoints = waypoints.slice(-1); drawMarkers(); }
  else if (wasCube) { waypoints = []; drawMarkers(); drawCube(null); preview = null; }   // leaving Cube mode clears the cube
  else planNow(false);
});
function setPick(k) {
  cubePick = k === "home" ? "cube" : k;
  document.querySelectorAll("#pickSeg button").forEach((x) => x.classList.toggle("sel", x.dataset.k === cubePick));
}
document.querySelectorAll("#pickSeg button").forEach((b) => b.onclick = () => {
  if (b.dataset.k === "home") { waypoints = waypoints.slice(0, 1); setPick("cube"); drawMarkers(); return; }
  setPick(b.dataset.k);
});
for (const id of ["cx", "cy", "gx", "gy"]) $(id).addEventListener("change", () => {
  const num = (v) => (v.trim() === "" || !isFinite(+v)) ? null : +v;
  const c = [num($("cx").value), num($("cy").value)], g = [num($("gx").value), num($("gy").value)];
  if (c.includes(null)) return;            // wait until both cube numbers are in
  if (g.every((v) => v === null)) waypoints = [c];
  else if (!g.includes(null)) waypoints = [c, g];
  else { waypoints = [c].concat(waypoints.slice(1, 2)); return; }   // goal half typed
  drawMarkers();
});
document.querySelectorAll("#cubeSeg button").forEach((b) => b.onclick = () => {
  cubePolicy = b.dataset.p; document.querySelectorAll("#cubeSeg button").forEach((x) => x.classList.toggle("sel", x === b));
});
$("run").onclick = runNow;
$("clear").onclick = guard(async () => { waypoints = []; drawMarkers(); preview = null; await post("stop"); });
$("sweep").onclick = guard(async () => { await post("move", { kind: "sweep" }); started(); });
$("autoSweep").onclick = guard(async () => { await post("move", { kind: "auto" }); started(); });
$("square").onclick = guard(async () => { await post("move", { kind: "square" }); started(); });
$("home").onclick = guard(async () => { await post("move", { kind: "home" }); started(); });
$("moveJoints").onclick = guard(async () => { await post("move", { kind: "joints", joints: sliders.map((s) => s.get()) }); started(); });
$("syncSliders").onclick = () => { if (S && S.goal) setSliders(S.goal); preview = null; slidersTouched = false; };
$("speed").oninput = () => { $("speedVal").textContent = $("speed").value + " deg/s"; };
$("speed").onchange = guard(async () => { await post("speed", { speed: +$("speed").value }); planNow(false); });
$("estop").onclick = guard(() => post("estop"));
$("stop").onclick = guard(() => post("stop"));
$("setClear").onclick = guard(() => post("clearance", { value: +$("clear_mm").value }));
const GEO_KEYS = ["d1", "a1", "a2", "a3", "G"];
$("geo").innerHTML = GEO_KEYS.map((k) => `<div><small>${k}</small><input id="g_${k}"></div>`).join("");
$("setGeo").onclick = guard(() => post("geometry", Object.fromEntries(GEO_KEYS.map((k) => [k, +$("g_" + k).value]))));

function ask(text, word) {
  return new Promise((resolve) => {
    $("mText").innerHTML = text + `<br><br>Type <b>${word}</b> to continue.`;
    $("mInput").value = ""; $("modal").classList.add("open"); $("mInput").focus();
    const done = (v) => { $("modal").classList.remove("open"); resolve(v); };
    $("mOk").onclick = () => done($("mInput").value.trim()); $("mCancel").onclick = () => done(null);
    $("mInput").onkeydown = (e) => { if (e.key === "Enter") $("mOk").onclick(); };
  });
}
$("toHw").onclick = guard(async () => {
  const v = await ask("<b style='color:#D7262E'>Real arm.</b> Close any other program using the U2D2. Torque stays as it is until you press Torque on. Someone should stand by the arm and the 12 V switch.", "HARDWARE");
  if (v !== null) await post("hardware", { confirm: v });
});
$("toSim").onclick = guard(() => post("sim"));
$("torqueOn").onclick = guard(async () => {
  let confirm = "ON";
  if (S && S.mode === "hardware") {
    confirm = await ask("Hold the arm near straight up and keep fingers out of the joints. Torque switches on at the present position.", "ON");
    if (confirm === null) return;
  }
  await post("torque_on", { confirm });
});

// ---------- calibration wizard (real arm, torque off) ----------
$("calStart").onclick = guard(async () => {
  const v = await ask("<b style='color:#D7262E'>Calibrate the real arm.</b> Close any other program using the U2D2. Torque stays OFF, so one person must hold the arm the whole time. The 3D view shows the pose to set at each step.", "CALIBRATE");
  if (v !== null) await post("calib/start", { confirm: v });
});
$("calCap").onclick = guard(() => post("calib/capture"));
$("calBack").onclick = guard(() => post("calib/back"));
$("calSave").onclick = guard(async () => {
  const v = await ask("Save calibration.json and switch to Real arm mode with torque off?", "SAVE");
  if (v === "SAVE") await post("calib/save");
});
$("calCancel").onclick = guard(() => post("sim"));
let calHi = -1;
function highlight(k) {           // tint the link that the current joint moves
  if (k === calHi || !cad) return; calHi = k;
  for (let g = 0; g <= 4; g++) gReal[g].children.forEach((m) => m.material.emissive && m.material.emissive.setHex(g === k + 1 ? 0x8a3000 : 0x000000));
}
function renderCalib(s) {
  const c = s.calib, on = !!c;
  $("calIdle").style.display = on ? "none" : ""; $("calRun").style.display = on ? "" : "none";
  $("targetPanel").style.display = $("motionPanel").style.display = on ? "none" : "";
  if (on !== calWasOn) { calWasOn = on; setView(on ? "calib" : "tabCad"); }
  $("calStart").disabled = !s.allow_hardware || s.busy || s.mode === "hardware" && s.torque;
  $("calStart").title = s.allow_hardware ? "" : "Start with: python twin_server.py --hardware";
  if (!on) { highlight(-1); return; }
  $("calStep").textContent = `Step ${c.step + 1} of ${c.total}` + (c.done.length ? `, done: ${c.done.join(", ")}` : "");
  $("calTitle").textContent = c.title; $("calText").textContent = c.text;
  let live = c.raw ? "raw " + c.raw.join("  ") : "reading...";
  if (c.delta) live += "<br>from straight up " + c.delta.map((d, i) => (i === c.joint ? "<b>" : "") + `${JOINT_NAMES[i]} ${d.toFixed(1)}°` + (i === c.joint ? "</b>" : "")).join("  ");
  $("calLive").innerHTML = live;
  const verify = c.kind === "verify";
  $("calCap").style.display = verify ? "none" : ""; $("calSave").style.display = verify ? "" : "none";
  $("calBack").disabled = c.step === 0;
  highlight(c.joint === null ? -1 : c.joint);
}
document.addEventListener("keydown", (e) => {
  if ($("modal").classList.contains("open")) return;
  if (e.key === "Escape") { e.preventDefault(); post("estop").catch(() => {}); return; }
  const el = document.activeElement, typing = el.tagName === "INPUT" && !["range", "checkbox"].includes(el.type);
  if (e.code === "Space" && !typing) { e.preventDefault(); post("stop").catch(() => {}); }
  if (e.key === "Enter" && !typing) { e.preventDefault(); runNow(); }
});

// ---------- plots (canvas, RTJ style: centred title, legend line, light grid) ----------
function setupCanvas(cv) {
  const W = cv.clientWidth, H = cv.clientHeight, dpr = window.devicePixelRatio;
  if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); }
  const ctx = cv.getContext("2d"); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, W, H);
  return { ctx, W, H };
}
function niceTicks(lo, hi, n = 5) {
  const span = hi - lo || 1, step0 = span / n, mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => span / s <= n) || mag * 10;
  const out = []; for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(6)); return out;
}
function chart(cv, o) {
  const { ctx, W, H } = setupCanvas(cv);
  const L = 46, R = 12, T = 38, B = 26;
  ctx.textAlign = "center"; ctx.fillStyle = C.black; ctx.font = "700 15px Inter, sans-serif"; ctx.fillText(o.title, W / 2, 15);
  ctx.font = "12px Inter, sans-serif";
  let lx = W / 2 - o.legend.reduce((a, l) => a + ctx.measureText(l.name).width + 26, 0) / 2;
  ctx.textAlign = "left";
  for (const l of o.legend) {
    ctx.strokeStyle = l.color; ctx.lineWidth = 2; ctx.setLineDash(l.dash ? [4, 3] : []);
    ctx.beginPath(); ctx.moveTo(lx, 27); ctx.lineTo(lx + 14, 27); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = C.graphite; ctx.fillText(l.name, lx + 18, 31); lx += ctx.measureText(l.name).width + 26;
  }
  const pw = W - L - R, ph = H - T - B;
  let [x0, x1] = o.xr, [y0, y1] = o.yr;
  if (o.equal) {  // equal axis scale for the top view
    const s = Math.min(pw / (x1 - x0), ph / (y1 - y0));
    const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2; x0 = cx - pw / s / 2; x1 = cx + pw / s / 2; y0 = cy - ph / s / 2; y1 = cy + ph / s / 2;
  }
  const X = (v) => L + pw * (v - x0) / (x1 - x0), Y = (v) => T + ph * (y1 - v) / (y1 - y0);
  ctx.strokeStyle = C.grid; ctx.lineWidth = 1; ctx.fillStyle = C.graphite; ctx.font = "11px Inter, sans-serif";
  ctx.textAlign = "right"; for (const v of niceTicks(y0, y1, 4)) { ctx.beginPath(); ctx.moveTo(L, Y(v)); ctx.lineTo(L + pw, Y(v)); ctx.stroke(); ctx.fillText(String(v), L - 5, Y(v) + 4); }
  ctx.textAlign = "center"; for (const v of niceTicks(x0, x1, 6)) { ctx.beginPath(); ctx.moveTo(X(v), T); ctx.lineTo(X(v), T + ph); ctx.stroke(); ctx.fillText(String(v), X(v), T + ph + 14); }
  ctx.strokeStyle = C.black; ctx.strokeRect(L, T, pw, ph);
  ctx.save(); ctx.translate(11, T + ph / 2); ctx.rotate(-Math.PI / 2); ctx.fillText(o.ylabel, 0, 0); ctx.restore();
  ctx.textAlign = "right"; ctx.fillText(o.xlabel, L + pw, H - 1);
  ctx.save(); ctx.beginPath(); ctx.rect(L, T, pw, ph); ctx.clip();
  if (o.under) o.under(ctx, X, Y);
  for (const s of o.series) {
    if (!s.pts.length) continue;
    ctx.strokeStyle = s.color; ctx.lineWidth = s.width || 1.6; ctx.setLineDash(s.dash ? [5, 4] : []);
    ctx.beginPath(); let pen = false;
    for (const p of s.pts) { if (!p) { pen = false; continue; } if (pen) ctx.lineTo(X(p[0]), Y(p[1])); else { ctx.moveTo(X(p[0]), Y(p[1])); pen = true; } }
    ctx.stroke(); ctx.setLineDash([]);
  }
  if (o.over) o.over(ctx, X, Y);
  ctx.restore();
  cv._map = { inv: (px, py) => [x0 + (px - L) / pw * (x1 - x0), y1 - (py - T) / ph * (y1 - y0)] };
}

function drawPlots() {
  if (!S) return;
  const tNow = runStart !== null ? (performance.now() - runStart) / 1000 : 0;
  const tMax = Math.max(plan.length ? plan[plan.length - 1][0] : 0, history.length ? history[history.length - 1][0] : 0, 1);
  const cursor = (ctx, X) => { if (S.busy && runStart !== null) { ctx.strokeStyle = C.red; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(X(tNow), 0); ctx.lineTo(X(tNow), 2000); ctx.stroke(); } };
  const cur = S.measured || [0, 0, 0, 0];

  // Joint angles, planned dashed and measured solid
  const series = [];
  for (let j = 0; j < 4; j++) {
    series.push({ pts: plan.map((p) => [p[0], p[1 + j]]), color: JOINT_COLORS[j], dash: true });
    series.push({ pts: history.map((p) => [p[0], p[1 + j]]), color: JOINT_COLORS[j], width: 2 });
  }
  chart($("pAngle"), { title: "Joint Angles", xlabel: "s", ylabel: "deg", xr: [0, tMax], yr: [-90, 90],
    legend: JOINT_NAMES.map((n, j) => ({ name: `${n} ${cur[j].toFixed(1)}°`, color: JOINT_COLORS[j] })).concat([{ name: "plan", color: C.graphite, dash: true }]),
    series, over: cursor });

  // Joint speed of the plan, and the speed cap
  const sp = [[], [], [], []];
  for (let k = 1; k < plan.length; k++) {
    const dt = plan[k][0] - plan[k - 1][0]; if (dt <= 0) continue;
    for (let j = 0; j < 4; j++) sp[j].push([plan[k][0], Math.abs(plan[k][1 + j] - plan[k - 1][1 + j]) / dt]);
  }
  chart($("pSpeed"), { title: "Joint Speed", xlabel: "s", ylabel: "deg/s", xr: [0, tMax], yr: [0, Math.max(10, S.speed * 1.25)],
    legend: JOINT_NAMES.map((n, j) => ({ name: n, color: JOINT_COLORS[j] })).concat([{ name: `cap ${S.speed.toFixed(0)}`, color: C.red, dash: true }]),
    series: sp.map((pts, j) => ({ pts, color: JOINT_COLORS[j] })),
    under: (ctx, X, Y) => { ctx.strokeStyle = C.red; ctx.setLineDash([5, 4]); ctx.beginPath(); ctx.moveTo(X(0), Y(S.speed)); ctx.lineTo(X(tMax), Y(S.speed)); ctx.stroke(); ctx.setLineDash([]); },
    over: cursor });

  // Blade height above the table
  const zs = plan.map((p) => p[7]).concat(history.map((p) => p[7])).filter((v) => isFinite(v));
  const zTop = Math.min(Math.max(40, ...zs) + 5, 400);
  chart($("pHeight"), { title: "Blade Height", xlabel: "s", ylabel: "mm", xr: [0, tMax], yr: [-2, zTop],
    legend: [{ name: `actual ${S.tip ? S.tip[2].toFixed(2) : "-"} mm`, color: C.black }, { name: "plan", color: C.orange, dash: true }, { name: `floor ${S.clearance} mm`, color: C.red, dash: true }],
    series: [{ pts: plan.map((p) => [p[0], p[7]]), color: C.orange, dash: true }, { pts: history.map((p) => [p[0], p[7]]), color: C.black, width: 2 }],
    under: (ctx, X, Y) => { ctx.strokeStyle = C.red; ctx.setLineDash([5, 4]); ctx.beginPath(); ctx.moveTo(X(0), Y(S.clearance)); ctx.lineTo(X(tMax), Y(S.clearance)); ctx.stroke(); ctx.setLineDash([]); },
    over: cursor });

  // Top view of the table, click to set a target
  chart($("pTop"), { title: "Top View (click to set target)", xlabel: "x mm", ylabel: "y mm", xr: [40, 260], yr: [-120, 120], equal: true,
    legend: [{ name: "reach", color: C.amber }, { name: "plan", color: C.orange, dash: true }, { name: "blade trail", color: C.black }],
    series: [{ pts: S.trace.map((p) => [p[0], p[1]]), color: C.orange, dash: true }, { pts: trail, color: C.black, width: 2 }],
    under: (ctx, X, Y) => {
      if (S.reach) {
        const [r0, r1] = S.reach.r, [a0, a1] = S.reach.theta.map((v) => v * D2R), s = X(1) - X(0);
        ctx.fillStyle = "rgba(247,165,65,.25)"; ctx.beginPath();
        ctx.arc(X(0), Y(0), r1 * s, -a1, -a0); ctx.arc(X(0), Y(0), r0 * s, -a0, -a1, true); ctx.closePath(); ctx.fill();
      }
      ctx.fillStyle = C.black; ctx.beginPath(); ctx.arc(X(0), Y(0), 4, 0, 7); ctx.fill();
    },
    over: (ctx, X, Y) => {
      waypoints.forEach((p, i) => { ctx.strokeStyle = C.orange; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(X(p[0]), Y(p[1]), 5, 0, 7); ctx.stroke(); ctx.fillStyle = C.orange; ctx.fillText(String(i + 1), X(p[0]) + 12, Y(p[1]) - 6); });
      if (activeCube(S.cube)) {
        const c = S.cube, h = 12.5 * (X(1) - X(0));
        ctx.strokeStyle = C.red; ctx.setLineDash([4, 3]); ctx.beginPath();
        c.track.forEach((p, i) => (i ? ctx.lineTo(X(p[0]), Y(p[1])) : ctx.moveTo(X(p[0]), Y(p[1])))); ctx.stroke(); ctx.setLineDash([]);
        ctx.fillStyle = "rgba(215,38,46,.85)"; ctx.fillRect(X(c.now[0]) - h, Y(c.now[1]) - h, 2 * h, 2 * h);
      } else if (mode === "cube" && waypoints.length) {   // placed cube, not run yet
        const p = waypoints[0], h = 12.5 * (X(1) - X(0));
        ctx.fillStyle = "rgba(215,38,46,.85)"; ctx.fillRect(X(p[0]) - h, Y(p[1]) - h, 2 * h, 2 * h);
      }
      if (S.tip) { ctx.fillStyle = C.red; ctx.beginPath(); ctx.arc(X(S.tip[0]), Y(S.tip[1]), 4, 0, 7); ctx.fill(); }
    } });
}

// ---------- state ----------
let first = true, lastMode = null;
function render(s) {
  S = s;
  const g = s.geometry;
  $("sceneInfo").innerHTML = `${s.mode === "hardware" ? "REAL ARM" : s.mode === "calib" ? "CALIBRATING (target pose)" : "SIMULATION"}<br>torque ${s.torque ? "on" : "off"}`;
  renderCalib(s);
  $("bigVal").textContent = s.tip ? `${s.tip[0].toFixed(1)}, ${s.tip[1].toFixed(1)}, ${s.tip[2].toFixed(1)} mm` : "";
  $("bigSub").textContent = s.step ? `${s.step.label}, ${s.step.remaining} more` : (s.planned ? "planned, press Run or Enter" : "click the table to move there, shift-click adds waypoints");
  for (let i = 0; i < 4; i++) {
    if (s.measured) $("jv" + i).textContent = s.measured[i].toFixed(1) + "°";
    $("js" + i).textContent = s.goal ? `goal ${s.goal[i].toFixed(1)}°` : "torque off";
    $("jlo" + i).textContent = s.limits[i][0].toFixed(0); $("jhi" + i).textContent = s.limits[i][1].toFixed(0);
    sliders[i].range.min = s.limits[i][0]; sliders[i].range.max = s.limits[i][1];
  }
  $("log").innerHTML = s.log.map((l) => `<div class="${/ERROR/.test(l) ? "error" : /finished|started|on,/i.test(l) ? "good" : ""}">${l.replace(/&/g, "&amp;").replace(/</g, "&lt;")}</div>`).join("");
  $("log").scrollTop = 1e9;
  if (s.error) showError(s.error);
  $("speed").max = s.max_speed;
  if (document.activeElement !== $("speed")) { $("speed").value = s.speed; $("speedVal").textContent = s.speed.toFixed(0) + " deg/s"; }
  if (document.activeElement !== $("clear_mm")) $("clear_mm").value = s.clearance;
  $("limitsHint").textContent = `Peak joint speed ${s.speed.toFixed(0)} deg/s (max ${s.max_speed}). Blade floor ${s.clearance} mm, joints 3 and 4 stay ${s.min_joint_z} mm up.`
    + (s.reach ? ` The blade reaches the table from r ${s.reach.r[0]} to ${s.reach.r[1]} mm (orange band).` : "");
  if (first || s.mode !== lastMode) GEO_KEYS.forEach((k) => { $("g_" + k).value = g[k] ?? ""; });
  lastMode = s.mode;
  $("toSim").classList.toggle("sel", s.mode === "sim"); $("toHw").classList.toggle("sel", s.mode === "hardware");
  $("toHw").disabled = !s.allow_hardware || s.mode === "hardware" || s.busy;
  $("toHw").title = s.allow_hardware ? "" : "Start with: python twin_server.py --hardware";
  $("toSim").disabled = s.mode === "sim" || s.busy;
  $("torqueOn").disabled = s.torque || s.mode === "calib";
  if (s.mode === "calib") $("toSim").disabled = false;
  $("setGeo").disabled = s.mode !== "sim" || s.busy;
  for (const id of ["moveJoints", "home", "sweep", "square", "autoSweep"]) $(id).disabled = s.busy || !s.torque;
  $("autoSweep").textContent = s.auto ? "Auto sweep running, press STOP (Space)" : "Auto sweep (runs until STOP)";
  $("run").disabled = s.busy || !s.torque || (mode === "cube" ? !waypoints.length : !s.planned);
  updateReach(s.reach);

  const shown = s.calib && !s.motor ? s.calib.target : s.motor;
  if (shown && cad && cad.files.length) poseCad(gReal, shown);
  if (s.tip) addTrail(new THREE.Vector3(...s.tip));
  if (first && s.goal) { setSliders(s.goal); first = false; }
  if (!slidersTouched && s.goal) setSliders(s.goal);
  const show = preview && s.motor && cad && cad.files.length && preview.some((v, i) => Math.abs(v - s.motor[i]) > 0.3);
  cadGhost.visible = !!show; if (show) poseCad(gGhost, preview);
  traceGeo.setFromPoints(s.trace.map((p) => new THREE.Vector3(p[0], p[1], p[2] + 0.5)));
  drawCube(s.cube);

  if (s.timeline.length) plan = s.timeline;
  if (s.busy && runStart !== null && s.measured && s.tip) history.push([(performance.now() - runStart) / 1000, ...s.measured, ...s.tip]);
}

function resize() { renderer.setSize(view.clientWidth, view.clientHeight); camera.aspect = view.clientWidth / view.clientHeight; camera.updateProjectionMatrix(); }
window.addEventListener("resize", resize);
let lastPlot = 0;
function loop(t) {
  requestAnimationFrame(loop); controls.update(); renderer.render(scene, camera);
  if (t - lastPlot > 100) { lastPlot = t; drawPlots(); }
}
async function poll() {
  try { render(await (await fetch("/api/state", { cache: "no-store" })).json()); }
  catch (e) { showError("The twin server is not answering. Is twin_server.py still running?"); }
  setTimeout(poll, 80);
}
resize(); drawMarkers(); requestAnimationFrame(loop);
loadCad().catch((e) => console.error(e));
poll();
