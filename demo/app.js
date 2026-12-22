// Web demo VSign: lấy hình từ camera, gửi từng khung (đã cắt vuông giữa, CHƯA lật gương) về demo_server.py,
// vẽ khung xương và hiện trạng thái ESP32 / báo động qua MQTT. Kết quả nhận diện chỉ hiện trên OLED của ESP32.
// Mỗi lần chỉ gửi một khung; khung sau được chụp khi server trả lời xong khung trước, nên tốc độ tự khớp với máy.

const $ = (id) => document.getElementById(id);
const MAX_SIDE = 720;                 // cạnh ảnh gửi đi (px): đủ nét cho mô hình tay của Holistic
const JPEG_QUALITY = 0.85;
const STATE_TEXT = {
  no_rest: "Hạ hai tay xuống thấp (tư thế nghỉ)…",
  rest: "Sẵn sàng — làm ký hiệu",
  signing: "Đang ký…",
};
const POSE_EDGES = [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24]];
const HAND_EDGES = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17]];

const S = {
  info: null, running: false, session: 0, stream: null, t0: 0,
  last: null,                // phản hồi khung gần nhất (landmarks, state…)
  sent: 0, skipped: 0, lastSkip: "", iot: null, fps: 0, tPrev: 0,
  beepTimer: null, audio: null, flash: {},
};

const video = $("video");
const canvas = $("canvas");
const ctx = canvas.getContext("2d");
const grab = document.createElement("canvas");
const grabCtx = grab.getContext("2d");

// ------------------------------------------------------------------ API

async function api(path, opts = {}) {
  const r = await fetch(path, opts);
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw Object.assign(new Error(data.error || `HTTP ${r.status}`), { status: r.status });
  return data;
}

function showError(msg) {
  $("error").hidden = !msg;
  $("error").textContent = msg || "";
}

// ------------------------------------------------------------------ camera

async function listCameras() {
  const devs = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput");
  const sel = $("cameraSel");
  const cur = sel.value;
  sel.innerHTML = "";
  devs.forEach((d, i) => sel.add(new Option(d.label || `Camera ${i + 1}`, d.deviceId)));
  if (cur && devs.some((d) => d.deviceId === cur)) sel.value = cur;
  sel.hidden = devs.length < 2;
}

async function start() {
  showError("");
  if (!navigator.mediaDevices?.getUserMedia) {
    showError("Trình duyệt không cho dùng camera ở địa chỉ này. Mở trang bằng http://localhost:8000.");
    return;
  }
  try {
    const id = $("cameraSel").value;
    S.stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { ...(id ? { deviceId: { exact: id } } : {}), width: { ideal: 1280 }, height: { ideal: 720 } },
    });
  } catch (e) {
    showError(`Không mở được camera (${e.name}). Cho phép trình duyệt dùng camera rồi thử lại.`);
    return;
  }
  video.srcObject = S.stream;
  await video.play();
  listCameras().catch(() => {});
  try {
    S.session = (await api("/api/start", { method: "POST" })).session;
  } catch (e) {
    stopStream();
    showError(`Server lỗi: ${e.message}`);
    return;
  }
  S.running = true;
  S.t0 = performance.now();
  S.fps = 0;
  S.last = null;
  $("placeholder").hidden = true;
  $("hud").hidden = $("meter").hidden = false;
  $("startBtn").textContent = "Dừng";
  $("startBtn").classList.add("stop");
  unlockAudio();
  requestAnimationFrame(draw);
  loop();
}

function stopStream() {
  S.stream?.getTracks().forEach((t) => t.stop());
  S.stream = null;
  video.srcObject = null;
}

async function stop() {
  S.running = false;
  stopStream();
  $("placeholder").hidden = false;
  $("hud").hidden = $("meter").hidden = true;
  $("view").className = "view";
  $("startBtn").textContent = "Bắt đầu";
  $("startBtn").classList.remove("stop");
  setFlow({ camera: "off", mediapipe: "off", segment: "off" });
  try {
    onCounts(await api("/api/stop", { method: "POST" }));
  } catch { /* server đã tắt */ }
}

// Cắt vuông giữa khung camera (như keypoints.center_square), KHÔNG lật gương, nén JPEG.
function captureSquare() {
  const vw = video.videoWidth, vh = video.videoHeight;
  if (!vw || !vh) return null;
  const s = Math.min(vw, vh);
  const out = Math.min(s, MAX_SIDE);
  if (grab.width !== out) grab.width = grab.height = out;
  grabCtx.drawImage(video, (vw - s) / 2, (vh - s) / 2, s, s, 0, 0, out, out);
  return new Promise((res) => grab.toBlob(res, "image/jpeg", JPEG_QUALITY));
}

async function loop() {
  const session = S.session;
  while (S.running && S.session === session) {
    const t = performance.now() - S.t0;
    const blob = await captureSquare();
    if (!blob) { await new Promise((r) => setTimeout(r, 30)); continue; }
    try {
      const data = await api(`/api/frame?session=${session}&t=${t.toFixed(1)}`, {
        method: "POST", body: blob, headers: { "Content-Type": "image/jpeg" },
      });
      if (!S.running || S.session !== session) break;
      onFrame(data);
    } catch (e) {
      if (!S.running) break;
      showError(e.status === 409 ? e.message : `Mất kết nối tới server (${e.message}). Server còn chạy không?`);
      stop();
      break;
    }
  }
}

function onFrame(d) {
  const now = performance.now();
  const dt = Math.max(now - (S.tPrev || now - 33), 1);
  S.fps = S.fps ? 0.9 * S.fps + 0.1 * (1000 / dt) : 1000 / dt;
  S.tPrev = now;
  S.last = d;
  $("statePill").textContent = STATE_TEXT[d.state];
  $("statePill").className = `pill ${d.state}`;
  $("view").className = `view ${d.state}`;
  $("fps").textContent = `${S.fps.toFixed(1)} khung/s · ${d.proc_ms} ms`;
  const full = 1.0;
  $("meterFill").style.width = `${Math.min((d.activity ?? 0) / full, 1) * 100}%`;
  $("meterFill").className = `fill ${d.state === "signing" ? "signing" : ""}`;
  $("meterThr").style.left = `${(d.threshold / full) * 100}%`;
  const lm = d.landmarks;
  setFlow({
    camera: "on",
    mediapipe: lm.pose || lm.left || lm.right ? "on" : "busy",
    segment: d.state === "signing" ? "busy" : d.state === "rest" ? "on" : "off",
  });
  onCounts(d);
  if (d.iot) onIot(d.iot);
}

// ------------------------------------------------------------------ vẽ

function draw() {
  if (!S.running) return;
  const W = canvas.width;
  const vw = video.videoWidth, vh = video.videoHeight;
  if (vw && vh) {
    const s = Math.min(vw, vh);
    ctx.save();
    ctx.translate(W, 0);
    ctx.scale(-1, 1);                    // hiển thị như gương cho người ký dễ nhìn; ảnh gửi đi thì không lật
    ctx.drawImage(video, (vw - s) / 2, (vh - s) / 2, s, s, 0, 0, W, W);
    if ($("skelChk").checked && S.last) drawLandmarks(S.last.landmarks, W);
    ctx.restore();
  }
  requestAnimationFrame(draw);
}

function drawLandmarks(lm, W) {
  const P = (p) => [p[0] * W, p[1] * W];
  const skeleton = (pts, edges, color, ok = () => true) => {
    if (!pts) return;
    ctx.strokeStyle = ctx.fillStyle = color;
    ctx.lineWidth = 3;
    for (const [a, b] of edges) {
      if (!pts[a] || !pts[b] || !ok(pts[a]) || !ok(pts[b])) continue;
      ctx.beginPath();
      ctx.moveTo(...P(pts[a]));
      ctx.lineTo(...P(pts[b]));
      ctx.stroke();
    }
    const idx = new Set(edges.flat());
    for (const i of idx) {
      if (!pts[i] || !ok(pts[i])) continue;
      ctx.beginPath();
      ctx.arc(...P(pts[i]), 4, 0, 2 * Math.PI);
      ctx.fill();
    }
  };
  if (lm.face) {
    ctx.fillStyle = "#ffffff55";
    for (const p of lm.face) ctx.fillRect(p[0] * W - 1, p[1] * W - 1, 2, 2);
  }
  skeleton(lm.pose, POSE_EDGES, "#50c878", (p) => (p[2] ?? 1) > 0.3);
  skeleton(lm.left, HAND_EDGES, "#ff7a3c");
  skeleton(lm.right, HAND_EDGES, "#3c8cff");
}

// ------------------------------------------------------------------ ký hiệu đã gửi
// Trang không nhận nội dung kết quả: server chỉ báo đã gửi thêm một ký hiệu lên MQTT, chữ hiện trên OLED.

function onCounts(d) {
  if (d.sent === undefined) return;
  const more = d.sent > S.sent;
  const skippedMore = d.skipped > S.skipped;
  S.sent = d.sent;
  S.skipped = d.skipped;
  $("sentCount").textContent = d.sent ? `Đã gửi ${d.sent} ký hiệu lên ESP32.` : "Chưa gửi ký hiệu nào.";
  // Lý do gần nhất một đoạn không được gửi (không thấy tay, độ tin cậy thấp…), để người ký biết cần sửa gì.
  $("skipInfo").textContent = d.last_skip ? `Không gửi lần gần nhất: ${d.last_skip}.` : "";
  if (d.last_skip && (skippedMore || d.last_skip !== S.lastSkip)) {
    const el = $("skipInfo");
    el.classList.remove("flash");
    void el.offsetWidth;                 // chạy lại hiệu ứng nháy
    el.classList.add("flash");
  }
  S.lastSkip = d.last_skip;
  if (!more) return;
  flashFlow("model");
  if (S.iot?.connected) flashFlow("mqtt");
}

// ------------------------------------------------------------------ IoT

function onIot(iot) {
  S.iot = iot;
  const b = $("brokerStatus");
  if (!iot.enabled) b.innerHTML = `<span class="dot"></span>tắt (--no-mqtt)`;
  else b.innerHTML = iot.connected
    ? `<span class="dot ok"></span>đã nối ${esc(iot.broker)}`
    : `<span class="dot bad"></span>chưa nối ${esc(iot.broker)}`;

  const devs = Object.entries(iot.devices);
  const online = devs.filter(([, d]) => d.status === "online");
  $("deviceStatus").innerHTML = !devs.length
    ? `<span class="dot"></span>chưa thấy thiết bị`
    : devs.map(([id, d]) => `<span class="dot ${d.status === "online" ? "ok" : "bad"}"></span>${esc(id)} ${d.status === "online" ? "online" : "offline"}`).join("<br>");

  const a = iot.alert;
  const active = a?.state === "active";
  const silenced = a?.state === "silenced";
  $("alertStatus").innerHTML = !a ? `<span class="dot"></span>chưa có dữ liệu`
    : active ? `<span class="dot bad"></span>ĐANG BÁO ĐỘNG`
    : silenced ? `<span class="dot warn"></span>đã tắt còi, chưa ai xác nhận`
    : `<span class="dot ok"></span>bình thường`;

  setFlow({
    mqtt: iot.enabled ? (iot.connected ? "on" : "off") : "off",
    esp32: active ? "alarm" : online.length ? "on" : "off",
  });
  renderAlarm(a);
  $("events").innerHTML = iot.events.slice().reverse().map((e) => {
    const cls = e.event === "ack" ? "ack" : e.state === "active" ? "active" : "";
    return `<li class="${cls}"><span>${esc(eventText(e))}</span><span>${e.at.slice(11)}</span></li>`;
  }).join("");
}

function eventText(e) {
  const what = e.source === "button" ? "nút SOS" : `${e.text} ${Math.round((e.confidence || 0) * 100)}%`;
  const by = { button: "nút trên thiết bị", dashboard: "web / dashboard", timeout: "hết giờ" }[e.by] || e.by;
  return {
    triggered: `Báo động: ${what}`,
    repeat: `Lặp lại lần ${e.count}: ${what}`,
    held: "Giữ nút SOS: duy trì báo động",
    silenced: `Tắt còi sau ${e.active_s} s, chưa ai xác nhận`,
    ack: `Đã xác nhận bởi ${by} sau ${e.active_s} s`,
    boot: "Thiết bị khởi động",
    sync: "Thiết bị nối lại broker",
  }[e.event] || e.event;
}

function renderAlarm(a) {
  const on = a && (a.state === "active" || a.state === "silenced");
  $("alarm").hidden = !on;
  if (on) {
    $("alarmTitle").textContent = a.state === "active" ? "BÁO ĐỘNG" : "CHƯA AI XÁC NHẬN";
    const what = a.source === "button" ? "Người dùng giữ nút SOS" : `Ký hiệu "${a.text}" (${Math.round(a.confidence * 100)}%)`;
    $("alarmDetail").textContent = `${what} · thiết bị ${a.device}` + (a.count > 1 ? ` · ${a.count} lần` : "");
  }
  setBeep(a?.state === "active" && $("soundChk").checked);
}

async function ack() {
  $("ackBtn").disabled = true;
  try {
    const r = await api("/api/ack", { method: "POST" });
    if (!r.ok) showError(r.error);
  } catch (e) {
    showError(`Không gửi được xác nhận: ${e.message}`);
  } finally {
    setTimeout(() => { $("ackBtn").disabled = false; }, 800);
  }
}

// Còi trên web: bíp hai tiếng mỗi giây khi báo động (cần một lần bấm trên trang để trình duyệt cho phát âm thanh).
function unlockAudio() {
  if (!S.audio) S.audio = new (window.AudioContext || window.webkitAudioContext)();
  S.audio.resume();
}

function beep(freq, ms) {
  const ac = S.audio;
  if (!ac || ac.state !== "running") return;
  const o = ac.createOscillator(), g = ac.createGain();
  o.type = "square";
  o.frequency.value = freq;
  g.gain.value = 0.06;
  o.connect(g).connect(ac.destination);
  o.start();
  o.stop(ac.currentTime + ms / 1000);
}

function setBeep(on) {
  if (on && !S.beepTimer) {
    const tick = () => { beep(1760, 160); setTimeout(() => beep(1320, 160), 250); };
    tick();
    S.beepTimer = setInterval(tick, 1000);
  } else if (!on && S.beepTimer) {
    clearInterval(S.beepTimer);
    S.beepTimer = null;
  }
}

// ------------------------------------------------------------------ sơ đồ luồng

function setFlow(map) {
  for (const [step, cls] of Object.entries(map)) {
    const li = document.querySelector(`[data-step="${step}"]`);
    if (!li || S.flash[step]) continue;
    li.className = cls;
  }
}

function flashFlow(step) {
  const li = document.querySelector(`[data-step="${step}"]`);
  if (!li) return;
  clearTimeout(S.flash[step]);
  li.className = "flash";
  S.flash[step] = setTimeout(() => { delete S.flash[step]; li.className = "on"; }, 900);
}

// ------------------------------------------------------------------ khởi động

function esc(s) {
  return String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
}

async function poll() {
  if (!S.running) {
    try {
      const st = await api("/api/state");
      onIot(st.iot);
      onCounts(st);
    } catch { /* server chưa lên */ }
  }
  setTimeout(poll, 1000);
}

async function init() {
  try {
    S.info = await api("/api/info");
    $("modelInfo").textContent = `Mô hình: ${S.info.model}. Ngưỡng "chắc chắn": ${Math.round(S.info.min_conf * 100)}%.`;
    $("topicName").textContent = S.info.topic;
    $("labelList").textContent = S.info.labels.map((l) => l.text).join(", ") + ".";
  } catch {
    showError("Không kết nối được demo_server.py. Chạy: python demo_server.py rồi tải lại trang.");
  }
  $("startBtn").onclick = () => (S.running ? stop() : start());
  $("ackBtn").onclick = () => { unlockAudio(); ack(); };
  $("soundChk").onchange = () => { unlockAudio(); renderAlarm(S.iot?.alert); };
  $("cameraSel").onchange = () => { if (S.running) { stop().then(start); } };
  document.addEventListener("click", unlockAudio, { once: true });
  listCameras().catch(() => {});
  poll();
}

init();
