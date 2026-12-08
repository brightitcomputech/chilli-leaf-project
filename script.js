/* ============================================================
   Chilli AI — Frontend Controller
   - Talks to the Flask /predict service only
   - Never fabricates a prediction
   - Stores history in this browser (localStorage)
   - Includes the Severity & Action Converter
   ============================================================ */

/* -------------------- Configuration -------------------- */
const API_BASE_URL = (
  window.CHILLI_API_BASE_URL ||
  "http://127.0.0.1:8000"
).replace(/\/$/, "");

const MAX_FILE_SIZE = 10 * 1024 * 1024;
const ACCEPTED_TYPES = ["image/jpeg", "image/png", "image/webp", "image/jpg"];
const HISTORY_KEY = "chilli-ai-history-v1";
const REQUEST_TIMEOUT_MS = 120000;

/* Optional local model metrics.
   Leave values as null if you have no genuine evaluation.
   /metrics from the Flask API can override these. */
const MODEL_METRICS = {
  YOLOv5: { accuracy: null, inference: null },
  YOLOv7: { accuracy: null, inference: null },
  YOLOv8: { accuracy: null, inference: null }
};

/* Friendly notes for known class names. Extend to your dataset. */
const CLASS_INFO = {
  healthy: {
    description:
      "The leaf looks healthy to the model — no visible spots, discoloration or curling were detected.",
    precautions: [
      "Keep watering at the base of the plant so leaves stay dry.",
      "Check a few leaves each week for new spots or curling.",
      "Keep tools clean between plants."
    ]
  },
  "bacterial spot": {
    description:
      "Bacterial spot causes small water‑soaked marks that darken and can join together, reducing the leaf's ability to make food.",
    precautions: [
      "Remove and bin severely affected leaves today.",
      "Water at soil level instead of overhead.",
      "Wash hands and tools before touching healthy plants.",
      "Ask your local extension officer about a copper‑based spray."
    ]
  },
  "cercospora leaf spot": {
    description:
      "Cercospora leaf spot shows up as circular patches with light grey centres and dark edges — usually worse in humid weather.",
    precautions: [
      "Prune dense growth so air can move through the plant.",
      "Pick off and bin the worst leaves — don't compost them.",
      "Water in the morning so leaves dry by evening.",
      "Ask about a registered fungicide if spots keep appearing."
    ]
  },
  anthracnose: {
    description:
      "Anthracnose causes sunken dark patches on leaves and fruit, and spreads quickly in warm, wet conditions.",
    precautions: [
      "Remove and destroy infected leaves and fruit.",
      "Keep the canopy open so leaves dry quickly.",
      "Avoid working among wet plants.",
      "Ask an agronomist about a suitable fungicide programme."
    ]
  },
  "powdery mildew": {
    description:
      "Powdery mildew shows as a white, powdery coating on leaves. It likes still, humid air but dislikes sunlight and airflow.",
    precautions: [
      "Thin out crowded leaves to improve airflow.",
      "Water early in the day so leaves dry by evening.",
      "Try a sulfur‑ or potassium‑bicarbonate spray as advised.",
      "Avoid over‑fertilising with nitrogen."
    ]
  },
  "leaf curl": {
    description:
      "Leaf curl causes leaves to curl up or down — often linked to whitefly or aphid pressure, and sometimes to viruses.",
    precautions: [
      "Inspect the undersides of leaves for whitefly or aphids.",
      "Use yellow sticky traps to monitor flying pests.",
      "Remove badly curled leaves and isolate affected plants.",
      "Ask about virus‑free seedlings for the next season."
    ]
  }
};

/* -------------------- DOM helpers -------------------- */
const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

/* -------------------- Elements -------------------- */
const navToggle = $("#nav-toggle");
const nav = $("#primary-nav");
const form = $("#prediction-form");
const fileInput = $("#image-input");
const dropzone = $("#dropzone");
const analyzeBtn = $("#analyze-btn");
const formMessage = $("#form-message");
const apiPill = $("#api-pill");
const apiPillText = $("#api-pill-text");
const apiUrlDisplay = $("#api-url-display");

const fileRow = $("#file-row");
const fileNameEl = $("#file-name");
const fileSizeEl = $("#file-size");
const removeFileBtn = $("#remove-file");

const previewState = $("#preview-state");
const previewEmpty = $("#preview-empty");
const previewMedia = $("#preview-media");
const imagePreview = $("#image-preview");
const boxesLayer = $("#boxes");

const resultCard = $("#result-card");
const resultStatus = $("#result-status");
const resultDate = $("#result-date");
const resultClass = $("#result-class");
const resultConfidence = $("#result-confidence");
const confidenceFill = $("#confidence-fill");
const resultModel = $("#result-model");
const resultBoxes = $("#result-boxes");
const resultTime = $("#result-time");
const resultDescription = $("#result-description");
const resultPrecautions = $("#result-precautions");
const downloadBtn = $("#download-btn");
const sendToConverterBtn = $("#send-to-converter");

const historyList = $("#history-list");
const historyEmpty = $("#history-empty");
const historyCount = $("#history-count");
const clearHistoryBtn = $("#clear-history");

const statTotal = $("#stat-total");
const statHealthy = $("#stat-healthy");
const statDiseased = $("#stat-diseased");
const statModel = $("#stat-model");

const dashRecent = $("#dash-recent");
const dashEmpty = $("#dash-empty");

/* -------------------- State -------------------- */
let currentFile = null;
let previewUrl = null;
let lastPrediction = null;

/* -------------------- Bootstrap -------------------- */
document.addEventListener("DOMContentLoaded", () => {
  if (apiUrlDisplay) apiUrlDisplay.textContent = API_BASE_URL;
  const yearEl = $("#copyright-year");
  if (yearEl) yearEl.textContent = new Date().getFullYear();

  bindNavigation();
  bindUploader();
  bindModelSelection();
  bindForm();
  bindHistory();
  bindApiPill();
  initConverter();

  refreshApiStatus();
  renderAll();
  applyModelMetrics(MODEL_METRICS);
  loadRemoteMetrics();
});

/* ============================================================
   NAVIGATION
   ============================================================ */
function bindNavigation() {
  if (!navToggle || !nav) return;

  navToggle.addEventListener("click", () => {
    const expanded = navToggle.getAttribute("aria-expanded") === "true";
    navToggle.setAttribute("aria-expanded", String(!expanded));
    navToggle.setAttribute(
      "aria-label",
      expanded ? "Open navigation menu" : "Close navigation menu"
    );
    nav.classList.toggle("is-open", !expanded);
  });

  nav.addEventListener("click", (e) => {
    if (e.target.closest("a")) {
      navToggle.setAttribute("aria-expanded", "false");
      navToggle.setAttribute("aria-label", "Open navigation menu");
      nav.classList.remove("is-open");
    }
  });
}

/* ============================================================
   UPLOADER
   ============================================================ */
function bindUploader() {
  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });

  fileInput.addEventListener("change", () => {
    if (fileInput.files.length) setFile(fileInput.files[0]);
  });

  ["dragenter", "dragover"].forEach((ev) =>
    dropzone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropzone.classList.add("is-dragging");
    })
  );
  ["dragleave", "drop"].forEach((ev) =>
    dropzone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropzone.classList.remove("is-dragging");
    })
  );
  dropzone.addEventListener("drop", (e) => {
    const [file] = e.dataTransfer.files;
    if (file) setFile(file);
  });

  removeFileBtn.addEventListener("click", clearFile);
}

function setFile(file) {
  if (!ACCEPTED_TYPES.includes(file.type)) {
    showMessage("Choose a JPG, JPEG, PNG or WebP photo.", "error");
    return;
  }
  if (file.size > MAX_FILE_SIZE) {
    showMessage("This photo is larger than 10 MB. Please pick a smaller one.", "error");
    return;
  }

  currentFile = file;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(file);

  imagePreview.src = previewUrl;
  previewEmpty.hidden = true;
  previewMedia.hidden = false;
  boxesLayer.innerHTML = "";

  fileRow.hidden = false;
  fileNameEl.textContent = file.name;
  fileSizeEl.textContent = formatBytes(file.size);

  previewState.textContent = "PHOTO READY";
  analyzeBtn.disabled = false;
  resultCard.hidden = true;
  lastPrediction = null;
  showMessage("Photo added. Pick a model and press “Analyze image” when you’re ready.");
}

function clearFile() {
  currentFile = null;
  fileInput.value = "";
  imagePreview.removeAttribute("src");
  previewEmpty.hidden = false;
  previewMedia.hidden = true;
  boxesLayer.innerHTML = "";
  fileRow.hidden = true;
  analyzeBtn.disabled = true;
  resultCard.hidden = true;
  lastPrediction = null;
  previewState.textContent = "WAITING FOR A PHOTO";
  showMessage(
    `We’ll send your photo to the Python service at ${API_BASE_URL}. Start it to enable checks.`
  );
  if (previewUrl) {
    URL.revokeObjectURL(previewUrl);
    previewUrl = null;
  }
}

function showMessage(text, state = "") {
  formMessage.textContent = text;
  formMessage.classList.toggle("is-error", state === "error");
  formMessage.classList.toggle("is-success", state === "success");
}

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

/* ============================================================
   MODEL SELECTION
   ============================================================ */
function bindModelSelection() {
  $$("[data-select-model]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const model = btn.dataset.selectModel;
      const radio = document.querySelector(
        `input[name="model"][value="${model}"]`
      );
      if (radio) {
        radio.checked = true;
        showMessage(`${model} selected. Upload a photo to begin.`);
      }
      document.getElementById("detect")?.scrollIntoView({ behavior: "smooth" });
    });
  });
}

/* ============================================================
   API STATUS
   ============================================================ */
async function refreshApiStatus() {
  if (!apiPill) return;
  apiPill.dataset.state = "checking";
  apiPillText.textContent = "Checking service…";

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 3000);

  try {
    const response = await fetch(`${API_BASE_URL}/health`, {
      method: "GET",
      signal: controller.signal,
      cache: "no-store"
    });
    clearTimeout(timer);

    if (response.ok) {
      apiPill.dataset.state = "online";
      apiPillText.textContent = "Service online";
    } else if (response.status === 404) {
      // Server is up but no /health route — still usable
      apiPill.dataset.state = "online";
      apiPillText.textContent = "Service connected";
    } else {
      apiPill.dataset.state = "offline";
      apiPillText.textContent = `Service ${response.status}`;
    }
  } catch {
    clearTimeout(timer);
    apiPill.dataset.state = "offline";
    apiPillText.textContent = "Service unreachable";
  }
}

function bindApiPill() {
  if (!apiPill) return;
  const run = () => refreshApiStatus();
  apiPill.addEventListener("click", run);
  apiPill.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      run();
    }
  });
}

/* ============================================================
   PREDICTION
   ============================================================ */
function bindForm() {
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!currentFile) {
      showMessage("Please choose a photo before requesting a prediction.", "error");
      return;
    }

    const model = document.querySelector(
      'input[name="model"]:checked'
    )?.value || "YOLOv8";

    const fd = new FormData();
    fd.append("image", currentFile);
    fd.append("model", model);

    setAnalyzing(true);
    previewState.textContent = "TALKING TO THE SERVICE";
    showMessage(`Sending your photo to ${API_BASE_URL}/predict…`);

    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);

    try {
      const res = await fetch(`${API_BASE_URL}/predict`, {
        method: "POST",
        body: fd,
        signal: controller.signal
      });
      clearTimeout(timeout);

      const contentType = res.headers.get("content-type") || "";
      if (!contentType.includes("application/json")) {
        throw new Error(
          res.ok
            ? "The service replied, but not with JSON. Check the /predict response format."
            : `The prediction service responded with HTTP ${res.status}.`
        );
      }
      const data = await res.json();
      if (!res.ok) {
        throw new Error(
          data.error || data.message || `Prediction failed (HTTP ${res.status}).`
        );
      }

      const prediction = normalizePrediction(data, model);
      renderPrediction(prediction);
      saveToHistory(prediction);
      renderAll();
      showMessage("All done — here’s what the model saw.", "success");
    } catch (err) {
      previewState.textContent = "SERVICE ERROR";
      if (err.name === "AbortError") {
        showMessage(
          "The service took too long to answer. Check the Python process and try again.",
          "error"
        );
      } else if (err instanceof TypeError) {
        showMessage(
          `Cannot reach ${API_BASE_URL}/predict. Start the Flask app, check the address and enable CORS.`,
          "error"
        );
      } else {
        showMessage(err.message, "error");
      }
    } finally {
      setAnalyzing(false);
    }
  });
}

function setAnalyzing(active) {
  analyzeBtn.disabled = active;
  analyzeBtn.classList.toggle("is-loading", active);
  const label = analyzeBtn.querySelector(".btn-label");
  if (label) label.textContent = active ? "Analyzing…" : "Analyze image";
}

/* Normalise whatever shape the Flask API returns */
function normalizePrediction(data, requestedModel) {
  const body = data.prediction || data.result || data;
  const firstDetection = Array.isArray(data.detections) && data.detections.length
    ? data.detections[0]
    : null;

  const label =
    body.class ||
    body.label ||
    body.predicted_class ||
    body.disease ||
    (firstDetection && (firstDetection.class || firstDetection.label));

  if (typeof label !== "string" || !label.trim()) {
    throw new Error(
      "The service replied, but didn’t include a predicted class."
    );
  }

  const rawConfidence =
    body.confidence ?? (firstDetection && firstDetection.confidence);
  const confidence =
    rawConfidence == null || rawConfidence === ""
      ? null
      : Number(rawConfidence);

  const inferenceMs =
    data.inference_ms ??
    data.inference_time_ms ??
    body.inference_ms ??
    body.inference_time_ms ??
    null;

  const rawBoxes =
    (Array.isArray(data.detections) && data.detections) ||
    (Array.isArray(body.detections) && body.detections) ||
    [];

  const boxes = [];
  if (Array.isArray(body.boxes)) {
    body.boxes.forEach((b) => {
      const n = normalizeBox(b);
      if (n) boxes.push(n);
    });
  }
  if (body.bbox || body.box) {
    const n = normalizeBox(body.bbox || body.box);
    if (n) boxes.unshift(n);
  }
  rawBoxes.forEach((d) => {
    const n = normalizeBox(d.bbox || d.box);
    if (n) boxes.push(n);
  });

  const inferredBoxes = boxes.length
    ? boxes
    : firstDetection
    ? [normalizeBox(firstDetection.bbox || firstDetection.box)].filter(Boolean)
    : [];

  return {
    label: label.trim(),
    confidence: Number.isFinite(confidence) ? confidence : null,
    inferenceMs: Number.isFinite(Number(inferenceMs)) ? Number(inferenceMs) : null,
    boxes: inferredBoxes,
    model: data.model || body.model || requestedModel || "YOLOv8",
    timestamp: new Date().toISOString()
  };
}

/* Accept arrays, {x,y,w,h}, {x1,y1,x2,y2}, normalised 0–1 values */
function normalizeBox(box) {
  if (!box) return null;
  let x, y, width, height;

  if (Array.isArray(box) && box.length === 4) {
    [x, y, width, height] = box.map(Number);
  } else if (typeof box === "object") {
    if (["x1", "y1", "x2", "y2"].every((k) => Number.isFinite(Number(box[k])))) {
      x = Number(box.x1);
      y = Number(box.y1);
      width = Number(box.x2) - x;
      height = Number(box.y2) - y;
    } else {
      x = Number(box.x ?? box.xmin ?? box.left);
      y = Number(box.y ?? box.ymin ?? box.top);
      width = Number(box.width ?? box.w ?? Number(box.xmax) - x);
      height = Number(box.height ?? box.h ?? Number(box.ymax) - y);
    }
  } else {
    return null;
  }

  if (![x, y, width, height].every(Number.isFinite)) return null;
  if (Math.max(Math.abs(x), Math.abs(y), Math.abs(width), Math.abs(height)) > 1.5) {
    return null;
  }
  return {
    x: clamp(x, 0, 1),
    y: clamp(y, 0, 1),
    width: clamp(width, 0, 1),
    height: clamp(height, 0, 1)
  };
}

function clamp(n, min, max) { return Math.min(max, Math.max(min, n)); }

/* ============================================================
   RENDER RESULT
   ============================================================ */
function renderPrediction(p) {
  lastPrediction = p;
  resultCard.hidden = false;

  const isHealthy = /healthy|health/i.test(p.label);
  resultStatus.textContent = isHealthy ? "Looks healthy" : "Needs a look";
  resultStatus.className = `status-chip ${isHealthy ? "is-healthy" : "is-diseased"}`;

  resultDate.textContent = new Date(p.timestamp).toLocaleString();
  resultClass.textContent = prettyLabel(p.label);

  const pct = p.confidence == null
    ? null
    : p.confidence <= 1
    ? p.confidence * 100
    : p.confidence;

  resultConfidence.textContent = pct == null ? "Not returned" : `${pct.toFixed(1)}%`;
  confidenceFill.style.width = pct == null ? "0%" : `${clamp(pct, 0, 100)}%`;

  resultModel.textContent = p.model;
  resultBoxes.textContent = p.boxes.length
    ? `${p.boxes.length} area${p.boxes.length === 1 ? "" : "s"} marked`
    : "No areas marked";
  resultTime.textContent =
    p.inferenceMs == null ? "Not returned" : `${p.inferenceMs.toFixed(1)} ms`;

  renderBoxes(p.boxes);

  const info = lookupClassInfo(p.label);
  resultDescription.textContent = info.description;
  resultPrecautions.innerHTML = "";
  info.precautions.forEach((line) => {
    const li = document.createElement("li");
    li.textContent = line;
    resultPrecautions.appendChild(li);
  });

  previewState.textContent = "ANALYSIS COMPLETE";
}

function renderBoxes(boxes) {
  boxesLayer.innerHTML = "";
  boxes.forEach((b, i) => {
    const el = document.createElement("span");
    el.className = "box";
    el.style.left = `${b.x * 100}%`;
    el.style.top = `${b.y * 100}%`;
    el.style.width = `${b.width * 100}%`;
    el.style.height = `${b.height * 100}%`;
    el.dataset.label = `AREA ${i + 1}`;
    boxesLayer.appendChild(el);
  });
}

function prettyLabel(raw) {
  return String(raw)
    .replace(/[_-]+/g, " ")
    .replace(/\s+/g, " ")
    .trim()
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

function lookupClassInfo(label) {
  const key = String(label).toLowerCase().replace(/[_-]+/g, " ").trim();
  if (CLASS_INFO[key]) return CLASS_INFO[key];
  const partial = Object.keys(CLASS_INFO).find((k) => key.includes(k));
  if (partial) return CLASS_INFO[partial];
  return {
    description:
      "The model returned this class. Refer to your dataset documentation for a full description of the condition.",
    precautions: [
      "Take a clear photo in daylight and share it with a local expert.",
      "Inspect the plant regularly for new symptoms.",
      "Maintain good field hygiene and balanced irrigation."
    ]
  };
}

/* ============================================================
   HISTORY
   ============================================================ */
function bindHistory() {
  clearHistoryBtn.addEventListener("click", () => {
    if (!getHistory().length) return;
    if (!confirm("Clear all stored checks from this browser?")) return;
    localStorage.removeItem(HISTORY_KEY);
    renderAll();
  });

  downloadBtn.addEventListener("click", downloadLastPrediction);

  if (sendToConverterBtn) {
    sendToConverterBtn.addEventListener("click", () => {
      if (!lastPrediction) return;
      const convClass = document.getElementById("conv-class");
      const convConf = document.getElementById("conv-confidence");
      const convBoxes = document.getElementById("conv-boxes");

      // Try to match the class in the select
      const key = String(lastPrediction.label).toLowerCase()
        .replace(/[_-]+/g, " ").trim();
      const options = Array.from(convClass.options).map((o) => o.value);
      const matched = options.find((v) => key.includes(v) || v.includes(key));
      convClass.value = matched || "unknown";

      if (lastPrediction.confidence != null) {
        const pct = lastPrediction.confidence <= 1
          ? lastPrediction.confidence * 100
          : lastPrediction.confidence;
        convConf.value = pct.toFixed(1);
      }
      convBoxes.value = lastPrediction.boxes.length || "";

      document.getElementById("converter")?.scrollIntoView({ behavior: "smooth" });
    });
  }
}

function getHistory() {
  try {
    const raw = localStorage.getItem(HISTORY_KEY);
    const arr = raw ? JSON.parse(raw) : [];
    return Array.isArray(arr) ? arr : [];
  } catch {
    return [];
  }
}

function setHistory(arr) {
  try {
    localStorage.setItem(HISTORY_KEY, JSON.stringify(arr.slice(0, 100)));
  } catch {
    /* storage may be full or unavailable — ignore */
  }
}

function saveToHistory(p) {
  const list = getHistory();
  list.unshift({
    id: cryptoRandomId(),
    timestamp: p.timestamp,
    model: p.model,
    label: p.label,
    confidence: p.confidence,
    boxes: p.boxes.length
  });
  setHistory(list);
}

function cryptoRandomId() {
  if (window.crypto?.randomUUID) return crypto.randomUUID();
  return `p_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
}

function renderAll() {
  const history = getHistory();
  renderHistory(history);
  renderDashboard(history);
}

/* ============================================================
   RENDER HISTORY LIST
   ============================================================ */
function renderHistory(history) {
  historyCount.textContent = String(history.length);
  historyEmpty.hidden = history.length > 0;
  historyList.innerHTML = "";

  history.slice(0, 20).forEach((item) => {
    const isHealthy = /healthy|health/i.test(item.label);
    const node = document.createElement("div");
    node.className = "history-item";
    node.innerHTML = `
      <div class="history-thumb">🌿</div>
      <div class="history-main">
        <div class="history-class">
          <span class="history-dot ${isHealthy ? "" : "is-diseased"}"></span>
          ${escapeHtml(prettyLabel(item.label))}
        </div>
        <div class="history-meta">
          <span>${escapeHtml(item.model)}</span>
          <span>${new Date(item.timestamp).toLocaleString()}</span>
          <span>${item.boxes ? `${item.boxes} area${item.boxes === 1 ? "" : "s"}` : "no areas"}</span>
        </div>
      </div>
      <div class="history-confidence">${formatConfidence(item.confidence)}</div>
    `;
    historyList.appendChild(node);
  });
}

function formatConfidence(conf) {
  if (conf == null || Number.isNaN(Number(conf))) return "—";
  const n = Number(conf);
  const pct = n <= 1 ? n * 100 : n;
  return `${pct.toFixed(1)}%`;
}

function escapeHtml(str) {
  return String(str).replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
  }[c]));
}

/* ============================================================
   DASHBOARD
   ============================================================ */
function renderDashboard(history) {
  const total = history.length;
  const healthy = history.filter((h) => /healthy|health/i.test(h.label)).length;
  const diseased = total - healthy;

  statTotal.textContent = String(total);
  statHealthy.textContent = String(healthy);
  statDiseased.textContent = String(diseased);

  const modelCounts = countBy(history, (h) => h.model || "Unknown");
  const topModel = Object.entries(modelCounts).sort((a, b) => b[1] - a[1])[0];
  statModel.textContent = topModel ? topModel[0] : "—";

  dashRecent.innerHTML = "";
  dashEmpty.hidden = total > 0;
  history.slice(0, 5).forEach((item) => {
    const isHealthy = /healthy|health/i.test(item.label);
    const node = document.createElement("div");
    node.className = "recent-item";
    node.innerHTML = `
      <span class="dot ${isHealthy ? "" : "is-diseased"}"></span>
      <strong>${escapeHtml(prettyLabel(item.label))}</strong>
      <span class="model-tag">${escapeHtml(item.model)}</span>
      <time>${new Date(item.timestamp).toLocaleString()}</time>
    `;
    dashRecent.appendChild(node);
  });

  drawDonut(healthy, diseased);
  drawBars(modelCounts);
  drawLine(history);
}

function countBy(arr, keyFn) {
  return arr.reduce((acc, x) => {
    const k = keyFn(x);
    acc[k] = (acc[k] || 0) + 1;
    return acc;
  }, {});
}

/* -------- Canvas helpers -------- */
function setupCanvas(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(rect.width, 10);
  const h = Math.max(rect.height, 10);
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

function drawDonut(healthy, diseased) {
  const canvas = $("#chart-donut");
  if (!canvas) return;
  const { ctx, w, h } = setupCanvas(canvas);
  ctx.clearRect(0, 0, w, h);

  const total = healthy + diseased;
  const cx = w / 2;
  const cy = h / 2;
  const r = Math.min(w, h) / 2 - 24;
  const inner = r * 0.62;

  if (total === 0) {
    ctx.fillStyle = "#eef5e9";
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.fill();
    ctx.beginPath();
    ctx.arc(cx, cy, inner, 0, Math.PI * 2);
    ctx.fillStyle = "#ffffff";
    ctx.fill();
    drawCenterText(ctx, cx, cy, "0", "checks");
    return;
  }

  const segments = [
    { value: healthy, color: "#4caf6d" },
    { value: diseased, color: "#d7745a" }
  ];

  let start = -Math.PI / 2;
  segments.forEach((s) => {
    const angle = (s.value / total) * Math.PI * 2;
    if (angle <= 0) return;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.arc(cx, cy, r, start, start + angle);
    ctx.closePath();
    ctx.fillStyle = s.color;
    ctx.fill();
    start += angle;
  });

  ctx.beginPath();
  ctx.arc(cx, cy, inner, 0, Math.PI * 2);
  ctx.fillStyle = "#ffffff";
  ctx.fill();

  drawCenterText(ctx, cx, cy, String(total), "checks");
}

function drawCenterText(ctx, cx, cy, big, small) {
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillStyle = "#10241a";
  ctx.font = "900 26px Nunito, Segoe UI, Arial, sans-serif";
  ctx.fillText(big, cx, cy - 8);
  ctx.fillStyle = "#74877a";
  ctx.font = "700 10px Nunito, Segoe UI, Arial, sans-serif";
  ctx.fillText(small.toUpperCase(), cx, cy + 14);
}

function drawBars(modelCounts) {
  const canvas = $("#chart-bars");
  if (!canvas) return;
  const { ctx, w, h } = setupCanvas(canvas);
  ctx.clearRect(0, 0, w, h);

  const labels = ["YOLOv5", "YOLOv7", "YOLOv8"];
  const colors = ["#a6c995", "#4c9d68", "#3d8b5c"];
  const values = labels.map((l) => modelCounts[l] || 0);
  const max = Math.max(1, ...values);

  const padX = 28;
  const padTop = 16;
  const padBottom = 34;
  const chartH = h - padTop - padBottom;
  const barW = (w - padX * 2) / labels.length - 16;

  ctx.strokeStyle = "#e7efe2";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(padX, padTop + chartH);
  ctx.lineTo(w - padX, padTop + chartH);
  ctx.stroke();

  labels.forEach((label, i) => {
    const v = values[i];
    const barH = (v / max) * chartH;
    const x = padX + i * ((w - padX * 2) / labels.length) + 8;
    const y = padTop + chartH - barH;

    const grad = ctx.createLinearGradient(0, y, 0, padTop + chartH);
    grad.addColorStop(0, colors[i]);
    grad.addColorStop(1, shade(colors[i], -12));
    ctx.fillStyle = grad;
    roundRect(ctx, x, y, barW, barH, 6);
    ctx.fill();

    ctx.fillStyle = "#10241a";
    ctx.textAlign = "center";
    ctx.font = "800 12px Nunito, Segoe UI, Arial, sans-serif";
    ctx.fillText(String(v), x + barW / 2, y - 6);

    ctx.fillStyle = "#74877a";
    ctx.font = "700 10px Nunito, Segoe UI, Arial, sans-serif";
    ctx.fillText(label, x + barW / 2, h - 12);
  });
}

function drawLine(history) {
  const canvas = $("#chart-line");
  if (!canvas) return;
  const { ctx, w, h } = setupCanvas(canvas);
  ctx.clearRect(0, 0, w, h);

  const days = [];
  const today = new Date();
  today.setHours(0, 0, 0, 0);
  for (let i = 6; i >= 0; i--) {
    const d = new Date(today);
    d.setDate(today.getDate() - i);
    days.push(d);
  }

  const counts = days.map((d) => {
    const next = new Date(d); next.setDate(d.getDate() + 1);
    return history.filter((x) => {
      const t = new Date(x.timestamp);
      return t >= d && t < next;
    }).length;
  });

  const max = Math.max(1, ...counts);
  const padX = 30;
  const padTop = 18;
  const padBottom = 32;
  const chartH = h - padTop - padBottom;
  const stepX = (w - padX * 2) / (days.length - 1);

  ctx.strokeStyle = "#e7efe2";
  ctx.lineWidth = 1;
  for (let i = 0; i <= 3; i++) {
    const y = padTop + (chartH / 3) * i;
    ctx.beginPath();
    ctx.moveTo(padX, y);
    ctx.lineTo(w - padX, y);
    ctx.stroke();
  }

  const points = counts.map((c, i) => ({
    x: padX + stepX * i,
    y: padTop + chartH - (c / max) * chartH,
    c
  }));

  const areaGrad = ctx.createLinearGradient(0, padTop, 0, padTop + chartH);
  areaGrad.addColorStop(0, "rgba(61,139,92,.22)");
  areaGrad.addColorStop(1, "rgba(61,139,92,0)");
  ctx.beginPath();
  ctx.moveTo(points[0].x, padTop + chartH);
  points.forEach((p) => ctx.lineTo(p.x, p.y));
  ctx.lineTo(points[points.length - 1].x, padTop + chartH);
  ctx.closePath();
  ctx.fillStyle = areaGrad;
  ctx.fill();

  ctx.beginPath();
  points.forEach((p, i) => (i === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
  ctx.strokeStyle = "#3d8b5c";
  ctx.lineWidth = 2.2;
  ctx.lineJoin = "round";
  ctx.stroke();

  points.forEach((p, i) => {
    ctx.beginPath();
    ctx.arc(p.x, p.y, 4, 0, Math.PI * 2);
    ctx.fillStyle = "#ffffff";
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = "#3d8b5c";
    ctx.stroke();

    ctx.fillStyle = "#74877a";
    ctx.textAlign = "center";
    ctx.font = "700 10px Nunito, Segoe UI, Arial, sans-serif";
    const label = days[i].toLocaleDateString(undefined, { weekday: "short" });
    ctx.fillText(label, p.x, h - 10);
  });
}

function roundRect(ctx, x, y, w, h, r) {
  if (h < 0.5) h = 0.5;
  const radius = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + radius, y);
  ctx.arcTo(x + w, y, x + w, y + h, radius);
  ctx.arcTo(x + w, y + h, x, y + h, radius);
  ctx.arcTo(x, y + h, x, y, radius);
  ctx.arcTo(x, y, x + w, y, radius);
  ctx.closePath();
}

function shade(hex, amt) {
  const c = hex.replace("#", "");
  const n = parseInt(c, 16);
  const r = clamp(((n >> 16) & 0xff) + amt, 0, 255);
  const g = clamp(((n >> 8) & 0xff) + amt, 0, 255);
  const b = clamp((n & 0xff) + amt, 0, 255);
  return `rgb(${r},${g},${b})`;
}

/* ============================================================
   DOWNLOAD RESULT
   ============================================================ */
function downloadLastPrediction() {
  if (!lastPrediction) return;
  const payload = {
    generated_at: new Date().toISOString(),
    service: API_BASE_URL,
    prediction: lastPrediction
  };
  const blob = new Blob([JSON.stringify(payload, null, 2)], {
    type: "application/json"
  });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  const stamp = new Date(lastPrediction.timestamp)
    .toISOString()
    .replace(/[:.]/g, "-");
  a.href = url;
  a.download = `chilli-ai-check-${stamp}.json`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/* ============================================================
   MODEL METRICS
   ============================================================ */
function applyModelMetrics(metrics) {
  if (!metrics) return;
  Object.entries(metrics).forEach(([model, values]) => {
    const card = document.querySelector(`[data-model-card="${model}"]`);
    if (!card) return;
    const accEl = card.querySelector('[data-metric="accuracy"]');
    const infEl = card.querySelector('[data-metric="inference"]');
    if (accEl) {
      accEl.textContent = values.accuracy == null
        ? "Not recorded"
        : formatConfidence(values.accuracy);
    }
    if (infEl) {
      infEl.textContent = values.inference == null
        ? "Not recorded"
        : `${Number(values.inference).toFixed(1)} ms`;
    }
  });
}

async function loadRemoteMetrics() {
  try {
    const res = await fetch(`${API_BASE_URL}/metrics`, { cache: "no-store" });
    if (!res.ok) return;
    const data = await res.json();
    const mapped = {};
    ["YOLOv5", "YOLOv7", "YOLOv8"].forEach((m) => {
      if (data[m]) {
        mapped[m] = {
          accuracy: data[m].accuracy ?? data[m].top1 ?? null,
          inference: data[m].inference_ms ?? data[m].inference ?? null
        };
      }
    });
    if (Object.keys(mapped).length) applyModelMetrics(mapped);
  } catch {
    /* silent — the local MODEL_METRICS fallback applies */
  }
}

/* ============================================================
   SEVERITY & ACTION CONVERTER
   ============================================================ */
function initConverter() {
  const convForm = document.getElementById("converter-form");
  const output = document.getElementById("converter-output");
  if (!convForm || !output) return;

  const SEVERITY_BY_CLASS = {
    healthy: "low",
    "bacterial spot": "high",
    "cercospora leaf spot": "moderate",
    anthracnose: "high",
    "powdery mildew": "moderate",
    "leaf curl": "moderate",
    unknown: "unknown"
  };

  const CLASS_PLANS = {
    healthy: {
      headline: "Looking good — keep observing",
      summary:
        "No disease signs were reported for this leaf. A little care now keeps problems away.",
      steps: [
        "Water at the base of the plant so leaves stay dry.",
        "Check a few leaves every week for new spots or curling.",
        "Keep tools clean between plants."
      ]
    },
    "bacterial spot": {
      headline: "Act early — bacterial spot spreads fast",
      summary:
        "Bacterial spot can move between plants quickly, especially when leaves stay wet. Early removal and good airflow help a lot.",
      steps: [
        "Remove and bin the most affected leaves today.",
        "Avoid overhead watering; water at soil level instead.",
        "Wash hands and tools before touching healthy plants.",
        "Ask your local extension officer about a copper‑based spray."
      ]
    },
    "cercospora leaf spot": {
      headline: "Manage it before it spreads",
      summary:
        "Cercospora leaf spot usually starts small and grows in humid weather. Improving airflow and removing old leaves makes a real difference.",
      steps: [
        "Prune dense growth so air can move through the plant.",
        "Pick off and bin the worst leaves — don’t compost them.",
        "Keep foliage dry by watering in the morning.",
        "Consider a registered fungicide if spots keep appearing."
      ]
    },
    anthracnose: {
      headline: "Treat quickly — anthracnose damages fruit too",
      summary:
        "Anthracnose can affect leaves and fruit, and it loves warm, wet conditions. Fast action protects your harvest.",
      steps: [
        "Remove and destroy infected leaves and fruit.",
        "Keep the canopy open so leaves dry quickly.",
        "Avoid working among wet plants.",
        "Ask an agronomist about a suitable fungicide programme."
      ]
    },
    "powdery mildew": {
      headline: "Dry conditions help — here’s the plan",
      summary:
        "Powdery mildew shows as a white powder on leaves. It spreads in still, humid air but dislikes direct sun and airflow.",
      steps: [
        "Thin out crowded leaves to improve airflow.",
        "Water early in the day so leaves dry by evening.",
        "Try a sulfur‑ or potassium‑bicarbonate spray as advised.",
        "Avoid over‑fertilising with nitrogen."
      ]
    },
    "leaf curl": {
      headline: "Check for pests — curling often starts there",
      summary:
        "Leaf curl is often linked to whitefly or aphid pressure, and sometimes to viruses. Looking for the cause helps more than treating the symptom.",
      steps: [
        "Inspect the undersides of leaves for whitefly or aphids.",
        "Use yellow sticky traps to monitor flying pests.",
        "Remove badly curled leaves and isolate affected plants.",
        "Ask your local expert about virus‑free seedlings."
      ]
    },
    unknown: {
      headline: "Not sure yet — a closer look helps",
      summary:
        "This class isn’t in our quick guide. Take a clear photo in daylight and share it with a local agricultural officer for a confident answer.",
      steps: [
        "Photograph the whole leaf and the underside.",
        "Note whether spots are dry, wet, or powdery.",
        "Avoid applying treatments until you know the cause.",
        "Contact your local agricultural extension office."
      ]
    }
  };

  function severityFrom(confidence, boxes, classKey) {
    const base = SEVERITY_BY_CLASS[classKey] || "unknown";
    if (base === "unknown") return { level: "unknown", label: "Needs a closer look" };

    if (base === "low") {
      return { level: "low", label: "Low severity" };
    }

    const conf = Number(confidence);
    const boxCount = Number(boxes);

    const highConfidence = Number.isFinite(conf) && conf >= 85;
    const manyBoxes = Number.isFinite(boxCount) && boxCount >= 3;
    const moderateConfidence = Number.isFinite(conf) && conf >= 60;

    if (base === "high") {
      if (highConfidence || manyBoxes) return { level: "high", label: "High severity" };
      return { level: "moderate", label: "Moderate severity" };
    }
    if (base === "moderate") {
      if (highConfidence && manyBoxes) return { level: "high", label: "High severity" };
      if (moderateConfidence || manyBoxes) return { level: "moderate", label: "Moderate severity" };
      return { level: "low", label: "Low severity" };
    }
    return { level: "unknown", label: "Needs a closer look" };
  }

  function renderPlan(classKey, severity, confidence, boxes) {
    const plan = CLASS_PLANS[classKey] || CLASS_PLANS.unknown;
    const confText = Number.isFinite(Number(confidence)) && confidence !== ""
      ? `The model was ${Number(confidence).toFixed(1)}% confident`
      : "The model did not return a confidence value";
    const boxText = Number.isFinite(Number(boxes)) && Number(boxes) > 0
      ? `and marked ${boxes} area${Number(boxes) === 1 ? "" : "s"} on the leaf.`
      : "and did not mark any areas on the leaf.";

    output.innerHTML = `
      <span class="severity-badge ${severity.level}">
        <span class="sev-dot"></span>${severity.label}
      </span>
      <h4>${plan.headline}</h4>
      <p>${plan.summary}</p>
      <p class="converter-hint">${confText} ${boxText}</p>
      <ol class="converter-steps">
        ${plan.steps.map((s) => `<li>${s}</li>`).join("")}
      </ol>
    `;
  }

  convForm.addEventListener("submit", (e) => {
    e.preventDefault();
    const classKey = convForm.class.value;
    const confidence = convForm.confidence.value;
    const boxes = convForm.boxes.value;

    const severity = severityFrom(confidence, boxes, classKey);
    renderPlan(classKey, severity, confidence, boxes);
    output.scrollIntoView({ behavior: "smooth", block: "nearest" });
  });
}