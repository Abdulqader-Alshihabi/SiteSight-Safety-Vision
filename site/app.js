// SiteSight - Construction Safety & PPE Computer Vision
// Developed & Engineered by Abdulqader Alshihabi
//
// Every box on screen comes from running best.onnx on the frame being shown.
// If the model is not ready or fails, the page says so and draws no boxes.

const { MODEL_SIZE, letterbox, toCHW, decode } = SiteSightDetector;
const ALERT_CLASSES = new Set(["no-hardhat", "no-mask", "no-safety vest"]);
const PPE_CLASSES = new Set(["hardhat", "mask", "safety vest"]);

const $ = id => document.getElementById(id);
const canvas = $("resultCanvas");
const ctx = canvas.getContext("2d");

// The analysed frame and its results always change together, so boxes match the picture.
const frame = document.createElement("canvas");
const frameCtx = frame.getContext("2d");
const input = document.createElement("canvas");
input.width = input.height = MODEL_SIZE;
const inputCtx = input.getContext("2d", { willReadFrequently: true });

let detections = null; // null = this frame has not been analysed
let latencyMs = null;
let source = null;     // { name, kind, time }
let currentThreshold = 0.30; // same confidence as the notebook inference cell
let activeVideo = null;
let activeUrl = null;
let job = 0;           // bumped on every new selection; stale async work checks it and stops
let modelPromise = null;
let inferenceQueue = Promise.resolve();

window.addEventListener("DOMContentLoaded", () => {
  setupUI();
  loadModel().catch(() => {}); // reported by whichever selection is waiting for it
  loadSampleImage();
});

function setupUI() {
  $("btnSampleImage").addEventListener("click", loadSampleImage);
  $("btnSampleVideo").addEventListener("click", loadSampleVideo);

  $("btnBrowse").addEventListener("click", () => $("fileInput").click());
  $("dropZone").addEventListener("click", e => {
    if (e.target !== $("btnBrowse") && e.target !== $("fileInput")) $("fileInput").click();
  });
  $("fileInput").addEventListener("change", e => {
    if (e.target.files.length) handleCustomFile(e.target.files[0]);
    e.target.value = ""; // lets the same file be chosen again
  });

  const dz = $("dropZone");
  dz.addEventListener("dragover", e => { e.preventDefault(); dz.classList.add("dragover"); });
  dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
  dz.addEventListener("drop", e => {
    e.preventDefault();
    dz.classList.remove("dragover");
    if (e.dataTransfer.files.length) handleCustomFile(e.dataTransfer.files[0]);
  });

  $("thresholdSlider").addEventListener("input", e => {
    currentThreshold = parseInt(e.target.value, 10) / 100;
    $("thresholdVal").textContent = `${e.target.value}%`;
    renderScene();
  });

  $("btnPauseVideo").addEventListener("click", () => {
    if (!activeVideo) return;
    if (activeVideo.paused) activeVideo.play().catch(() => {});
    else activeVideo.pause();
  });
  $("btnExportReport").addEventListener("click", exportReport);
}

function setStatus(text) {
  $("engineStatus").textContent = text;
}

// ---------- Model ----------

function loadModel() {
  if (!modelPromise) {
    modelPromise = (async () => {
      if (!window.ort) throw new Error("ONNX Runtime did not load");
      ort.env.wasm.numThreads = 1; // static hosting has no COOP/COEP headers
      ort.env.wasm.proxy = true;   // run in a worker so the page stays responsive
      ort.env.wasm.wasmPaths = new URL("vendor/", document.baseURI).href;
      return ort.InferenceSession.create(new URL("models/best.onnx", document.baseURI).href, { executionProviders: ["wasm"] });
    })();
    modelPromise.catch(err => {
      console.error("Model failed to load:", err);
      modelPromise = null; // the next selection retries
    });
  }
  return modelPromise;
}

// A session handles one run at a time, so calls are queued.
function detect(picture, width, height) {
  const run = async () => {
    const session = await loadModel();
    const fit = letterbox(width, height);
    inputCtx.fillStyle = "rgb(114,114,114)";
    inputCtx.fillRect(0, 0, MODEL_SIZE, MODEL_SIZE);
    inputCtx.drawImage(picture, fit.padX, fit.padY, fit.drawWidth, fit.drawHeight);
    const pixels = inputCtx.getImageData(0, 0, MODEL_SIZE, MODEL_SIZE).data;
    const tensor = new ort.Tensor("float32", toCHW(pixels), [1, 3, MODEL_SIZE, MODEL_SIZE]);
    const started = performance.now();
    const results = await session.run({ images: tensor });
    const elapsed = performance.now() - started;
    return { boxes: decode(results.output0.data, width, height, fit), elapsed };
  };
  const result = inferenceQueue.then(run);
  inferenceQueue = result.catch(() => {});
  return result;
}

// ---------- Sources ----------

function beginSource(name, title, kind, sampleButton) {
  job++;
  if (activeVideo) {
    activeVideo.pause();
    activeVideo.removeAttribute("src");
    activeVideo.load();
    activeVideo = null;
  }
  if (activeUrl) URL.revokeObjectURL(activeUrl);
  activeUrl = null;
  source = { name, kind, time: null };
  detections = null;
  latencyMs = null;
  frame.width = frame.height = 0;
  canvas.width = canvas.height = MODEL_SIZE;
  $("btnPauseVideo").hidden = true;
  $("viewTitle").textContent = title;
  $("btnSampleImage").classList.toggle("active", sampleButton === "btnSampleImage");
  $("btnSampleVideo").classList.toggle("active", sampleButton === "btnSampleVideo");
  setStatus("Loading file...");
  updateMetrics();
  return job;
}

function captureFrame(picture, width, height) {
  if (frame.width !== width || frame.height !== height) {
    frame.width = width;
    frame.height = height;
  }
  frameCtx.drawImage(picture, 0, 0, width, height);
}

function fail(id, message, err) {
  if (id !== job) return;
  if (err) console.error(message, err);
  detections = null;
  latencyMs = null;
  if (activeVideo) activeVideo.pause();
  $("btnPauseVideo").hidden = true;
  renderScene();
  setStatus(message);
}

function loadSampleImage() {
  const id = beginSource("sample-construction.jpg", "Construction Crew PPE Inspection", "image", "btnSampleImage");
  analyseImage(id, "assets/sample-construction.jpg");
}

function loadSampleVideo() {
  const id = beginSource("site_clip.mp4", "Active Site Video (hard case: expect missed workers)", "video", "btnSampleVideo");
  analyseVideo(id, "assets/site_clip.mp4");
}

function handleCustomFile(file) {
  const kind = file.type.startsWith("video/") ? "video" : "image";
  const id = beginSource(file.name, file.name, kind, null);
  activeUrl = URL.createObjectURL(file);
  if (kind === "video") analyseVideo(id, activeUrl);
  else analyseImage(id, activeUrl);
}

function analyseImage(id, url) {
  const img = new Image();
  img.onerror = () => fail(id, "This image could not be opened");
  img.onload = async () => {
    if (id !== job) return;
    captureFrame(img, img.naturalWidth, img.naturalHeight);
    renderScene();
    setStatus("Loading model, no detections yet...");
    try {
      await loadModel();
      if (id !== job) return;
      setStatus("Analysing image...");
      const { boxes, elapsed } = await detect(frame, frame.width, frame.height);
      if (id !== job) return;
      detections = boxes;
      latencyMs = elapsed;
      renderScene();
      setStatus("Image analysed in your browser");
    } catch (err) {
      fail(id, "Detection failed, no results to show", err);
    }
  };
  img.src = url;
}

function analyseVideo(id, url) {
  const video = document.createElement("video");
  video.loop = true;
  video.muted = true;
  video.playsInline = true;
  activeVideo = video;

  video.onerror = () => fail(id, "This video could not be opened");
  video.onpause = () => {
    if (id !== job) return;
    $("btnPauseVideo").textContent = "Resume Stream";
    if (detections) setStatus("Video paused on an analysed frame");
  };

  let looping = false;
  video.onplay = async () => {
    if (id !== job) return;
    $("btnPauseVideo").textContent = "Pause Stream";
    if (looping) return;
    looping = true;
    try {
      while (id === job && !video.paused) {
        // Analyse a fixed copy, then show that same copy with its own boxes.
        const width = video.videoWidth;
        const height = video.videoHeight;
        const time = video.currentTime;
        const still = document.createElement("canvas");
        still.width = width;
        still.height = height;
        still.getContext("2d").drawImage(video, 0, 0);
        const { boxes, elapsed } = await detect(still, width, height);
        if (id !== job) return;
        captureFrame(still, width, height);
        detections = boxes;
        latencyMs = elapsed;
        source.time = time;
        renderScene();
        setStatus(video.paused
          ? "Video paused on an analysed frame"
          : `Analysing live: about ${(1000 / elapsed).toFixed(1)} frames/s`);
        await new Promise(resolve => setTimeout(resolve)); // let the page paint
      }
    } catch (err) {
      fail(id, "Detection failed, no results to show", err);
    } finally {
      looping = false;
    }
  };

  video.onloadeddata = async () => {
    video.onloadeddata = null;
    if (id !== job) return;
    captureFrame(video, video.videoWidth, video.videoHeight);
    renderScene();
    setStatus("Loading model, no detections yet...");
    try {
      await loadModel();
    } catch (err) {
      fail(id, "Detection failed, no results to show", err);
      return;
    }
    if (id !== job) return;
    $("btnPauseVideo").textContent = "Pause Stream";
    $("btnPauseVideo").hidden = false;
    setStatus("Analysing video...");
    video.play().catch(() => {
      if (id !== job) return;
      $("btnPauseVideo").textContent = "Resume Stream";
      setStatus("Press Resume Stream to start");
    });
  };
  video.src = url;
}

// ---------- Rendering ----------

function visibleDetections() {
  return (detections || []).filter(b => b.score >= currentThreshold);
}

function renderScene() {
  if (frame.width && frame.height) {
    canvas.width = frame.width;
    canvas.height = frame.height;
    ctx.drawImage(frame, 0, 0);
    drawBoxes(visibleDetections());
  }
  updateMetrics();
}

function drawBoxes(boxes) {
  const w = canvas.width;
  ctx.lineWidth = Math.max(2, Math.round(w / 280));
  ctx.font = `600 ${Math.max(12, Math.round(w / 46))}px Plus Jakarta Sans, Arial`;

  for (const box of boxes) {
    const color = ALERT_CLASSES.has(box.label) ? "#fbbf24" : (PPE_CLASSES.has(box.label) ? "#34d399" : "#38bdf8");
    ctx.strokeStyle = color;
    ctx.strokeRect(box.x1, box.y1, box.x2 - box.x1, box.y2 - box.y1);

    const text = `${box.label} ${Math.round(box.score * 100)}%`;
    const textWidth = ctx.measureText(text).width + 12;
    const badgeHeight = Math.max(20, Math.round(w / 34));
    const badgeY = Math.max(0, box.y1 - badgeHeight);
    ctx.fillStyle = color;
    ctx.fillRect(box.x1, badgeY, textWidth, badgeHeight);
    ctx.fillStyle = "#0b1120";
    ctx.fillText(text, box.x1 + 6, badgeY + badgeHeight - 5);
  }
}

// Share of PPE observations that are compliant; null when no PPE was observed either way.
function complianceRate(boxes) {
  const violations = boxes.filter(b => ALERT_CLASSES.has(b.label)).length;
  const worn = boxes.filter(b => PPE_CLASSES.has(b.label)).length;
  return violations + worn ? Math.round(100 * worn / (violations + worn)) : null;
}

function updateMetrics() {
  const analysed = detections !== null;
  const boxes = visibleDetections();
  const violations = boxes.filter(b => ALERT_CLASSES.has(b.label)).length;
  const rate = complianceRate(boxes);

  $("metricCount").textContent = analysed ? boxes.length : "–";
  $("metricViolations").textContent = analysed ? violations : "–";
  $("metricCompliance").textContent = rate === null ? "–" : `${rate}%`;
  $("metricCompliance").className = `metric-val ${rate === null ? "neutral" : (violations ? "alert" : "success")}`;
  $("metricLatency").textContent = latencyMs === null ? "–" : `${Math.round(latencyMs)} ms`;
  $("btnExportReport").disabled = !analysed;

  const counts = {};
  for (const b of boxes) counts[b.label] = (counts[b.label] || 0) + 1;
  const container = $("tagContainer");
  container.replaceChildren();
  for (const [label, count] of Object.entries(counts)) {
    const span = document.createElement("span");
    span.className = `tag-badge ${ALERT_CLASSES.has(label) ? "alert" : ""}`;
    span.textContent = `${label} (${count})`;
    container.appendChild(span);
  }
  if (!boxes.length) {
    const note = document.createElement("span");
    note.className = "tag-empty";
    note.textContent = analysed ? "No items meet the current confidence threshold" : "Not analysed yet";
    container.appendChild(note);
  }
}

// ---------- Report ----------

function buildReport() {
  const boxes = visibleDetections();
  const rate = complianceRate(boxes);
  return {
    system: "SiteSight — Construction Safety Vision AI",
    engineer: "Abdulqader Alshihabi",
    timestamp: new Date().toISOString(),
    source: source.name,
    source_type: source.kind,
    video_time_seconds: source.time === null ? null : Number(source.time.toFixed(2)),
    scope: source.kind === "video" ? "single analysed video frame" : "single image",
    model: "YOLO11n best.onnx",
    inference_ms: Math.round(latencyMs),
    confidence_threshold: currentThreshold,
    total_detected_objects: boxes.length,
    violations_detected: boxes.filter(b => ALERT_CLASSES.has(b.label)).length,
    ppe_compliance_rate: rate === null ? null : `${rate}%`,
    note: "Research demo. Held-out test recall is 0.369, so many items are missed. Not a substitute for a safety inspection.",
    detections: boxes
  };
}

function exportReport() {
  if (detections === null) return;
  const url = URL.createObjectURL(new Blob([JSON.stringify(buildReport(), null, 2)], { type: "application/json" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = "sitesight-safety-audit.json";
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
