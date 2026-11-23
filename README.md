<div align="center">

# SiteSight — Zero-Cloud Construction Safety & PPE Computer Vision

**Browser-Native YOLO11n Object Detection Powered by ONNX Runtime Web WASM (`best.onnx`), Tracking 17 Jobsite Classes & Critical Safety Violations**

[![Live Demo](https://img.shields.io/badge/LIVE_DEMO-abdulqader--alshihabi.github.io/SiteSight-06B6D4?style=for-the-badge&logo=googlechrome&logoColor=white)](https://abdulqader-alshihabi.github.io/SiteSight-Safety-Vision/)
[![Colab Notebook](https://img.shields.io/badge/COLAB-Construction_Safety_AI.ipynb-F59E0B?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/Abdulqader-Alshihabi/SiteSight-Safety-Vision/blob/main/notebooks/Construction_Safety_AI.ipynb)
[![Model](https://img.shields.io/badge/YOLO11n_PyTorch-101_Fused_Layers_(2.60M)-10B981?style=for-the-badge&logo=pytorch&logoColor=white)](#model-anatomy--held-out-evaluation)
[![Runtime](https://img.shields.io/badge/ONNX_Runtime_Web-v1.31.1_WASM-6366F1?style=for-the-badge&logo=webassembly&logoColor=white)](#dual-path-architecture)

[Live Browser App](https://abdulqader-alshihabi.github.io/SiteSight-Safety-Vision/) &nbsp;|&nbsp; [Engineering Problems Solved](#four-real-world-edge-vision-problems-solved) &nbsp;|&nbsp; [System Architecture](#dual-path-architecture) &nbsp;|&nbsp; [Evaluation Benchmarks](#model-anatomy--held-out-evaluation) &nbsp;|&nbsp; [Extensibility](#modular-extension-paths)

---

| System Dimension | Verified Specification | Architectural Guarantee |
| :--- | :--- | :--- |
| **Detection Architecture** | `YOLO11n` (`yolo11n.pt`) | `101` fused layers (`2,600,939` params, `6.5` GFLOPs) |
| **Edge Weight Artifact** | `docs/models/best.onnx` (`10.18 MiB`) | `[1, 3, 640, 640]` float32 graph exported with `simplify=True` |
| **Dataset Scope** | `pyimagesearch/construction-safety-object-detection-paligemma` | `307` train / `57` val (`221` obj) / `34` test (`73` obj) |
| **Taxonomy & Violations** | **17** Jobsite Classes (`3` Critical Alerts) | Flags `no-hardhat`, `no-mask`, `no-safety vest` in real time |
| **Held-Out Test Benchmark** | **`0.465` mAP@0.50** (`0.873` Box P) | Strong heavy machinery & hardhat signals (`0.749–0.984` AP50) |
| **A100 Inference Latency** | **`4.7 ms`** test (`6.2 ms` val) | Paired with progressive browser background hydration (`v1.31.1`) |

</div>

---

## Why Edge Computer Vision for Construction Safety?

Deploying computer vision on active construction sites hits three immediate walls in practice: streaming multi-megapixel site footage to remote cloud GPUs saturates limited jobsite bandwidth, raises continuous API compute costs, and introduces worker privacy compliance risks. **SiteSight** executes the quantized `YOLO11n` ONNX graph locally inside the visitor's browser via **ONNX Runtime Web (`v1.31.1`)** WebAssembly SIMD execution—leaving every uploaded frame cleanly inside client memory.

<div align="center">
  <img src="assets/screenshots/sitesight-ui.png" alt="SiteSight Construction PPE Detection UI Showing Real-Time Hardhat Bounding Boxes" width="100%" />
  <p><em>Live Browser Inspector: progressive sample preview immediately ready alongside async WebAssembly session hydration (`docs/index.html`, `docs/app.js`).</em></p>
</div>

---

## Four Real-World Edge Vision Problems Solved

<div align="center">
  <img src="assets/diagrams/diagram-1-problems-solved.png" alt="Four Real-World Edge Vision Challenges Solved by SiteSight" width="100%" />
</div>

1. **Zero-Cloud Privacy via Browser WASM (`docs/app.js` + `docs/vendor/`):** Bundles `ort.wasm.min.js`, `ort-wasm-simd-threaded.mjs`, and the `10.18 MiB` `docs/models/best.onnx` directly for static GitHub Pages delivery (`numThreads = 1` so static hosting requires no COOP/COEP headers).
2. **PaliGemma Box Normalization (`Construction_Safety_AI.ipynb`):** Upstream Hugging Face safety annotations (`(x, y, box_width, box_height)`) are deterministically transformed into normalized centered YOLO tensors (`center_x center_y width height`), preserving empty background frames (`4` train, `1` val, `1` test) to suppress false alarms.
3. **Non-Blocking First Paint (`initBackgroundONNX()`):** Downloading a `10.68 MB` binary model shouldn't freeze the UI. SiteSight mounts `PRECACHED_SAMPLE_IMAGE` synchronously while initializing `ort.InferenceSession` asynchronously in the background.
4. **Honest Separation of Offline Benchmarks vs. Browser Demo Modes:** Transparently distinguishes between full A100 offline evaluation (`val mAP50 = 0.409`, `test mAP50 = 0.465`), static precached image execution, and lightweight fallback simulation in `processVideoStream()` / cold-start custom drops while ONNX completes hydration.

---

## Dual-Path Architecture

SiteSight bridges reproducible GPU training in [notebooks/Construction_Safety_AI.ipynb](notebooks/Construction_Safety_AI.ipynb) (`PyTorch 2.14.1`, `Ultralytics 8.4.211`, `NVIDIA A100-SXM4-80GB`) cleanly to static client inference via ONNX opset export:

<div align="center">
  <img src="assets/diagrams/diagram-2-architecture.png" alt="SiteSight End-to-End Pipeline from A100 Training to Browser ONNX WASM Tensorizer" width="100%" />
</div>

### Tensor Pipeline Inside `runONNXInference(img)`

- **Input Canvas Preprocessor:** Draws any user photo onto an offscreen `640x640` 2D canvas (`willReadFrequently: true`) and packs RGBA channels into normalized `[0, 1]` CHW float32 memory (`[1, 3, 640, 640]`) fed under key `images`.
- **Single-Shot Head Parsing:** Reads `results.output0.data` spanning **`8,400` candidate anchors × `21` channels** (`4` box coordinates + `17` class probabilities), thresholding `maxScore >= 0.25` and rescaling boxes (`scaleX = img.width / 640`, `scaleY = img.height / 640`).
- **Compliance Export (`exportReport()`):** Generates downloadable `sitesight-safety-audit.json` payloads summarizing frame counts, `violations_detected`, and computed `compliance_rate`.
- **Offline Video & Image Reporting (`Cell 8`):** For full-throughput batch auditing outside browser constraints, the notebook executes `model.predict(..., conf=0.30)`, encodes `libx264` annotated video via `ffmpeg`, and emits `<stem>_report.json`.

<div align="center">
  <img src="docs/assets/sample-construction.jpg" alt="SiteSight Benchmark Construction Crew Sample Frame" width="85%" />
  <p><em>Bundled high-density crew benchmark image used for zero-latency cold-start PPE verification.</em></p>
</div>

---

## Model Anatomy & Held-Out Evaluation

Rather than quoting cherry-picked or unverified figures, all evaluation metrics below come directly from executed Cell 6 logs in `Construction_Safety_AI.ipynb` (`YOLO11n`, `40` epochs, `batch=8`, `AdamW lr=0.000476`, `amp=True`, `mosaic=1.0`):

<div align="center">
  <img src="assets/diagrams/diagram-3-evaluation-matrix.png" alt="SiteSight 17-Class Taxonomy and Held-Out Quantitative Benchmark" width="100%" />
</div>

### Verified Quantitative Breakdown

| Evaluation Split | Images / Instances | Box Precision | Recall | mAP@0.50 | mAP@0.50:0.95 | A100 Inference |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Validation (`val`)** | `57` imgs / `221` inst (`1` bg) | `0.748` | `0.384` | `0.409` | `0.276` | `6.2 ms` (`0.1ms` pre / `1.0ms` post) |
| **Held-Out (`test`)** | `34` imgs / `73` inst (`1` bg) | **`0.873`** | `0.369` | **`0.465`** | **`0.301`** | **`4.7 ms`** (`1.0ms` pre / `1.9ms` post) |

- **High-Confidence Classes (Test `mAP50`):** `wheel loader` (`0.984`), `dump truck` (`0.850`), `hardhat` (`0.749`), `no-hardhat` (`0.724`), `no-safety vest` (`0.578`).
- **Low-Sample / Small-Object Classes:** `safety vest` (`0.247`), `person` (`0.035`), `no-mask` (`0.0141`), `gloves` (`0.000` — constrained by tiny pixel area and `307` training scenes at `640px`).
- **Model Compression Profile:** `181` unfused layers (`2,593,155` params) -> **`101` fused layers (`2,600,939` params, `6.5` GFLOPs)**; `models/best.pt` (`5.5 MB`) -> `docs/models/best.onnx` (`10.18 MiB`).

---

## Modular Extension Paths

<div align="center">
  <img src="assets/diagrams/diagram-4-extensibility-seams.png" alt="Four Modular Seams for Extending SiteSight Beyond Construction PPE" width="100%" />
</div>

- **Dataset & Taxonomy Swap:** Update `EXISTING_YOLO_YAML` in notebook Cell 4, retrain, export `best.onnx`, and sync `CLASSES`, `ALERT_CLASSES`, and `numChannels = 4 + CLASSES.length` in `docs/app.js`.
- **Upgrading Browser Post-Processing:** `runONNXInference` is isolated cleanly to accept client-side IoU Non-Maximum Suppression, letterbox padding, and true per-frame `<video>` canvas capture without altering layout chrome.
- **Local Development:** Run `python scripts/serve.py` (`ThreadingHTTPServer` registering `.mjs -> application/javascript`) so ONNX Runtime Web ES module workers load cleanly on localhost.

<div align="center">

[Open Live Safety App](https://abdulqader-alshihabi.github.io/SiteSight-Safety-Vision/) &nbsp;|&nbsp; [Portfolio](https://abdulqader-alshihabi.github.io/) &nbsp;|&nbsp; [LinkedIn](https://www.linkedin.com/in/abdulqader-alshihabi-859b19260/) &nbsp;|&nbsp; Built by **Abdulqader Alshihabi**

</div>
