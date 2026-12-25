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
| **Taxonomy & Violations** | **17** Jobsite Classes (`3` Critical Alerts) | Flags `no-hardhat`, `no-mask`, `no-safety vest` |
| **Held-Out Test Benchmark** | **`0.465` mAP@0.50** (`0.873` Box P) | Strong heavy machinery & hardhat signals (`0.749–0.984` AP50) |
| **A100 Inference Latency** | **`4.7 ms`** test (`6.2 ms` val) | GPU figure; browser WASM is far slower (see Video Loop below) |

</div>

---

## Why Edge Computer Vision for Construction Safety?

Deploying computer vision on active construction sites hits three immediate walls in practice: streaming multi-megapixel site footage to remote cloud GPUs saturates limited jobsite bandwidth, raises continuous API compute costs, and introduces worker privacy compliance risks. **SiteSight** executes the `YOLO11n` ONNX graph locally inside the visitor's browser via **ONNX Runtime Web (`v1.31.1`)** WebAssembly SIMD execution—leaving every uploaded frame cleanly inside client memory.

<div align="center">
  <img src="assets/screenshots/sitesight-ui.png" alt="SiteSight Construction PPE Detection UI Showing Hardhat Bounding Boxes" width="100%" />
  <p><em>Live Browser Inspector: sample image analysed by the ONNX model in the browser (`docs/index.html`, `docs/app.js`).</em></p>
</div>

---

## Four Real-World Edge Vision Problems Solved

<div align="center">
  <img src="assets/diagrams/diagram-1-problems-solved.png" alt="Four Real-World Edge Vision Challenges Solved by SiteSight" width="100%" />
</div>

1. **Zero-Cloud Privacy via Browser WASM (`docs/app.js` + `docs/vendor/`):** Bundles `ort.wasm.min.js`, `ort-wasm-simd-threaded.mjs`, and the `10.18 MiB` `docs/models/best.onnx` directly for static GitHub Pages delivery (`numThreads = 1` so static hosting requires no COOP/COEP headers).
2. **PaliGemma Box Normalization (`Construction_Safety_AI.ipynb`):** Upstream Hugging Face safety annotations (`(x, y, box_width, box_height)`) are deterministically transformed into normalized centered YOLO tensors (`center_x center_y width height`), preserving empty background frames (`4` train, `1` val, `1` test) to suppress false alarms.
3. **Non-Blocking Loading (`loadModel()`):** The `10.68 MB` model downloads in the background and inference runs in a Web Worker (`ort.env.wasm.proxy`), so the page stays responsive. Until the model is ready the page shows the picture with no boxes and says it is loading.
4. **No Simulated Results (`docs/app.js`):** Every box, for sample and uploaded images and videos, comes from running `best.onnx` on the exact frame being shown. If the model fails to load, the page reports the failure, draws nothing and disables the report export.

---

## Dual-Path Architecture

SiteSight bridges reproducible GPU training in [notebooks/Construction_Safety_AI.ipynb](notebooks/Construction_Safety_AI.ipynb) (`PyTorch 2.14.1`, `Ultralytics 8.4.211`, `NVIDIA A100-SXM4-80GB`) cleanly to static client inference via ONNX opset export:

<div align="center">
  <img src="assets/diagrams/diagram-2-architecture.png" alt="SiteSight End-to-End Pipeline from A100 Training to Browser ONNX WASM Tensorizer" width="100%" />
</div>

### Tensor Pipeline Inside `detect()`

- **Input Canvas Preprocessor:** Letterboxes the frame into a `640x640` canvas (aspect ratio kept, grey padding, as in training) and packs RGBA channels into normalized `[0, 1]` CHW float32 memory (`[1, 3, 640, 640]`) fed under key `images`.
- **Decoding and NMS (`docs/detector.js`):** Reads `results.output0.data` spanning **`8,400` candidate anchors × `21` channels** (`4` box coordinates + `17` class probabilities), keeps `maxScore >= 0.25`, maps boxes back to source pixels, then removes same-class duplicates with non-maximum suppression at IoU `0.5`. Tested by `node scripts/test_detector.mjs`.
- **Video Loop (`analyseVideo()`):** Analyses one frame at a time and displays that same frame with its boxes. Single-threaded WASM took roughly `270–430 ms` per frame on the development PC (about `2–4` frames/s), so frames in between are skipped.
- **Compliance Export (`exportReport()`):** Downloads `sitesight-safety-audit.json` for the image or the single video frame on screen, with its source, `violations_detected` and `ppe_compliance_rate` (worn PPE ÷ all PPE observations, `null` when none were seen).
- **Offline Video & Image Reporting (`Cell 8`):** For full-throughput batch auditing outside browser constraints, the notebook executes `model.predict(..., conf=0.30)`, encodes `libx264` annotated video via `ffmpeg`, and emits `<stem>_report.json`.

<div align="center">
  <img src="docs/assets/sample-construction.jpg" alt="SiteSight Benchmark Construction Crew Sample Frame" width="85%" />
  <p><em>Bundled high-density crew benchmark image analysed when the page opens.</em></p>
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
- **Sample Video Is a Hard Case:** Over `68` frames sampled at 2 fps, the model found nothing in `26`, never detected a person or vest, and only `2` hardhats scored `0.50` or higher. It is kept in the demo to show the model's limits on small, distant workers.
- **Model Compression Profile:** `181` unfused layers (`2,593,155` params) -> **`101` fused layers (`2,600,939` params, `6.5` GFLOPs)**; `models/best.pt` (`5.5 MB`) -> `docs/models/best.onnx` (`10.18 MiB`).

---

## Modular Extension Paths

<div align="center">
  <img src="assets/diagrams/diagram-4-extensibility-seams.png" alt="Four Modular Seams for Extending SiteSight Beyond Construction PPE" width="100%" />
</div>

- **Dataset & Taxonomy Swap:** Update `EXISTING_YOLO_YAML` in notebook Cell 4, retrain, export `best.onnx`, and sync `CLASSES` in `docs/detector.js` and `ALERT_CLASSES` / `PPE_CLASSES` in `docs/app.js`.
- **Faster Browser Inference:** `detect()` is the single inference entry point, so a WebGPU execution provider can replace WASM without touching the UI.
- **Local Development:** Run `python scripts/serve.py` (`ThreadingHTTPServer` registering `.mjs -> application/javascript`) so ONNX Runtime Web ES module workers load cleanly on localhost.

<div align="center">

[Open Live Safety App](https://abdulqader-alshihabi.github.io/SiteSight-Safety-Vision/) &nbsp;|&nbsp; [Portfolio](https://abdulqader-alshihabi.github.io/) &nbsp;|&nbsp; [LinkedIn](https://www.linkedin.com/in/abdulqader-alshihabi-859b19260/) &nbsp;|&nbsp; Built by **Abdulqader Alshihabi**

</div>
