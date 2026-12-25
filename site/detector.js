// SiteSight detection maths: letterboxing, YOLO output decoding and non-maximum suppression.
// Pure functions with no DOM access, so scripts/test_detector.mjs can run them in Node.
(function (root) {
  const MODEL_SIZE = 640;
  const CLASSES = [
    "barricade", "dumpster", "excavators", "gloves", "hardhat", "mask",
    "no-hardhat", "no-mask", "no-safety vest", "person", "safety net",
    "safety shoes", "safety vest", "dump truck", "mini-van", "truck", "wheel loader"
  ];
  const MIN_SCORE = 0.25;
  const NMS_IOU = 0.5;

  // Fit the source inside the square model input without changing its aspect ratio.
  function letterbox(width, height, size = MODEL_SIZE) {
    const scale = Math.min(size / width, size / height);
    const drawWidth = Math.round(width * scale);
    const drawHeight = Math.round(height * scale);
    return {
      scale, drawWidth, drawHeight,
      padX: Math.floor((size - drawWidth) / 2),
      padY: Math.floor((size - drawHeight) / 2)
    };
  }

  // RGBA bytes to a normalised [1, 3, size, size] tensor buffer.
  function toCHW(rgba, size = MODEL_SIZE) {
    const area = size * size;
    const out = new Float32Array(3 * area);
    for (let i = 0; i < area; i++) {
      out[i] = rgba[i * 4] / 255;
      out[area + i] = rgba[i * 4 + 1] / 255;
      out[2 * area + i] = rgba[i * 4 + 2] / 255;
    }
    return out;
  }

  function iou(a, b) {
    const w = Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1);
    const h = Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1);
    if (w <= 0 || h <= 0) return 0;
    const inter = w * h;
    return inter / ((a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter);
  }

  // Class-aware NMS: keep the highest-scoring box of each overlapping same-class group.
  function nms(boxes, threshold = NMS_IOU) {
    const kept = [];
    for (const box of [...boxes].sort((a, b) => b.score - a.score)) {
      if (!kept.some(k => k.label === box.label && iou(k, box) > threshold)) kept.push(box);
    }
    return kept;
  }

  // output: [4 + classes, anchors] flattened, boxes as centre/size in letterboxed pixels.
  function decode(output, width, height, fit) {
    const anchors = output.length / (4 + CLASSES.length);
    const clamp = (value, max) => Math.min(max, Math.max(0, value));
    const boxes = [];
    for (let i = 0; i < anchors; i++) {
      let score = 0;
      let best = -1;
      for (let c = 0; c < CLASSES.length; c++) {
        const s = output[(4 + c) * anchors + i];
        if (s > score) { score = s; best = c; }
      }
      if (score < MIN_SCORE) continue;
      const cx = output[i];
      const cy = output[anchors + i];
      const w = output[2 * anchors + i];
      const h = output[3 * anchors + i];
      boxes.push({
        label: CLASSES[best],
        score,
        x1: clamp((cx - w / 2 - fit.padX) / fit.scale, width),
        y1: clamp((cy - h / 2 - fit.padY) / fit.scale, height),
        x2: clamp((cx + w / 2 - fit.padX) / fit.scale, width),
        y2: clamp((cy + h / 2 - fit.padY) / fit.scale, height)
      });
    }
    return nms(boxes);
  }

  root.SiteSightDetector = { MODEL_SIZE, CLASSES, MIN_SCORE, NMS_IOU, letterbox, toCHW, iou, nms, decode };
})(globalThis);
