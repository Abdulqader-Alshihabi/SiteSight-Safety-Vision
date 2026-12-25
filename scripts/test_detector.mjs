// Run: node scripts/test_detector.mjs
import assert from "node:assert/strict";
import "../docs/detector.js";

const { CLASSES, letterbox, iou, nms, decode } = globalThis.SiteSightDetector;
const box = (label, score, x1, y1, x2, y2) => ({ label, score, x1, y1, x2, y2 });

// NMS drops same-class duplicates, keeps other classes and separate objects.
const kept = nms([
  box("hardhat", 0.7, 2, 2, 102, 102),
  box("hardhat", 0.9, 0, 0, 100, 100),
  box("person", 0.6, 0, 0, 100, 100),
  box("hardhat", 0.5, 300, 300, 400, 400)
]);
assert.deepEqual(kept.map(b => [b.label, b.score]), [["hardhat", 0.9], ["person", 0.6], ["hardhat", 0.5]]);
assert.equal(iou(box("a", 1, 0, 0, 10, 10), box("a", 1, 20, 20, 30, 30)), 0);

// Letterboxing keeps the aspect ratio and decode maps boxes back to source pixels.
const fit = letterbox(1280, 720);
assert.deepEqual(fit, { scale: 0.5, drawWidth: 640, drawHeight: 360, padX: 0, padY: 140 });
const anchors = 3;
const out = new Float32Array((4 + CLASSES.length) * anchors);
const put = (i, cx, cy, w, h, label, score) => {
  [cx, cy, w, h].forEach((v, k) => { out[k * anchors + i] = v; });
  out[(4 + CLASSES.indexOf(label)) * anchors + i] = score;
};
put(0, 320, 320, 100, 100, "hardhat", 0.75);
put(1, 322, 320, 100, 100, "hardhat", 0.5);  // duplicate
put(2, 100, 200, 50, 50, "person", 0.1);     // below the minimum score
assert.deepEqual(decode(out, 1280, 720, fit), [box("hardhat", 0.75, 540, 260, 740, 460)]);

console.log("detector tests passed");
