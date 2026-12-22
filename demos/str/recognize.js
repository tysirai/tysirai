// Text recognition in the browser with the ONNX export of tysirai/CRNN-STR@v1 (#423, piece 4).
// The steps outside the network are those of the model graph, written again here:
// 1. `str.ImageProcessor@1`: the image as float32 / 255 back to 8 bits (truncated, as
//    torchvision's to_pil_image), Pillow's RGB to L, Pillow's bilinear resize to 100 x 32
//    (fixed point, the pass order of Pillow 13), then (x / 255 - 0.5) / 0.5;
// 2. the network (onnxruntime-web);
// 3. `str.CTCTokenizer@1`: the best class at each step, repeats merged, blanks (class 0) removed.
// Nothing leaves the browser: the image is read from the visitor's file.

(function (root) {
  "use strict";

  const PRECISION_BITS = 32 - 8 - 2; // Pillow's fixed point for 8-bit images

  // Pillow's ImagingConvert RGB to L (ITU-R 601-2, rounded).
  function luma(r, g, b) {
    return (r * 19595 + g * 38470 + b * 7471 + 0x8000) >> 16;
  }

  // A uint8 value after float32 / 255 and torchvision's mul(255).byte() (a truncation).
  const BACK = new Uint8Array(256);
  for (let v = 0; v < 256; v++) {
    BACK[v] = Math.trunc(Math.fround(Math.fround(v / 255) * 255));
  }

  // Pillow's precompute_coeffs and normalize_coeffs_8bpc for the bilinear (triangle) filter.
  function coefficients(inSize, outSize) {
    const scale = inSize / outSize;
    const filterscale = Math.max(scale, 1);
    const support = 1.0 * filterscale;
    const out = [];
    for (let xx = 0; xx < outSize; xx++) {
      const center = (xx + 0.5) * scale;
      const ss = 1.0 / filterscale;
      let xmin = Math.trunc(center - support + 0.5);
      if (xmin < 0) xmin = 0;
      let xmax = Math.trunc(center + support + 0.5);
      if (xmax > inSize) xmax = inSize;
      xmax -= xmin;
      const k = [];
      let ww = 0;
      for (let x = 0; x < xmax; x++) {
        const t = Math.abs((x + xmin - center + 0.5) * ss);
        const w = t < 1 ? 1 - t : 0;
        k.push(w);
        ww += w;
      }
      const fixed = k.map((w) => {
        const v = (ww !== 0 ? w / ww : w) * (1 << PRECISION_BITS);
        return v < 0 ? Math.trunc(-0.5 + v) : Math.trunc(0.5 + v);
      });
      out.push({ xmin, k: fixed });
    }
    return out;
  }

  function clip8(ss) {
    const v = Math.floor(ss / (1 << PRECISION_BITS));
    return v < 0 ? 0 : v > 255 ? 255 : v;
  }

  // Pillow's resize of an 8-bit gray image (w x h) to (outW x outH), bilinear. Pillow 13 runs
  // the vertical pass first when the height shrinks by more than twice what the width shrinks
  // (ImagingResampleInner); each pass rounds to 8 bits, so the order changes some values.
  function resizeGray(gray, w, h, outW, outH) {
    if (h - outH > 0 && h - outH > (w - outW) * 2) {
      return pass(pass(gray, w, h, w, outH), w, outH, outW, outH);
    }
    return pass(pass(gray, w, h, outW, h), outW, h, outW, outH);
  }

  // One pass of Pillow's resize: only one of the two sizes changes.
  function pass(gray, w, h, outW, outH) {
    let src = gray;
    let width = w;
    if (outW !== w) {
      const cx = coefficients(w, outW);
      const tmp = new Uint8Array(outW * h);
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < outW; x++) {
          const { xmin, k } = cx[x];
          let ss = 1 << (PRECISION_BITS - 1);
          for (let i = 0; i < k.length; i++) ss += src[y * width + xmin + i] * k[i];
          tmp[y * outW + x] = clip8(ss);
        }
      }
      src = tmp;
      width = outW;
    }
    if (outH !== h) {
      const cy = coefficients(h, outH);
      const tmp = new Uint8Array(width * outH);
      for (let y = 0; y < outH; y++) {
        const { xmin, k } = cy[y];
        for (let x = 0; x < width; x++) {
          let ss = 1 << (PRECISION_BITS - 1);
          for (let i = 0; i < k.length; i++) ss += src[(xmin + i) * width + x] * k[i];
          tmp[y * width + x] = clip8(ss);
        }
      }
      src = tmp;
    }
    return src;
  }

  // The network input (1 x 1 x height x width, float32) from RGBA pixels.
  function preprocess(rgba, w, h, height, width) {
    const gray = new Uint8Array(w * h);
    for (let i = 0; i < w * h; i++) {
      gray[i] = luma(BACK[rgba[4 * i]], BACK[rgba[4 * i + 1]], BACK[rgba[4 * i + 2]]);
    }
    const small = resizeGray(gray, w, h, width, height);
    const out = new Float32Array(width * height);
    for (let i = 0; i < out.length; i++) {
      out[i] = Math.fround(Math.fround(Math.fround(small[i] / 255) - 0.5) / 0.5);
    }
    return out;
  }

  // Greedy CTC decoding of scores (steps x classes); class 0 is the blank.
  function decode(scores, steps, classes, characters) {
    let text = "";
    let previous = -1;
    for (let t = 0; t < steps; t++) {
      let best = 0;
      for (let c = 1; c < classes; c++) {
        if (scores[t * classes + c] > scores[t * classes + best]) best = c;
      }
      if (best !== previous && best !== 0) text += characters[best - 1];
      previous = best;
    }
    return text;
  }

  const api = { luma, coefficients, resizeGray, preprocess, decode };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.Recognize = api;
})(typeof self !== "undefined" ? self : this);
