// The page of the STR demo: load and check the network, then read the visitor's image.
(async function () {
  "use strict";
  const cfg = window.DEMO;
  const status = document.getElementById("status");
  const result = document.getElementById("result");
  const say = (text) => { status.textContent = text; };

  async function sha256(buffer) {
    const digest = await crypto.subtle.digest("SHA-256", buffer);
    return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, "0")).join("");
  }

  let session;
  try {
    ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
    const url = new URLSearchParams(location.search).get("model") || cfg.modelUrl;
    const response = await fetch(url);
    if (!response.ok) throw new Error(`the model file answered ${response.status}`);
    const bytes = await response.arrayBuffer();
    if ((await sha256(bytes)) !== cfg.modelSha256) throw new Error("the model file has another SHA-256");
    session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
    say(`Model ready (${cfg.model}). Choose an image.`);
  } catch (error) {
    say(`The model could not be loaded: ${error.message}`);
    return;
  }

  document.getElementById("file").addEventListener("change", async (event) => {
    const file = event.target.files[0];
    if (!file) return;
    result.textContent = "";
    try {
      const bitmap = await createImageBitmap(file, { colorSpaceConversion: "none" });
      document.getElementById("preview").src = URL.createObjectURL(file);
      const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
      const context = canvas.getContext("2d");
      context.fillStyle = "#fff"; // a transparent pixel reads as white
      context.fillRect(0, 0, bitmap.width, bitmap.height);
      context.drawImage(bitmap, 0, 0);
      const rgba = context.getImageData(0, 0, bitmap.width, bitmap.height).data;
      const pixels = Recognize.preprocess(rgba, bitmap.width, bitmap.height, cfg.height, cfg.width);
      const shown = document.getElementById("input").getContext("2d");
      const view = shown.createImageData(cfg.width, cfg.height);
      pixels.forEach((v, i) => {
        const g = Math.round((v * 0.5 + 0.5) * 255);
        view.data.set([g, g, g, 255], 4 * i);
      });
      shown.putImageData(view, 0, 0);
      const start = performance.now();
      const input = new ort.Tensor("float32", pixels, [1, 1, cfg.height, cfg.width]);
      const output = await session.run({ [session.inputNames[0]]: input });
      const scores = output[session.outputNames[0]];
      const [, steps, classes] = scores.dims;
      result.textContent = Recognize.decode(scores.data, steps, classes, cfg.characters) || "(nothing read)";
      say(`Read in ${Math.round(performance.now() - start)} ms.`);
    } catch (error) {
      say(`This image could not be read: ${error.message}`);
    }
  });
})();
