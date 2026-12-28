// Equations of the docs: KaTeX, loaded only on a page that has one. It writes MathML, which the
// browser draws with its own fonts: no stylesheet and no font is fetched. Without KaTeX the
// LaTeX source stays on the page.
let katexLoaded;
function loadKatex() {
  katexLoaded ??= new Promise((resolve, reject) => {
    const script = document.createElement("script");
    script.src = "https://unpkg.com/katex@0.19.4/dist/katex.min.js";
    script.integrity = "sha384-thazbaCpP+I6tVPDyFZFqjnu9Pqd1h2QBusTc8yYsmRgA5X1x4igiZRq5vt5BxU5";
    script.crossOrigin = "anonymous";
    script.onload = resolve;
    script.onerror = reject;
    document.head.append(script);
  });
  return katexLoaded;
}

// document$ emits at each page, also with instant navigation
document$.subscribe(async () => {
  const nodes = document.querySelectorAll(".arithmatex");
  if (!nodes.length) return;
  await loadKatex();
  for (const node of nodes) {
    const tex = node.textContent.trim().replace(/^\\\(|\\\)$/g, "");
    katex.render(tex, node, { displayMode: node.tagName === "DIV", output: "mathml", throwOnError: false });
  }
});
