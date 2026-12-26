// Builds the Design tab of `tysirai ui`: design.jsx and its packages into one file, its style,
// and the licenses of what is in it. `npm ci && npm run build`; the results are committed.
import { build } from "esbuild";
import { readFileSync, readdirSync, writeFileSync } from "node:fs";

const out = "../src/tysirai/ui/";
const { metafile } = await build({
  entryPoints: ["design.jsx"], outfile: out + "design.js", bundle: true, minify: true, metafile: true,
  jsx: "automatic", format: "iife", globalName: "TysirAIDesign", legalComments: "none",
  define: { "process.env.NODE_ENV": '"production"' }, logLevel: "info",
});
const packages = [...new Set(Object.keys(metafile.inputs)
  .map((f) => f.match(/^node_modules\/((?:@[^/]+\/)?[^/]+)/)?.[1]).filter(Boolean))].sort();
const texts = packages.map((name) => {
  const folder = `node_modules/${name}/`, { version, license, repository } = JSON.parse(readFileSync(folder + "package.json"));
  const file = readdirSync(folder).find((f) => /^licen[cs]e/i.test(f));
  if (!license) throw new Error(`${name} states no license`);
  const text = file ? readFileSync(folder + file, "utf8").trim() : `The package has no license file; its source: ${repository?.url ?? repository}`;
  return `${name} ${version} (${license})\n\n${text}\n`;
});
const text = "design.js and design.css contain these packages.\n\n" + texts.join("\n" + "-".repeat(80) + "\n\n");
writeFileSync(out + "design.LICENSES.txt", text.replace(/\r/g, "").replace(/[ \t]+$/gm, ""));
