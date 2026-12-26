// The Design tab: a canvas that writes graph/1 documents. The document is the only state of the
// design; the canvas is drawn from it, and the server gives the ports and the errors.
import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { BaseEdge, Controls, Handle, Position, ReactFlow, ReactFlowProvider, getBezierPath, useEdgesState, useNodesState, useReactFlow, useUpdateNodeInternals } from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import "./design.css";
import dagre from "@dagrejs/dagre";
import example from "../examples/stacks/face_age.json";
import classifier from "../examples/image_classifier.json";
import * as g from "./graph.js";

const EMPTY = { schema: "graph/1", inputs: { images: "image" }, nodes: {}, outputs: {} };
const KEEP = "tysirai-design", W = 270, HEAD = 46, ROW = 20;
const UNKNOWN = { known: false, inputs: {}, outputs: {} };

function saved() {
  try { const s = JSON.parse(localStorage.getItem(KEEP)); return s && !g.problem(s.doc) ? { doc: s.doc, pos: s.pos || {}, tidy: s.tidy || null, sizes: s.sizes || {}, editing: s.editing || null } : null; } catch { return null; }
}

// --- what is drawn ----------------------------------------------------------------------
function boxes(doc, ports, errors, given) {
  const all = [{ id: g.IN, title: "inputs", sub: "of the graph", inputs: {}, outputs: Object.fromEntries(Object.entries(doc.inputs).map(([k, type]) => [k, { type }])), shapes: Object.fromEntries(Object.entries(given).map(([k, v]) => [k, v.shape])), dtypes: Object.fromEntries(Object.entries(given).map(([k, v]) => [k, v.dtype])), known: true }];
  for (const [name, spec] of Object.entries(doc.nodes)) all.push({ id: name, title: name, sub: spec.type === "graph" ? g.modelOf(doc, spec).replace(/^module:\/\//, "module ") : spec.type, ...(ports[name] || UNKNOWN) });
  all.push({ id: g.OUT, title: "outputs", sub: "of the graph", inputs: Object.fromEntries(Object.keys(doc.outputs).map((k) => [k, { type: "" }])), outputs: {}, known: true });
  const by = Object.fromEntries(all.map((b) => [b.id, { ...b, inputs: { ...b.inputs }, outputs: { ...b.outputs }, errors: errors[b.id] || [] }]));
  const edges = g.links(doc).filter((l) => l.from in by);
  for (const l of edges) {  // a link to a port that the node does not have stays in sight
    by[l.from].outputs[l.fromPort] ??= { type: by[l.from].known ? "no such output" : "", missing: by[l.from].known };
    by[l.to].inputs[l.toPort] ??= { type: by[l.to].known ? "no such input" : "", missing: by[l.to].known };
  }
  for (const b of Object.values(by)) for (const [k, shape] of Object.entries(b.shapes || {})) if (b.outputs[k]) b.outputs[k] = { ...b.outputs[k], shape: `${shape.join("x") || "1"} ${b.dtypes[k]}` };
  for (const b of Object.values(by)) b.h = HEAD + ROW * Math.max(Object.keys(b.inputs).length + (b.id === g.OUT), Object.keys(b.outputs).length, 1) + (b.errors.length || b.note ? 20 : 6);
  return { by, edges };
}

function arrange({ by, edges }) {
  const graph = new dagre.graphlib.Graph({ multigraph: true }).setGraph({ rankdir: "LR", nodesep: 40, ranksep: 90, edgesep: 24 }).setDefaultEdgeLabel(() => ({}));
  for (const b of Object.values(by)) graph.setNode(b.id, { width: W, height: b.h });
  for (const e of edges) graph.setEdge(e.from, e.to, {}, e.id);
  dagre.layout(graph);
  const pos = {}, routes = {};
  for (const b of Object.values(by)) { const n = graph.node(b.id); pos[b.id] = { x: n.x - W / 2, y: n.y - b.h / 2 }; }
  // the places where a link passes a column of nodes: its points at the center of a column
  const columns = new Set(Object.keys(by).map((id) => Math.round(graph.node(id).x)));
  for (const e of edges) {
    const p = graph.edge(e.from, e.to, e.id).points.slice(1, -1).filter((q) => columns.has(Math.round(q.x)));
    if (p.length) routes[e.id] = p;
  }
  return { pos, routes };
}

function Port({ side, name, id = name, port, i }) {
  const top = HEAD + ROW * i, input = side === "in";
  return <>
    <Handle id={id} type={input ? "target" : "source"} position={input ? Position.Left : Position.Right} className={port.missing ? "missing" : ""} style={{ top: top + 10 }} aria-label={`${input ? "input" : "output"} ${name}`} />
    <span className={"dz-port" + (input ? "" : " dz-out") + (port.missing ? " missing" : "")} title={`${name}: ${port.type}${port.shape ? `, ${port.shape} for each item` : ""}`} style={{ top, [input ? "left" : "right"]: 10 }}>{port.shape && <small>{port.shape} </small>}{name}{port.optional ? "?" : ""}</span>
  </>;
}

const Box = memo(function Box({ id, data: b }) {
  const refresh = useUpdateNodeInternals(), names = JSON.stringify([Object.keys(b.inputs), Object.keys(b.outputs)]);
  useEffect(() => { refresh(id); }, [id, names, refresh]);  // the links find the new ports
  const inputs = Object.entries(b.inputs);
  return <div className={"dz-box" + (b.errors.length || b.note ? " bad" : "")} style={{ width: W, height: b.h }}>
    <div className="dz-head"><b>{b.title}</b><small title={b.sub}>{b.sub}</small></div>
    {inputs.map(([k, p], i) => <Port key={k} side="in" name={k} port={p} i={i} />)}
    {id === g.OUT && <Port side="in" name="+ new output" key={g.NEW} port={{ type: "drag an output here" }} id={g.NEW} i={inputs.length} />}
    {Object.entries(b.outputs).map(([k, p], i) => <Port key={k} side="out" name={k} port={p} i={i} />)}
    {b.errors.length > 0 && <span className="dz-err" title={b.errors.join("\n")}>{b.errors.length > 1 ? `${b.errors.length} problems` : b.errors[0].replace(/^nodes\.\w+\.?/, "")}</span>}
    {!b.errors.length && b.note && <span className="dz-err" title={b.note}>{b.note}</span>}
  </div>;
});

function Link({ id, sourceX, sourceY, targetX, targetY, sourcePosition, targetPosition, data }) {
  if (!data?.route) return <BaseEdge id={id} path={getBezierPath({ sourceX, sourceY, targetX, targetY, sourcePosition, targetPosition })[0]} />;
  // flat over the width of the column it passes, curved between two columns
  const stops = [[sourceX, sourceX, sourceY], ...data.route.map((p) => [p.x - W / 2, p.x + W / 2, p.y]), [targetX, targetX, targetY]];
  let path = `M${sourceX},${sourceY}`;
  for (let i = 1; i < stops.length; i++) {
    const [, x, y] = stops[i - 1], [x2, x3, y2] = stops[i], m = (x + x2) / 2;
    path += `C${m},${y} ${m},${y2} ${x2},${y2}L${x3},${y2}`;
  }
  return <BaseEdge id={id} path={path} />;
}
const nodeTypes = { box: Box }, edgeTypes = { link: Link };

// --- the panels ---------------------------------------------------------------------------
function Field({ label, value, onSave, ...rest }) {  // written on Enter and on leaving the field
  const [text, setText] = useState(value);
  useEffect(() => setText(value), [value]);
  const save = () => { if (text !== value && onSave(text) === false) setText(value); };
  return <input aria-label={label} value={text} onChange={(e) => setText(e.target.value)} onBlur={save} onKeyDown={(e) => { if (e.key === "Enter") save(); }} {...rest} />;
}

function Size({ label, value, common, onSave }) {  // a common value, or another one that is typed
  const [other, setOther] = useState(false);
  return <div><label>{label}<select aria-label={label} value={other ? "" : value} onChange={(e) => { setOther(!e.target.value); if (e.target.value) onSave(+e.target.value); }}>
    {[...new Set([...common, value])].sort((a, b) => a - b).map((v) => <option key={v}>{v}</option>)}<option value="">other...</option></select></label>
    {other && <Field label={`other ${label}`} value={String(value)} inputMode="numeric" onSave={(t) => { const typed = g.shape(t); if (typed?.length !== 1) return false; onSave(typed[0]); setOther(false); }} />}</div>;
}

function Palette({ doc, nodes, models, modules, edit, show }) {
  const [q, setQ] = useState("");
  const words = q.toLowerCase().split(/\s+/).filter(Boolean), has = (...t) => words.every((w) => t.join(" ").toLowerCase().includes(w));
  const typed = /^(\S+\/\S+@\S+|file:\/\/\S+)$/.test(q.trim()) && !models.some((m) => m.name === q.trim());
  const foundModules = modules.filter((m) => has(m.name, m.doc || ""));
  const foundModels = models.filter((m) => has(m.name, m.task || "")), foundNodes = nodes.filter((n) => has(n.type, n.doc));
  const add = (fn, what) => { show(fn(structuredClone(doc), what)); edit((d) => { fn(d, what); }); };
  return <div className="dz-col">
    <input aria-label="search models and nodes" placeholder="search, or org/name@v1" value={q} onChange={(e) => setQ(e.target.value)} />
    <details key={"models" + !!words.length} open={!!words.length}><summary>models ({foundModels.length})</summary><div className="dz-list">
      {typed && <button onClick={() => add(g.addModel, q.trim())}>+ {q.trim()}</button>}
      {foundModels.slice(0, 40).map((m) => <button key={m.name} title={m.task} onClick={() => add(g.addModel, m.name)}>{m.name}</button>)}
      {foundModels.length > 40 && <span className="muted">40 of {foundModels.length} shown: search for the others</span>}
    </div></details>
    {modules.length > 0 && <details key={"modules" + !!words.length} open={!!words.length}><summary>my modules ({foundModules.length})</summary>
      <div className="dz-list">{foundModules.map((m) => <button key={m.name} title={m.error || m.doc} disabled={!!m.error} onClick={() => add(g.addModule, m.source)}>{m.name} v{m.versions.at(-1)}</button>)}</div></details>}
    {g.groups(foundNodes).map(([group, found]) => <details key={group + !!words.length} open={!!words.length}><summary>{group} ({found.length})</summary>
      <div className="dz-list">{found.map((n) => <button key={n.type} title={n.doc} onClick={() => add(g.addNode, n.type)}>{n.type.replace(/^torch\.nn\./, "")}</button>)}</div></details>)}
  </div>;
}

function Bindings({ box, drawn, edit }) {  // the links of a node by keyboard
  const sources = Object.values(drawn.by).filter((b) => b.id !== box.id).flatMap((b) => Object.entries(b.outputs).filter(([, p]) => !p.missing).map(([k]) => g.join(b.id, k)));
  const now = Object.fromEntries(drawn.edges.filter((e) => e.to === box.id).map((e) => [e.toPort, g.join(e.from, e.fromPort)]));
  return Object.entries(box.inputs).map(([k, p]) => <label key={k} title={p.type}>{k}{p.optional ? " (optional)" : ""}
    <select aria-label={`input ${k}`} value={now[k] || ""} onChange={(e) => edit((doc) => { if (e.target.value) g.connect(doc, ...g.cut(e.target.value), box.id, k); else g.disconnect(doc, box.id, k); })}>
      <option value="">not linked</option>
      {[...new Set([...(now[k] ? [now[k]] : []), ...sources])].map((s) => <option key={s}>{s}</option>)}
    </select></label>);
}

const settingsOf = (file) => Object.entries(file.defaults).map(([name, value]) => ({ name, type: "", required: false, default: value }));
function Args({ name, spec, args, edit }) {
  const known = args || Object.keys(spec.args || {}).map((k) => ({ name: k, type: "", required: false, default: null }));
  if (!known.length) return null;
  const save = (k) => (text) => edit((doc) => {
    const to = (doc.nodes[name].args ??= {});
    if (!text.trim()) delete to[k]; else { try { to[k] = JSON.parse(text); } catch { to[k] = text; } }  // a plain word is a string
    if (!Object.keys(to).length) delete doc.nodes[name].args;
  });
  return <><h2>Arguments</h2>{known.map((a) => <label key={a.name} title={a.type}>{a.name}{a.required ? " (required)" : ""} <span className="muted">{a.type}</span>
    <Field label={a.name} value={spec.args && a.name in spec.args ? JSON.stringify(spec.args[a.name]) : ""} placeholder={a.required ? "" : JSON.stringify(a.default)} onSave={save(a.name)} /></label>)}</>;
}

function Selected({ id, doc, drawn, edit, types, models, modules, files, openModule, inputTypes, dtypes, given, setSize, setSel, say }) {
  const box = drawn.by[id], NAME = /^[A-Za-z_]\w*$/;
  if (id === g.IN) return <><h2>Inputs of the graph</h2>
    {Object.entries(doc.inputs).map(([k, type]) => <div key={k}><div className="dz-row"><code>{k}</code>
      <select aria-label={`type of ${k}`} value={type} onChange={(e) => edit((d) => { d.inputs[k] = e.target.value; })}>{[...new Set([type, ...Object.keys(inputTypes)])].map((t) => <option key={t}>{t}</option>)}</select>
      <button aria-label={`remove ${k}`} onClick={() => edit((d) => g.removeInput(d, k))}>remove</button></div>
      {given[k] && <>
        {inputTypes[type].dims ? inputTypes[type].dims.map((dim, i) => { const [label, common] = g.dimension(type, dim); return typeof dim === "string" && <Size key={dim} label={`${label} of ${k}`} value={given[k].shape[i]} common={common} onSave={(v) => setSize(k, type, { ...given[k], shape: given[k].shape.map((old, j) => (j === i ? v : old)) })} />; })
          : <label>shape of {k}, without the batch<Field label={`shape of ${k}`} value={given[k].shape.join(", ")} placeholder="empty: one value for each item" onSave={(t) => { const shape = g.shape(t); if (!shape) { say(`${t}: write sizes from 1, such as 64, 28, 28`); return false; } setSize(k, type, { ...given[k], shape }); }} /></label>}
        {inputTypes[type].dtype ? <p className="muted">dtype {given[k].dtype}, fixed by the type</p>
          : <label>dtype of {k}<select aria-label={`dtype of ${k}`} value={given[k].dtype} onChange={(e) => setSize(k, type, { ...given[k], dtype: e.target.value })}>{dtypes.map((t) => <option key={t}>{t}</option>)}</select></label>}</>}</div>)}
    <p className="muted">The sizes serve the shapes on the nodes. They stay in this browser and are not written in the graph.</p>
    <Field label="new input" placeholder="name of a new input" value="" key={Object.keys(doc.inputs).length} onSave={(t) => { if (!NAME.test(t) || t in doc.inputs) { say(`${t}: use letters, digits and _, and a new name`); return false; } edit((d) => { d.inputs[t] = "image"; }); }} /></>;
  if (id === g.OUT) return <><h2>Outputs of the graph</h2><p className="muted">Drag an output of a node to "+ new output".</p>
    {Object.entries(doc.outputs).map(([k, ref]) => <div className="dz-row" key={k}><Field label={`name of ${ref}`} value={k} onSave={(t) => { if (!t.trim() || t in doc.outputs) { say(`${t}: give a new name`); return false; } edit((d) => g.renameOutput(d, k, t.trim())); }} /><code title={ref}>{ref}</code>
      <button aria-label={`remove ${k}`} onClick={() => edit((d) => g.disconnect(d, g.OUT, k))}>remove</button></div>)}</>;
  const spec = doc.nodes[id], used = g.moduleOf(spec), file = used && files[spec.source], all = used && (modules.find((m) => m.name === used.name)?.versions || [used.version]);
  const rename = (t) => { if (!NAME.test(t) || t in doc.nodes) { say(`${t}: use letters, digits and _, and a new name`); return false; } edit((d) => g.renameNode(d, id, t), [id, t]); setSel(t); };
  return <><h2>{id}</h2>
    {box.errors.map((e) => <p className="error" key={e}>{e}</p>)}
    {box.note && <p className="error">For inputs of these sizes: {box.note}</p>}
    <label>name<Field label="name" value={id} onSave={rename} /></label>
    {used ? <><p>{file?.doc || "A module"}</p>
      <label>version of {used.name}{all.at(-1) > used.version && <span className="muted"> (v{all.at(-1)} is the latest)</span>}<select aria-label="version" value={used.version} onChange={(e) => edit((d) => { d.nodes[id].source = `module://${used.name}@v${e.target.value}`; })}>{all.map((v) => <option key={v} value={v}>v{v}</option>)}</select></label>
      <button disabled={!file} onClick={() => openModule(file, id)}>Open the module</button></>
    : spec.type === "graph"
      ? <label>model<Field label="model" list="dz-models" value={g.modelOf(doc, spec)} onSave={(t) => edit((d) => g.setModel(d, id, t.trim()))} /><datalist id="dz-models">{models.map((m) => <option key={m.name} value={m.name} />)}</datalist></label>
      : <p><code>{spec.type}</code> <span className="muted">{types[spec.type]?.doc}</span></p>}
    <h2>Inputs</h2><Bindings box={box} drawn={drawn} edit={edit} />
    <Args name={id} spec={spec} args={file ? settingsOf(file) : types[spec.type]?.args} edit={edit} />
    <button onClick={() => { edit((d) => g.removeNode(d, id)); setSel(null); }}>Remove the node</button></>;
}

function useJob(api) {  // start a job and follow it; the last one started wins
  const [job, setJob] = useState(null), [error, setError] = useState(""), asked = useRef(0);
  const reset = useCallback(() => { asked.current++; setJob(null); }, []);
  useEffect(() => () => { asked.current++; }, []);
  const start = async (path, body) => {
    const mine = ++asked.current, current = () => mine === asked.current;
    setError(""); setJob({ state: "sending" });
    try {
      let j = await api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(await body()) });
      while (current()) {
        setJob(j);
        if (j.state !== "queued" && j.state !== "running") return;
        await new Promise((r) => setTimeout(r, 1500));
        j = await api("jobs/" + encodeURIComponent(j.id));
      }
    } catch (e) { if (current()) { setJob(null); setError(e.message); } }
  };
  return { job, error, start, reset, active: !!job && ["sending", "queued", "running"].includes(job.state) };
}

function JobState({ job, error, wait }) {
  return <>{error && <p className="error">{error}</p>}
    {job && <p>{job.state} {job.id && <a href={"#jobs/" + job.id}>job {job.id}</a>}{job.state === "queued" && <span className="muted"> jobs run one at a time{wait}</span>}</p>}
    {job?.error && <p className="error">{[job.error, ...(job.problems || [])].join("; ")}</p>}</>;
}

function Run({ api, doc, ready }) {
  const [file, setFile] = useState(null), [url, setUrl] = useState(null), { job, error, start, reset, active } = useJob(api);
  useEffect(() => { if (!file) return setUrl(null); const u = URL.createObjectURL(file); setUrl(u); return () => URL.revokeObjectURL(u); }, [file]);
  const body = async () => {
    const bytes = await new Promise((ok, no) => { const r = new FileReader(); r.onload = () => ok(r.result); r.onerror = () => no(r.error); r.readAsDataURL(file); });
    return { document: doc, image: bytes.slice(bytes.indexOf(",") + 1) };
  };
  const end = job?.result;
  return <><h2>Run on an image</h2>
    <input type="file" accept="image/*" aria-label="image" onChange={(e) => { setFile(e.target.files[0] || null); reset(); }} />
    {url && <img className="dz-preview" src={url} alt="the image to run on" />}
    <button disabled={!file || !ready || active} onClick={() => start("design/run", body)}>Run</button>
    {!ready && <span className="muted"> the graph has problems</span>}
    <JobState job={job} error={error} wait="; the first run downloads the models" />
    {end && <><p className="muted">image {end.size[1]} x {end.size[0]}, on {end.device}</p>
      {Object.entries(end.outputs).map(([k, v]) => <div key={k}><b>{k}</b><pre>{JSON.stringify(v)}</pre></div>)}</>}</>;
}

const LOSS = { "multilabel.labels": "bce", "text.labels": "ctc", "age.real": "l1" };  // by the type of the target
function Train({ api, doc, drawn, ready }) {
  const [data, setData] = useState(null), [said, say] = useState(""), { job, error, start, active } = useJob(api);
  const [form, setForm] = useState({ epochs: "10", batch_size: "32", lr: "0.001", optimizer: "adamw", resize: "224, 224", precision: "no" });
  const load = () => { if (!data) api("datasets").then((all) => setData(all.filter((d) => d.local.length)), (e) => say(e.message)); };
  const scores = drawn.edges.length ? Object.values(drawn.by).filter((b) => b.id !== g.IN && b.id !== g.OUT).flatMap((b) => Object.keys(b.outputs).map((k) => g.join(b.id, k))) : [];
  const card = data?.find((d) => d.name === form.dataset) || data?.[0], pick = (value, from) => (from.includes(value) ? value : from[0] || "");
  const target = pick(form.target, Object.keys(card?.layers || {})), split = pick(form.split, [...(card?.local || [])].sort((a, b) => /^train/.test(b) - /^train/.test(a)));
  const now = { ...form, dataset: card?.name, split, target, val: (card?.local || []).includes(form.val) ? form.val : "", loss: form.loss || LOSS[card?.layers[target]] || "cross_entropy", logits: pick(form.logits, [...scores.filter((s) => s.endsWith(":logits")), ...scores]) };
  const set = (k) => (e) => setForm((f) => ({ ...f, [k]: e.target.value, ...(k === "dataset" ? { split: "", val: "", target: "", loss: "" } : k === "target" ? { loss: "" } : {}) }));
  const choose = (k, label, from) => <label>{label}<select aria-label={label} value={now[k]} onChange={set(k)}>{from.map((v) => <option key={v} value={v}>{v || "none"}</option>)}</select></label>;
  const write = (k, label, more) => <label>{label}<input aria-label={label} value={form[k]} onChange={set(k)} {...more} /></label>;
  return <details onToggle={(e) => { if (e.target.open) load(); }}><summary>Train</summary>
    {said && <p className="error">{said}</p>}
    {data && !data.length && <p className="muted">No dataset is found on this machine: run tysirai data scan on its folder.</p>}
    {card && <>
      {choose("dataset", "dataset", data.map((d) => d.name))}{choose("split", "training split", card.local)}{choose("val", "validation split", ["", ...card.local])}
      {choose("target", "target", Object.keys(card.layers))}{choose("loss", "loss", ["cross_entropy", "bce", "l1", "mse", "ctc"])}{choose("logits", "output that the loss reads", scores)}
      {write("resize", "height and width of the images (empty: as they are)")}{write("epochs", "epochs", { inputMode: "numeric" })}{write("batch_size", "batch size", { inputMode: "numeric" })}
      {choose("optimizer", "optimizer", ["adamw", "adam", "sgd", "adadelta"])}{write("lr", "learning rate", { inputMode: "decimal" })}
      {choose("precision", "precision (fp16 and bf16: mixed)", ["no", "fp16", "bf16"])}
      <p className="muted">The weights start from random values.</p>
      <button disabled={!ready || active || !now.logits} onClick={() => start("design/train", () => ({ document: doc, recipe: g.recipe(now) }))}>Start training</button>
      {!ready && <span className="muted"> the graph has problems</span>}
    </>}
    <JobState job={job} error={error} wait="" />
    {active && job.log?.length > 0 && <pre>{job.log.slice(-3).join("\n")}</pre>}
    {job?.args?.recipe && <p className="muted">Recipe: <code>{job.args.recipe}</code></p>}
    {job?.result && <p>The trained model is <code>file://{job.result}</code>. Search this name to add it to a stack.</p>}
  </details>;
}

// save nodes as a module; while a module is edited, all of the canvas is the module
function SaveModule({ api, doc, drawn, files, inputTypes, picked, setPicked, editing, onSaved }) {
  const file = editing && files[editing.source], [name, setName] = useState(editing?.name || ""), [about, setAbout] = useState(file?.doc || "");
  const [names, setNames] = useState(() => Object.fromEntries(Object.entries(file?.settings || {}).flatMap(([k, refs]) => refs.map((r) => [r, k]))));
  const [error, setError] = useState(""), [busy, setBusy] = useState(false), [open, setOpen] = useState(false);
  useEffect(() => { if (picked.length > 1) setOpen(true); }, [picked]);  // nodes selected on the canvas open the form
  const chosen = Object.keys(doc.nodes).filter((n) => editing || picked.includes(n));
  const values = {};  // what can be a setting: the arguments that are set, and the settings of the modules inside
  for (const n of chosen) for (const [k, v] of Object.entries({ ...files[doc.nodes[n].source]?.defaults, ...doc.nodes[n].args })) values[`${n}.${k}`] = v;
  const save = async () => {
    setError(""); setBusy(true);
    try {
      const made = editing ? { graph: structuredClone(doc) } : g.extract(doc, chosen, drawn.by, Object.keys(inputTypes));
      const settings = g.bySetting(Object.fromEntries(Object.entries(names).filter(([ref]) => ref in values)));
      for (const ref of Object.values(settings).flat()) { const [n, k] = ref.split("."); (made.graph.nodes[n].args ??= {})[k] = values[ref]; }
      const saved = await api("modules", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name: name.trim(), doc: about.trim(), graph: made.graph, settings }) });
      onSaved(saved, chosen, made); if (!editing) { setName(""); setAbout(""); setNames({}); }
    } catch (e) { setError(e.message); }
    setBusy(false);
  };
  const form = <>
    {!editing && <><p className="muted">Shift and drag on the canvas to select nodes, or choose them here.</p>
      {Object.keys(doc.nodes).map((n) => <label className="dz-check" key={n}><input type="checkbox" checked={picked.includes(n)} onChange={(e) => setPicked((p) => (e.target.checked ? [...p, n] : p.filter((k) => k !== n)))} /> {n}</label>)}
      <label>name of the module<input aria-label="name of the module" placeholder="lowercase letters, digits, - and _" value={name} onChange={(e) => setName(e.target.value)} /></label></>}
    <label>what it does<input aria-label="what it does" value={about} onChange={(e) => setAbout(e.target.value)} /></label>
    {Object.keys(values).length > 0 && <><p className="muted">Settings: name the arguments that each use can change. One name on several arguments sets them together.</p>
      {Object.entries(values).map(([ref, v]) => <label className="dz-row" key={ref}><code>{ref} = {JSON.stringify(v)}</code><input aria-label={`setting of ${ref}`} placeholder="fixed" value={names[ref] || ""} onChange={(e) => setNames((s) => ({ ...s, [ref]: e.target.value }))} /></label>)}</>}
    <button disabled={busy || !chosen.length || !name.trim()} onClick={save}>{editing ? "Save as the next version" : "Save the module"}</button>
    {error && <p className="error">{error}</p>}</>;
  return editing ? <><h2>Module {editing.name}</h2>{form}</> : <details open={open} onToggle={(e) => setOpen(e.target.open)}><summary>Save as a module</summary>{form}</details>;
}

// --- the tab --------------------------------------------------------------------------------
const view = ({ doc, pos, tidy, sizes, editing }) => ({ doc, pos, tidy, sizes, editing });  // what Undo and the way back restore
const before = (s) => [...s.past.slice(-49), view(s)];
function Design({ api }) {
  // tidy: the last arrangement, { pos, routes }; a link keeps its route while its ends stay there
  const [state, setState] = useState(() => ({ ...(saved() || { doc: EMPTY, pos: {}, tidy: null, sizes: {}, editing: null }), past: [] }));
  const { doc, pos, tidy, sizes, editing } = state;  // sizes: those chosen for the inputs; editing: the module on the canvas, and the design to go back to
  const [report, setReport] = useState({ valid: null, errors: [], nodes: {}, checking: true });
  const [lists, setLists] = useState({ nodes: [], inputs: {}, dtypes: [], models: null, modules: [] }), [files, setFiles] = useState({}), [picked, setPicked] = useState([]), [sel, setSel] = useState(null), [said, say] = useState("");
  const [nodes, setNodes, onNodesChange] = useNodesState([]), [edges, setEdges, onEdgesChange] = useEdgesState([]);
  const { fitBounds } = useReactFlow(), file = useRef(null);

  // `names` keeps the place of a renamed node
  const edit = useCallback((change, names) => { say(""); setState((s) => {
    const doc = structuredClone(s.doc); change(doc);
    const pos = names ? Object.fromEntries(Object.entries(s.pos).map(([k, v]) => [k === names[0] ? names[1] : k, v])) : s.pos;
    return { ...s, doc, pos, past: before(s) };
  }); }, []);
  const open = (doc) => { say(""); setSel(null); setPicked([]); setState((s) => ({ ...s, doc, pos: {}, tidy: null, sizes: {}, editing: null, past: before(s) })); };
  const openModule = (file, id) => { say(""); setSel(null); setPicked([]); setState((s) => ({ ...s, doc: file.graph, pos: {}, tidy: null, sizes: g.sizesAt(s.doc, id, drawn.by, file.graph.inputs), editing: { name: file.name, source: file.source, back: view(s) }, past: before(s) })); };
  const leave = () => { say(""); setSel(null); setState((s) => ({ ...s, ...s.editing.back, past: before(s) })); };
  const saved_ = (file, names, made) => {
    setFiles((f) => ({ ...f, [file.source]: file })); listModules();
    if (editing) { leave(); say(`${file.name} v${file.version} is saved; a node keeps its version until you change it`); return; }
    const fresh = structuredClone(doc), name = g.replace(fresh, names, made, file.source);
    edit((d) => { g.replace(d, names, made, file.source); }); setPicked([]); setSel(name);
  };

  const listModules = useCallback(() => api("modules").then((modules) => setLists((l) => ({ ...l, modules })), (e) => say(e.message)), [api]);
  useEffect(() => {
    listModules();
    api("nodes").then((r) => setLists((l) => ({ ...l, ...r })), (e) => say(e.message));
    api("search?kind=model").then((models) => setLists((l) => ({ ...l, models })), (e) => say(e.message));
  }, [api, listModules]);
  useEffect(() => {  // the files of the modules that the design uses
    for (const spec of Object.values(doc.nodes)) {
      const used = g.moduleOf(spec);
      if (used && !(spec.source in files)) { setFiles((f) => ({ ...f, [spec.source]: null })); api(`modules/${used.name}/${used.version}`).then((file) => setFiles((f) => ({ ...f, [spec.source]: file })), () => { /* the check of the graph says it */ }); }
    }
  }, [api, doc, files]);
  const take = useCallback(({ nodes: all }) => { const ids = all.map((n) => n.id).filter((id) => id !== g.IN && id !== g.OUT); if (ids.length > 1) setPicked(ids); }, []);
  useEffect(() => { try { localStorage.setItem(KEEP, JSON.stringify({ doc, pos, tidy, sizes, editing })); } catch { /* no storage: the design lives with the page */ } }, [doc, pos, tidy, sizes, editing]);
  const given = useMemo(() => g.given(doc, sizes, lists.inputs), [doc, sizes, lists.inputs]);
  const setSize = useCallback((name, type, { shape, dtype }) => setState((s) => ({ ...s, sizes: { ...s.sizes, [name]: { type, shape, dtype } }, past: before(s) })), []);
  useEffect(() => {  // the last change wins
    let current = true;
    setReport((r) => ({ ...r, checking: true }));
    const wait = setTimeout(() => api("design", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ document: doc, inputs: given, part: !!editing }) }).then(
      (r) => { if (current) setReport({ ...r, of: doc, given }); },
      (e) => { if (current) setReport((r) => ({ ...r, valid: null, errors: [e.message], checking: false, of: doc, given })); }), 250);
    return () => { current = false; clearTimeout(wait); };
  }, [api, doc, given, editing]);

  const empty = !Object.keys(doc.nodes).length, errors = useMemo(() => (empty ? {} : g.byBox(report.errors, doc)), [report.errors, doc, empty]);
  const drawn = useMemo(() => boxes(doc, report.nodes, errors, given), [doc, report.nodes, errors, given]);
  const fit = useCallback((pos) => {  // by the known sizes: the nodes may not be on the page yet
    const all = Object.values(drawn.by).filter((b) => pos[b.id]).map((b) => ({ ...pos[b.id], h: b.h }));
    const x = Math.min(...all.map((b) => b.x)), y = Math.min(...all.map((b) => b.y));
    const width = Math.max(...all.map((b) => b.x + W)) - x, height = Math.max(...all.map((b) => b.y + b.h)) - y;
    fitBounds({ x: x - 20, y: y - 20, width: Math.max(width, 900) + 40, height: Math.max(height, 300) + 40 }, { padding: 0 });
  }, [drawn, fitBounds]);
  const layout = useCallback(() => { const t = arrange(drawn); setState((s) => ({ ...s, pos: t.pos, tidy: t })); fit(t.pos); }, [drawn, fit]);
  // a design just opened has no places: arrange it when its ports are known
  const shown = useRef(false);
  useEffect(() => {
    if (report.of !== doc) return;
    if (!(g.IN in pos)) layout(); else if (!shown.current) fit(pos);  // a design kept from before
    shown.current = true;
  }, [pos, report, doc, layout, fit]);

  useEffect(() => {
    const low = Math.max(0, ...Object.values(drawn.by).filter((b) => pos[b.id]).map((b) => pos[b.id].y + b.h)) + 30;
    let i = 0;
    const waiting = g.IN in pos ? Object.keys(drawn.by).filter((id) => !pos[id]) : [];
    if (waiting.length) {  // a new node goes below the others, and the view shows it
      const all = { ...pos, ...Object.fromEntries(waiting.map((id) => [id, { x: pos[g.IN].x + 260 * i++, y: low }])) };
      setState((s) => ({ ...s, pos: { ...all, ...s.pos } })); fit(all);
      return;
    }
    setNodes((old) => Object.values(drawn.by).map((b) => ({ ...old.find((o) => o.id === b.id), id: b.id, type: "box", data: b, deletable: b.id !== g.IN && b.id !== g.OUT, selected: b.id === sel, position: pos[b.id] || { x: 0, y: 0 } })));
    const still = (id) => tidy && pos[id] && tidy.pos[id] && pos[id].x === tidy.pos[id].x && pos[id].y === tidy.pos[id].y;
    setEdges((old) => drawn.edges.map((e) => ({ id: e.id, type: "link", source: e.from, sourceHandle: e.fromPort, target: e.to, targetHandle: e.toPort, selected: !!old.find((o) => o.id === e.id)?.selected, data: { route: still(e.from) && still(e.to) ? tidy.routes[e.id] : null } })));
  }, [drawn, pos, tidy, sel, fit, setNodes, setEdges]);

  const load = async (f) => {
    if (!f) return;
    try { const d = JSON.parse(await f.text()), why = g.problem(d); if (why) throw new Error(why); open(d); } catch (e) { say(`${f.name}: ${e.message}`); }
  };
  const download = (what) => {
    const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([JSON.stringify(what, null, 2) + "\n"], { type: "application/json" }));
    a.download = "graph.json"; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };
  const types = useMemo(() => Object.fromEntries(lists.nodes.map((n) => [n.type, n])), [lists.nodes]);
  const fresh = report.of === doc && report.given === given, state_ = empty ? "empty: add a model or a node" : !fresh ? "checking..." : report.valid ? "valid" : report.valid === null ? "cannot be checked" : `${report.errors.length} problem${report.errors.length > 1 ? "s" : ""}`;
  const chosen = sel && drawn.by[sel] ? sel : null;
  return <>
    <div className="bar">
      <button onClick={() => open(structuredClone(EMPTY))}>New</button>
      <button onClick={() => open(structuredClone(example))}>Face and age example</button>
      <button onClick={() => open(structuredClone(classifier))}>New model example</button>
      <button onClick={() => file.current.click()}>Open a file</button>
      <input ref={file} type="file" accept=".json,application/json" hidden onChange={(e) => { load(e.target.files[0]); e.target.value = ""; }} />
      <button onClick={() => download(doc)} disabled={empty}>Download</button>
      {fresh && report.flat && !editing && <button title="The graph without its modules, for another machine" onClick={() => download(report.flat)}>Download without modules</button>}
      <button disabled={!state.past.length} onClick={() => { say(""); setState((s) => ({ ...s, ...s.past.at(-1), past: s.past.slice(0, -1) })); }}>Undo</button>
      <button onClick={layout}>Arrange</button>
      <span role="status" className={"tag" + (empty || !fresh ? "" : report.valid ? " ok" : " no")}>{state_}</span>
      {editing && <><span className="tag">module {editing.name}</span><button onClick={leave}>Back to the design</button></>}
      {said && <span className="muted">{said}</span>}
    </div>
    <div className="dz">
      <Palette doc={doc} nodes={lists.nodes} models={lists.models || []} modules={lists.modules} edit={edit} show={setSel} />
      <div className="dz-canvas">
        <ReactFlow nodes={nodes} edges={edges} nodeTypes={nodeTypes} edgeTypes={edgeTypes} minZoom={0.2} onNodesChange={onNodesChange} onSelectionChange={take} onEdgesChange={onEdgesChange}
          deleteKeyCode={["Backspace", "Delete"]} onKeyDown={(e) => {  // a node that has the focus opens as on a click
            if (e.target.classList.contains("react-flow__node") && ["Enter", " ", "Escape"].includes(e.key)) setSel(e.key === "Escape" ? null : e.target.dataset.id); }}
          onNodeClick={(_, n) => setSel(n.id)} onPaneClick={() => setSel(null)} onNodeDragStop={(_, n) => setState((s) => ({ ...s, pos: { ...s.pos, [n.id]: n.position } }))}
          onConnect={(c) => edit((d) => g.connect(d, c.source, c.sourceHandle, c.target, c.targetHandle))}
          onDelete={({ nodes: gone, edges: cut }) => edit((d) => { for (const n of gone) g.removeNode(d, n.id); for (const e of cut) g.disconnect(d, ...JSON.parse(e.id)); })}>
          <Controls showInteractive={false} />
        </ReactFlow>
      </div>
      <div className="dz-col">
        {chosen ? <Selected key={chosen} id={chosen} doc={doc} drawn={drawn} edit={edit} types={types} models={lists.models || []} modules={lists.modules} files={files} openModule={openModule} inputTypes={lists.inputs} dtypes={lists.dtypes} given={given} setSize={setSize} setSel={setSel} say={say} /> : <p className="muted">Select a node to see its settings.</p>}
        {(errors[""] || []).map((e) => <p className="error" key={e}>{e}</p>)}
        {(!editing || files[editing.source]) && <SaveModule key={editing?.source || ""} api={api} doc={doc} drawn={drawn} files={files} inputTypes={lists.inputs} picked={picked} setPicked={setPicked} editing={editing} onSaved={saved_} />}
        {!editing && <><Run api={api} doc={doc} ready={fresh && report.valid === true} />
        <Train api={api} doc={doc} drawn={drawn} ready={fresh && report.valid === true} /></>}
      </div>
    </div></>;
}

export function mount(element, api) {
  const root = createRoot(element);
  root.render(<ReactFlowProvider><Design api={api} /></ReactFlowProvider>);
  return () => root.unmount();
}
