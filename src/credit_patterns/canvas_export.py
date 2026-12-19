"""Generate JSON Canvas 1.0 (`docs/architecture.canvas`) and interactive HTML Canvas (`docs/canvas.html`).

Uses Python's `ast` module on `src/credit_patterns/*.py` so every node, metric, function list,
and dependency edge reflects the real codebase with zero manual drift.

Usage:
    uv run python -m credit_patterns.canvas_export
"""

from __future__ import annotations

import ast
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .config import PROJECT_ROOT

SRC_PACKAGE_DIR = PROJECT_ROOT / "src" / "credit_patterns"
DEFAULT_JSON_CANVAS = PROJECT_ROOT / "docs" / "architecture.canvas"
DEFAULT_HTML_CANVAS = PROJECT_ROOT / "docs" / "canvas.html"

# Visual layer metadata: (group_label, hex_color, json_canvas_color_code, column_index)
LAYER_META: dict[str, tuple[str, str, str, int]] = {
    "config": ("Core & Contracts", "#38bdf8", "5", 0),
    "data": ("Data & Reproducibility", "#38bdf8", "5", 0),
    "features": ("Data & Reproducibility", "#0ea5e9", "5", 0),
    "feature_store": ("Phase 4 · Enterprise MLOps", "#10b981", "4", 1),
    "modeling": ("Modeling & 3-Way Triage", "#a78bfa", "6", 1),
    "governance": ("Governance & Responsible AI", "#f59e0b", "3", 2),
    "registry": ("Phase 4 · Enterprise MLOps", "#10b981", "4", 2),
    "api": ("Serving & Observability", "#f43f5e", "1", 3),
    "cli": ("Serving & Observability", "#fb7185", "1", 3),
    "dashboard": ("Analytics & Showcase", "#2dd4bf", "5", 4),
    "math_stats_report": ("Analytics & Showcase", "#c084fc", "6", 4),
    "media": ("Analytics & Showcase", "#f472b6", "1", 4),
    "canvas_export": ("Analytics & Showcase", "#34d399", "4", 4),
}


@dataclass(frozen=True)
class ModuleNode:
    id: str
    label: str
    layer: str
    color: str
    canvas_color: str
    x: int
    y: int
    width: int
    height: int
    loc: int
    functions: list[str]
    classes: list[str]
    doc: str
    imports: list[str]


def _extract_internal_imports(tree: ast.AST, known_modules: set[str]) -> list[str]:
    deps: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level >= 1 and node.module:
            base = node.module.split(".")[0]
            if base in known_modules:
                deps.add(base)
    return sorted(deps)


def inspect_package(
    pkg_dir: Path = SRC_PACKAGE_DIR,
) -> tuple[list[ModuleNode], list[dict[str, str]]]:
    """Parse package modules via AST and return positioned nodes plus directed import edges."""
    py_files = sorted(p for p in pkg_dir.glob("*.py") if p.name != "__init__.py")
    known = {p.stem for p in py_files}
    col_counts: dict[int, int] = {}
    nodes: list[ModuleNode] = []
    edges: list[dict[str, str]] = []

    for path in py_files:
        name = path.stem
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        doc = (ast.get_docstring(tree) or "Module in credit_patterns.").splitlines()[0].strip()
        funcs = [
            n.name
            for n in tree.body
            if isinstance(n, ast.FunctionDef) and not n.name.startswith("_")
        ]
        classes = [
            n.name for n in tree.body if isinstance(n, ast.ClassDef) and not n.name.startswith("_")
        ]
        deps = [d for d in _extract_internal_imports(tree, known) if d != name]

        layer, color, cc, col = LAYER_META.get(name, ("Other", "#94a3b8", "2", 3))
        row = col_counts.get(col, 0)
        col_counts[col] = row + 1

        width, height = 270, 132
        x = 60 + col * 330
        y = 80 + row * 195
        nodes.append(
            ModuleNode(
                id=name,
                label=f"{name}.py",
                layer=layer,
                color=color,
                canvas_color=cc,
                x=x,
                y=y,
                width=width,
                height=height,
                loc=len(source.splitlines()),
                functions=funcs,
                classes=classes,
                doc=doc,
                imports=deps,
            )
        )
        for dep in deps:
            edges.append({"id": f"e_{dep}_to_{name}", "from": dep, "to": name})
    return nodes, edges


def build_json_canvas(nodes: list[ModuleNode], edges: list[dict[str, str]]) -> dict:
    """Serialize architecture graph using JSON Canvas Spec 1.0 (Obsidian compatible)."""
    jc_nodes = []
    for n in nodes:
        summary_fns = ", ".join(n.functions[:4])
        if len(n.functions) > 4:
            summary_fns += f" (+{len(n.functions) - 4})"
        body = f"**{n.label}** · `{n.layer}` ({n.loc} LOC)\n\n{n.doc}"
        if summary_fns:
            body += f"\n\n*API:* `{summary_fns}`"
        jc_nodes.append(
            {
                "id": n.id,
                "type": "text",
                "x": n.x,
                "y": n.y,
                "width": n.width,
                "height": n.height,
                "color": n.canvas_color,
                "text": body,
            }
        )

    jc_edges = [
        {
            "id": e["id"],
            "fromNode": e["from"],
            "fromSide": "right",
            "toNode": e["to"],
            "toSide": "left",
        }
        for e in edges
    ]
    return {"nodes": jc_nodes, "edges": jc_edges}


def build_html_canvas(nodes: list[ModuleNode], edges: list[dict[str, str]]) -> str:
    """Build a self-contained interactive HTML Canvas (pan/zoom, drag, hover highlight, inspector)."""
    payload = json.dumps(
        {"nodes": [asdict(n) for n in nodes], "edges": edges},
        ensure_ascii=False,
    )
    return f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Interactive Architecture Canvas — ML Design Patterns Credit Risk</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: #0b1120;
    color: #e2e8f0;
    overflow: hidden;
    height: 100vh;
    display: flex;
    flex-direction: column;
  }}
  header {{
    height: 56px;
    background: #0f172a;
    border-bottom: 1px solid #1e293b;
    padding: 0 20px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    z-index: 20;
  }}
  header h1 {{ font-size: 16px; font-weight: 700; color: #f8fafc; }}
  header .sub {{ font-size: 12px; color: #94a3b8; margin-left: 12px; }}
  .controls button {{
    background: #1e293b; color: #e2e8f0; border: 1px solid #334155;
    padding: 6px 12px; border-radius: 6px; cursor: pointer; font-size: 12px; margin-left: 6px;
  }}
  .controls button:hover {{ background: #334155; }}
  main {{ flex: 1; display: flex; position: relative; overflow: hidden; }}
  #viewport {{
    flex: 1;
    position: relative;
    cursor: grab;
    background-image: radial-gradient(#1e293b 1px, transparent 1px);
    background-size: 24px 24px;
  }}
  #viewport:active {{ cursor: grabbing; }}
  #stage {{ position: absolute; top: 0; left: 0; transform-origin: 0 0; }}
  svg#edges {{ position: absolute; top: 0; left: 0; width: 2200px; height: 1200px; pointer-events: none; }}
  .edge {{ fill: none; stroke: #475569; stroke-width: 1.8; opacity: 0.55; transition: all 0.15s; }}
  .edge.active {{ stroke: #38bdf8; stroke-width: 3; opacity: 1; }}
  .edge.dim {{ opacity: 0.12; }}
  .node {{
    position: absolute;
    background: #111827;
    border: 1.5px solid #334155;
    border-radius: 12px;
    padding: 12px 14px;
    cursor: pointer;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
    transition: border-color 0.15s, opacity 0.15s, box-shadow 0.15s;
    user-select: none;
  }}
  .node:hover, .node.selected {{
    border-color: #38bdf8;
    box-shadow: 0 0 0 2px rgba(56, 189, 248, 0.25), 0 12px 30px rgba(0, 0, 0, 0.5);
  }}
  .node.dim {{ opacity: 0.25; }}
  .node .bar {{ height: 4px; width: 48px; border-radius: 4px; margin-bottom: 8px; }}
  .node .title {{ font-size: 14px; font-weight: 700; color: #f8fafc; }}
  .node .layer {{ font-size: 11px; color: #94a3b8; margin-top: 2px; }}
  .node .meta {{ font-size: 11px; color: #cbd5e1; margin-top: 8px; display: flex; justify-content: space-between; }}
  .node .doc {{ font-size: 11px; color: #94a3b8; margin-top: 6px; line-height: 1.3; max-height: 30px; overflow: hidden; }}
  aside {{
    width: 320px;
    background: #0f172a;
    border-left: 1px solid #1e293b;
    padding: 18px;
    overflow-y: auto;
    z-index: 15;
  }}
  aside h2 {{ font-size: 15px; color: #38bdf8; margin-bottom: 6px; }}
  aside .pill {{
    display: inline-block; font-size: 11px; padding: 3px 8px; border-radius: 999px;
    background: #1e293b; color: #cbd5e1; margin-bottom: 12px;
  }}
  aside p {{ font-size: 12.5px; color: #cbd5e1; line-height: 1.5; margin-bottom: 14px; }}
  aside h3 {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: #64748b; margin: 12px 0 6px; }}
  aside ul {{ list-style: none; font-size: 12px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  aside li {{ padding: 4px 8px; background: #111827; border: 1px solid #1e293b; border-radius: 6px; margin-bottom: 4px; color: #e2e8f0; }}
</style>
</head>
<body>
<header>
  <div style="display:flex;align-items:baseline;">
    <h1>Interactive Architecture Canvas</h1>
    <span class="sub">credit_patterns · AST-generated · drag nodes, pan &amp; zoom</span>
  </div>
  <div class="controls">
    <button onclick="zoomBy(1.15)">Zoom +</button>
    <button onclick="zoomBy(0.87)">Zoom -</button>
    <button onclick="resetView()">Reset View</button>
  </div>
</header>
<main>
  <div id="viewport">
    <div id="stage">
      <svg id="edges">
        <defs>
          <marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="3.5" orient="auto">
            <polygon points="0 0, 8 3.5, 0 7" fill="#64748b" />
          </marker>
          <marker id="arrow-active" markerWidth="8" markerHeight="8" refX="7" refY="3.5" orient="auto">
            <polygon points="0 0, 8 3.5, 0 7" fill="#38bdf8" />
          </marker>
        </defs>
      </svg>
      <div id="nodes"></div>
    </div>
  </div>
  <aside id="inspector">
    <h2>Selecciona un módulo</h2>
    <span class="pill">AST Live Map</span>
    <p>Haz clic en cualquier nodo para inspeccionar su propósito, funciones públicas, clases y dependencias internas. Arrastra los nodos para reorganizar el canvas.</p>
  </aside>
</main>
<script>
const GRAPH = {payload};
const stage = document.getElementById("stage");
const viewport = document.getElementById("viewport");
const edgesSvg = document.getElementById("edges");
const nodesEl = document.getElementById("nodes");
const inspector = document.getElementById("inspector");

let scale = 0.80, tx = 20, ty = 20;
let selectedId = null;
const nodeMap = new Map(GRAPH.nodes.map(n => [n.id, n]));

function applyTransform() {{
  stage.style.transform = `translate(${{tx}}px, ${{ty}}px) scale(${{scale}})`;
}}
function resetView() {{ scale = 0.80; tx = 20; ty = 20; applyTransform(); }}
function zoomBy(f) {{ scale = Math.min(2.0, Math.max(0.35, scale * f)); applyTransform(); }}

function renderEdges() {{
  edgesSvg.querySelectorAll("path.edge").forEach(p => p.remove());
  for (const e of GRAPH.edges) {{
    const a = nodeMap.get(e.from), b = nodeMap.get(e.to);
    if (!a || !b) continue;
    const x1 = a.x + a.width, y1 = a.y + a.height / 2;
    const x2 = b.x, y2 = b.y + b.height / 2;
    const dx = Math.max(60, Math.abs(x2 - x1) * 0.45);
    const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
    path.setAttribute("d", `M ${{x1}} ${{y1}} C ${{x1 + dx}} ${{y1}}, ${{x2 - dx}} ${{y2}}, ${{x2}} ${{y2}}`);
    path.setAttribute("class", "edge");
    const connected = selectedId && (e.from === selectedId || e.to === selectedId);
    if (selectedId) {{
      path.classList.add(connected ? "active" : "dim");
      path.setAttribute("marker-end", connected ? "url(#arrow-active)" : "url(#arrow)");
    }} else {{
      path.setAttribute("marker-end", "url(#arrow)");
    }}
    edgesSvg.appendChild(path);
  }}
}}

function showInspector(n) {{
  const inDeps = GRAPH.edges.filter(e => e.to === n.id).map(e => e.from + ".py");
  const outDeps = GRAPH.edges.filter(e => e.from === n.id).map(e => e.to + ".py");
  inspector.innerHTML = `
    <h2 style="color:${{n.color}}">${{n.label}}</h2>
    <span class="pill">${{n.layer}} · ${{n.loc}} LOC</span>
    <p>${{n.doc}}</p>
    <h3>Funciones Públicas (${{n.functions.length}})</h3>
    <ul>${{n.functions.map(f => `<li>${{f}}()</li>`).join("") || "<li>—</li>"}}</ul>
    <h3>Clases (${{n.classes.length}})</h3>
    <ul>${{n.classes.map(c => `<li>${{c}}</li>`).join("") || "<li>—</li>"}}</ul>
    <h3>Importa de (${{inDeps.length}})</h3>
    <ul>${{inDeps.map(d => `<li>← ${{d}}</li>`).join("") || "<li>—</li>"}}</ul>
    <h3>Consumido por (${{outDeps.length}})</h3>
    <ul>${{outDeps.map(d => `<li>→ ${{d}}</li>`).join("") || "<li>—</li>"}}</ul>
  `;
}}

function updateHighlight() {{
  const linked = new Set();
  if (selectedId) {{
    linked.add(selectedId);
    for (const e of GRAPH.edges) {{
      if (e.from === selectedId) linked.add(e.to);
      if (e.to === selectedId) linked.add(e.from);
    }}
  }}
  document.querySelectorAll(".node").forEach(el => {{
    const id = el.dataset.id;
    el.classList.toggle("selected", id === selectedId);
    el.classList.toggle("dim", Boolean(selectedId && !linked.has(id)));
  }});
  renderEdges();
}}

for (const n of GRAPH.nodes) {{
  const el = document.createElement("div");
  el.className = "node";
  el.dataset.id = n.id;
  el.style.cssText = `left:${{n.x}}px; top:${{n.y}}px; width:${{n.width}}px; min-height:${{n.height}}px;`;
  el.innerHTML = `
    <div class="bar" style="background:${{n.color}}"></div>
    <div class="title">${{n.label}}</div>
    <div class="layer">${{n.layer}}</div>
    <div class="doc">${{n.doc}}</div>
    <div class="meta"><span>${{n.loc}} LOC</span><span>${{n.functions.length}} fn · ${{n.classes.length}} cls</span></div>
  `;
  el.addEventListener("pointerdown", ev => {{
    ev.stopPropagation();
    const startX = ev.clientX, startY = ev.clientY, origX = n.x, origY = n.y;
    let moved = false;
    const onMove = me => {{
      const dx = (me.clientX - startX) / scale, dy = (me.clientY - startY) / scale;
      if (Math.abs(dx) > 3 || Math.abs(dy) > 3) moved = true;
      n.x = origX + dx; n.y = origY + dy;
      el.style.left = n.x + "px"; el.style.top = n.y + "px";
      renderEdges();
    }};
    const onUp = () => {{
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      if (!moved) {{
        selectedId = selectedId === n.id ? null : n.id;
        updateHighlight();
        if (selectedId) showInspector(n);
      }}
    }};
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
  }});
  nodesEl.appendChild(el);
}}

viewport.addEventListener("pointerdown", ev => {{
  const sx = ev.clientX, sy = ev.clientY, otx = tx, oty = ty;
  let moved = false;
  const onMove = me => {{
    if (Math.abs(me.clientX - sx) > 3 || Math.abs(me.clientY - sy) > 3) moved = true;
    tx = otx + (me.clientX - sx); ty = oty + (me.clientY - sy);
    applyTransform();
  }};
  const onUp = () => {{
    window.removeEventListener("pointermove", onMove);
    window.removeEventListener("pointerup", onUp);
    if (!moved) {{ selectedId = null; updateHighlight(); }}
  }};
  window.addEventListener("pointermove", onMove);
  window.addEventListener("pointerup", onUp);
}});

viewport.addEventListener("wheel", ev => {{
  ev.preventDefault();
  zoomBy(ev.deltaY < 0 ? 1.09 : 0.92);
}}, {{ passive: false }});

applyTransform();
renderEdges();
</script>
</body>
</html>
"""


def export_canvas(
    pkg_dir: Path = SRC_PACKAGE_DIR,
    json_out: Path = DEFAULT_JSON_CANVAS,
    html_out: Path = DEFAULT_HTML_CANVAS,
) -> dict[str, int | str]:
    nodes, edges = inspect_package(pkg_dir)
    json_out.parent.mkdir(parents=True, exist_ok=True)
    html_out.parent.mkdir(parents=True, exist_ok=True)

    json_out.write_text(json.dumps(build_json_canvas(nodes, edges), indent=2), encoding="utf-8")
    html_out.write_text(build_html_canvas(nodes, edges), encoding="utf-8")
    return {
        "nodes": len(nodes),
        "edges": len(edges),
        "json_canvas": str(json_out),
        "html_canvas": str(html_out),
    }


if __name__ == "__main__":
    print(json.dumps(export_canvas(), indent=2))
