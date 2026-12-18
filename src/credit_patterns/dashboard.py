"""Standalone self-contained HTML Executive Cockpit for ML Design Patterns Credit Risk."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from .config import DATA_PROCESSED_DIR, PATTERN_CATALOG, PROJECT_ROOT, REPORTS_DASHBOARD_DIR
from .governance import load_run_manifest

DEFAULT_DASHBOARD_PATH = REPORTS_DASHBOARD_DIR / "credit_patterns_dashboard.html"
GITHUB_PAGES_INDEX_PATH = PROJECT_ROOT / "docs" / "index.html"


def build_dashboard(
    processed_dir: Path = DATA_PROCESSED_DIR,
    output_path: Path = DEFAULT_DASHBOARD_PATH,
    sync_github_pages: bool = True,
) -> Path:
    """Build self-contained HTML cockpit from processed CSV/JSON Single Source of Truth."""
    policies = pd.read_csv(processed_dir / "policy_benchmark.csv").to_dict(orient="records")
    fairness = pd.read_csv(processed_dir / "fairness_audit.csv").to_dict(orient="records")
    drift = pd.read_csv(processed_dir / "drift_monitor.csv").to_dict(orient="records")
    explanations = (
        pd.read_csv(processed_dir / "global_explanations.csv").head(8).to_dict(orient="records")
    )
    manifest = load_run_manifest(processed_dir / "run_manifest.json")

    payload = {
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "model_version": manifest.get("model_version", "v1.1.0-champion"),
        "drift_gate": manifest.get("drift_gate", {}),
        "policies": policies,
        "fairness": fairness,
        "drift": drift,
        "explanations": explanations,
        "patterns": list(PATTERN_CATALOG),
    }
    data_json = json.dumps(payload, separators=(",", ":"))

    html = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>ML Design Patterns Credit Risk Cockpit — Guillén Concepción</title>
<style>
  :root {{ --bg:#0b1120; --surface:#111827; --border:#334155; --text:#f8fafc; --muted:#94a3b8; --accent:#38bdf8; --emerald:#10b981; --amber:#f59e0b; --rose:#f43f5e; }}
  * {{ box-sizing:border-box; margin:0; padding:0; }}
  body {{ font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:radial-gradient(circle at top right,#172554 0%,var(--bg) 48%); color:var(--text); min-height:100vh; }}
  header {{ padding:18px 26px; border-bottom:1px solid var(--border); display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px; background:rgba(11,17,32,.92); }}
  .container {{ max-width:1360px; margin:0 auto; padding:20px; }}
  .kpi-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:14px; margin-bottom:18px; }}
  .kpi {{ background:var(--surface); border:1px solid var(--border); border-radius:12px; padding:16px; }}
  .kpi .lbl {{ font-size:.73rem; color:var(--muted); text-transform:uppercase; }}
  .kpi .val {{ font-size:1.5rem; font-weight:800; margin-top:6px; }}
  .card {{ background:var(--surface); border:1px solid var(--border); border-radius:12px; padding:18px; margin-bottom:16px; }}
  .card h2 {{ font-size:1.02rem; margin-bottom:6px; }}
  .sub {{ font-size:.8rem; color:var(--muted); margin-bottom:12px; }}
  table {{ width:100%; border-collapse:collapse; font-size:.82rem; }}
  th, td {{ padding:9px 10px; border-bottom:1px solid rgba(51,65,85,.6); text-align:left; }}
  th {{ color:var(--muted); font-size:.72rem; text-transform:uppercase; }}
  .num {{ text-align:right; font-variant-numeric:tabular-nums; }}
  .c-em {{ color:var(--emerald); }} .c-ac {{ color:var(--accent); }} .c-am {{ color:var(--amber); }} .c-ro {{ color:var(--rose); }}
  .badge {{ display:inline-block; padding:3px 9px; border-radius:999px; font-size:.72rem; font-weight:700; border:1px solid var(--border); }}
  .gate {{ padding:10px 14px; border-radius:10px; margin-bottom:14px; font-size:.84rem; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; }}
  .gate-crit {{ background:rgba(244,63,94,.12); border:1px solid rgba(244,63,94,.45); }}
  .gate-ok {{ background:rgba(16,185,129,.12); border:1px solid rgba(16,185,129,.45); }}
  .bar-row {{ display:grid; grid-template-columns:190px 1fr 74px; align-items:center; gap:10px; margin-bottom:8px; font-size:.82rem; }}
  .bar-track {{ background:rgba(51,65,85,.45); border-radius:999px; height:10px; overflow:hidden; }}
  .bar-fill {{ height:100%; border-radius:999px; background:linear-gradient(90deg,var(--accent),var(--emerald)); }}
  .pat-grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(235px,1fr)); gap:10px; }}
  .pat-item {{ background:rgba(15,23,42,.7); border:1px solid rgba(51,65,85,.7); border-radius:10px; padding:10px 12px; }}
  .pat-head {{ display:flex; justify-content:space-between; align-items:center; margin-bottom:4px; }}
  .pat-name {{ font-size:.83rem; font-weight:700; }}
  .pat-meta {{ font-size:.73rem; color:var(--muted); margin-top:3px; }}
  footer {{ margin-top:20px; padding-top:12px; border-top:1px solid var(--border); display:flex; justify-content:space-between; font-size:.78rem; color:var(--muted); flex-wrap:wrap; }}
  footer a {{ color:var(--accent); text-decoration:none; }}
</style>
</head>
<body>
<header>
  <div>
    <h1 style="font-size:1.2rem;">ML Design Patterns — Credit Risk &amp; 3-Way Triage Cockpit</h1>
    <p style="font-size:.8rem;color:var(--muted);">19 Patrones de Diseño ML (Lakshmanan, Robinson &amp; Munn) · FastAPI · Model-Driven XAI · Fairness Lens · PSI Drift</p>
  </div>
  <div style="display:flex;gap:8px;align-items:center;">
    <span class="badge c-em" id="ver-badge"></span>
    <span class="badge c-ac">Guillén Concepción · Senior DS &amp; MLOps</span>
  </div>
</header>
<div class="container">
  <div id="drift-banner"></div>
  <div class="kpi-grid" id="kpis"></div>
  <div class="card">
    <h2>1. Comparativa Financiera: Heuristic Benchmark (P28) vs. Stacking Calibrado + 3-Way Expected-Value Triage (P5/P7/P8/P9/P10)</h2>
    <p class="sub">Evaluación en holdout determinista (Pattern 22 Repeatable Splitting · Decisión óptima por valor esperado USD)</p>
    <div style="overflow-x:auto;"><table><thead><tr><th>Política</th><th class="num">Approve %</th><th class="num">Neutral %</th><th class="num">Decline %</th><th class="num">ROC-AUC</th><th class="num">PR-AUC</th><th class="num">P&amp;L Portafolio</th></tr></thead><tbody id="pol-tbl"></tbody></table></div>
  </div>
  <div class="card">
    <h2>2. Responsible AI — Fairness Lens (P30) &amp; Continued Model Evaluation / Drift (P18)</h2>
    <p class="sub">Auditoría de Regla del 80% (Disparate Impact) y Monitoreo PSI ante shock macroeconómico</p>
    <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(440px,1fr));gap:16px;">
      <div><table><thead><tr><th>Dimensión</th><th>Grupo</th><th class="num">Funded %</th><th class="num">DI Ratio</th><th class="num">Regla 80%</th></tr></thead><tbody id="fair-tbl"></tbody></table></div>
      <div><table><thead><tr><th>Señal</th><th class="num">PSI</th><th class="num">KS Stat</th><th>Estado</th></tr></thead><tbody id="drift-tbl"></tbody></table></div>
    </div>
  </div>
  <div class="card">
    <h2>3. Explainable Predictions (P29) — Importancia Global por Permutación (PR-AUC Holdout)</h2>
    <p class="sub">Contribución marginal promedio de cada variable sobre la métrica PR-AUC en el conjunto holdout</p>
    <div id="xai-bars"></div>
  </div>
  <div class="card">
    <h2>4. Catálogo Verificado de 19 ML Design Patterns Implementados</h2>
    <p class="sub">Trazabilidad directa entre cada patrón de diseño del libro de O'Reilly y su módulo productivo en <code>src/credit_patterns/</code></p>
    <div class="pat-grid" id="pat-grid"></div>
  </div>
  <footer>
    <div>Generado automáticamente · <span id="ts"></span></div>
    <div><strong>Guillén Concepción</strong> · <a href="https://github.com/GuillenConcepcion" target="_blank">GitHub</a> · <a href="https://www.linkedin.com/in/guillen-concepcion-25266b127" target="_blank">LinkedIn</a></div>
  </footer>
</div>
<script>
const D = {data_json};
const fmt = v => (v < 0 ? "-$" : "$") + Math.abs(Number(v)).toLocaleString("en-US", {{maximumFractionDigits:0}});
document.getElementById("ts").textContent = D.generated_at;
document.getElementById("ver-badge").textContent = D.model_version;

const dg = D.drift_gate || {{}};
const retrain = Boolean(dg.retrain_triggered);
document.getElementById("drift-banner").innerHTML = `<div class="gate ${{retrain ? 'gate-crit' : 'gate-ok'}}">
  <div><strong>Pattern 18 · Continued Model Evaluation Gate:</strong> ${{retrain ? 'ALERTA DE DRIFT — Reentrenamiento disparado automáticamente' : 'ESTABLE — Sin drift crítico detectado'}}</div>
  <div><code>predicted_pd PSI = ${{Number(dg.predicted_pd_psi || 0).toFixed(4)}}</code> · Señales críticas: <strong>${{dg.n_critical_features || 0}}</strong></div>
</div>`;

const p0 = D.policies[0], p2 = D.policies[D.policies.length - 1];
const lift = p2.realized_portfolio_pnl_usd - p0.realized_portfolio_pnl_usd;
document.getElementById("kpis").innerHTML = [
  ["Heuristic Benchmark P&L (P28)", fmt(p0.realized_portfolio_pnl_usd), "c-am"],
  ["Stacking + 3-Way Triage P&L", fmt(p2.realized_portfolio_pnl_usd), "c-em"],
  ["Lift Financiero vs. Heurística", (lift >= 0 ? "+" : "") + fmt(lift), "c-ac"],
  ["ROC-AUC / PR-AUC Champion", `${{p2.roc_auc.toFixed(4)}} / ${{p2.pr_auc.toFixed(4)}}`, "c-em"],
].map(([l,v,c]) => `<div class="kpi"><div class="lbl">${{l}}</div><div class="val ${{c}}">${{v}}</div></div>`).join("");

document.getElementById("pol-tbl").innerHTML = D.policies.map(r => `<tr>
  <td><strong>${{r.policy}}</strong></td><td class="num">${{r.approve_pct}}%</td><td class="num">${{r.neutral_review_pct}}%</td>
  <td class="num">${{r.decline_pct}}%</td><td class="num">${{r.roc_auc.toFixed(4)}}</td><td class="num">${{r.pr_auc.toFixed(4)}}</td>
  <td class="num c-em"><strong>${{fmt(r.realized_portfolio_pnl_usd)}}</strong></td></tr>`).join("");

document.getElementById("fair-tbl").innerHTML = D.fairness.map(r => `<tr>
  <td>${{r.slice_dimension}}</td><td>${{r.group}}</td><td class="num">${{r.funded_rate_pct}}%</td>
  <td class="num">${{r.disparate_impact_ratio.toFixed(3)}}</td>
  <td class="${{r.passes_80pct_rule?'c-em':'c-ro'}}"><strong>${{r.passes_80pct_rule?'PASS':'REVIEW'}}</strong></td></tr>`).join("");

document.getElementById("drift-tbl").innerHTML = D.drift.map(r => `<tr>
  <td><code>${{r.signal}}</code></td><td class="num">${{r.psi.toFixed(4)}}</td><td class="num">${{r.ks_stat.toFixed(4)}}</td>
  <td class="${{r.status==='CRITICAL'?'c-ro':(r.status==='WARNING'?'c-am':'c-em')}}"><strong>${{r.status}}</strong></td></tr>`).join("");

const maxImp = Math.max(...D.explanations.map(e => Math.max(Number(e.importance_mean), 0)), 0.001);
document.getElementById("xai-bars").innerHTML = D.explanations.map(e => {{
  const val = Number(e.importance_mean);
  const pct = Math.max(0, Math.min(100, (val / maxImp) * 100));
  return `<div class="bar-row">
    <div><code>${{e.feature}}</code></div>
    <div class="bar-track"><div class="bar-fill" style="width:${{pct.toFixed(1)}}%"></div></div>
    <div class="num">${{val.toFixed(4)}}</div>
  </div>`;
}}).join("");

document.getElementById("pat-grid").innerHTML = D.patterns.map(p => `<div class="pat-item">
  <div class="pat-head"><span class="badge c-ac">${{p.id}}</span><span style="font-size:.7rem;color:var(--muted);">${{p.cat}}</span></div>
  <div class="pat-name">${{p.name}}</div>
  <div class="pat-meta">Módulo: <code>${{p.module}}</code></div>
</div>`).join("");
</script>
</body>
</html>"""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    if sync_github_pages:
        GITHUB_PAGES_INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
        GITHUB_PAGES_INDEX_PATH.write_text(html, encoding="utf-8")
    return output_path
