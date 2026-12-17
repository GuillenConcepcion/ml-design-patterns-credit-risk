"""Standalone self-contained HTML Executive Cockpit for ML Design Patterns Credit Risk."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from .config import DATA_PROCESSED_DIR, PATTERN_CATALOG, PROJECT_ROOT, REPORTS_DASHBOARD_DIR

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
    explanations = pd.read_csv(processed_dir / "global_explanations.csv").head(8).to_dict(orient="records")

    payload = {
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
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
  header {{ padding:18px 26px; border-bottom:1px solid var(--border); display:flex; justify-content:space-between; flex-wrap:wrap; gap:12px; background:rgba(11,17,32,.92); }}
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
  footer {{ margin-top:20px; padding-top:12px; border-top:1px solid var(--border); display:flex; justify-content:space-between; font-size:.78rem; color:var(--muted); flex-wrap:wrap; }}
  footer a {{ color:var(--accent); text-decoration:none; }}
</style>
</head>
<body>
<header>
  <div>
    <h1 style="font-size:1.2rem;">ML Design Patterns — Credit Risk &amp; 3-Way Triage Cockpit</h1>
    <p style="font-size:.8rem;color:var(--muted);">15 Patrones de Diseño ML (Lakshmanan, Robinson &amp; Munn) · FastAPI · Fairness Lens · PSI Drift</p>
  </div>
  <div><span class="badge c-ac">Guillén Concepción · Senior DS &amp; MLOps</span></div>
</header>
<div class="container">
  <div class="kpi-grid" id="kpis"></div>
  <div class="card">
    <h2>1. Comparativa Financiera: Heuristic Benchmark (P28) vs. Ensemble Calibrado + 3-Way Triage (P5/P7/P8/P9/P10)</h2>
    <p class="sub">Evaluación en holdout determinista (Pattern 22 Repeatable Splitting)</p>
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
  <footer>
    <div>Generado automáticamente · <span id="ts"></span></div>
    <div><strong>Guillén Concepción</strong> · <a href="https://github.com/GuillenConcepcion" target="_blank">GitHub</a> · <a href="https://www.linkedin.com/in/guillen-concepcion-25266b127" target="_blank">LinkedIn</a></div>
  </footer>
</div>
<script>
const D = {data_json};
const fmt = v => (v < 0 ? "-$" : "$") + Math.abs(Number(v)).toLocaleString("en-US", {{maximumFractionDigits:0}});
document.getElementById("ts").textContent = D.generated_at;
const p0 = D.policies[0], p2 = D.policies[D.policies.length - 1];
const lift = p2.realized_portfolio_pnl_usd - p0.realized_portfolio_pnl_usd;
document.getElementById("kpis").innerHTML = [
  ["Heuristic Benchmark P&L (P28)", fmt(p0.realized_portfolio_pnl_usd), "c-am"],
  ["Ensemble + 3-Way Triage P&L", fmt(p2.realized_portfolio_pnl_usd), "c-em"],
  ["Lift Financiero vs. Heurística", (lift >= 0 ? "+" : "") + fmt(lift), "c-ac"],
  ["PR-AUC Champion (Holdout)", p2.pr_auc.toFixed(4), "c-em"],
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
</script>
</body>
</html>"""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    if sync_github_pages:
        GITHUB_PAGES_INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
        GITHUB_PAGES_INDEX_PATH.write_text(html, encoding="utf-8")
    return output_path
