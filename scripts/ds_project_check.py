#!/usr/bin/env python3
"""Reusable Data Science & MLOps Project Readiness Checklist (Inception -> Publication).

Audits any portfolio/production DS repository against Senior/Staff standards:
1. Business Framing, Motivation, IVADO & Recruiter Docs
2. Root Notebook (00_) & Mandatory Dataset Audit
3. Engineering, Contracts, Math/Stats, Serving & Phase 4 Enterprise MLOps
4. Governance Artifacts, SHA-256 Manifest Verification & Showcase Media
5. Container Hardening, Observability & CI/CD
6. Live Quality Gates (optional: --run-tools for ruff + pytest-cov)
7. Git & Publication Readiness

Usage:
    uv run python scripts/ds_project_check.py
    uv run python scripts/ds_project_check.py --root path/to/new-project --run-tools
    uv run python scripts/ds_project_check.py --json-out data/processed/readiness_report.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class CheckResult:
    phase: str
    name: str
    status: str  # "PASS" | "WARN" | "FAIL"
    detail: str


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore") if path.exists() else ""


def _scan_src_text(root: Path) -> str:
    src_dir = root / "src"
    if not src_dir.exists():
        return ""
    return "\n".join(_read_text(p) for p in src_dir.rglob("*.py"))


def check_phase1_business_and_docs(root: Path) -> list[CheckResult]:
    p = "1. Negocio & Docs"
    out: list[CheckResult] = []
    readme = _read_text(root / "README.md")
    rl = readme.lower()

    out.append(
        CheckResult(
            p,
            "README.md existe",
            "PASS" if readme else "FAIL",
            "Presente" if readme else "Falta README.md en la raíz",
        )
    )
    out.append(
        CheckResult(
            p,
            "Sección de Motivación",
            "PASS" if "motivaci" in rl or "motivation" in rl else "WARN",
            "Detectada en README.md" if "motivaci" in rl or "motivation" in rl else "No encontrada",
        )
    )
    out.append(
        CheckResult(
            p,
            "Objetivo de Negocio / KPIs",
            "PASS"
            if ("objetivo de negocio" in rl or "business objective" in rl) and "kpi" in rl
            else "WARN",
            "Objetivo + KPIs documentados"
            if ("objetivo de negocio" in rl or "business objective" in rl) and "kpi" in rl
            else "Definir objetivo cuantificado y KPIs de éxito en README.md",
        )
    )
    ivado_ok = all(k in rl for k in ("understand", "predict", "decide"))
    out.append(
        CheckResult(
            p,
            "Marco IVADO (Understand → Predict → Decide)",
            "PASS" if ivado_ok else "WARN",
            "Continuo completo declarado" if ivado_ok else "Falta declarar algún bloque IVADO",
        )
    )
    algo_ok = "matriz de selecci" in rl or "trade-off" in rl or "baseline" in rl
    out.append(
        CheckResult(
            p,
            "Matriz de Selección de Algoritmos",
            "PASS" if algo_ok else "WARN",
            "Justificación y trade-offs presentes"
            if algo_ok
            else "Añadir comparativa Baseline → Modelo final",
        )
    )
    contact_ok = "guillenconcepcion@gmail.com" in rl and "github.com/guillenconcepcion" in rl
    out.append(
        CheckResult(
            p,
            "Credenciales de Autor",
            "PASS" if contact_ok else "WARN",
            "Perfil y contacto presentes" if contact_ok else "Revisar bloque de autor en README.md",
        )
    )

    rec_doc = root / "docs" / "RECRUITER_AND_DS_STRATEGY.md"
    out.append(
        CheckResult(
            p,
            "docs/RECRUITER_AND_DS_STRATEGY.md",
            "PASS" if rec_doc.exists() else "FAIL",
            "Presente" if rec_doc.exists() else "Obligatorio para portafolio (30s / 5 min / 6 Q&A)",
        )
    )

    arch_doc = root / "docs" / "ARCHITECTURE_AND_ROADMAP.md"
    arch_txt = _read_text(arch_doc).lower()
    has_mermaid = "```mermaid" in arch_txt
    has_c4_seq = all(k in arch_txt for k in ("roadmap", "c4", "sequencediagram"))
    out.append(
        CheckResult(
            p,
            "docs/ARCHITECTURE_AND_ROADMAP.md (Roadmap + C4 + Secuencia)",
            "PASS" if arch_doc.exists() and has_mermaid and has_c4_seq else "WARN",
            "Completo con diagramas Mermaid"
            if arch_doc.exists() and has_mermaid and has_c4_seq
            else "Crear/completar Roadmap, C4, Proceso y Secuencia",
        )
    )
    return out


def check_phase2_notebook(root: Path) -> list[CheckResult]:
    p = "2. Notebook 00_ & EDA"
    out: list[CheckResult] = []
    nb_dir = root / "notebooks"
    root_nbs = sorted(nb_dir.glob("00_*.ipynb")) if nb_dir.exists() else []
    if not root_nbs:
        out.append(
            CheckResult(
                p,
                "Notebook raíz 00_*.ipynb",
                "FAIL",
                "No se encontró cuaderno con prefijo 00_ en notebooks/",
            )
        )
        return out

    nb_path = root_nbs[0]
    try:
        nb = json.loads(_read_text(nb_path))
        raw = json.dumps(nb).lower()
        out.append(CheckResult(p, "Notebook raíz JSON válido", "PASS", nb_path.name))
    except json.JSONDecodeError as exc:
        out.append(CheckResult(p, "Notebook raíz JSON válido", "FAIL", f"{nb_path.name}: {exc}"))
        return out

    checks = {
        "Diccionario de variables": "diccionario" in raw or "dictionary" in raw,
        "Estructura e integridad (info/shape)": "info(" in raw and "shape" in raw,
        "Estadística descriptiva (describe)": "describe(" in raw,
        "Visualización Boxplot": "boxplot" in raw,
    }
    for label, ok in checks.items():
        out.append(
            CheckResult(
                p,
                label,
                "PASS" if ok else "WARN",
                "Presente en notebook 00_" if ok else "Falta en auditoría descriptiva obligatoria",
            )
        )
    return out


def check_phase3_engineering(root: Path) -> list[CheckResult]:
    p = "3. Ingeniería & MLOps"
    out: list[CheckResult] = []
    out.append(
        CheckResult(
            p,
            "pyproject.toml + uv.lock",
            "PASS"
            if (root / "pyproject.toml").exists() and (root / "uv.lock").exists()
            else "FAIL",
            "Entorno reproducible con uv"
            if (root / "pyproject.toml").exists() and (root / "uv.lock").exists()
            else "Falta pyproject.toml o uv.lock",
        )
    )

    src_txt = _scan_src_text(root)
    signals = [
        (
            "Contratos de datos centralizados",
            bool(re.search(r"DataContractBounds|validate_.*contract", src_txt)),
        ),
        (
            "API FastAPI (/health, /ready, /metrics)",
            all(e in src_txt for e in ("/health", "/ready", "/metrics")),
        ),
        ("Trazabilidad X-Request-ID", "X-Request-ID" in src_txt),
        ("Verificación SHA-256 en serving", "sha256" in src_txt.lower()),
        ("Monitoreo de Drift (PSI/KS)", "compute_psi" in src_txt or "psi" in src_txt.lower()),
        (
            "Explicabilidad (XAI) & Fairness",
            "explain" in src_txt.lower() and "fairness" in src_txt.lower(),
        ),
        (
            "Model Registry / Promotion Gate",
            "promote_challenger" in src_txt or "registry" in src_txt.lower(),
        ),
        ("Shadow / Canary mode", "shadow" in src_txt.lower()),
        ("Feature Store online (LRU/TTL)", "FeatureStore" in src_txt or "ttl_seconds" in src_txt),
        ("Auto-retrain gate CLI", "auto-retrain" in src_txt),
        (
            "Reporte Matemático & Monte Carlo",
            "hosmer_lemeshow" in src_txt or "monte_carlo" in src_txt,
        ),
    ]
    for label, ok in signals:
        out.append(
            CheckResult(
                p,
                label,
                "PASS" if ok else "WARN",
                "Implementado en src/" if ok else "Recomendado para nivel Senior/Enterprise",
            )
        )
    return out


def check_phase4_artifacts_and_media(root: Path) -> list[CheckResult]:
    p = "4. Artefactos & Media"
    out: list[CheckResult] = []
    manifest_path = root / "data" / "processed" / "run_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(_read_text(manifest_path))
        artifacts = manifest.get("artifacts", {})
        mismatches: list[str] = []
        for rel, meta in artifacts.items():
            expected_hash = meta.get("sha256")
            if not expected_hash:
                continue
            cand = root / rel if rel.startswith("models/") else manifest_path.parent / rel
            if cand.exists() and _sha256(cand) != expected_hash:
                mismatches.append(rel)
        out.append(
            CheckResult(
                p,
                "run_manifest.json SHA-256 íntegro",
                "PASS" if not mismatches else "FAIL",
                f"{len(artifacts)} artefactos verificados"
                if not mismatches
                else f"Mismatch SHA-256 en: {', '.join(mismatches)}",
            )
        )
    else:
        out.append(
            CheckResult(
                p, "run_manifest.json SHA-256 íntegro", "WARN", "No existe run_manifest.json"
            )
        )

    figs = (
        list((root / "reports" / "figures").glob("*.png"))
        if (root / "reports" / "figures").exists()
        else []
    )
    out.append(
        CheckResult(
            p,
            "Gráficos exportados (reports/figures/*.png)",
            "PASS" if figs else "WARN",
            f"{len(figs)} figura(s)" if figs else "Generar gráficos analíticos/matemáticos",
        )
    )

    mp4s = (
        list((root / "reports" / "media").glob("*.mp4"))
        if (root / "reports" / "media").exists()
        else []
    )
    gifs = (
        list((root / "reports" / "media").glob("*.gif"))
        if (root / "reports" / "media").exists()
        else []
    )
    out.append(
        CheckResult(
            p,
            "Showcase Media (MP4 LinkedIn + GIF README)",
            "PASS" if mp4s and gifs else "WARN",
            f"MP4={len(mp4s)}, GIF={len(gifs)}"
            if mp4s and gifs
            else "Generar video HD y GIF preview",
        )
    )

    dash = root / "docs" / "index.html"
    out.append(
        CheckResult(
            p,
            "Cockpit HTML (docs/index.html)",
            "PASS" if dash.exists() else "WARN",
            "Presente" if dash.exists() else "Opcional/recomendado para demo interactiva",
        )
    )
    jc = root / "docs" / "architecture.canvas"
    hc = root / "docs" / "canvas.html"
    out.append(
        CheckResult(
            p,
            "Canvas Interactivo (architecture.canvas + canvas.html)",
            "PASS" if jc.exists() and hc.exists() else "WARN",
            "JSON Canvas 1.0 + HTML interactivo"
            if jc.exists() and hc.exists()
            else "Opcional: generar con `canvas_export`",
        )
    )
    return out


def check_phase5_infra_and_ci(root: Path) -> list[CheckResult]:
    p = "5. Contenedor & CI"
    out: list[CheckResult] = []
    cf = root / "Containerfile"
    if not cf.exists():
        cf = root / "Dockerfile"
    if cf.exists():
        txt = _read_text(cf)
        non_root = bool(re.search(r"^USER\s+(?!root\b)\S+", txt, flags=re.MULTILINE))
        has_hc = "HEALTHCHECK" in txt
        pinned_uv = "uv:latest" not in txt
        out.append(
            CheckResult(
                p,
                f"{cf.name} no-root",
                "PASS" if non_root else "FAIL",
                "USER no-root activo" if non_root else "Agregar USER no-root",
            )
        )
        out.append(
            CheckResult(
                p,
                f"{cf.name} HEALTHCHECK",
                "PASS" if has_hc else "WARN",
                "Configurado" if has_hc else "Agregar HEALTHCHECK con timeout",
            )
        )
        out.append(
            CheckResult(
                p,
                f"{cf.name} sin :latest en uv",
                "PASS" if pinned_uv else "WARN",
                "Versión fijada" if pinned_uv else "Fijar tag exacto en lugar de uv:latest",
            )
        )
    else:
        out.append(CheckResult(p, "Containerfile / Dockerfile", "FAIL", "No encontrado"))

    ignore_ok = (root / ".containerignore").exists() or (root / ".dockerignore").exists()
    out.append(
        CheckResult(
            p,
            ".containerignore / .dockerignore",
            "PASS" if ignore_ok else "WARN",
            "Presente" if ignore_ok else "Recomendado para builds limpios",
        )
    )
    wf_files = (
        list((root / ".github" / "workflows").glob("*.y*ml"))
        if (root / ".github" / "workflows").exists()
        else []
    )
    out.append(
        CheckResult(
            p,
            "CI GitHub Actions",
            "PASS" if wf_files else "FAIL",
            f"{len(wf_files)} workflow(s)" if wf_files else "Crear .github/workflows/ci.yml",
        )
    )
    mon_ok = (root / "monitoring" / "prometheus.yml").exists() and (
        root / "monitoring" / "alerts.yml"
    ).exists()
    out.append(
        CheckResult(
            p,
            "Observabilidad (monitoring/*.yml)",
            "PASS" if mon_ok else "WARN",
            "Prometheus + alerts presentes" if mon_ok else "Opcional para stack de alertas",
        )
    )
    return out


def check_phase6_tools(root: Path) -> list[CheckResult]:
    p = "6. Quality Gates"
    out: list[CheckResult] = []
    cmds = [
        ("Ruff check", ["uv", "run", "ruff", "check", "src", "tests"]),
        ("Ruff format --check", ["uv", "run", "ruff", "format", "--check", "src", "tests"]),
        (
            "Pytest + coverage >= 80%",
            ["uv", "run", "pytest", "-q", "--cov=.", "--cov-fail-under=80"],
        ),
    ]
    for label, cmd in cmds:
        try:
            res = subprocess.run(cmd, cwd=root, capture_output=True, text=True, check=False)
            ok = res.returncode == 0
            tail = (res.stdout + res.stderr).strip().splitlines()
            summary = tail[-1] if tail else f"rc={res.returncode}"
            out.append(CheckResult(p, label, "PASS" if ok else "FAIL", summary[:120]))
        except OSError as exc:
            out.append(CheckResult(p, label, "FAIL", str(exc)))
    return out


def check_phase7_git_publication(root: Path) -> list[CheckResult]:
    p = "7. Git & Publicación"
    out: list[CheckResult] = []
    out.append(
        CheckResult(
            p,
            ".gitignore existe",
            "PASS" if (root / ".gitignore").exists() else "FAIL",
            "Presente" if (root / ".gitignore").exists() else "Falta .gitignore",
        )
    )
    try:
        st = subprocess.run(
            ["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, check=False
        )
        clean = st.returncode == 0 and not st.stdout.strip()
        n_dirty = len(st.stdout.strip().splitlines()) if st.stdout.strip() else 0
        out.append(
            CheckResult(
                p,
                "Working tree limpio",
                "PASS" if clean else "WARN",
                "Sin cambios sin commitear"
                if clean
                else f"{n_dirty} archivo(s) pendientes de commit",
            )
        )
        rem = subprocess.run(
            ["git", "remote", "get-url", "origin"],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
        has_origin = rem.returncode == 0 and bool(rem.stdout.strip())
        out.append(
            CheckResult(
                p,
                "Remoto Git (origin)",
                "PASS" if has_origin else "WARN",
                rem.stdout.strip() if has_origin else "Configurar remoto origin antes de publicar",
            )
        )
    except OSError as exc:
        out.append(CheckResult(p, "Git CLI", "WARN", str(exc)))
    return out


def run_audit(root: Path, run_tools: bool = False) -> list[CheckResult]:
    results: list[CheckResult] = []
    results.extend(check_phase1_business_and_docs(root))
    results.extend(check_phase2_notebook(root))
    results.extend(check_phase3_engineering(root))
    results.extend(check_phase4_artifacts_and_media(root))
    results.extend(check_phase5_infra_and_ci(root))
    if run_tools:
        results.extend(check_phase6_tools(root))
    results.extend(check_phase7_git_publication(root))
    return results


def print_report(results: list[CheckResult]) -> tuple[int, int, int]:
    icon = {"PASS": "[OK]  ", "WARN": "[WARN]", "FAIL": "[FAIL]"}
    current_phase = ""
    for r in results:
        if r.phase != current_phase:
            current_phase = r.phase
            print(f"\n=== {current_phase} ===")
        print(f"  {icon[r.status]} {r.name} — {r.detail}")

    n_pass = sum(1 for r in results if r.status == "PASS")
    n_warn = sum(1 for r in results if r.status == "WARN")
    n_fail = sum(1 for r in results if r.status == "FAIL")
    total = max(len(results), 1)
    pct = round((n_pass / total) * 100.0, 1)
    print("\n------------------------------------------------------------")
    print(f"READINESS SCORE: {pct}% ({n_pass}/{total} PASS · {n_warn} WARN · {n_fail} FAIL)")
    print("------------------------------------------------------------")
    return n_pass, n_warn, n_fail


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DS/MLOps Project Readiness Checklist")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Project root directory")
    parser.add_argument(
        "--run-tools", action="store_true", help="Execute ruff and pytest-cov checks"
    )
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON report path")
    args = parser.parse_args(argv)

    root = args.root.resolve()
    results = run_audit(root, run_tools=args.run_tools)
    n_pass, n_warn, n_fail = print_report(results)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "root": str(root),
            "summary": {"pass": n_pass, "warn": n_warn, "fail": n_fail, "total": len(results)},
            "checks": [asdict(r) for r in results],
        }
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return 1 if n_fail > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
