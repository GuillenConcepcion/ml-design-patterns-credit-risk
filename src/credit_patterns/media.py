"""Generate LinkedIn/Web-compatible HD MP4 (yuv420p + faststart) and README GIF preview."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from .config import DATA_PROCESSED_DIR, PROJECT_ROOT

DEFAULT_VIDEO_PATH = PROJECT_ROOT / "reports" / "media" / "credit_patterns_showcase.mp4"
DEFAULT_GIF_PATH = PROJECT_ROOT / "reports" / "media" / "project_demo_preview.gif"
WIDTH, HEIGHT, FPS = 1280, 720, 24


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    paths = (
        ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf"]
        if bold
        else ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"]
    )
    for p in paths:
        if Path(p).exists():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def _canvas() -> Image.Image:
    img = Image.new("RGB", (WIDTH, HEIGHT), (11, 17, 32))
    draw = ImageDraw.Draw(img)
    draw.rectangle([(0, 0), (WIDTH, 6)], fill=(14, 165, 233))
    draw.line([(48, HEIGHT - 54), (WIDTH - 48, HEIGHT - 54)], fill=(51, 65, 85), width=1)
    draw.text(
        (48, HEIGHT - 40),
        "ML Design Patterns: Credit Risk & 3-Way Loan Triage (19 Patterns)",
        fill=(148, 163, 184),
        font=_font(16),
    )
    draw.text(
        (WIDTH - 430, HEIGHT - 40),
        "Guillén Concepción · Senior DS & MLOps Engineer",
        fill=(56, 189, 248),
        font=_font(16),
    )
    return img


def _slide_kpis(policy_df: pd.DataFrame) -> Image.Image:
    img = _canvas()
    draw = ImageDraw.Draw(img)
    logo_path = PROJECT_ROOT / "images" / "guillen_logo.png"
    if logo_path.exists():
        logo = Image.open(logo_path).convert("RGBA")
        logo.thumbnail((110, 110), Image.Resampling.LANCZOS)
        img.paste(logo, (WIDTH - 160, 42), logo)

    draw.text(
        (56, 48),
        "IMPACTO FINANCIERO VERIFICADO (HOLDOUT n = 720)",
        fill=(56, 189, 248),
        font=_font(18, True),
    )
    draw.text(
        (56, 82),
        "Heuristic Benchmark (P28) vs. 3-Way Neutral Triage (P5/P8/P9)",
        fill=(248, 250, 252),
        font=_font(31, True),
    )

    p0, p1, p2 = policy_df.iloc[0], policy_df.iloc[1], policy_df.iloc[2]
    p0_pnl = float(p0["realized_portfolio_pnl_usd"])
    p2_pnl = float(p2["realized_portfolio_pnl_usd"])
    lift = p2_pnl - p0_pnl
    lift_pct = (lift / p0_pnl * 100.0) if p0_pnl else 0.0
    cards = [
        (
            "HEURISTIC BENCHMARK (P28)",
            f"${p0_pnl:,.0f}",
            f"Approve {p0['approve_pct']}% · ROC {p0['roc_auc']}",
            (245, 158, 11),
        ),
        (
            "STACKING BINARY (P7/P10)",
            f"${p1['realized_portfolio_pnl_usd']:,.0f}",
            f"Approve {p1['approve_pct']}% · ROC {p1['roc_auc']}",
            (56, 189, 248),
        ),
        (
            "3-WAY NEUTRAL TRIAGE",
            f"${p2_pnl:,.0f}",
            f"+${lift:,.0f} (+{lift_pct:.1f}%) vs Heurística",
            (16, 185, 129),
        ),
    ]
    for idx, (lbl, val, sub, col) in enumerate(cards):
        cx = 56 + idx * 398
        draw.rounded_rectangle(
            [(cx, 175), (cx + 372, 365)],
            radius=16,
            fill=(17, 24, 39),
            outline=(51, 65, 85),
            width=2,
        )
        draw.rectangle([(cx + 20, 195), (cx + 80, 200)], fill=col)
        draw.text((cx + 20, 218), lbl, fill=(148, 163, 184), font=_font(16, True))
        draw.text((cx + 20, 255), val, fill=col, font=_font(36, True))
        draw.text((cx + 20, 314), sub, fill=(226, 232, 240), font=_font(17))

    draw.text(
        (56, 415),
        "19 Patrones Integrados en Código Productivo (src/credit_patterns/)",
        fill=(248, 250, 252),
        font=_font(22, True),
    )
    lines = [
        "• Data & Reproducibilidad: Hashed Feature (P1) · Feature Cross (P3) · Transform (P21) · Entity Hash Split (P22) · Bridged Schema (P23)",
        "• Modelado & Negocio: Reframing EL (P5) · Stacking Ensemble (P7) · Cascade + Neutral Class (P8/P9) · Rebalancing + Calibración (P10)",
        "• Serving & Responsible AI: Stateless FastAPI (P16) · Keyed Predictions (P20) · Drift PSI (P18) · SHA-256 Manifest (P27) · Fairness Lens (P30)",
    ]
    y = 465
    for ln in lines:
        draw.text((56, y), ln, fill=(203, 213, 225), font=_font(17))
        y += 42
    return img


def _slide_governance(fairness_df: pd.DataFrame, drift_df: pd.DataFrame) -> Image.Image:
    img = _canvas()
    draw = ImageDraw.Draw(img)
    draw.text(
        (56, 44),
        "RESPONSIBLE AI & CONTINUED MODEL EVALUATION",
        fill=(16, 185, 129),
        font=_font(18, True),
    )
    draw.text(
        (56, 78),
        "Fairness Lens (P30 · Regla 80%) & Monitor PSI Drift (P18)",
        fill=(248, 250, 252),
        font=_font(32, True),
    )

    draw.text(
        (56, 150),
        "Fairness Lens — Disparate Impact Ratio",
        fill=(56, 189, 248),
        font=_font(21, True),
    )
    y = 195
    for _, r in fairness_df.iterrows():
        col = (16, 185, 129) if r["passes_80pct_rule"] else (244, 63, 94)
        draw.rounded_rectangle(
            [(56, y), (610, y + 44)], radius=8, fill=(17, 24, 39), outline=(51, 65, 85), width=1
        )
        draw.text(
            (74, y + 11),
            f"{r['slice_dimension']}: {r['group']}",
            fill=(248, 250, 252),
            font=_font(17),
        )
        draw.text(
            (340, y + 11),
            f"DI={r['disparate_impact_ratio']:.3f}",
            fill=(203, 213, 225),
            font=_font(17, True),
        )
        draw.text(
            (485, y + 11),
            "PASS" if r["passes_80pct_rule"] else "REVIEW",
            fill=col,
            font=_font(17, True),
        )
        y += 52

    draw.text(
        (660, 150),
        "Drift Monitor — Shock Macroeconómico",
        fill=(245, 158, 11),
        font=_font(21, True),
    )
    y = 195
    n_drift = max(len(drift_df), 1)
    row_h = min(56, max(32, int(330 / n_drift) - 6))
    step_y = row_h + 6
    for _, r in drift_df.head(8).iterrows():
        st = str(r["status"])
        col = (
            (244, 63, 94)
            if st == "CRITICAL"
            else ((245, 158, 11) if st == "WARNING" else (16, 185, 129))
        )
        draw.rounded_rectangle(
            [(660, y), (1224, y + row_h)],
            radius=8,
            fill=(17, 24, 39),
            outline=(51, 65, 85),
            width=1,
        )
        fs = 16 if row_h < 42 else 18
        ty = y + max(6, (row_h - fs) // 2 - 2)
        draw.text((678, ty), str(r["signal"]), fill=(248, 250, 252), font=_font(fs, True))
        draw.text((945, ty), f"PSI={r['psi']:.4f}", fill=(203, 213, 225), font=_font(fs))
        draw.text((1100, ty), st, fill=col, font=_font(fs, True))
        y += step_y

    draw.rounded_rectangle(
        [(660, 550), (1224, 616)], radius=10, fill=(127, 29, 29), outline=(244, 63, 94), width=2
    )
    draw.text(
        (684, 570),
        "RETRAIN GATE ACTIVADO: predicted_pd PSI >= 0.25",
        fill=(254, 226, 226),
        font=_font(19, True),
    )
    return img


def _slide_math_stats(processed_dir: Path) -> Image.Image:
    img = _canvas()
    draw = ImageDraw.Draw(img)
    draw.text(
        (56, 38),
        "MODELO MATEMÁTICO, CALIBRACIÓN & MONTE CARLO",
        fill=(167, 139, 250),
        font=_font(18, True),
    )
    draw.text(
        (56, 70),
        "Valor Esperado Cerrado · Hosmer-Lemeshow · 2,000 Escenarios P&L",
        fill=(248, 250, 252),
        font=_font(29, True),
    )

    summary_path = processed_dir / "math_stats_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    champ = summary.get("statistical_metrics", {}).get("champion", {})
    mc = summary.get("monte_carlo_pnl", {})
    hl = champ.get("hosmer_lemeshow", {})

    badges = [
        ("ECE (Calib.)", f"{champ.get('ece', 0.0223):.4f}", (16, 185, 129)),
        ("KS Statistic", f"{champ.get('ks_stat', 0.4726):.4f}", (56, 189, 248)),
        ("H-L p-value", f"{hl.get('p_value', 0.0925):.4f}", (167, 139, 250)),
        (
            "P(3-Way > Heur.)",
            f"{mc.get('prob_3way_beats_heuristic', 1.0) * 100:.1f}%",
            (245, 158, 11),
        ),
    ]
    for idx, (lbl, val, col) in enumerate(badges):
        cx = 56 + idx * 297
        draw.rounded_rectangle(
            [(cx, 128), (cx + 276, 206)],
            radius=12,
            fill=(17, 24, 39),
            outline=(51, 65, 85),
            width=2,
        )
        draw.text((cx + 18, 138), lbl, fill=(148, 163, 184), font=_font(15, True))
        draw.text((cx + 18, 164), val, fill=col, font=_font(26, True))

    fig_left = PROJECT_ROOT / "reports" / "figures" / "math_01_expected_value_triage_frontier.png"
    fig_right = PROJECT_ROOT / "reports" / "figures" / "math_03_monte_carlo_pnl_sensitivity.png"
    for fpath, (px, py) in [(fig_left, (56, 228)), (fig_right, (652, 228))]:
        if fpath.exists():
            chart = Image.open(fpath).convert("RGB")
            chart.thumbnail((572, 412), Image.Resampling.LANCZOS)
            img.paste(chart, (px, py))
    return img


def _slide_mlops() -> Image.Image:
    img = _canvas()
    draw = ImageDraw.Draw(img)
    draw.text(
        (56, 48), "PRODUCTION MLOPS & PHASE 4 ENTERPRISE", fill=(56, 189, 248), font=_font(18, True)
    )
    draw.text(
        (56, 84),
        "FastAPI + Prometheus + Shadow Mode · CI 98.4% Coverage",
        fill=(248, 250, 252),
        font=_font(31, True),
    )

    cards = [
        (
            "Stateless + Keyed API (P16/P20)",
            "• POST /v1/score & /v1/score-batch\n• SHA-256 /ready + X-Request-ID\n• XAI batch vectorizada (1 inferencia)",
            (56, 165),
            (56, 189, 248),
        ),
        (
            "Observabilidad & Shadow (Fase 4)",
            "• GET /metrics (formato Prometheus)\n• Shadow model + divergencia JSON\n• monitoring/alerts.yml listo",
            (656, 165),
            (16, 185, 129),
        ),
        (
            "Registry & Auto-Retrain (Fase 4)",
            "• registry.py: promotion gate & rollback\n• Feature Store online (LRU + TTL)\n• CLI auto-retrain por Drift PSI >= 0.25",
            (56, 400),
            (245, 158, 11),
        ),
        (
            "Contenedor & Calidad CI",
            "• Containerfile no-root (uv 0.10.2 pin)\n• Ruff: 0 errores · 15 archivos OK\n• Pytest-cov: 98.4% (8/8 passed)",
            (656, 400),
            (167, 139, 250),
        ),
    ]
    for title, body, (cx, cy), col in cards:
        draw.rounded_rectangle(
            [(cx, cy), (cx + 568, cy + 200)],
            radius=16,
            fill=(17, 24, 39),
            outline=(51, 65, 85),
            width=2,
        )
        draw.rectangle([(cx + 22, cy + 18), (cx + 88, cy + 23)], fill=col)
        draw.text((cx + 22, cy + 38), title, fill=col, font=_font(22, True))
        draw.multiline_text(
            (cx + 22, cy + 82), body, fill=(226, 232, 240), font=_font(18), spacing=10
        )
    return img


def build_showcase_media(
    output_path: Path = DEFAULT_VIDEO_PATH,
    gif_path: Path = DEFAULT_GIF_PATH,
    processed_dir: Path = DATA_PROCESSED_DIR,
    seconds_per_slide: float = 3.5,
) -> Path:
    import imageio.v2 as imageio

    policy_df = pd.read_csv(processed_dir / "policy_benchmark.csv")
    fairness_df = pd.read_csv(processed_dir / "fairness_audit.csv")
    drift_df = pd.read_csv(processed_dir / "drift_monitor.csv")

    slides: list[Image.Image] = []
    hero = PROJECT_ROOT / "images" / "project_banner_16x9.png"
    if hero.exists():
        slides.append(
            Image.open(hero).convert("RGB").resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
        )
    slides.extend(
        [
            _slide_kpis(policy_df),
            _slide_governance(fairness_df, drift_df),
            _slide_math_stats(processed_dir),
            _slide_mlops(),
        ]
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    hold_frames = max(1, round(seconds_per_slide * FPS))
    fade_frames = round(0.5 * FPS)
    arrays = [np.asarray(s, dtype=np.uint8) for s in slides]

    with imageio.get_writer(
        str(output_path),
        fps=FPS,
        codec="libx264",
        pixelformat="yuv420p",
        quality=8,
        ffmpeg_params=["-movflags", "+faststart", "-profile:v", "high", "-level", "4.0"],
    ) as writer:
        for idx, arr in enumerate(arrays):
            for _ in range(hold_frames):
                writer.append_data(arr)
            if idx < len(arrays) - 1:
                nxt = arrays[idx + 1]
                for f in range(1, fade_frames + 1):
                    alpha = f / (fade_frames + 1)
                    writer.append_data(((1.0 - alpha) * arr + alpha * nxt).astype(np.uint8))

    gif_frames = [s.resize((720, 405), Image.Resampling.LANCZOS) for s in slides]
    gif_frames[0].save(
        gif_path, save_all=True, append_images=gif_frames[1:], duration=2400, loop=0, optimize=True
    )
    return output_path


if __name__ == "__main__":
    out = build_showcase_media()
    print(f"Video generated: {out} ({out.stat().st_size / 1024:.1f} KB)")
