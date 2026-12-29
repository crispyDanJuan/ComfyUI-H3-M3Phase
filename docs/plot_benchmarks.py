#!/usr/bin/env python3
"""
Publication-ready benchmark visualizations for MiniMax H3 M3-Phase Technical Whitepaper.
100% CPU-only matplotlib script. All metrics verbatim from verified RTX 5070 Ti (16GB)
experiment logs.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT_DIR = os.environ.get("M3_OUT_DIR", os.path.dirname(os.path.abspath(__file__)))
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Microsoft YaHei", "DejaVu Sans", "Arial"],
    "axes.unicode_minus": False,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FAFBFD",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 1.0,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.8,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "text.color": "#0F172A",
})

PALETTE = {
    "crimson": "#DC2626",
    "rose": "#F43F5E",
    "amber": "#D97706",
    "slate": "#64748B",
    "navy": "#1E293B",
    "blue": "#2563EB",
    "sky": "#0284C7",
    "teal": "#0D9488",
    "emerald": "#059669",
    "purple": "#7C3AED",
    "gold": "#F59E0B",
}


def make_chart1_speed_quality_pareto():
    """
    Chart 1: h3_speed_quality_pareto.png
    Left:  20-Step 768p/56f End-to-End Latency Ladder & WDDM 16GB Cliff Recovery
    Right: Speedup vs. Visual Quality (SSIM) Pareto Frontier across Gen 2 -> Gen 4
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17.2, 7.6), dpi=300, gridspec_kw={"width_ratios": [1.06, 1.14]})
    fig.patch.set_facecolor("#FFFFFF")

    # =========================================================================
    # LEFT PANEL: 20-step 768p/56f End-to-End Latency Ladder
    # =========================================================================
    configs = [
        ("NVFP4-HQ + Sparse\n(No Reserve — WDDM Cliff)", 324.28, 0.47, PALETTE["crimson"], "16.21 s/it"),
        ("NVFP4-HQ + Sparse + M3\n(No Reserve — WDDM Thrash)", 168.06, 0.91, PALETTE["rose"], "8.40 s/it"),
        ("INT8-ConvRot Dense\n(Baseline, 19.53 GiB)", 153.63, 1.00, PALETTE["slate"], "7.68 s/it"),
        ("NVFP4-HQ Dense\n(13.60 GiB, 170 FP4 + 30 BF16)", 149.07, 1.03, "#475569", "7.45 s/it"),
        ("INT8 + M3-Phase20\n(70% -> 45% -> OFF)", 124.25, 1.24, PALETTE["sky"], "6.21 s/it"),
        ("NVFP4-HQ + M3-Phase20\n(70% -> 45% -> OFF)", 117.57, 1.31, PALETTE["blue"], "5.88 s/it"),
        ("INT8 + Sparse + M3-Phase20\n(sol-attn tau=1.3)", 76.47, 2.01, PALETTE["teal"], "3.82 s/it"),
        ("NVFP4-HQ + Sparse + M3\n(--reserve-vram 3.5, Cold Init)", 69.35, 2.22, PALETTE["emerald"], "3.47 s/it"),
        ("NVFP4-HQ + Sparse + M3\n(--reserve-vram 3.5, Warm Loop)", 65.40, 2.35, "#047857", "3.27 s/it"),
    ]

    y_pos = np.arange(len(configs))
    times = [c[1] for c in configs]
    speedups = [c[2] for c in configs]
    colors = [c[3] for c in configs]
    labels = [c[0] for c in configs]

    bars = ax1.barh(y_pos, times, height=0.62, color=colors, edgecolor="#0F172A", linewidth=0.6, alpha=0.93, zorder=3)
    for idx in (7, 8):
        bars[idx].set_edgecolor("#B45309")
        bars[idx].set_linewidth(1.8)

    ax1.axvline(153.63, color=PALETTE["slate"], linestyle=":", linewidth=1.4, zorder=2)
    ax1.text(153.63, -0.66, "INT8 Baseline (153.63s)", fontsize=8.3, color="#475569",
             ha="center", va="bottom", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.2", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.7))

    for i, (t, sp, rate) in enumerate(zip(times, speedups, [c[4] for c in configs])):
        txt = f"{t:.2f}s  ({sp:.2f}x | {rate})"
        if t > 260:
            ax1.text(t - 8, i, txt, va="center", ha="right", fontsize=8.8, fontweight="bold", color="#FFFFFF", zorder=4)
        else:
            weight = "bold" if i >= 6 else "semibold"
            col = "#065F46" if i >= 7 else ("#991B1B" if i <= 1 else "#1E293B")
            ax1.text(t + 5, i, txt, va="center", ha="left", fontsize=8.6, fontweight=weight, color=col, zorder=4)

    # Callout placed in clean lower-right whitespace, pointing right past the warm-loop label
    ax1.annotate(
        "WDDM 16 GB Cliff Eliminated!\n324.3s -> 65.4s (4.96x faster\nvs. thrashing Sparse-Only)",
        xy=(222, 8.0),
        xytext=(218, 6.25),
        fontsize=8.5,
        fontweight="bold",
        color="#065F46",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#ECFDF5", edgecolor="#059669", lw=1.2),
        arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=-0.28", color="#059669", lw=1.6),
        zorder=5,
    )

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=8.5, fontweight="normal")
    ax1.set_ylim(8.65, -1.05)
    ax1.set_xlim(0, 355)
    ax1.set_xlabel("20-Step Total Sampling Latency (seconds, lower is better)", fontsize=10, fontweight="bold", labelpad=8)
    ax1.set_title("A. 20-Step 768p/56f Latency Ladder & WDDM Cliff Fix", fontsize=11.8, fontweight="bold", pad=12, loc="left")
    ax1.grid(axis="x", zorder=1)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # =========================================================================
    # RIGHT PANEL: Speedup vs. SSIM Pareto Frontier (Gen 2 -> Gen 4)
    # =========================================================================
    ax2.axhspan(0.28, 0.455, color="#FEE2E2", alpha=0.42, zorder=0)
    ax2.text(0.39, 0.292, "Visual Collapse Zone (Gen 2 OASF & Gen 3 M2-ResCache)",
             fontsize=8.1, color="#991B1B", ha="left", va="bottom", style="italic", fontweight="semibold")

    ax2.axhspan(0.64, 0.84, color="#ECFDF5", alpha=0.38, zorder=0)
    ax2.text(0.39, 0.828, "20-Step Production Fidelity Band (LatentCos 0.90 - 0.96)",
             fontsize=8.3, color="#065F46", ha="left", va="top", fontweight="semibold")

    ax2.axvline(1.0, color=PALETTE["slate"], linestyle=":", linewidth=1.3, zorder=1)
    ax2.text(1.015, 0.618, "1.0x Baseline", fontsize=8.0, color="#475569", va="center", fontweight="semibold")

    # (name, speedup, ssim, group, xytext_abs, ha)
    points = [
        # Gen 2 & Gen 3 Failed (4-step Turbo)
        ("OASF-HQ\n(Gen 2, PSNR 9.0dB)", 0.97, 0.3512, "fail", (0.74, 0.365), "right"),
        ("OASF-Fast\n(Gen 2, Cos 0.185)", 1.06, 0.3521, "fail", (1.28, 0.335), "left"),
        ("M2-ResCache\n(Gen 3, collapse)", 1.10, 0.4217, "fail", (0.86, 0.432), "right"),
        ("M2+M3 Combo\n(Gen 3)", 1.25, 0.4112, "fail", (1.42, 0.418), "left"),

        # Gen 4 4-Step Turbo
        ("Sparse-Only (4-step)\nWDDM/JIT 59.3s", 0.61, 0.5377, "turbo", (0.61, 0.578), "center"),
        ("M3-ToMe35\n(4-step)", 1.12, 0.5480, "turbo", (1.12, 0.585), "center"),
        ("M3-60 (4-step)", 1.34, 0.5181, "turbo", (1.36, 0.480), "center"),
        ("M3-Phase (4-step)", 1.34, 0.5295, "turbo", (1.50, 0.562), "center"),
        ("Sparse + M3-Phase\n(4-step Turbo, 21.9s)", 1.64, 0.5278, "turbo_best", (1.84, 0.485), "center"),

        # Gen 4 20-Step Standard (INT8)
        ("INT8 + M3-Phase20\n(124.3s, Cos 0.902)", 1.24, 0.6737, "s20_int8", (1.17, 0.648), "center"),
        ("INT8 + Sparse + M3\n(76.5s, Cos 0.908)", 2.01, 0.6783, "s20_int8", (2.01, 0.646), "center"),

        # Gen 4 20-Step Standard (NVFP4-HQ)
        ("NVFP4-HQ + Sparse\n(WDDM Cliff 324s, Cos 0.962)", 0.47, 0.7722, "cliff", (0.50, 0.730), "left"),
        ("NVFP4-HQ + Sparse + M3\n(No Reserve 168s)", 0.91, 0.7554, "cliff", (0.91, 0.695), "center"),
        ("NVFP4-HQ + M3-Phase20\n(117.6s, PSNR 18.9dB)", 1.31, 0.7489, "s20_nvfp4", (1.50, 0.713), "center"),
        ("CHAMPION: NVFP4-HQ + Sparse + M3\n(--reserve-vram 3.5)\n65.4s warm (2.35x) | 69.4s cold (2.22x)\nPSNR 19.39 dB | Cos 0.946 | SSIM 0.755",
         2.35, 0.7554, "champ", (2.04, 0.578), "center"),
    ]

    # Cold Init (2.22x) connected to Warm Loop (2.35x)
    ax2.plot([2.22, 2.35], [0.7554, 0.7554], color="#047857", linewidth=2.4, zorder=4)
    ax2.scatter([2.22], [0.7554], s=85, marker="D", facecolor="#A7F3D0", edgecolor="#047857", linewidth=1.4, zorder=5)

    # Dashed WDDM fix recovery arrow
    ax2.annotate(
        "",
        xy=(2.18, 0.7554),
        xytext=(0.95, 0.7554),
        arrowprops=dict(arrowstyle="->", linestyle="--", color="#059669", lw=1.7),
        zorder=3,
    )
    ax2.text(1.58, 0.778, "--reserve-vram 3.5 (+2.58x recovery, zero quality loss)",
             fontsize=8.1, color="#065F46", ha="center", va="bottom", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFFFF", edgecolor="#A7F3D0", alpha=0.94, lw=0.9),
             zorder=6)

    style_map = {
        "fail": dict(marker="X", s=110, facecolor=PALETTE["crimson"], edgecolor="#7F1D1D", lw=1.0),
        "turbo": dict(marker="s", s=85, facecolor=PALETTE["amber"], edgecolor="#92400E", lw=1.0),
        "turbo_best": dict(marker="s", s=115, facecolor="#EA580C", edgecolor="#7C2D12", lw=1.4),
        "s20_int8": dict(marker="o", s=105, facecolor=PALETTE["sky"], edgecolor="#075985", lw=1.2),
        "s20_nvfp4": dict(marker="D", s=105, facecolor=PALETTE["blue"], edgecolor="#1E3A8A", lw=1.2),
        "cliff": dict(marker="v", s=115, facecolor=PALETTE["rose"], edgecolor="#881337", lw=1.2),
        "champ": dict(marker="*", s=360, facecolor="#10B981", edgecolor="#B45309", lw=1.8),
    }

    for name, sp, ssim, grp, (tx, ty), ha in points:
        st = style_map[grp]
        ax2.scatter([sp], [ssim], zorder=6 if grp == "champ" else 5, **st)

        is_champ = (grp == "champ")
        bbox_kw = dict(boxstyle="round,pad=0.38", facecolor="#ECFDF5", edgecolor="#059669", lw=1.3) if is_champ else None
        font_col = "#064E3B" if is_champ else ("#991B1B" if grp in ("fail", "cliff") else "#1E293B")
        fs = 7.9 if is_champ else 7.6
        fw = "bold" if is_champ or grp == "turbo_best" else "normal"

        arrow_kw = dict(arrowstyle="->", connectionstyle="arc3,rad=0.18", color="#059669", lw=1.5) if is_champ else dict(arrowstyle="-", color="#94A3B8", lw=0.85)
        ax2.annotate(
            name,
            xy=(sp, ssim),
            xytext=(tx, ty),
            ha=ha,
            va="center",
            fontsize=fs,
            fontweight=fw,
            color=font_col,
            bbox=bbox_kw,
            arrowprops=arrow_kw,
            zorder=7,
        )

    legend_handles = [
        Line2D([0], [0], marker="*", color="w", label="Champion (20-step NVFP4+Sparse+M3+Resv)", markerfacecolor="#10B981", markeredgecolor="#B45309", markersize=13),
        Line2D([0], [0], marker="D", color="w", label="20-Step NVFP4-HQ", markerfacecolor=PALETTE["blue"], markeredgecolor="#1E3A8A", markersize=7.5),
        Line2D([0], [0], marker="o", color="w", label="20-Step INT8-ConvRot", markerfacecolor=PALETTE["sky"], markeredgecolor="#075985", markersize=8),
        Line2D([0], [0], marker="s", color="w", label="4-Step Turbo (INT8)", markerfacecolor=PALETTE["amber"], markeredgecolor="#92400E", markersize=7.5),
        Line2D([0], [0], marker="v", color="w", label="WDDM 16GB Thrashing Cliff", markerfacecolor=PALETTE["rose"], markeredgecolor="#881337", markersize=8),
        Line2D([0], [0], marker="X", color="w", label="Gen 2/3 Failed (Collapse)", markerfacecolor=PALETTE["crimson"], markeredgecolor="#7F1D1D", markersize=8),
    ]
    ax2.legend(handles=legend_handles, loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=7.6, framealpha=0.96)

    ax2.set_xlim(0.35, 2.52)
    ax2.set_ylim(0.28, 0.842)
    ax2.set_xlabel("End-to-End Speedup vs. Dense Baseline (higher is better)", fontsize=10, fontweight="bold", labelpad=8)
    ax2.set_ylabel("Visual Fidelity: Frame-Averaged SSIM vs. Reference (higher is better)", fontsize=10, fontweight="bold", labelpad=8)
    ax2.set_title("B. Speedup vs. Visual Quality Pareto Evolution (Gen 2 -> Gen 4)", fontsize=11.8, fontweight="bold", pad=12, loc="left")
    ax2.grid(True, zorder=1)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        "MiniMax H3 (33B Omni-DiT, 1344x768 / 56f) Acceleration Benchmarks on RTX 5070 Ti 16GB",
        fontsize=14,
        fontweight="bold",
        y=0.985,
        color="#0F172A",
    )
    fig.text(
        0.5, 0.01,
        "Verified ground-truth metrics (seed=42, res_multistep, S=17,357 tokens). 20-step NVFP4 quality evaluated vs. NVFP4-HQ Dense; INT8 & 4-step runs evaluated vs. INT8 Dense.",
        ha="center", fontsize=8.3, color="#64748B",
    )

    plt.tight_layout(rect=[0.0, 0.03, 1.0, 0.945])
    out_path = os.path.join(OUT_DIR, "h3_speed_quality_pareto.png")
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print("Saved:", out_path)


def make_chart2_step_latency_profile():
    """
    Chart 2: h3_step_latency_profile.png
    Exact per-step latency curves across steps 1..20 directly from tqdm logs.
    """
    steps = np.arange(1, 21)

    int8_base = [7.59, 7.75, 7.65, 7.63, 7.64, 7.65, 7.67, 7.62, 7.63, 7.68,
                 7.70, 7.70, 7.68, 7.71, 7.68, 7.68, 7.67, 7.70, 7.71, 7.68]

    int8_m3 = [6.19, 5.40, 5.40, 5.42, 5.43, 5.42, 5.41, 5.42, 5.41, 5.42,
               6.16, 6.15, 6.14, 6.14, 6.15, 7.69, 7.69, 7.68, 7.69, 7.70]

    int8_sp_m3 = [5.41, 5.37, 5.38, 5.37, 5.38, 3.40, 2.76, 2.80, 2.78, 2.81,
                  3.50, 3.09, 3.09, 3.09, 3.10, 4.13, 3.58, 3.59, 3.59, 3.57]

    nvfp4_thrash = [5.37, 5.15, 5.07, 5.09, 5.08, 12.17, 7.23, 7.28, 7.26, 7.29,
                    12.57, 8.62, 8.62, 8.60, 8.57, 14.74, 9.79, 9.81, 9.79, 9.83]

    nvfp4_resv = [8.01, 5.04, 4.88, 4.89, 4.95, 2.69, 2.30, 2.29, 2.29, 2.29,
                  2.85, 2.57, 2.56, 2.57, 2.57, 3.40, 3.04, 3.04, 3.04, 3.04]

    fig, ax = plt.subplots(figsize=(14.4, 7.5), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    phases = [
        (0.5, 5.5, "#EFF6FF", "#1D4ED8", "Phase 1 (Steps 1-5)\nM3-70% | Sparse OFF\nS = 11,712 (-32.5%)\nSteady: 4.89 s/it"),
        (5.5, 10.5, "#ECFDF5", "#047857", "Phase 2 (Steps 6-10)\nM3-70% + sol-attn ON\nS = 11,712 (-32.5%)\nSteady: 2.29 s/it (3.35x!)"),
        (10.5, 15.5, "#F0FDFA", "#0F766E", "Phase 3 (Steps 11-15)\nM3-45% + sol-attn ON\nS = 13,728 (-20.9%)\nSteady: 2.56 s/it (3.00x)"),
        (15.5, 20.5, "#FEFCE8", "#A16207", "Phase 4 (Steps 16-20)\nM3 OFF (100% Full) + Sparse\nS = 17,357 (Full Polish)\nSteady: 3.04 s/it (2.53x)"),
    ]
    for x0, x1, bg, col, label in phases:
        ax.axvspan(x0, x1, color=bg, alpha=0.65, zorder=0)
        ax.axvline(x1, color="#94A3B8", linestyle="--", linewidth=0.9, alpha=0.7, zorder=1)
        ax.text((x0 + x1) / 2, 15.95, label, ha="center", va="top", fontsize=8.3,
                fontweight="bold", color=col,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFFFFF", edgecolor=col, alpha=0.92, lw=0.9),
                zorder=5)

    ax.plot(steps, nvfp4_thrash, color=PALETTE["crimson"], linestyle="--", linewidth=2.0, marker="v", markersize=6.2,
            label="NVFP4-HQ + Sparse + M3 (No Reserve — WDDM Thrashing: 168.1s, 8.40 s/it)", alpha=0.88, zorder=3)
    ax.plot(steps, int8_base, color=PALETTE["slate"], linestyle="-", linewidth=2.2, marker="o", markersize=5.0,
            label="INT8-ConvRot Baseline-20 (Dense, 153.6s, 7.68 s/it)", alpha=0.9, zorder=3)
    ax.plot(steps, int8_m3, color=PALETTE["sky"], linestyle="-.", linewidth=2.0, marker="s", markersize=5.0,
            label="INT8 + M3-Phase20 (124.3s, 6.21 s/it, 1.24x)", alpha=0.88, zorder=3)
    ax.plot(steps, int8_sp_m3, color=PALETTE["purple"], linestyle="-", linewidth=2.2, marker="^", markersize=5.8,
            label="INT8 + Sparse + M3-Phase20 (76.5s, 3.82 s/it, 2.01x)", alpha=0.9, zorder=4)
    ax.plot(steps, nvfp4_resv, color=PALETTE["emerald"], linestyle="-", linewidth=3.2, marker="D", markersize=6.5,
            markerfacecolor="#10B981", markeredgecolor="#064E3B", markeredgewidth=1.0,
            label="NVFP4-HQ + Sparse + M3 + --reserve-vram 3.5 (65.4s warm / 69.4s cold, 2.35x)", zorder=6)

    ax.annotate("Cold Model Init\n(8.01 s/it, step 1 only)", xy=(1, 8.01), xytext=(1.55, 10.65),
                fontsize=8.1, fontweight="semibold", color="#065F46",
                arrowprops=dict(arrowstyle="->", color="#059669", lw=1.3),
                bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFFFFF", edgecolor="#10B981", lw=0.9), zorder=7)

    ax.annotate("Peak Speed: 2.29 s/it\n(3.35x vs. INT8 7.68 s/it!)", xy=(8, 2.29), xytext=(7.2, 0.78),
                fontsize=8.7, fontweight="bold", color="#064E3B",
                arrowprops=dict(arrowstyle="->", color="#059669", lw=1.6),
                bbox=dict(boxstyle="round,pad=0.32", facecolor="#D1FAE5", edgecolor="#059669", lw=1.1), zorder=7)

    ax.annotate("WDDM Paging Spikes!\n(12.17s -> 12.57s -> 14.74s)\nseq_len changes trigger\nsol-attn workspace realloc",
                xy=(16, 14.74), xytext=(12.45, 11.45),
                fontsize=8.0, fontweight="semibold", color="#991B1B",
                arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=1.4),
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#FEF2F2", edgecolor=PALETTE["crimson"], lw=1.0), zorder=7)

    ax.annotate("Note: NVFP4-HQ + Sparse-Only (no reserve)\npeaked at 52.01 s/it (step 6) & held 16.21 s/it\n(above chart y-axis ceiling)",
                xy=(6, 12.17), xytext=(1.0, 12.35),
                fontsize=7.7, color="#7F1D1D", style="italic",
                bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFF1F2", edgecolor="#FDA4AF", lw=0.8), zorder=5)

    for sx, sy, lbl in [(4, 4.89, "4.89s"), (13, 2.56, "2.56s"), (18, 3.04, "3.04s")]:
        ax.text(sx, sy - 0.50, lbl, ha="center", va="top", fontsize=8.5, fontweight="bold", color="#065F46", zorder=7)

    ax.annotate("+0.36s shape switch\n(S: 13.7k -> 17.4k)", xy=(16, 3.40), xytext=(16.55, 5.25),
                fontsize=7.9, color="#0F766E", fontweight="semibold",
                arrowprops=dict(arrowstyle="->", color="#0F766E", lw=1.1), zorder=7)

    ax.set_xticks(steps)
    ax.set_xlim(0.5, 20.5)
    ax.set_ylim(0.0, 16.6)
    ax.set_xlabel("Denoising Step Index (20-Step Standard Schedule, No LoRA, 1344x768 / 56 frames)", fontsize=10.2, fontweight="bold", labelpad=8)
    ax.set_ylabel("Per-Step Latency (seconds / iteration)", fontsize=10.2, fontweight="bold", labelpad=8)
    ax.set_title("Per-Step Latency Dynamics: 4-Phase M3-Phase20 + sol-attn + NVFP4-HQ vs. INT8 Baseline & WDDM Thrashing",
                 fontsize=12.4, fontweight="bold", pad=12, loc="left")
    ax.grid(True, axis="y", zorder=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Place legend cleanly outside below the x-axis (0% overlap with any data curve!)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.125), frameon=True, facecolor="#F8FAFC",
              edgecolor="#CBD5E1", fontsize=8.4, ncol=2, columnspacing=1.8)

    plt.tight_layout(rect=[0.0, 0.04, 1.0, 1.0])
    out_path = os.path.join(OUT_DIR, "h3_step_latency_profile.png")
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print("Saved:", out_path)


def make_chart3_vram_and_rank_anatomy():
    """
    Chart 3: h3_vram_and_rank_anatomy.png
    Left:  16GB RTX 5070 Ti VRAM Budget Anatomy (Why --reserve-vram 3.5 kills WDDM thrashing)
    Right: Weight EffRank vs. Real Video Activation EffRank (~50x-150x Rank Collapse Gap)
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 7.1), dpi=300, gridspec_kw={"width_ratios": [1.14, 1.0]})
    fig.patch.set_facecolor("#FFFFFF")

    # =========================================================================
    # LEFT PANEL: 16GB VRAM Budget & WDDM Paging Anatomy
    # =========================================================================
    regimes = [
        "INT8-ConvRot\nDense\n(153.6s)",
        "NVFP4-HQ\nDense\n(149.1s)",
        "NVFP4-HQ + Sparse\nNo Reserve\n(324.3s CLIFF!)",
        "NVFP4-HQ + Sparse\n+ M3 (--reserve 3.5)\n(65.4s CHAMP!)",
    ]
    x = np.arange(len(regimes))
    resident_weights = np.array([12.4, 12.8, 14.44, 12.1])
    pytorch_acts = np.array([2.36, 2.36, 2.37, 2.15])
    os_wddm = np.array([0.8, 0.8, 0.8, 0.8])

    w = 0.50
    ax1.bar(x, resident_weights, w, label="Resident DiT Weights on GPU (comfy-aimdo)", color=PALETTE["blue"], edgecolor="#1E3A8A", lw=0.8, zorder=3)
    ax1.bar(x, pytorch_acts, w, bottom=resident_weights, label="PyTorch Activations + sol-attn Workspace (~2.2-2.4 GB)", color=PALETTE["teal"], edgecolor="#115E59", lw=0.8, zorder=3)
    ax1.bar(x, os_wddm, w, bottom=resident_weights + pytorch_acts, label="Windows Desktop / WDDM Driver Overhead (~0.8 GB)", color="#94A3B8", edgecolor="#475569", lw=0.8, zorder=3)

    totals = resident_weights + pytorch_acts + os_wddm
    ax1.bar([2], [totals[2] - 16.0], w, bottom=16.0, color="#FCA5A5", edgecolor=PALETTE["crimson"], hatch="///", lw=1.4,
            label="WDDM Spill into Shared System RAM (PCIe Page Fault Storm!)", zorder=4)

    # 16 GB ceiling line + clean non-overlapping label on the right
    ax1.axhline(16.0, color=PALETTE["crimson"], linestyle="--", linewidth=2.0, zorder=5)
    ax1.text(3.45, 16.25, "16.0 GB Physical VRAM Ceiling", ha="right", va="bottom",
             fontsize=8.4, fontweight="bold", color=PALETTE["crimson"],
             bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFFFFF", edgecolor="none", alpha=0.85), zorder=6)

    # Elevate all 4 callout boxes cleanly above y=18.5 with crisp arrows down to bar tops
    notes = [
        ("20.97 GB total\n(~8.6 GB streamed\nevery step)", 19.3, "#334155", "#F8FAFC", "#CBD5E1"),
        ("14.44 GB model\nRight at 16 GB edge\n(No sparse buffer)", 19.3, "#334155", "#F8FAFC", "#CBD5E1"),
        ("~17.6 GB demand!\nSpills >16 GB ->\nWDDM Thrashing\n(16.21 s/it!)", 19.8, "#991B1B", "#FEF2F2", PALETTE["crimson"]),
        ("3.5 GB Reserve\nCaps aimdo ->\n0 WDDM Faults!\n(2.29 s/it peak)", 19.8, "#065F46", "#ECFDF5", PALETTE["emerald"]),
    ]
    for i, (note, y_box, col, bg, ec) in enumerate(notes):
        ax1.annotate(
            note,
            xy=(i, totals[i] + 0.15),
            xytext=(i, y_box),
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="semibold",
            color=col,
            bbox=dict(boxstyle="round,pad=0.3", facecolor=bg, edgecolor=ec, lw=1.0),
            arrowprops=dict(arrowstyle="->", color=ec if i >= 2 else "#64748B", lw=1.2),
            zorder=7,
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(regimes, fontsize=8.4, fontweight="semibold")
    ax1.set_xlim(-0.55, 3.55)
    ax1.set_ylim(0, 24.4)
    ax1.set_ylabel("Peak GPU Memory Demand (GB)", fontsize=10, fontweight="bold")
    ax1.set_title("A. 16 GB VRAM Budget & Windows WDDM Thrashing Mechanism", fontsize=11.5, fontweight="bold", pad=12, loc="left")
    ax1.grid(axis="y", zorder=1)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=7.8, frameon=True,
               facecolor="#F8FAFC", edgecolor="#CBD5E1", ncol=1)

    # =========================================================================
    # RIGHT PANEL: Weight Effective Rank vs. Real Video Activation Effective Rank
    # =========================================================================
    blocks = ["Block 5\n(Early)", "Block 25\n(Middle)", "Block 40\n(Late)"]
    bx = np.arange(len(blocks))
    bw = 0.21

    w_q_rank = [2733.6, 3303.8, 2859.8]      # exp_out.txt
    w_mlp_rank = [4236.9, 4249.6, 3921.6]    # exp_out.txt
    act_s0_rank = [31.4, 22.4, 51.6]         # exp_real_out.txt Step 0
    act_s3_rank = [29.6, 42.6, 60.9]         # exp_real_out.txt Step 3

    ax2.bar(bx - 1.5 * bw, w_mlp_rank, bw, label="Weight EffRank: MLP Gate (exp_out.txt)", color="#334155", edgecolor="#0F172A", lw=0.7, zorder=3)
    ax2.bar(bx - 0.5 * bw, w_q_rank, bw, label="Weight EffRank: Attn W_Q (exp_out.txt)", color=PALETTE["slate"], edgecolor="#1E293B", lw=0.7, zorder=3)
    ax2.bar(bx + 0.5 * bw, act_s0_rank, bw, label="Real Activation EffRank: Step 0 (sigma=1.0)", color=PALETTE["teal"], edgecolor="#115E59", lw=0.7, zorder=3)
    ax2.bar(bx + 1.5 * bw, act_s3_rank, bw, label="Real Activation EffRank: Step 3 (sigma=0.8)", color=PALETTE["emerald"], edgecolor="#065F46", lw=0.7, zorder=3)

    ax2.set_yscale("log")
    ax2.set_ylim(10, 14000)

    for i in range(len(blocks)):
        ax2.text(bx[i] - 1.5 * bw, w_mlp_rank[i] * 1.13, f"{w_mlp_rank[i]:.0f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1E293B")
        ax2.text(bx[i] - 0.5 * bw, w_q_rank[i] * 1.13, f"{w_q_rank[i]:.0f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#475569")
        ax2.text(bx[i] + 0.5 * bw, act_s0_rank[i] * 1.15, f"{act_s0_rank[i]:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0F766E")
        ax2.text(bx[i] + 1.5 * bw, act_s3_rank[i] * 1.15, f"{act_s3_rank[i]:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#065F46")

    ax2.annotate(
        "",
        xy=(1 + 0.5 * bw, 38),
        xytext=(1 - 0.5 * bw, 2850),
        arrowprops=dict(arrowstyle="<->", color=PALETTE["amber"], lw=1.8),
        zorder=6,
    )
    ax2.text(1.02, 340, "~147x Rank Gap!\nWeights = Full-Rank\nVideo Tokens = Sparse",
             ha="center", va="center", fontsize=8.2, fontweight="bold", color="#92400E",
             bbox=dict(boxstyle="round,pad=0.32", facecolor="#FFFBEB", edgecolor=PALETTE["amber"], lw=1.1), zorder=7)

    ax2.set_xticks(bx)
    ax2.set_xticklabels(blocks, fontsize=9.0, fontweight="semibold")
    ax2.set_ylabel("Roy-Vetterli Effective Rank (Log Scale)", fontsize=10, fontweight="bold")
    ax2.set_title("B. Why Gen 1 Failed & Gen 4 Won: Weight vs. Token Rank", fontsize=11.5, fontweight="bold", pad=12, loc="left")
    ax2.grid(axis="y", which="both", alpha=0.55, zorder=1)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=7.8, frameon=True,
               facecolor="#F8FAFC", edgecolor="#CBD5E1", ncol=1)

    fig.suptitle(
        "Systems & Spectral Root-Cause Analysis on MiniMax H3 (50-Block DiT, D = 5,376)",
        fontsize=13.8,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5, 0.008,
        "Left: comfy-aimdo model_size (20.97 GB INT8 / 14.44 GB NVFP4-HQ) & measured PeakAlloc (2.36-2.38 GB). Right: exact SVD EffRank from exp_out.txt & exp_real_out.txt.",
        ha="center", fontsize=8.2, color="#64748B",
    )

    plt.tight_layout(rect=[0.0, 0.04, 1.0, 0.945])
    out_path = os.path.join(OUT_DIR, "h3_vram_and_rank_anatomy.png")
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print("Saved:", out_path)


if __name__ == "__main__":
    make_chart1_speed_quality_pareto()
    make_chart2_step_latency_profile()
    make_chart3_vram_and_rank_anatomy()
    print("All 3 charts regenerated cleanly!")
