"""Generate publication-quality vector PDF and 300-DPI PNG figures for paper/main.tex.

All values are taken verbatim from verified experimental logs (Experiments C4, D, E, F, G).
"""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path(__file__).resolve().parents[1] / "paper" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Clean academic styling
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})


def make_fig1():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.85), dpi=300)

    # --- Panel (a): Compression-dependent sensitivity of K8 x 0.3 on 16K WT2 ---
    labels_a = ["Dense\nFP16", "1.0 BPW\n(FW-1k)", "0.5 BPW\n(FW-1k)", "0.5 BPW\n(WT2-200)"]
    rel_dppl = [1.25, -0.03, -0.21, -0.36]  # exact % ΔPPL on 16K WT2
    impr_txt = ["12/64", "32/64", "46/64", "55/64"]
    colors_a = ["#c0392b", "#7f8c8d", "#2980b9", "#1f618d"]

    x = np.arange(len(labels_a))
    bars = ax1.bar(x, rel_dppl, width=0.55, color=colors_a, edgecolor="black", linewidth=0.6, zorder=3)
    ax1.axhline(0.0, color="black", linewidth=0.8, zorder=2)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_a)
    ax1.set_ylabel("WT2 Relative $\\Delta$PPL (%)")
    ax1.set_title("(a) $K_8 \\times 0.3$ Sensitivity Across Bitrates")
    ax1.set_ylim(-0.85, 1.65)

    for bar, val, imp in zip(bars, rel_dppl, impr_txt):
        y_off = 0.05 if val >= 0 else -0.06
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + y_off,
            f"{val:+.2f}%\n({imp})",
            ha="center",
            va="bottom" if val >= 0 else "top",
            fontsize=7.2,
        )

    # --- Panel (b): Experiment D (0.5 BPW FW-1000) In-Domain FineWeb ΔPPL with 95% CI ---
    conds_b = [
        "K15 × 0.3 (late)",
        "QK_comp_L8 (sanity)",
        "K8 × 0.3 (spike)",
        "K8 match K15",
        "K0 × 0.3 (spike)",
        "K2 × 0.3 (early)",
        "K1 × 0.3 (spike)",
    ]
    means_b = [-0.18, 0.03, 0.12, 0.15, 0.38, 0.41, 3.39]
    ci_lo_b = [-0.37, -0.08, -0.09, 0.00, -0.20, -0.14, 2.44]
    ci_hi_b = [-0.02, 0.13, 0.33, 0.30, 0.99, 0.90, 4.29]
    err_lo = [m - lo for m, lo in zip(means_b, ci_lo_b)]
    err_hi = [hi - m for m, hi in zip(means_b, ci_hi_b)]
    colors_b = ["#27ae60", "#7f8c8d", "#e67e22", "#e67e22", "#d35400", "#d35400", "#c0392b"]

    y = np.arange(len(conds_b))
    ax2.axvline(0.0, color="black", linewidth=0.8, zorder=2)
    ax2.barh(
        y,
        means_b,
        xerr=[err_lo, err_hi],
        height=0.58,
        color=colors_b,
        edgecolor="black",
        linewidth=0.6,
        capsize=2.5,
        error_kw={"elinewidth": 0.9, "ecolor": "#222222"},
        zorder=3,
    )
    ax2.set_yticks(y)
    ax2.set_yticklabels(conds_b)
    ax2.set_xlabel("Disjoint FineWeb $\\Delta$PPL (95% Boot CI)")
    ax2.set_title("(b) Exp. D: Early vs. Late $k_{\\text{proj}}$ (0.5 BPW)")
    ax2.set_xlim(-0.65, 4.65)

    plt.tight_layout(w_pad=1.6)
    fig.savefig(OUT_DIR / "fig1_compression_sensitivity.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig1_compression_sensitivity.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def make_fig2():
    # Exact 10-seed values from Experiment G log (1.0 BPW FW-1000)
    rl_rep3 = [0.581, 0.558, 0.553, 0.572, 0.614, 0.572, 0.581, 0.617, 0.589, 0.575]
    rl_fw   = [-0.00, +0.03, +0.03, -0.04, -0.09, +0.03, +0.03, +0.05, +0.03, -0.05]

    rs_rep3 = [0.567, 0.539, 0.583, 0.567, 0.561, 0.533, 0.561, 0.617, 0.578, 0.578]
    rs_fw   = [-0.06, -0.00, -0.04, +0.07, -0.03, +0.30, -0.06, +0.13, +0.02, -0.09]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.95), dpi=300)

    # --- Panel (a): Scatter of Unseen Rep3 vs Locked FineWeb ΔPPL ---
    ax1.fill_between([0.515, 0.600], -0.17, 0.0, color="#d5f5e3", alpha=0.5, zorder=1)
    ax1.axvline(0.600, color="#555555", linestyle=":", linewidth=0.9, zorder=2)
    ax1.axhline(0.0, color="#555555", linestyle=":", linewidth=0.9, zorder=2)

    ax1.scatter(rl_rep3, rl_fw, c="#2980b9", marker="o", s=34, alpha=0.88, edgecolor="black", linewidth=0.5, label="RandLayer (10 seeds)", zorder=4)
    ax1.scatter(rs_rep3, rs_fw, c="#27ae60", marker="^", s=38, alpha=0.88, edgecolor="black", linewidth=0.5, label="RandSubspace (10 seeds)", zorder=4)
    ax1.scatter([0.600], [0.000], c="black", marker="*", s=95, label="Baseline", zorder=5)
    ax1.scatter([0.608], [0.494], c="#c0392b", marker="X", s=75, edgecolor="black", linewidth=0.5, label="Contrastive Subspace", zorder=5)

    ax1.annotate(
        "Contrastive\n(+0.49, 0.608)",
        xy=(0.608, 0.494),
        xytext=(0.598, 0.25),
        ha="center",
        arrowprops={"arrowstyle": "->", "color": "#c0392b", "lw": 0.9},
        fontsize=7.2,
        color="#922b21",
        fontweight="bold",
    )
    ax1.text(0.517, -0.155, "Better than Baseline\n(lower Rep3 & PPL)", fontsize=6.8, color="#1e8449")

    ax1.set_xlabel("Unseen 12-Prompt 3-Gram Repetition (Rep3 $\\downarrow$)")
    ax1.set_ylabel("Locked FineWeb $\\Delta$PPL ($\\downarrow$)")
    ax1.set_title("(a) Locked FineWeb $\\Delta$PPL vs. Unseen Rep3")
    ax1.set_xlim(0.515, 0.630)
    ax1.set_ylim(-0.17, 0.58)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92)

    # --- Panel (b): 10-Seed Rep3 Distribution ---
    bp = ax2.boxplot(
        [rl_rep3, rs_rep3],
        positions=[1, 2],
        widths=0.42,
        showfliers=False,
        patch_artist=True,
        medianprops={"color": "black", "linewidth": 1.3},
        boxprops={"linewidth": 0.8},
        whiskerprops={"linewidth": 0.8},
        capprops={"linewidth": 0.8},
        zorder=3,
    )
    bp["boxes"][0].set_facecolor("#aed6f1")
    bp["boxes"][1].set_facecolor("#abebc6")

    # Overlay jittered individual seed points
    rng = np.random.default_rng(0)
    ax2.scatter(1 + rng.uniform(-0.08, 0.08, len(rl_rep3)), rl_rep3, c="#1f618d", s=20, zorder=4)
    ax2.scatter(2 + rng.uniform(-0.08, 0.08, len(rs_rep3)), rs_rep3, c="#1e8449", s=20, zorder=4)

    ax2.axhline(0.600, color="black", linestyle="--", linewidth=1.0, label="Baseline (0.600)", zorder=2)
    ax2.axhline(0.608, color="#c0392b", linestyle="-", linewidth=1.1, label="Contrastive (0.608)", zorder=2)

    ax2.set_xticks([1, 2])
    ax2.set_xticklabels(["RandLayer\n(8/10 beat all-3)", "RandSubspace\n(9/10 beat all-3)"])
    ax2.set_ylabel("Unseen 3-Gram Repetition (Rep3 $\\downarrow$)")
    ax2.set_title("(b) 10-Seed Unseen Repetition Distribution")
    ax2.set_ylim(0.520, 0.630)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.9)

    plt.tight_layout(w_pad=1.6)
    fig.savefig(OUT_DIR / "fig2_multiseed_random_vs_targeted.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig2_multiseed_random_vs_targeted.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    print("Generated figures in:", OUT_DIR)
    for f in sorted(OUT_DIR.iterdir()):
        print(f"  {f.name} ({f.stat().st_size / 1024:.1f} KB)")
