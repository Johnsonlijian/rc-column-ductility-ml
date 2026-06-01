"""
Consistent Matplotlib style for peer-reviewed figures (fonts, mathtext, export).

- **Text**: Times New Roman (or nearest serif fallback) — matches “新罗马” / common journal body font.
- **Mathtext**: ``mathtext.fontset = "stix"`` — pairs with Times for readable math (STIX, not DejaVu Sans).
- 300 dpi PNG/PDF; Type 42 fonts in PDF for journal-friendly editing.
- Ticks inward; minor style tweaks for print clarity.

**斜体/正体约定**（与常见 SCI/工程期刊一致，在 ``$...$`` 中实现）:
- 变量与标量量：用默认数学体（斜体），如 ``$\\mu$``, ``$\\hat{\\mu}$``, ``$f_c$``（$f$ 斜体、下标 c 为描述性文字用 ``\\mathrm{c}`` 若需全规范；本项目的 ``$f_c$`` 已用标准写法）。
- 有名称的常数/缩写/算子名：**正体** ``$\\mathrm{SHAP}$``, ``$\\mathrm{SD}$``；单位 ``(mm)`` 放在数学模式外为罗马体。
- 非变量的下标/标签：``$D_\\mathrm{eq}$``, ``$R^2_\\mathrm{random}$`` 中 ``\\mathrm{...}`` 表文字下标（正体）。
- 决定系数：图中统一为 ``$\\mathrm{R}^{2}$``、``$\\Delta\\mathrm{R}^{2}$``（$\\mathrm{R}$ 正体、上标 2），与许多期刊中“$R^2$ 为命名统计量”的写法一致。
- 纯英文说明语（非公式）使用普通正文字体，不强制斜体。
"""
from __future__ import annotations

import matplotlib as mpl

# 不使用 LaTeX 引擎，便于在 Windows/各环境复现
def apply_sci_figure_style() -> None:
    mpl.rcParams.update(
        {
            "font.size": 9.0,
            "font.family": "serif",
            "font.serif": [
                "Times New Roman",
                "Times",
                "Liberation Serif",
                "DejaVu Serif",
                "Nimbus Roman",
                "serif",
            ],
            "mathtext.default": "regular",
            # STIX 与 Times 系正文搭配，避免 dejavu sans 与衬线混用
            "mathtext.fontset": "stix",
            "axes.labelsize": 9.0,
            "axes.titlesize": 9.0,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 8.0,
            "figure.titlesize": 9.5,
            "axes.linewidth": 0.8,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.major.pad": 3.0,
            "ytick.major.pad": 3.0,
            "lines.linewidth": 1.0,
            "lines.markersize": 4.0,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
            "figure.autolayout": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_fig_both(fig, path_stem) -> None:
    """path_stem: Path or str without extension; writes .png and .pdf at 300 dpi."""
    from pathlib import Path

    p = Path(path_stem)
    fig.savefig(p.with_suffix(".png"), dpi=300, facecolor="white", edgecolor="none")
    fig.savefig(p.with_suffix(".pdf"), facecolor="white", edgecolor="none")


def feature_name_to_label(name: str) -> str:
    """Matplotlib mathtext labels for model features (PEER column names)."""
    spec = {
        "B_mm": r"$B$ (mm)",
        "H_mm": r"$H$ (mm)",
        "L_mm": r"$L$ (mm)",
        "D_eq_mm": r"$D_\mathrm{eq}$ (mm)",
        "fc_MPa": r"$f_\mathrm{c}$ (MPa)",
        "fy_long_MPa": r"$f_\mathrm{y}$ (MPa)",
        "rho_long": r"$\rho_\mathrm{l}$",
        "rho_trans": r"$\rho_\mathrm{t}$",
        "axial_load_kN": r"$N$ (kN)",
        # 量符号 *P*、*Δ* 为斜体，其间用长横
        "P_over_D": r"$P$–$\Delta$ index",
        "L_over_h": r"$L/h$",
        "aspect_BH": r"$B/H$",
    }
    if name in spec:
        return spec[name]
    return str(name).replace("_", " ")


def add_panel_letter(ax, letter: str, x: float = 0.02, y: float = 0.98) -> None:
    """(a)(b) 用正体加粗，不作斜体（期刊惯例）。"""
    ax.text(
        x,
        y,
        f"({letter})",
        transform=ax.transAxes,
        fontsize=10.0,
        fontweight="bold",
        style="normal",
        va="top",
        ha="left",
    )
