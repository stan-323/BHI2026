from __future__ import annotations

import argparse
import shutil
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PACKAGE = ROOT / "results" / "clean_package"
DEFAULT_STYLE = ROOT.parent / "作图标准" / "ieee_trans.mplstyle"

# Scheme A / Role Hierarchy from 作图标准/color_design.html.
C_PROPOSED = "#1B4F8A"
C_BASELINE = "#B03A2E"
C_LYAP = "#1E8449"
C_ABL_1 = "#6FA3D0"
C_ABL_2 = "#9DB8CE"
C_CONST = "#C8862E"
C_ENERGY = "#C0392B"
C_UTIL = "#E67E22"
C_REF = "#333333"
C_SPAN = "#D8E8F5"
C_GRID = "#D6DCE2"


def apply_ieee_style(style_path: Path) -> None:
    plt.style.use(str(style_path))
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "legend.frameon": False,
            "legend.handlelength": 1.45,
            "legend.handletextpad": 0.35,
            "legend.labelspacing": 0.25,
            "axes.titlesize": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "lines.linewidth": 1.05,
            "lines.markersize": 3.6,
            "grid.alpha": 0.45,
            "grid.linewidth": 0.35,
            "grid.color": C_GRID,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def save_figure(fig: plt.Figure, out_dir: Path, stem: str) -> list[Path]:
    paths = []
    fig.tight_layout(pad=0.25)
    for suffix in (".png", ".pdf", ".svg"):
        path = out_dir / f"{stem}{suffix}"
        if suffix == ".png":
            fig.savefig(path, dpi=600, bbox_inches="tight", pad_inches=0.02)
        else:
            fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
        paths.append(path)
    plt.close(fig)
    return paths


def backup_existing_pngs(package_dir: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = package_dir / f"_png_backup_before_ieee_redraw_{stamp}"
    backup_dir.mkdir(parents=True, exist_ok=False)
    for path in package_dir.glob("*.png"):
        if path.name.startswith("_"):
            continue
        shutil.copy2(path, backup_dir / path.name)
    return backup_dir


def set_percent_axis(ax: plt.Axes, top: float | None = None) -> None:
    ax.set_ylim(bottom=0.0)
    if top is not None:
        ax.set_ylim(0.0, top)
    ax.grid(axis="x", visible=False)


def method_label(name: str) -> str:
    return {
        "point": "Point estimate",
        "weighted_ours": "Uncertainty-aware",
        "constant_reserve": "Constant reserve",
        "Point estimate": "Point estimate",
        "Uncertainty-aware (ours)": "Uncertainty-aware",
        "Constant reserve": "Constant reserve",
    }.get(name, name)


def method_color(name: str) -> str:
    label = method_label(name)
    return {
        "Point estimate": C_BASELINE,
        "Uncertainty-aware": C_PROPOSED,
        "Constant reserve": C_CONST,
    }.get(label, C_REF)


def stress_spans(df: pd.DataFrame, column: str = "stress_window") -> list[tuple[float, float]]:
    if column not in df.columns:
        return []
    active = df[df[column].astype(bool)].sort_values("slot")
    if active.empty:
        return []
    slots = active["slot"].to_numpy(float)
    all_slots = np.sort(df["slot"].unique().astype(float))
    step = float(np.median(np.diff(all_slots))) if len(all_slots) > 1 else 1.0
    spans: list[tuple[float, float]] = []
    start = slots[0]
    prev = slots[0]
    for value in slots[1:]:
        if value > prev + 1.5 * step:
            spans.append((start, prev + step))
            start = value
        prev = value
    spans.append((start, prev + step))
    return spans


def shade_stress(ax: plt.Axes, df: pd.DataFrame) -> None:
    for start, end in stress_spans(df):
        ax.axvspan(start, end, color=C_SPAN, alpha=0.75, linewidth=0, zorder=0)
        ax.axvline(start, color="#777777", linestyle="--", linewidth=0.45, zorder=1)
        ax.axvline(end, color="#777777", linestyle="--", linewidth=0.45, zorder=1)


def plot_confidence_reliability(package_dir: Path) -> list[Path]:
    df = pd.read_csv(package_dir / "confidence_reliability_table.csv")
    fig, ax = plt.subplots(figsize=(3.5, 2.35))
    ax.errorbar(
        df["confidence_bin_center"],
        df["misclassification_rate_target"],
        yerr=df["ci95_target"],
        color=C_PROPOSED,
        ecolor=C_PROPOSED,
        marker="o",
        linestyle="-",
        capsize=2.0,
        zorder=3,
    )
    ax.set_title("Confidence tracks decision risk")
    ax.set_xlabel("Decision confidence")
    ax.set_ylabel("Stress-state misclassification rate")
    ax.set_xlim(0.05, 0.95)
    set_percent_axis(ax, top=max(df["misclassification_rate_target"] + df["ci95_target"]) * 1.18)
    return save_figure(fig, package_dir, "confidence_reliability_small_ci")


def plot_noise_sweep(package_dir: Path) -> list[Path]:
    df = pd.read_csv(package_dir / "noise_sweep_table.csv")
    fig, ax = plt.subplots(figsize=(3.5, 2.35))
    ax.errorbar(
        df["sigma_o_dB"],
        df["point_shortage_rate_target"],
        yerr=df["point_ci95_target"],
        marker="o",
        linestyle="--",
        color=C_BASELINE,
        ecolor=C_BASELINE,
        capsize=2.0,
        label="Point estimate",
        zorder=3,
    )
    ax.errorbar(
        df["sigma_o_dB"],
        df["proposed_shortage_rate_target"],
        yerr=df["proposed_ci95_target"],
        marker="s",
        linestyle="-",
        color=C_PROPOSED,
        ecolor=C_PROPOSED,
        capsize=2.0,
        label="Uncertainty-aware",
        zorder=4,
    )
    ax.set_title("Safety under observation noise")
    ax.set_xlabel(r"Observation noise $\sigma_o$ (dB)")
    ax.set_ylabel("Critical shortage rate")
    ax.legend(loc="upper left")
    set_percent_axis(ax, top=max(df["point_shortage_rate_target"] + df["point_ci95_target"]) * 1.22)
    return save_figure(fig, package_dir, "noise_sweep_small_ci")


def plot_kappa_frontier(package_dir: Path) -> list[Path]:
    df = pd.read_csv(package_dir / "kappa_frontier_table.csv").sort_values("kappa")
    fig, ax = plt.subplots(figsize=(3.5, 2.35))
    ax.errorbar(
        df["surface_served_ratio_target"],
        df["shortage_rate_target"],
        xerr=df["surface_ci95_target"],
        yerr=df["shortage_ci95_target"],
        marker="o",
        linestyle="-",
        color=C_PROPOSED,
        ecolor=C_PROPOSED,
        capsize=2.0,
        zorder=3,
    )
    for _, row in df.iterrows():
        ax.annotate(
            rf"$\kappa={row['kappa']:g}$",
            (row["surface_served_ratio_target"], row["shortage_rate_target"]),
            textcoords="offset points",
            xytext=(4, 3),
            fontsize=6,
            color=C_REF,
        )
    ax.set_title("Safety-service frontier")
    ax.set_xlabel("Surface served ratio")
    ax.set_ylabel("Critical shortage rate")
    ax.set_ylim(bottom=0.0)
    ax.margins(x=0.10, y=0.16)
    return save_figure(fig, package_dir, "kappa_frontier_small_ci")


def plot_heterogeneous_noise(package_dir: Path) -> list[Path]:
    df = pd.read_csv(package_dir / "heterogeneous_noise_table.csv")
    order = ["point", "weighted_ours", "constant_reserve"]
    df = df.set_index("method").reindex(order).reset_index()
    colors = [method_color(name) for name in df["method"]]
    fig, ax = plt.subplots(figsize=(3.5, 2.35))
    x = np.arange(len(df))
    ax.bar(
        x,
        df["shortage_rate_target"],
        yerr=df["shortage_ci95_target"],
        color=colors,
        edgecolor="#333333",
        linewidth=0.35,
        capsize=2.3,
        error_kw={"elinewidth": 0.6, "capthick": 0.6, "ecolor": "#222222"},
        width=0.62,
        zorder=3,
    )
    ax.set_xticks(x, [method_label(name).replace("Uncertainty-aware", "Uncertainty-\naware") for name in df["method"]])
    ax.set_title("Heterogeneous observation noise")
    ax.set_ylabel("Critical shortage rate")
    set_percent_axis(ax, top=max(df["shortage_rate_target"] + df["shortage_ci95_target"]) * 1.22)
    return save_figure(fig, package_dir, "heterogeneous_noise_small_ci")


def plot_certificate_behavior(package_dir: Path) -> list[Path]:
    df = pd.read_csv(package_dir / "certificate_compliance_table.csv")
    fig, ax = plt.subplots(figsize=(3.5, 2.35))
    for _, row in df.iterrows():
        label = method_label(row["method"])
        ax.scatter(
            row["warning_rate"],
            row["actual_shortage_rate"],
            s=22,
            color=method_color(label),
            edgecolor="#222222",
            linewidth=0.35,
            zorder=3,
        )
        offset = {
            "Point estimate": (-48, -2),
            "Uncertainty-aware": (4, 3),
            "Constant reserve": (4, 3),
        }[label]
        ax.annotate(label, (row["warning_rate"], row["actual_shortage_rate"]), textcoords="offset points", xytext=offset, fontsize=6, color=C_REF)
    ax.set_title("Certificate behavior and safety outcome")
    ax.set_xlabel("Certificate warning rate")
    ax.set_ylabel("Actual shortage rate")
    ax.set_xlim(df["warning_rate"].min() - 0.006, df["warning_rate"].max() + 0.012)
    ax.set_ylim(0.0, max(df["actual_shortage_rate"]) * 1.16)
    return save_figure(fig, package_dir, "certificate_behavior")


def plot_gp_validation(package_dir: Path) -> list[Path]:
    df = pd.read_csv(package_dir / "gp_validation_dualband_table.csv")
    labels = ["HFSS prior\nonly", "Plain GP", "EQS-prior\nGP"]
    x = np.arange(len(df))
    width = 0.34
    fig, ax = plt.subplots(figsize=(3.5, 2.35))
    ax.bar(
        x - width / 2,
        df["rmse_13_56MHz_dB"],
        width,
        color=C_PROPOSED,
        edgecolor="#333333",
        linewidth=0.3,
        label="13.56 MHz",
        zorder=3,
    )
    ax.bar(
        x + width / 2,
        df["rmse_40MHz_dB"],
        width,
        color=C_UTIL,
        edgecolor="#333333",
        linewidth=0.3,
        label="40 MHz",
        zorder=3,
    )
    ax.set_xticks(x, labels)
    ax.set_title("Two-band GP validation")
    ax.set_ylabel("LOO RMSE (dB)")
    ax.legend(loc="upper right")
    ax.set_ylim(0.0, max(df["rmse_13_56MHz_dB"].max(), df["rmse_40MHz_dB"].max()) * 1.18)
    ax.grid(axis="x", visible=False)
    return save_figure(fig, package_dir, "gp_validation_dualband")


def plot_mechanism_confidence_reserve(package_dir: Path) -> list[Path]:
    df = pd.read_csv(package_dir / "mechanism_trajectory_table.csv")
    fig, ax = plt.subplots(figsize=(3.5, 2.35))
    shade_stress(ax, df)
    ax.plot(df["slot"], df["decision_confidence_ours"], color=C_PROPOSED, linestyle="-", label="Decision confidence", zorder=3)
    ax.plot(df["slot"], df["reserve_boost_ours"], color=C_CONST, linestyle="-", label="Reserve boost", zorder=4)
    ax.set_title("Confidence and reserve boost")
    ax.set_xlabel("Slot")
    ax.set_ylabel("Value")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(loc="lower right")
    return save_figure(fig, package_dir, "mechanism_confidence_reserve")


def plot_mechanism_energy_share(package_dir: Path) -> list[Path]:
    df = pd.read_csv(package_dir / "mechanism_trajectory_table.csv")
    fig, ax = plt.subplots(figsize=(3.5, 2.35))
    shade_stress(ax, df)
    ax.plot(df["slot"], df["energy_share_uE_point"], color=C_BASELINE, linestyle="--", label="Point estimate", zorder=3)
    ax.plot(df["slot"], df["energy_share_uE_ours"], color=C_PROPOSED, linestyle="-", label="Uncertainty-aware", zorder=4)
    ax.set_title("Critical-node energy allocation")
    ax.set_xlabel("Slot")
    ax.set_ylabel(r"Energy-support share $u_i^E$")
    ax.legend(loc="upper left")
    ax.margins(y=0.12)
    return save_figure(fig, package_dir, "mechanism_energy_share")


def plot_mechanism_energy_trajectory(package_dir: Path) -> list[Path]:
    df = pd.read_csv(package_dir / "mechanism_trajectory_table.csv")
    fig, ax = plt.subplots(figsize=(3.5, 2.35))
    shade_stress(ax, df)
    ax.plot(df["slot"], df["point_energy"], color=C_BASELINE, linestyle="--", label="Point estimate", zorder=3)
    ax.plot(df["slot"], df["ours_energy"], color=C_PROPOSED, linestyle="-", label="Uncertainty-aware", zorder=4)
    ax.plot(df["slot"], df["E_min"], color=C_REF, linestyle=":", linewidth=0.8, label=r"$E_{\min}$", zorder=2)
    ax.set_title("Implant energy trajectory")
    ax.set_xlabel("Slot")
    ax.set_ylabel("Implant energy")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 0.02), ncol=3, fontsize=6, handlelength=1.1, columnspacing=0.7)
    ax.margins(y=0.12)
    return save_figure(fig, package_dir, "mechanism_energy_trajectory")


PLOTTERS = [
    plot_certificate_behavior,
    plot_confidence_reliability,
    plot_gp_validation,
    plot_heterogeneous_noise,
    plot_kappa_frontier,
    plot_mechanism_confidence_reserve,
    plot_mechanism_energy_share,
    plot_mechanism_energy_trajectory,
    plot_noise_sweep,
]


def redraw(package_dir: Path, style_path: Path, *, backup: bool = True) -> tuple[Path | None, list[Path]]:
    package_dir = package_dir.resolve()
    style_path = style_path.resolve()
    if not package_dir.exists():
        raise FileNotFoundError(package_dir)
    if not style_path.exists():
        raise FileNotFoundError(style_path)
    backup_dir = backup_existing_pngs(package_dir) if backup else None
    apply_ieee_style(style_path)
    outputs: list[Path] = []
    for plotter in PLOTTERS:
        outputs.extend(plotter(package_dir))
    return backup_dir, outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Redraw clean_package figures with the IEEE style standard.")
    parser.add_argument("--package-dir", type=Path, default=DEFAULT_PACKAGE)
    parser.add_argument("--style", type=Path, default=DEFAULT_STYLE)
    parser.add_argument("--no-backup", action="store_true")
    args = parser.parse_args()
    backup_dir, outputs = redraw(args.package_dir, args.style, backup=not args.no_backup)
    if backup_dir is not None:
        print(f"backup: {backup_dir}")
    for path in outputs:
        print(path)


if __name__ == "__main__":
    main()
