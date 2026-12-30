#!/usr/bin/env python3
"""Plot an interpretable summary of the interpolation-baseline JSON report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/downscaling/interpolation_baseline_summary.png"),
    )
    return parser.parse_args()


def variable_family(name: str) -> str:
    if "specific_humidity" in name:
        return "Humidity"
    if "wind" in name:
        return "Wind"
    if name.startswith("temperature_") or name == "2m_temperature":
        return "Temperature"
    if name.startswith("geopotential_"):
        return "Geopotential"
    return "Surface"


def compact_name(name: str) -> str:
    replacements = {
        "specific_humidity_": "q ",
        "u_component_of_wind_": "u ",
        "v_component_of_wind_": "v ",
        "geopotential_": "z ",
        "temperature_": "T ",
        "10m_u_component_of_wind": "u10",
        "10m_v_component_of_wind": "v10",
        "2m_temperature": "T2m",
        "mean_sea_level_pressure": "MSLP",
    }
    for prefix, replacement in replacements.items():
        if name == prefix or name.startswith(prefix):
            return name.replace(prefix, replacement, 1)
    return name


def main() -> None:
    args = parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    rows = [
        {
            "name": name,
            "label": compact_name(name),
            "family": variable_family(name),
            **metrics,
        }
        for name, metrics in report["per_variable"].items()
    ]

    family_order = ["Humidity", "Wind", "Temperature", "Geopotential", "Surface"]
    colors = {
        "Humidity": "#6f5bd3",
        "Wind": "#2878b5",
        "Temperature": "#d65f5f",
        "Geopotential": "#4b9b67",
        "Surface": "#d49435",
    }
    worst = sorted(rows, key=lambda row: row["normalized_rmse"], reverse=True)[:15]
    frames = report["data"]["number_of_frames"]
    variables = report["configuration"]["number_of_variables"]
    mean_nrmse = report["aggregate"]["mean_normalized_rmse"]
    mean_cycle = report["aggregate"]["mean_coarse_cycle_normalized_rmse"]

    figure = plt.figure(figsize=(15, 11), constrained_layout=True)
    grid = figure.add_gridspec(3, 2, height_ratios=(0.78, 2.3, 2.1))

    schematic = figure.add_subplot(grid[0, :])
    schematic.axis("off")
    schematic.text(
        0.5,
        1.18,
        "ERA5 1.40625° → 0.25° interpolation baseline",
        transform=schematic.transAxes,
        ha="center",
        va="center",
        fontsize=18,
        weight="bold",
        clip_on=False,
    )
    schematic.text(
        0.02,
        0.60,
        "128×256 coarse ERA5",
        ha="left",
        va="center",
        fontsize=13,
        weight="bold",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#e8f0f7", edgecolor="#7c9ab3"),
    )
    schematic.annotate(
        "",
        xy=(0.41, 0.60),
        xytext=(0.24, 0.60),
        arrowprops=dict(arrowstyle="->", linewidth=2, color="#4c5f70"),
    )
    schematic.text(
        0.325,
        0.78,
        "coordinate-aware\nbilinear remapping",
        ha="center",
        va="center",
        fontsize=10,
    )
    schematic.text(
        0.43,
        0.60,
        "721×1440 estimate",
        ha="left",
        va="center",
        fontsize=13,
        weight="bold",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#e7f3ea", edgecolor="#76a581"),
    )
    schematic.text(0.625, 0.60, "vs.", ha="center", va="center", fontsize=12)
    schematic.text(
        0.66,
        0.60,
        "0.25° ERA5 truth",
        ha="left",
        va="center",
        fontsize=13,
        weight="bold",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#f7ecdf", edgecolor="#be9565"),
    )
    schematic.text(
        0.82,
        0.15,
        f"{frames} frames  ·  {variables} variables\n"
        f"mean NRMSE {100 * mean_nrmse:.2f}%  ·  coarse-cycle {100 * mean_cycle:.2f}%",
        ha="center",
        va="center",
        fontsize=11,
        weight="bold",
    )

    bar_axis = figure.add_subplot(grid[1, 0])
    ordered = list(reversed(worst))
    y = np.arange(len(ordered))
    bar_axis.barh(
        y,
        [100 * row["normalized_rmse"] for row in ordered],
        color=[colors[row["family"]] for row in ordered],
        alpha=0.88,
    )
    bar_axis.set_yticks(y, [row["label"] for row in ordered])
    bar_axis.axvline(100 * mean_nrmse, color="#303030", linestyle="--", linewidth=1.4)
    bar_axis.text(
        100 * mean_nrmse + 0.25,
        len(ordered) - 0.3,
        f"all-variable mean {100 * mean_nrmse:.2f}%",
        fontsize=9,
        va="top",
    )
    bar_axis.set_xlabel("Normalized RMSE (% of target standard deviation)")
    bar_axis.set_title("Where interpolation loses the most fine-scale information", loc="left", weight="bold")
    bar_axis.spines[["top", "right"]].set_visible(False)
    bar_axis.grid(axis="x", alpha=0.22)

    scatter_axis = figure.add_subplot(grid[1, 1])
    for family in family_order:
        subset = [row for row in rows if row["family"] == family]
        if not subset:
            continue
        scatter_axis.scatter(
            [100 * row["normalized_rmse"] for row in subset],
            [100 * row["coarse_cycle_normalized_rmse"] for row in subset],
            s=40,
            alpha=0.8,
            label=family,
            color=colors[family],
        )
    for row in worst[:5]:
        scatter_axis.annotate(
            row["label"],
            (100 * row["normalized_rmse"], 100 * row["coarse_cycle_normalized_rmse"]),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=8,
        )
    scatter_axis.axvline(100 * mean_nrmse, color="#777777", linestyle=":", linewidth=1)
    scatter_axis.axhline(100 * mean_cycle, color="#777777", linestyle=":", linewidth=1)
    scatter_axis.set_xlabel("Fine-grid normalized RMSE (%)")
    scatter_axis.set_ylabel("Coarse-cycle normalized RMSE (%)")
    scatter_axis.set_title("Fine-scale loss versus coarse-field preservation", loc="left", weight="bold")
    scatter_axis.spines[["top", "right"]].set_visible(False)
    scatter_axis.grid(alpha=0.18)
    scatter_axis.legend(frameon=False, fontsize=9, ncols=2)

    family_axis = figure.add_subplot(grid[2, :])
    family_rows = [
        [100 * row["normalized_rmse"] for row in rows if row["family"] == family]
        for family in family_order
    ]
    boxes = family_axis.boxplot(
        family_rows,
        patch_artist=True,
        widths=0.55,
        showfliers=False,
        medianprops=dict(color="#222222", linewidth=1.5),
    )
    family_axis.set_xticks(range(1, len(family_order) + 1), family_order)
    for patch, family in zip(boxes["boxes"], family_order):
        patch.set_facecolor(colors[family])
        patch.set_alpha(0.38)
    random = np.random.default_rng(7)
    for index, (family, values) in enumerate(zip(family_order, family_rows), start=1):
        jitter = random.uniform(-0.12, 0.12, size=len(values))
        family_axis.scatter(
            index + jitter,
            values,
            s=24,
            color=colors[family],
            alpha=0.76,
            edgecolors="none",
        )
    family_axis.axhline(100 * mean_nrmse, color="#303030", linestyle="--", linewidth=1.3)
    family_axis.set_ylabel("Normalized RMSE (%)")
    family_axis.set_title("Interpolation error by variable family", loc="left", weight="bold")
    family_axis.spines[["top", "right"]].set_visible(False)
    family_axis.grid(axis="y", alpha=0.22)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=180, bbox_inches="tight")
    plt.close(figure)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
