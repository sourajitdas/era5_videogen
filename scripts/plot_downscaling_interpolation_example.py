#!/usr/bin/env python3
"""Plot one coarse/interpolated/fine ERA5 frame and its interpolation error."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from era5_videogen.downscaling.contracts import GridContract, load_variables
from era5_videogen.downscaling.data import PairedERA5FrameDataset
from era5_videogen.downscaling.remap import CoordinateBilinearRemapper


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coarse-root", type=Path, required=True)
    parser.add_argument("--fine-root", type=Path, required=True)
    parser.add_argument("--coarse-files-glob", default="test/*.h5")
    parser.add_argument("--fine-files-glob", default="test/test/*.h5")
    parser.add_argument(
        "--fine-grid-preset",
        choices=("weatherbench2-0p25",),
        default="weatherbench2-0p25",
    )
    parser.add_argument(
        "--variables-config", type=Path, default=Path("src/ae/config1.yaml")
    )
    parser.add_argument("--variable", default="2m_temperature")
    parser.add_argument(
        "--frame",
        default=None,
        help="Paired HDF5 basename, for example 2020_0093.h5; defaults to first pair.",
    )
    parser.add_argument(
        "--fine-latitude-flip",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Flip stored north-to-south fine rows into the coarse convention.",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/downscaling/interpolation_example.png"),
    )
    return parser.parse_args()


def resolve_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if value == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested, but CUDA is unavailable")
    return torch.device(value)


def display_transform(variable: str, values: np.ndarray) -> tuple[np.ndarray, str]:
    """Return plotting values and a compact physical-unit label."""

    if variable == "2m_temperature" or variable.startswith("temperature_"):
        return values - 273.15, "°C"
    if variable == "mean_sea_level_pressure":
        return values / 100.0, "hPa"
    if variable.startswith("specific_humidity_"):
        return values * 1000.0, "g kg⁻¹"
    if "wind" in variable:
        return values, "m s⁻¹"
    if variable.startswith("geopotential_"):
        return values, "m² s⁻²"
    return values, "native units"


def choose_frame(dataset: PairedERA5FrameDataset, requested: str | None) -> int:
    if requested is None:
        return 0
    matches = [index for index, pair in enumerate(dataset.pairs) if pair.name == requested]
    if not matches:
        examples = ", ".join(pair.name for pair in dataset.pairs[:5])
        raise SystemExit(
            f"frame {requested!r} is not a paired basename; first available: {examples}"
        )
    return matches[0]


def add_field(
    axis: plt.Axes,
    values: np.ndarray,
    *,
    title: str,
    longitude: np.ndarray,
    latitude: np.ndarray,
    vmin: float,
    vmax: float,
    cmap: str,
) -> matplotlib.image.AxesImage:
    longitude_step = float(np.median(np.diff(longitude)))
    latitude_step = float(np.median(np.diff(latitude)))
    image = axis.imshow(
        values,
        origin="lower",
        extent=(
            longitude[0] - longitude_step / 2,
            longitude[-1] + longitude_step / 2,
            latitude[0] - latitude_step / 2,
            latitude[-1] + latitude_step / 2,
        ),
        aspect="auto",
        interpolation="nearest",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        rasterized=True,
    )
    axis.set_title(title, loc="left", weight="bold")
    axis.set_xlim(0.0, 360.0)
    axis.set_ylim(-90.0, 90.0)
    axis.set_xticks(np.arange(0, 361, 60))
    axis.set_yticks(np.arange(-90, 91, 30))
    axis.grid(color="white", linewidth=0.4, alpha=0.35)
    return image


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    canonical_variables = load_variables(args.variables_config)
    if args.variable not in canonical_variables:
        raise SystemExit(
            f"unknown --variable {args.variable!r}; it is absent from "
            f"{args.variables_config}"
        )

    coarse_grid = GridContract.from_root(args.coarse_root)
    fine_grid = GridContract.from_preset(args.fine_root, args.fine_grid_preset)
    fine_latitude = fine_grid.latitude
    if args.fine_latitude_flip:
        fine_latitude = fine_latitude[::-1].copy()
    if not np.all(np.diff(fine_latitude) > 0):
        raise SystemExit("canonical fine latitude must be strictly ascending")

    dataset = PairedERA5FrameDataset(
        args.coarse_root,
        args.fine_root,
        coarse_files_glob=args.coarse_files_glob,
        fine_files_glob=args.fine_files_glob,
        variables=(args.variable,),
        coarse_shape=coarse_grid.shape,
        fine_shape=fine_grid.shape,
        fine_latitude_flip=args.fine_latitude_flip,
        max_pairs=None,
    )
    sample = dataset[choose_frame(dataset, args.frame)]
    coarse = sample["coarse"].unsqueeze(0).to(device)
    target = sample["fine"].unsqueeze(0).to(device)

    remapper = CoordinateBilinearRemapper(
        coarse_grid.latitude,
        coarse_grid.longitude,
        fine_latitude,
        fine_grid.longitude,
    ).to(device)
    with torch.no_grad():
        prediction = remapper(coarse)

    coarse_np = coarse[0, 0].detach().cpu().numpy()
    prediction_np = prediction[0, 0].detach().cpu().numpy()
    target_np = target[0, 0].detach().cpu().numpy()
    error_np = prediction_np - target_np

    coarse_plot, unit = display_transform(args.variable, coarse_np)
    prediction_plot, _ = display_transform(args.variable, prediction_np)
    target_plot, _ = display_transform(args.variable, target_np)
    # Offsets cancel for temperature, while scale conversions remain correct.
    error_plot = prediction_plot - target_plot

    common_values = np.concatenate((prediction_plot.ravel(), target_plot.ravel()))
    field_vmin, field_vmax = np.nanpercentile(common_values, (1.0, 99.0))
    error_limit = float(np.nanpercentile(np.abs(error_plot), 99.0))
    if not np.isfinite(error_limit) or error_limit == 0.0:
        error_limit = 1.0

    rmse = float(np.sqrt(np.mean(error_np.astype(np.float64) ** 2)))
    target_std = float(np.std(target_np.astype(np.float64)))
    nrmse = rmse / target_std if target_std > 0.0 else float("nan")
    correlation = float(np.corrcoef(prediction_np.ravel(), target_np.ravel())[0, 1])

    figure, axes = plt.subplots(
        2,
        2,
        figsize=(16, 8.7),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    coarse_image = add_field(
        axes[0, 0],
        coarse_plot,
        title="A. Coarse input (128×256)",
        longitude=coarse_grid.longitude,
        latitude=coarse_grid.latitude,
        vmin=field_vmin,
        vmax=field_vmax,
        cmap="viridis",
    )
    add_field(
        axes[0, 1],
        prediction_plot,
        title="B. Bilinear estimate (721×1440)",
        longitude=fine_grid.longitude,
        latitude=fine_latitude,
        vmin=field_vmin,
        vmax=field_vmax,
        cmap="viridis",
    )
    add_field(
        axes[1, 0],
        target_plot,
        title="C. True 0.25° ERA5 field",
        longitude=fine_grid.longitude,
        latitude=fine_latitude,
        vmin=field_vmin,
        vmax=field_vmax,
        cmap="viridis",
    )
    error_image = add_field(
        axes[1, 1],
        error_plot,
        title="D. Error: estimate − truth",
        longitude=fine_grid.longitude,
        latitude=fine_latitude,
        vmin=-error_limit,
        vmax=error_limit,
        cmap="RdBu_r",
    )

    for axis in axes[1]:
        axis.set_xlabel("Longitude (degrees east)")
    for axis in axes[:, 0]:
        axis.set_ylabel("Latitude (degrees north)")
    field_bar = figure.colorbar(
        coarse_image,
        ax=axes[:, 0],
        location="left",
        shrink=0.84,
        pad=0.055,
    )
    field_bar.set_label(f"{args.variable} ({unit})")
    error_bar = figure.colorbar(
        error_image,
        ax=axes[:, 1],
        location="right",
        shrink=0.84,
        pad=0.035,
    )
    error_bar.set_label(f"Error ({unit})")
    figure.suptitle(
        f"Interpolation baseline · {sample['name']} · {args.variable}\n"
        f"NRMSE {100 * nrmse:.2f}%  ·  correlation {correlation:.5f}  ·  device {device}",
        fontsize=16,
        weight="bold",
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=180, bbox_inches="tight")
    plt.close(figure)
    print("INTERPOLATION EXAMPLE COMPLETE")
    print(f"  frame:       {sample['name']}")
    print(f"  variable:    {args.variable}")
    print(f"  NRMSE:       {nrmse:.6f}")
    print(f"  correlation: {correlation:.6f}")
    print(f"  output:      {args.output.resolve()}")


if __name__ == "__main__":
    main()
