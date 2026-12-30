#!/usr/bin/env python3
"""Evaluate coordinate-aware bilinear interpolation on paired ERA5 frames.

This is the non-learned Step-2 baseline. It reads only the requested variables,
canonicalizes fine latitude to the coarse south-to-north convention, performs
periodic longitude interpolation on the selected device, and writes aggregate
metrics without saving full 0.25-degree predictions.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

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
    parser.add_argument(
        "--variables",
        default=None,
        help="Optional comma-separated subset; canonical config order is retained.",
    )
    parser.add_argument(
        "--fine-latitude-flip",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Flip stored north-to-south fine rows into the coarse convention.",
    )
    parser.add_argument(
        "--max-pairs",
        type=int,
        default=8,
        help="Evenly spaced paired frames to evaluate; 0 evaluates all pairs.",
    )
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/downscaling/interpolation_baseline.json"),
    )
    return parser.parse_args()


def _resolve_variables(args: argparse.Namespace) -> tuple[str, ...]:
    canonical = load_variables(args.variables_config)
    if args.variables is None:
        return canonical
    requested = {item.strip() for item in args.variables.split(",") if item.strip()}
    unknown = sorted(requested - set(canonical))
    if unknown:
        raise SystemExit(f"unknown variables requested: {unknown}")
    selected = tuple(name for name in canonical if name in requested)
    if not selected:
        raise SystemExit("--variables selected no variables")
    return selected


def _resolve_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if value == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested, but CUDA is unavailable")
    return torch.device(value)


def _reduce_channels(values: torch.Tensor) -> np.ndarray:
    return (
        values.to(dtype=torch.float64)
        .sum(dim=(0, 2, 3))
        .detach()
        .cpu()
        .numpy()
    )


def main() -> None:
    args = parse_args()
    variables = _resolve_variables(args)
    device = _resolve_device(args.device)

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
        variables=variables,
        coarse_shape=coarse_grid.shape,
        fine_shape=fine_grid.shape,
        fine_latitude_flip=args.fine_latitude_flip,
        max_pairs=args.max_pairs,
    )
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )

    upsampler = CoordinateBilinearRemapper(
        coarse_grid.latitude,
        coarse_grid.longitude,
        fine_latitude,
        fine_grid.longitude,
    ).to(device)
    cycle_downsampler = CoordinateBilinearRemapper(
        fine_latitude,
        fine_grid.longitude,
        coarse_grid.latitude,
        coarse_grid.longitude,
    ).to(device)

    channels = len(variables)
    squared_error = np.zeros(channels, dtype=np.float64)
    absolute_error = np.zeros(channels, dtype=np.float64)
    latitude_squared_error = np.zeros(channels, dtype=np.float64)
    target_sum = np.zeros(channels, dtype=np.float64)
    target_squared_sum = np.zeros(channels, dtype=np.float64)
    cycle_squared_error = np.zeros(channels, dtype=np.float64)
    coarse_sum = np.zeros(channels, dtype=np.float64)
    coarse_squared_sum = np.zeros(channels, dtype=np.float64)
    frame_names: list[str] = []

    latitude_weights = torch.cos(
        torch.deg2rad(torch.as_tensor(fine_latitude, dtype=torch.float32))
    ).clamp_min(0.0)
    latitude_weights = latitude_weights.to(device)[None, None, :, None]

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    with torch.no_grad():
        for frame_index, batch in enumerate(loader, start=1):
            coarse = batch["coarse"].to(device, non_blocking=True)
            target = batch["fine"].to(device, non_blocking=True)
            prediction = upsampler(coarse)
            error = prediction - target
            cycle = cycle_downsampler(prediction)
            cycle_error = cycle - coarse

            squared_error += _reduce_channels(error.square())
            absolute_error += _reduce_channels(error.abs())
            latitude_squared_error += _reduce_channels(
                error.square() * latitude_weights
            )
            target_sum += _reduce_channels(target)
            target_squared_sum += _reduce_channels(target.square())
            cycle_squared_error += _reduce_channels(cycle_error.square())
            coarse_sum += _reduce_channels(coarse)
            coarse_squared_sum += _reduce_channels(coarse.square())

            name = batch["name"][0]
            frame_names.append(name)
            if args.log_every > 0 and (
                frame_index % args.log_every == 0 or frame_index == len(dataset)
            ):
                print(f"evaluated {frame_index}/{len(dataset)}: {name}", flush=True)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start

    fine_count = float(len(dataset) * fine_grid.shape[0] * fine_grid.shape[1])
    coarse_count = float(
        len(dataset) * coarse_grid.shape[0] * coarse_grid.shape[1]
    )
    latitude_count = float(
        len(dataset) * fine_grid.shape[1] * latitude_weights.sum().item()
    )
    target_mean = target_sum / fine_count
    target_variance = np.maximum(
        target_squared_sum / fine_count - target_mean**2, 0.0
    )
    target_std = np.sqrt(target_variance)
    coarse_mean = coarse_sum / coarse_count
    coarse_variance = np.maximum(
        coarse_squared_sum / coarse_count - coarse_mean**2, 0.0
    )
    coarse_std = np.sqrt(coarse_variance)

    rmse = np.sqrt(squared_error / fine_count)
    mae = absolute_error / fine_count
    latitude_rmse = np.sqrt(latitude_squared_error / latitude_count)
    normalized_rmse = np.divide(
        rmse,
        target_std,
        out=np.full_like(rmse, np.nan),
        where=target_std > 0,
    )
    cycle_rmse = np.sqrt(cycle_squared_error / coarse_count)
    cycle_normalized_rmse = np.divide(
        cycle_rmse,
        coarse_std,
        out=np.full_like(cycle_rmse, np.nan),
        where=coarse_std > 0,
    )

    per_variable = {
        name: {
            "rmse": float(rmse[index]),
            "mae": float(mae[index]),
            "latitude_weighted_rmse": float(latitude_rmse[index]),
            "target_std": float(target_std[index]),
            "normalized_rmse": float(normalized_rmse[index]),
            "coarse_cycle_rmse": float(cycle_rmse[index]),
            "coarse_cycle_normalized_rmse": float(cycle_normalized_rmse[index]),
        }
        for index, name in enumerate(variables)
    }
    report = {
        "method": "coordinate_bilinear_periodic_longitude",
        "status": "pass",
        "configuration": {
            "coarse_root": str(args.coarse_root.resolve()),
            "fine_root": str(args.fine_root.resolve()),
            "coarse_files_glob": args.coarse_files_glob,
            "fine_files_glob": args.fine_files_glob,
            "fine_grid_preset": args.fine_grid_preset,
            "fine_latitude_flip": args.fine_latitude_flip,
            "device": str(device),
            "number_of_variables": channels,
            "variables": list(variables),
        },
        "data": {
            "number_of_frames": len(dataset),
            "frame_names": frame_names,
            "coarse_shape": list(coarse_grid.shape),
            "fine_shape": list(fine_grid.shape),
        },
        "timing": {
            "total_seconds": elapsed,
            "seconds_per_frame": elapsed / len(dataset),
        },
        "aggregate": {
            "mean_normalized_rmse": float(np.nanmean(normalized_rmse)),
            "mean_coarse_cycle_normalized_rmse": float(
                np.nanmean(cycle_normalized_rmse)
            ),
        },
        "per_variable": per_variable,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("INTERPOLATION BASELINE COMPLETE")
    print(f"  device:                    {device}")
    print(f"  frames:                    {len(dataset)}")
    print(f"  variables:                 {channels}")
    print(f"  mean normalized RMSE:      {report['aggregate']['mean_normalized_rmse']:.6f}")
    print(
        "  mean cycle normalized RMSE: "
        f"{report['aggregate']['mean_coarse_cycle_normalized_rmse']:.6f}"
    )
    print(f"  seconds/frame:             {elapsed / len(dataset):.3f}")
    print(f"  report:                    {args.output.resolve()}")


if __name__ == "__main__":
    main()
