#!/usr/bin/env python3
"""Audit the paired 1.40625-degree and 0.25-degree ERA5 data contract.

Example
-------
python scripts/audit_downscaling_data.py \
  --coarse-root /path/to/era5_1.40625deg \
  --fine-root /path/to/era5_0.25deg \
  --split train \
  --output outputs/downscaling/data_contract_train.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from era5_videogen.downscaling.contracts import (
    DataContractError,
    audit_data_contract,
    load_variables,
    write_report,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coarse-root", type=Path, required=True)
    parser.add_argument("--fine-root", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val", "test"), default="train")
    parser.add_argument(
        "--variables-config",
        type=Path,
        default=Path("src/ae/config1.yaml"),
        help="YAML file containing the canonical ordered variables list.",
    )
    parser.add_argument("--expected-timesteps", type=int, default=32)
    parser.add_argument(
        "--coarse-files-glob",
        default=None,
        help="Optional root-relative HDF5 glob; default is '<split>/*.h5'.",
    )
    parser.add_argument(
        "--fine-files-glob",
        default=None,
        help="Optional root-relative HDF5 glob, for example 'test/test/*.h5'.",
    )
    parser.add_argument(
        "--fine-grid-preset",
        choices=("weatherbench2-0p25",),
        default=None,
        help="Documented coordinate grid to use when fine lat/lon sidecars are absent.",
    )
    parser.add_argument(
        "--allow-fine-missing-normalization",
        action="store_true",
        help="Audit geometry/pairing without fine normalization sidecars.",
    )
    parser.add_argument(
        "--allow-latitude-flip",
        action="store_true",
        help="Authorize an explicit fine-latitude flip after empirical verification.",
    )
    parser.add_argument(
        "--expected-scale",
        type=float,
        default=5.625,
        help="Expected coarse/fine longitude-spacing ratio.",
    )
    parser.add_argument(
        "--files-to-check",
        type=int,
        default=8,
        help="Number of evenly spaced paired HDF5 frames to inspect; 0 checks all.",
    )
    parser.add_argument(
        "--deployment-sample",
        type=Path,
        default=None,
        help="Optional posterior samples.npy to validate as (K,C,T,H,W).",
    )
    parser.add_argument(
        "--allow-unmatched-files",
        action="store_true",
        help="Permit extra coarse/fine frames and audit only the filename intersection.",
    )
    parser.add_argument(
        "--allow-regional-grid",
        action="store_true",
        help="Do not require longitude to cover a complete periodic globe.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/downscaling/data_contract.json"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        variables = load_variables(args.variables_config)
        report = audit_data_contract(
            args.coarse_root,
            args.fine_root,
            split=args.split,
            variables=variables,
            expected_timesteps=args.expected_timesteps,
            expected_scale=args.expected_scale,
            files_to_check=args.files_to_check,
            deployment_sample=args.deployment_sample,
            require_exact_file_match=not args.allow_unmatched_files,
            require_global=not args.allow_regional_grid,
            coarse_files_glob=args.coarse_files_glob,
            fine_files_glob=args.fine_files_glob,
            fine_grid_preset=args.fine_grid_preset,
            require_fine_normalization=not args.allow_fine_missing_normalization,
            allow_latitude_flip=args.allow_latitude_flip,
        )
        write_report(report, args.output)
    except DataContractError as error:
        failure = {"contract_version": 1, "status": "fail", "error": str(error)}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(failure, indent=2) + "\n", encoding="utf-8")
        raise SystemExit(f"DATA CONTRACT FAILED: {error}") from error

    print("DATA CONTRACT PASSED")
    print(f"  variables:       {report['number_of_variables']}")
    print(f"  coarse grid:     {tuple(report['coarse']['grid']['shape'])}")
    print(f"  fine grid:       {tuple(report['fine']['grid']['shape'])}")
    print(
        "  spacing ratio:  "
        f"lat={report['grid_relation']['latitude_spacing_ratio']:.8g}, "
        f"lon={report['grid_relation']['longitude_spacing_ratio']:.8g}"
    )
    print(f"  paired frames:   {report['pairing']['number_of_paired_frames']}")
    print(f"  checked pairs:   {report['pairing']['checked_pair_count']}")
    if report["deployment_sample"] is not None:
        print(f"  sample shape:    {tuple(report['deployment_sample']['shape'])}")
    print(f"  report:          {args.output.resolve()}")


if __name__ == "__main__":
    main()
