"""Paired coarse/fine HDF5 loading for ERA5 downscaling."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from .contracts import DataContractError


@dataclass(frozen=True)
class PairedFrame:
    """One timestamp-aligned coarse/fine HDF5 pair."""

    name: str
    coarse_path: Path
    fine_path: Path


def _index_unique(files: Sequence[Path], label: str) -> dict[str, Path]:
    indexed: dict[str, Path] = {}
    for path in files:
        if path.name in indexed:
            raise DataContractError(
                f"duplicate {label} basename {path.name!r}: "
                f"{indexed[path.name]} and {path}"
            )
        indexed[path.name] = path
    return indexed


def discover_paired_frames(
    coarse_root: str | Path,
    fine_root: str | Path,
    *,
    coarse_files_glob: str,
    fine_files_glob: str,
) -> tuple[PairedFrame, ...]:
    """Return basename-matched coarse/fine frames in chronological order."""

    coarse_root = Path(coarse_root)
    fine_root = Path(fine_root)
    coarse_files = tuple(sorted(coarse_root.glob(coarse_files_glob)))
    fine_files = tuple(sorted(fine_root.glob(fine_files_glob)))
    if not coarse_files:
        raise DataContractError(
            f"no coarse files match {coarse_files_glob!r} under {coarse_root}"
        )
    if not fine_files:
        raise DataContractError(
            f"no fine files match {fine_files_glob!r} under {fine_root}"
        )

    coarse_by_name = _index_unique(coarse_files, "coarse")
    fine_by_name = _index_unique(fine_files, "fine")
    names = sorted(set(coarse_by_name) & set(fine_by_name))
    if not names:
        raise DataContractError("coarse and fine file globs have no common basenames")
    return tuple(
        PairedFrame(name, coarse_by_name[name], fine_by_name[name]) for name in names
    )


def _select_evenly_spaced(
    pairs: tuple[PairedFrame, ...], maximum: int | None
) -> tuple[PairedFrame, ...]:
    if maximum is None or maximum <= 0 or maximum >= len(pairs):
        return pairs
    indices = sorted(
        set(int(value) for value in np.linspace(0, len(pairs) - 1, maximum))
    )
    return tuple(pairs[index] for index in indices)


def _read_variables(
    path: Path,
    variables: Sequence[str],
    expected_shape: tuple[int, int],
) -> np.ndarray:
    output = np.empty((len(variables), *expected_shape), dtype=np.float32)
    with h5py.File(path, "r") as handle:
        group = handle["input"] if "input" in handle else handle
        missing = [name for name in variables if name not in group]
        if missing:
            raise DataContractError(f"{path} is missing variables: {missing}")
        for channel, name in enumerate(variables):
            values = np.asarray(group[name], dtype=np.float32).squeeze()
            if values.shape != expected_shape:
                raise DataContractError(
                    f"{path}:{group.name}/{name} has shape {values.shape}; "
                    f"expected {expected_shape}"
                )
            output[channel] = values
    return output


class PairedERA5FrameDataset(Dataset):
    """Load physical-unit coarse/fine fields with a canonical latitude order.

    Items are dictionaries containing ``coarse`` and ``fine`` tensors in
    ``(C,H,W)`` order plus their common filename.  A verified latitude flip is
    applied while loading fine fields so both tensors follow the coarse grid's
    south-to-north convention.
    """

    def __init__(
        self,
        coarse_root: str | Path,
        fine_root: str | Path,
        *,
        coarse_files_glob: str,
        fine_files_glob: str,
        variables: Sequence[str],
        coarse_shape: tuple[int, int],
        fine_shape: tuple[int, int],
        fine_latitude_flip: bool,
        max_pairs: int | None = None,
    ) -> None:
        super().__init__()
        if not variables:
            raise DataContractError("variables must not be empty")
        self.variables = tuple(variables)
        self.coarse_shape = tuple(coarse_shape)
        self.fine_shape = tuple(fine_shape)
        self.fine_latitude_flip = bool(fine_latitude_flip)
        discovered = discover_paired_frames(
            coarse_root,
            fine_root,
            coarse_files_glob=coarse_files_glob,
            fine_files_glob=fine_files_glob,
        )
        self.pairs = _select_evenly_spaced(discovered, max_pairs)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        pair = self.pairs[index]
        coarse = _read_variables(
            pair.coarse_path, self.variables, self.coarse_shape
        )
        fine = _read_variables(pair.fine_path, self.variables, self.fine_shape)
        if self.fine_latitude_flip:
            # Copy removes the negative stride, which torch.from_numpy rejects.
            fine = fine[:, ::-1, :].copy()
        return {
            "name": pair.name,
            "coarse": torch.from_numpy(coarse),
            "fine": torch.from_numpy(fine),
        }
