"""Differentiable latitude/longitude remapping baselines."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def _ascending_regular_axis(values: Sequence[float], label: str) -> np.ndarray:
    axis = np.asarray(values, dtype=np.float64)
    if axis.ndim != 1 or axis.size < 2:
        raise ValueError(f"{label} must be a one-dimensional coordinate array")
    differences = np.diff(axis)
    if not np.all(differences > 0):
        raise ValueError(f"{label} must be strictly ascending")
    spacing = float(np.median(differences))
    if not np.allclose(differences, spacing, rtol=1e-5, atol=1e-8):
        raise ValueError(f"{label} must be regularly spaced")
    return axis


class CoordinateBilinearRemapper(nn.Module):
    """Bilinearly map regular global fields using their physical coordinates.

    Longitude is periodic: the source's first column is appended at 360 degrees
    before interpolation. Target latitudes outside a cell-centred source grid
    (the two poles in this project) use the closest source row.
    """

    def __init__(
        self,
        source_latitude: Sequence[float],
        source_longitude: Sequence[float],
        target_latitude: Sequence[float],
        target_longitude: Sequence[float],
    ) -> None:
        super().__init__()
        source_lat = _ascending_regular_axis(source_latitude, "source_latitude")
        source_lon = _ascending_regular_axis(source_longitude, "source_longitude")
        target_lat = _ascending_regular_axis(target_latitude, "target_latitude")
        target_lon = _ascending_regular_axis(target_longitude, "target_longitude")

        source_lat_step = float(np.median(np.diff(source_lat)))
        source_lon_step = float(np.median(np.diff(source_lon)))
        longitude_period = source_lon_step * source_lon.size
        if not np.isclose(longitude_period, 360.0, rtol=1e-5, atol=1e-5):
            raise ValueError(
                "source longitude must be a complete periodic global grid; "
                f"N*spacing={longitude_period}"
            )

        latitude_index = (target_lat - source_lat[0]) / source_lat_step
        latitude_index = np.clip(latitude_index, 0.0, source_lat.size - 1.0)
        longitude_index = (
            (target_lon - source_lon[0]) % longitude_period
        ) / source_lon_step

        # The extended source has W+1 columns, so align_corners normalization
        # divides by (W+1)-1 = W.
        x_normalized = 2.0 * longitude_index / source_lon.size - 1.0
        y_normalized = (
            2.0 * latitude_index / (source_lat.size - 1.0) - 1.0
        )
        grid_y, grid_x = np.meshgrid(
            y_normalized, x_normalized, indexing="ij"
        )
        sampling_grid = np.stack((grid_x, grid_y), axis=-1).astype(np.float32)
        self.register_buffer(
            "sampling_grid", torch.from_numpy(sampling_grid)[None], persistent=True
        )
        self.source_shape = (int(source_lat.size), int(source_lon.size))
        self.target_shape = (int(target_lat.size), int(target_lon.size))

    def forward(self, fields: torch.Tensor) -> torch.Tensor:
        squeeze_batch = fields.ndim == 3
        if squeeze_batch:
            fields = fields.unsqueeze(0)
        if fields.ndim != 4:
            raise ValueError("fields must have shape (C,H,W) or (B,C,H,W)")
        if tuple(fields.shape[-2:]) != self.source_shape:
            raise ValueError(
                f"source field shape is {tuple(fields.shape[-2:])}; "
                f"expected {self.source_shape}"
            )

        periodic_fields = torch.cat((fields, fields[..., :1]), dim=-1)
        grid = self.sampling_grid.to(device=fields.device, dtype=fields.dtype)
        if grid.shape[0] != fields.shape[0]:
            grid = grid.expand(fields.shape[0], -1, -1, -1)
        result = F.grid_sample(
            periodic_fields,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )
        return result[0] if squeeze_batch else result
