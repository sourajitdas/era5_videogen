from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
import torch

from era5_videogen.downscaling.data import PairedERA5FrameDataset
from era5_videogen.downscaling.remap import CoordinateBilinearRemapper


class DownscalingDataTests(unittest.TestCase):
    def test_pairing_and_fine_latitude_flip(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            coarse_root = root / "coarse"
            fine_root = root / "fine"
            (coarse_root / "test").mkdir(parents=True)
            (fine_root / "nested" / "test").mkdir(parents=True)

            for frame in range(3):
                name = f"2020_{frame:04d}.h5"
                with h5py.File(coarse_root / "test" / name, "w") as handle:
                    group = handle.create_group("input")
                    group.create_dataset(
                        "temperature",
                        data=np.full((2, 4), frame, dtype=np.float32),
                    )
                fine_values = np.stack(
                    (
                        np.full((4,), 10 + frame, dtype=np.float32),
                        np.full((4,), 20 + frame, dtype=np.float32),
                        np.full((4,), 30 + frame, dtype=np.float32),
                    )
                )
                with h5py.File(
                    fine_root / "nested" / "test" / name, "w"
                ) as handle:
                    group = handle.create_group("input")
                    group.create_dataset("temperature", data=fine_values)

            dataset = PairedERA5FrameDataset(
                coarse_root,
                fine_root,
                coarse_files_glob="test/*.h5",
                fine_files_glob="nested/test/*.h5",
                variables=("temperature",),
                coarse_shape=(2, 4),
                fine_shape=(3, 4),
                fine_latitude_flip=True,
                max_pairs=2,
            )
            self.assertEqual(len(dataset), 2)
            self.assertEqual(dataset.pairs[0].name, "2020_0000.h5")
            self.assertEqual(dataset.pairs[1].name, "2020_0002.h5")
            item = dataset[0]
            self.assertEqual(tuple(item["coarse"].shape), (1, 2, 4))
            np.testing.assert_array_equal(
                item["fine"][0, :, 0].numpy(),
                np.array([30, 20, 10], dtype=np.float32),
            )


class CoordinateRemapperTests(unittest.TestCase):
    def test_identity_grid_is_exact(self) -> None:
        latitude = np.array([-60.0, -20.0, 20.0, 60.0])
        longitude = np.array([0.0, 90.0, 180.0, 270.0])
        remapper = CoordinateBilinearRemapper(
            latitude, longitude, latitude, longitude
        )
        fields = torch.arange(2 * 4 * 4, dtype=torch.float32).reshape(2, 4, 4)
        torch.testing.assert_close(remapper(fields), fields)

    def test_periodic_longitude_interpolates_across_seam(self) -> None:
        latitude = np.array([-45.0, 45.0])
        source_longitude = np.array([0.0, 90.0, 180.0, 270.0])
        target_longitude = np.array([45.0, 135.0, 225.0, 315.0])
        values = np.cos(np.deg2rad(source_longitude)).astype(np.float32)
        fields = torch.from_numpy(np.stack((values, values))[None])
        remapper = CoordinateBilinearRemapper(
            latitude, source_longitude, latitude, target_longitude
        )
        result = remapper(fields)[0].numpy()
        # Piecewise-linear interpolation gives +/-0.5 at the half-grid points;
        # the final value proves the 270 -> 360/0 seam is treated periodically.
        expected = np.array([0.5, -0.5, -0.5, 0.5], dtype=np.float32)
        np.testing.assert_allclose(result[0], expected, atol=1e-6)
        np.testing.assert_allclose(result[1], expected, atol=1e-6)

    def test_target_poles_clamp_to_source_edge_rows(self) -> None:
        source_latitude = np.array([-60.0, -20.0, 20.0, 60.0])
        target_latitude = np.array([-90.0, 0.0, 90.0])
        longitude = np.array([0.0, 90.0, 180.0, 270.0])
        fields = torch.from_numpy(
            np.repeat(source_latitude[:, None], 4, axis=1).astype(np.float32)
        )[None]
        remapper = CoordinateBilinearRemapper(
            source_latitude, longitude, target_latitude, longitude
        )
        result = remapper(fields)[0, :, 0].numpy()
        np.testing.assert_allclose(result, [-60.0, 0.0, 60.0], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
