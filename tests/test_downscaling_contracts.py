from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from era5_videogen.downscaling.contracts import (
    DataContractError,
    audit_data_contract,
)


VARIABLES = ("temperature", "u_wind")


def _make_root(root: Path, shape: tuple[int, int], spacing: float) -> None:
    root.mkdir(parents=True)
    (root / "train").mkdir()
    n_lat, n_lon = shape
    # A global regular cell-centred grid has half as much latitude span as
    # longitude span for equal H:W=1:1 synthetic test dimensions.
    lat = (np.arange(n_lat) - (n_lat - 1) / 2) * (spacing / 2)
    lon = np.arange(n_lon) * spacing
    np.save(root / "lat.npy", lat.astype(np.float32))
    np.save(root / "lon.npy", lon.astype(np.float32))
    np.savez(root / "normalize_mean.npz", **{name: 0.0 for name in VARIABLES})
    np.savez(root / "normalize_std.npz", **{name: 1.0 for name in VARIABLES})

    for frame in range(3):
        with h5py.File(root / "train" / f"frame_{frame:03d}.h5", "w") as handle:
            group = handle.create_group("input")
            group.create_dataset("time", data=np.bytes_(f"2020-01-01T{frame * 6:02d}:00:00"))
            for variable in VARIABLES:
                group.create_dataset(variable, data=np.zeros(shape, dtype=np.float32))


class DownscalingContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        base = Path(self.tempdir.name)
        self.coarse = base / "coarse"
        self.fine = base / "fine"
        _make_root(self.coarse, (4, 4), 90.0)
        _make_root(self.fine, (8, 8), 45.0)

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def test_valid_contract_and_deployment_sample(self) -> None:
        sample_path = Path(self.tempdir.name) / "samples.npy"
        np.save(sample_path, np.zeros((4, 2, 3, 4, 4), dtype=np.float32))
        report = audit_data_contract(
            self.coarse,
            self.fine,
            split="train",
            variables=VARIABLES,
            expected_timesteps=3,
            expected_scale=2.0,
            files_to_check=2,
            deployment_sample=sample_path,
        )
        self.assertEqual(report["status"], "pass")
        self.assertEqual(report["pairing"]["number_of_paired_frames"], 3)
        self.assertEqual(report["deployment_sample"]["number_of_members"], 4)

    def test_variable_shape_mismatch_fails(self) -> None:
        path = self.fine / "train" / "frame_001.h5"
        with h5py.File(path, "r+") as handle:
            del handle["input/temperature"]
            handle["input"].create_dataset(
                "temperature", data=np.zeros((7, 8), dtype=np.float32)
            )
        with self.assertRaisesRegex(DataContractError, r"expected \(8, 8\)"):
            audit_data_contract(
                self.coarse,
                self.fine,
                split="train",
                variables=VARIABLES,
                expected_timesteps=3,
                expected_scale=2.0,
                files_to_check=0,
            )

    def test_timestamp_mismatch_fails(self) -> None:
        path = self.fine / "train" / "frame_002.h5"
        with h5py.File(path, "r+") as handle:
            del handle["input/time"]
            handle["input"].create_dataset("time", data=np.bytes_("1999-01-01T00:00:00"))
        with self.assertRaisesRegex(DataContractError, "timestamp mismatch"):
            audit_data_contract(
                self.coarse,
                self.fine,
                split="train",
                variables=VARIABLES,
                expected_timesteps=3,
                expected_scale=2.0,
                files_to_check=0,
            )

    def test_wrong_deployment_shape_fails(self) -> None:
        sample_path = Path(self.tempdir.name) / "bad_samples.npy"
        np.save(sample_path, np.zeros((4, 2, 2, 4, 4), dtype=np.float32))
        with self.assertRaisesRegex(DataContractError, "core shape"):
            audit_data_contract(
                self.coarse,
                self.fine,
                split="train",
                variables=VARIABLES,
                expected_timesteps=3,
                expected_scale=2.0,
                deployment_sample=sample_path,
            )

    def test_nested_weatherbench_layout_records_required_flip(self) -> None:
        nested = self.fine / "nested" / "test"
        nested.mkdir(parents=True)
        for source in sorted((self.fine / "train").glob("*.h5")):
            source.rename(nested / source.name)
        (self.fine / "lat.npy").unlink()
        (self.fine / "lon.npy").unlink()
        (self.fine / "normalize_mean.npz").unlink()
        (self.fine / "normalize_std.npz").unlink()

        # Use metadata-only datasets at the real WeatherBench2 grid shape.
        for path in nested.glob("*.h5"):
            frame = int(path.stem.rsplit("_", 1)[1])
            with h5py.File(path, "w") as handle:
                group = handle.create_group("input")
                group.create_dataset(
                    "time",
                    data=np.bytes_(f"2020-01-01T{frame * 6:02d}:00:00"),
                )
                for variable in VARIABLES:
                    group.create_dataset(
                        variable,
                        shape=(721, 1440),
                        dtype=np.float32,
                        chunks=(1, 1440),
                    )

        common = dict(
            split="train",
            variables=VARIABLES,
            expected_timesteps=3,
            expected_scale=None,
            fine_files_glob="nested/test/*.h5",
            fine_grid_preset="weatherbench2-0p25",
            require_fine_normalization=False,
        )
        with self.assertRaisesRegex(DataContractError, "latitude-flip authorization"):
            audit_data_contract(self.coarse, self.fine, **common)

        report = audit_data_contract(
            self.coarse,
            self.fine,
            allow_latitude_flip=True,
            **common,
        )
        self.assertEqual(
            report["grid_relation"]["fine_to_coarse_orientation_transform"],
            ["flip_latitude"],
        )
        self.assertFalse(report["fine"]["normalization"]["present"])


if __name__ == "__main__":
    unittest.main()
