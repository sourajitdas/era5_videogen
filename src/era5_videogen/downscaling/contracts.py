"""Validation contract for paired coarse/fine ERA5 downscaling data.

This module intentionally contains no trainable model.  It establishes the
geometry, variable ordering, normalization metadata, temporal pairing, and
deployment-array shape that every later downscaling stage must obey.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import h5py
import numpy as np
import yaml


CONTRACT_VERSION = 1
TIME_KEYS = ("time", "valid_time", "timestamp", "datetime")


class DataContractError(RuntimeError):
    """Raised when coarse/fine data violate the downscaling contract."""


def load_variables(config_path: str | Path) -> tuple[str, ...]:
    """Load the canonical ordered variable list from a YAML configuration."""

    path = Path(config_path)
    if not path.is_file():
        raise DataContractError(f"variable configuration does not exist: {path}")
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    candidates: list[Any] = []
    if isinstance(config, dict):
        candidates.append(config.get("variables"))
        dataset = config.get("dataset")
        if isinstance(dataset, dict):
            candidates.append(dataset.get("variables"))
        data = config.get("data")
        if isinstance(data, dict) and isinstance(data.get("dataset"), dict):
            candidates.append(data["dataset"].get("variables"))

    variables = next(
        (value for value in candidates if isinstance(value, list) and value), None
    )
    if variables is None or not all(isinstance(item, str) for item in variables):
        raise DataContractError(
            f"could not find an ordered variables list in YAML configuration: {path}"
        )
    if len(set(variables)) != len(variables):
        raise DataContractError(f"variable list contains duplicates: {path}")
    return tuple(variables)


def _load_coordinate(path: Path, label: str) -> np.ndarray:
    if not path.is_file():
        raise DataContractError(f"missing {label} coordinate: {path}")
    values = np.asarray(np.load(path, allow_pickle=False), dtype=np.float64).squeeze()
    if values.ndim != 1 or values.size < 2:
        raise DataContractError(
            f"{label} coordinate must be one-dimensional with at least two values; "
            f"got {values.shape} from {path}"
        )
    if not np.all(np.isfinite(values)):
        raise DataContractError(f"{label} coordinate contains non-finite values: {path}")
    return values


@dataclass(frozen=True)
class GridContract:
    """Validated regular latitude/longitude grid."""

    root: Path
    latitude: np.ndarray
    longitude: np.ndarray
    latitude_spacing: float
    longitude_spacing: float
    latitude_direction: str
    longitude_direction: str
    longitude_periodic: bool
    source: str

    @classmethod
    def from_root(cls, root: str | Path, *, require_global: bool = True) -> "GridContract":
        root = Path(root)
        latitude = _load_coordinate(root / "lat.npy", "latitude")
        longitude = _load_coordinate(root / "lon.npy", "longitude")
        lat_step, lat_direction = _validate_regular_axis(latitude, "latitude", root)
        lon_step, lon_direction = _validate_regular_axis(longitude, "longitude", root)

        if np.min(latitude) < -90.0001 or np.max(latitude) > 90.0001:
            raise DataContractError(
                f"latitude values fall outside [-90, 90] under {root}"
            )

        # A periodic grid normally omits the duplicate 360-degree endpoint, so
        # N * dx = 360.  Also accept a grid that explicitly includes both ends.
        no_duplicate_error = abs(longitude.size * lon_step - 360.0)
        duplicate_error = abs((longitude.size - 1) * lon_step - 360.0)
        periodic_tolerance = max(1e-3, lon_step * 1e-3)
        longitude_periodic = (
            min(no_duplicate_error, duplicate_error) <= periodic_tolerance
        )
        if require_global and not longitude_periodic:
            raise DataContractError(
                f"longitude under {root} is not a regular global periodic grid: "
                f"N={longitude.size}, spacing={lon_step:.10g} degrees"
            )

        return cls(
            root=root,
            latitude=latitude,
            longitude=longitude,
            latitude_spacing=lat_step,
            longitude_spacing=lon_step,
            latitude_direction=lat_direction,
            longitude_direction=lon_direction,
            longitude_periodic=longitude_periodic,
            source="lat.npy/lon.npy",
        )

    @classmethod
    def from_preset(
        cls,
        root: str | Path,
        preset: str,
        *,
        require_global: bool = True,
    ) -> "GridContract":
        """Construct coordinates for a documented grid absent from the data root."""

        if preset != "weatherbench2-0p25":
            raise DataContractError(f"unsupported grid preset: {preset}")
        root = Path(root)
        # WeatherBench2's 1440x721 grid includes both poles. ERA5 stores rows
        # north-to-south and longitudes eastward from Greenwich.
        latitude = np.linspace(90.0, -90.0, 721, dtype=np.float64)
        longitude = np.arange(1440, dtype=np.float64) * 0.25
        lat_step, lat_direction = _validate_regular_axis(latitude, "latitude", root)
        lon_step, lon_direction = _validate_regular_axis(longitude, "longitude", root)
        longitude_periodic = bool(np.isclose(longitude.size * lon_step, 360.0))
        if require_global and not longitude_periodic:
            raise DataContractError(f"grid preset is not global: {preset}")
        return cls(
            root=root,
            latitude=latitude,
            longitude=longitude,
            latitude_spacing=lat_step,
            longitude_spacing=lon_step,
            latitude_direction=lat_direction,
            longitude_direction=lon_direction,
            longitude_periodic=longitude_periodic,
            source=f"preset:{preset}",
        )

    @property
    def shape(self) -> tuple[int, int]:
        return int(self.latitude.size), int(self.longitude.size)

    def summary(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "shape": list(self.shape),
            "latitude": {
                "minimum": float(np.min(self.latitude)),
                "maximum": float(np.max(self.latitude)),
                "spacing_degrees": self.latitude_spacing,
                "direction": self.latitude_direction,
            },
            "longitude": {
                "minimum": float(np.min(self.longitude)),
                "maximum": float(np.max(self.longitude)),
                "spacing_degrees": self.longitude_spacing,
                "direction": self.longitude_direction,
                "periodic": self.longitude_periodic,
            },
        }


def _validate_regular_axis(
    values: np.ndarray, label: str, root: Path
) -> tuple[float, str]:
    differences = np.diff(values)
    if np.all(differences > 0):
        direction = "ascending"
    elif np.all(differences < 0):
        direction = "descending"
    else:
        raise DataContractError(f"{label} coordinate is not strictly monotonic: {root}")

    spacing = float(np.median(np.abs(differences)))
    regularity_error = float(np.max(np.abs(np.abs(differences) - spacing)))
    tolerance = max(1e-8, spacing * 1e-5)
    if regularity_error > tolerance:
        raise DataContractError(
            f"{label} coordinate is not regular under {root}: median spacing "
            f"{spacing:.10g}, maximum deviation {regularity_error:.10g}"
        )
    return spacing, direction


@dataclass(frozen=True)
class DatasetContract:
    """Metadata for one ERA5 resolution and split."""

    root: Path
    split: str
    grid: GridContract
    files: tuple[Path, ...]
    variables: tuple[str, ...]
    normalization: dict[str, Any]
    files_glob: str

    @classmethod
    def from_root(
        cls,
        root: str | Path,
        split: str,
        variables: Sequence[str],
        *,
        require_global: bool = True,
        files_glob: str | None = None,
        grid_preset: str | None = None,
        require_normalization: bool = True,
    ) -> "DatasetContract":
        root = Path(root)
        if not root.is_dir():
            raise DataContractError(f"dataset root does not exist: {root}")
        relative_glob = files_glob or f"{split}/*.h5"
        files = tuple(sorted(root.glob(relative_glob)))
        if not files:
            raise DataContractError(
                f"no .h5 files found under {root} with glob {relative_glob!r}"
            )
        grid = (
            GridContract.from_preset(
                root, grid_preset, require_global=require_global
            )
            if grid_preset is not None
            else GridContract.from_root(root, require_global=require_global)
        )
        normalization = _validate_normalization(
            root, variables, required=require_normalization
        )
        return cls(
            root=root,
            split=split,
            grid=grid,
            files=files,
            variables=tuple(variables),
            normalization=normalization,
            files_glob=relative_glob,
        )

    def summary(self) -> dict[str, Any]:
        return {
            "root": str(self.root.resolve()),
            "split": self.split,
            "files_glob": self.files_glob,
            "number_of_frames": len(self.files),
            "first_file": self.files[0].name,
            "last_file": self.files[-1].name,
            "grid": self.grid.summary(),
            "normalization": self.normalization,
        }


def _validate_normalization(
    root: Path, variables: Sequence[str], *, required: bool = True
) -> dict[str, Any]:
    mean_path = root / "normalize_mean.npz"
    std_path = root / "normalize_std.npz"
    if not mean_path.is_file() or not std_path.is_file():
        if required:
            raise DataContractError(
                f"normalization metadata missing under {root}; expected "
                "normalize_mean.npz and normalize_std.npz"
            )
        return {
            "present": False,
            "required": False,
            "note": "must be supplied or computed from training-only data before training",
        }

    with np.load(mean_path, allow_pickle=False) as means, np.load(
        std_path, allow_pickle=False
    ) as stds:
        missing_mean = [name for name in variables if name not in means]
        missing_std = [name for name in variables if name not in stds]
        if missing_mean or missing_std:
            raise DataContractError(
                f"normalization metadata under {root} is incomplete; "
                f"missing means={missing_mean}, missing stds={missing_std}"
            )
        for name in variables:
            mean = np.asarray(means[name])
            std = np.asarray(stds[name])
            if not np.all(np.isfinite(mean)):
                raise DataContractError(f"non-finite normalization mean for {name}: {root}")
            if not np.all(np.isfinite(std)) or np.any(std <= 0):
                raise DataContractError(
                    f"normalization std must be finite and positive for {name}: {root}"
                )

    return {
        "present": True,
        "required": required,
        "mean_file": mean_path.name,
        "std_file": std_path.name,
        "number_of_variables": len(variables),
    }


def _h5_group(handle: h5py.File) -> h5py.Group:
    return handle["input"] if "input" in handle else handle


def _squeezed_shape(shape: Iterable[int]) -> tuple[int, ...]:
    squeezed = tuple(int(value) for value in shape if int(value) != 1)
    return squeezed or (1,)


def _decode_time(value: Any) -> str:
    value = np.asarray(value)
    if value.size != 1:
        raise DataContractError(f"timestamp must be scalar, got shape {value.shape}")
    scalar = value.reshape(()).item()
    if isinstance(scalar, bytes):
        scalar = scalar.decode("utf-8")
    return str(scalar)


def _read_timestamp(handle: h5py.File) -> tuple[str | None, str | None]:
    group = _h5_group(handle)
    for key in TIME_KEYS:
        if key in group:
            return _decode_time(group[key][()]), f"dataset:{group.name}/{key}"
        if key in handle.attrs:
            return _decode_time(handle.attrs[key]), f"attribute:/{key}"
        if key in group.attrs:
            return _decode_time(group.attrs[key]), f"attribute:{group.name}/{key}"
    return None, None


def _inspect_frame(
    path: Path, grid_shape: tuple[int, int], variables: Sequence[str]
) -> dict[str, Any]:
    with h5py.File(path, "r") as handle:
        group = _h5_group(handle)
        missing = [name for name in variables if name not in group]
        if missing:
            raise DataContractError(f"{path} is missing variables: {missing}")

        dtypes: set[str] = set()
        for name in variables:
            dataset = group[name]
            shape = _squeezed_shape(dataset.shape)
            if shape != grid_shape:
                raise DataContractError(
                    f"{path}:{group.name}/{name} has squeezed shape {shape}; "
                    f"expected {grid_shape}"
                )
            if not np.issubdtype(dataset.dtype, np.number):
                raise DataContractError(
                    f"{path}:{group.name}/{name} has non-numeric dtype {dataset.dtype}"
                )
            dtypes.add(str(dataset.dtype))
        timestamp, timestamp_source = _read_timestamp(handle)

    return {
        "file": path.name,
        "timestamp": timestamp,
        "timestamp_source": timestamp_source,
        "dtypes": sorted(dtypes),
    }


def _evenly_spaced_indices(length: int, count: int) -> list[int]:
    if count <= 0 or count >= length:
        return list(range(length))
    return sorted(set(int(value) for value in np.linspace(0, length - 1, count)))


def _index_unique_basenames(
    files: Sequence[Path], label: str
) -> dict[str, Path]:
    indexed: dict[str, Path] = {}
    for path in files:
        if path.name in indexed:
            raise DataContractError(
                f"duplicate {label} basename {path.name!r}: "
                f"{indexed[path.name]} and {path}"
            )
        indexed[path.name] = path
    return indexed


def _validate_deployment_sample(
    sample_path: str | Path,
    *,
    channels: int,
    timesteps: int,
    coarse_shape: tuple[int, int],
) -> dict[str, Any]:
    path = Path(sample_path)
    if not path.is_file():
        raise DataContractError(f"deployment sample does not exist: {path}")
    sample = np.load(path, mmap_mode="r", allow_pickle=False)
    if sample.ndim == 4:
        expected = (channels, timesteps, *coarse_shape)
        actual_core = tuple(sample.shape)
        number_of_members = 1
    elif sample.ndim == 5:
        expected = (channels, timesteps, *coarse_shape)
        actual_core = tuple(sample.shape[1:])
        number_of_members = int(sample.shape[0])
    else:
        raise DataContractError(
            f"deployment sample must have shape (C,T,H,W) or (K,C,T,H,W); "
            f"got {sample.shape} from {path}"
        )
    if actual_core != expected:
        raise DataContractError(
            f"deployment sample core shape is {actual_core}; expected {expected}: {path}"
        )
    if not np.issubdtype(sample.dtype, np.floating):
        raise DataContractError(
            f"deployment sample must use a floating dtype, got {sample.dtype}: {path}"
        )
    return {
        "path": str(path.resolve()),
        "shape": list(sample.shape),
        "dtype": str(sample.dtype),
        "number_of_members": number_of_members,
        "units": "physical (generate_posterior.py saves denormalized samples.npy)",
    }


def audit_data_contract(
    coarse_root: str | Path,
    fine_root: str | Path,
    *,
    split: str,
    variables: Sequence[str],
    expected_timesteps: int = 32,
    expected_scale: float | None = 5.625,
    files_to_check: int = 8,
    deployment_sample: str | Path | None = None,
    require_exact_file_match: bool = True,
    require_global: bool = True,
    coarse_files_glob: str | None = None,
    fine_files_glob: str | None = None,
    fine_grid_preset: str | None = None,
    require_fine_normalization: bool = True,
    allow_latitude_flip: bool = False,
) -> dict[str, Any]:
    """Validate and summarize a paired coarse/fine downscaling dataset."""

    if not variables:
        raise DataContractError("the ordered variable list must not be empty")
    if expected_timesteps < 1:
        raise DataContractError("expected_timesteps must be positive")

    coarse = DatasetContract.from_root(
        coarse_root,
        split,
        variables,
        require_global=require_global,
        files_glob=coarse_files_glob,
    )
    fine = DatasetContract.from_root(
        fine_root,
        split,
        variables,
        require_global=require_global,
        files_glob=fine_files_glob,
        grid_preset=fine_grid_preset,
        require_normalization=require_fine_normalization,
    )

    if fine.grid.shape[0] <= coarse.grid.shape[0] or fine.grid.shape[1] <= coarse.grid.shape[1]:
        raise DataContractError(
            f"fine grid {fine.grid.shape} must be larger than coarse grid {coarse.grid.shape}"
        )
    latitude_flip_required = (
        coarse.grid.latitude_direction != fine.grid.latitude_direction
    )
    if latitude_flip_required and not allow_latitude_flip:
        raise DataContractError(
            "coarse and fine latitude axes run in opposite directions; pass an explicit "
            "latitude-flip authorization only after verifying alignment empirically"
        )
    if coarse.grid.longitude_direction != fine.grid.longitude_direction:
        raise DataContractError(
            "coarse and fine longitude axes run in opposite directions; remapping must "
            "not proceed until the datasets use an explicit common orientation"
        )

    scale_lat = coarse.grid.latitude_spacing / fine.grid.latitude_spacing
    scale_lon = coarse.grid.longitude_spacing / fine.grid.longitude_spacing
    if expected_scale is not None:
        # Longitude is the unambiguous periodic dimension; latitude grids may
        # differ in whether they include the poles.
        tolerance = max(1e-5, abs(expected_scale) * 1e-4)
        if abs(scale_lon - expected_scale) > tolerance:
            raise DataContractError(
                f"longitude scale is {scale_lon:.10g}; expected {expected_scale:.10g}"
            )

    coarse_by_name = _index_unique_basenames(coarse.files, "coarse")
    fine_by_name = _index_unique_basenames(fine.files, "fine")
    common_names = sorted(set(coarse_by_name) & set(fine_by_name))
    coarse_only = sorted(set(coarse_by_name) - set(fine_by_name))
    fine_only = sorted(set(fine_by_name) - set(coarse_by_name))
    if not common_names:
        raise DataContractError(
            "coarse and fine splits have no matching HDF5 filenames; rename/link frames "
            "by timestamp or add an explicit manifest before training"
        )
    if require_exact_file_match and (coarse_only or fine_only):
        raise DataContractError(
            "coarse and fine frame sets differ; "
            f"coarse-only={coarse_only[:5]}, fine-only={fine_only[:5]}"
        )
    if len(common_names) < expected_timesteps:
        raise DataContractError(
            f"only {len(common_names)} paired frames are available, fewer than one "
            f"{expected_timesteps}-frame video"
        )

    checked_pairs: list[dict[str, Any]] = []
    for index in _evenly_spaced_indices(len(common_names), files_to_check):
        name = common_names[index]
        coarse_info = _inspect_frame(coarse_by_name[name], coarse.grid.shape, variables)
        fine_info = _inspect_frame(fine_by_name[name], fine.grid.shape, variables)
        coarse_time = coarse_info["timestamp"]
        fine_time = fine_info["timestamp"]
        if coarse_time is not None and fine_time is not None and coarse_time != fine_time:
            raise DataContractError(
                f"timestamp mismatch for paired frame {name}: coarse={coarse_time!r}, "
                f"fine={fine_time!r}"
            )
        checked_pairs.append({"name": name, "coarse": coarse_info, "fine": fine_info})

    report: dict[str, Any] = {
        "contract_version": CONTRACT_VERSION,
        "status": "pass",
        "variables": list(variables),
        "number_of_variables": len(variables),
        "expected_timesteps": expected_timesteps,
        "coarse": coarse.summary(),
        "fine": fine.summary(),
        "grid_relation": {
            "latitude_spacing_ratio": float(scale_lat),
            "longitude_spacing_ratio": float(scale_lon),
            "integer_scale": bool(
                np.isclose(scale_lat, round(scale_lat))
                and np.isclose(scale_lon, round(scale_lon))
            ),
            "remapping_requirement": (
                "coordinate-aware non-integer remapping"
                if not (
                    np.isclose(scale_lat, round(scale_lat))
                    and np.isclose(scale_lon, round(scale_lon))
                )
                else "integer-scale remapping"
            ),
            "fine_to_coarse_orientation_transform": (
                ["flip_latitude"] if latitude_flip_required else []
            ),
        },
        "pairing": {
            "key": "HDF5 filename; embedded timestamps compared when present",
            "number_of_paired_frames": len(common_names),
            "coarse_only_count": len(coarse_only),
            "fine_only_count": len(fine_only),
            "checked_pair_count": len(checked_pairs),
            "checked_pairs": checked_pairs,
        },
        "deployment_sample": None,
    }
    if deployment_sample is not None:
        report["deployment_sample"] = _validate_deployment_sample(
            deployment_sample,
            channels=len(variables),
            timesteps=expected_timesteps,
            coarse_shape=coarse.grid.shape,
        )
    return report


def write_report(report: dict[str, Any], path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
