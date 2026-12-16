"""Parsers of MLIP .mtp files."""

import itertools
import os
import warnings
from dataclasses import asdict
from numbers import Integral, Real
from pathlib import Path
from typing import TextIO

import numpy as np

from motep.potentials.mmtp.data import MagMTPData
from motep.potentials.mtp.data import MTPData

_RADIAL_COEFFS_NDIM_MAG = 6  # (spc, spc, rfc, rbs, mbs, mbs)


def _parse_radial_coeffs(file: TextIO, data: dict) -> np.ndarray:
    coeffs = []
    for _ in range(data["species_count"]):
        for _ in range(data["species_count"]):
            next(file)  # skip line with e.g. `0-0`
            for _ in range(data["radial_funcs_count"]):
                tmp = next(file).strip().strip("{}").split(",")
                coeffs.append([float(_) for _ in tmp])
    shape = (
        data["species_count"],
        data["species_count"],
        data["radial_funcs_count"],
        data["radial_basis"]["size"],
    )
    return np.array(coeffs).reshape(shape)


def _parse_radial_mag_coeffs(file: TextIO, data: dict) -> np.ndarray:
    coeffs = []

    rad_basis_size = data["radial_basis"]["size"]
    mag_basis_size = data["magnetic_basis"]["size"]

    for _ in range(data["species_count"]):
        for _ in range(data["species_count"]):
            next(file)  # skip line with e.g. `0-0`
            for _ in range(data["radial_funcs_count"]):
                tmp = next(file).strip().strip("{}").split(",")
                coeffs.append([float(_) for _ in tmp])
    shape = (
        data["species_count"],
        data["species_count"],
        data["radial_funcs_count"],
        rad_basis_size,
        mag_basis_size,
        mag_basis_size,
    )
    return np.array(coeffs).reshape(shape)


def _parse_braced_array(value: str, dtype: np.dtype) -> np.ndarray:
    """Parse ``"{v1, v2}"``, ``"{{v1, v2}, {v3, v4}}"``, or ``"{}"``."""
    stripped = value.strip()
    if stripped == "{}":
        return np.array([], dtype=dtype)
    conv = float if np.issubdtype(dtype, np.floating) else int
    if stripped.startswith("{{"):
        rows = [
            [conv(x) for x in row.split(",")]
            for row in stripped.strip("{}").split("}, {")
            if row.strip()
        ]
        return np.array(rows, dtype=dtype)
    return np.fromiter(
        (conv(v) for v in stripped.strip("{}").split(",")),
        dtype=dtype,
    )


def _parse_float_array(value: str) -> np.ndarray:
    return _parse_braced_array(value, np.float64)


def _parse_int_array(value: str) -> np.ndarray:
    return _parse_braced_array(value, np.int32)


def _parse_basis_bound(value: str) -> np.float64 | np.ndarray:
    """Parse a basis min/max value.

    Accepts a scalar ``"0.5"``, a braced array ``"{-3.5, -2.0}"``, or a
    space-separated array ``"-3.5 -2.0"``.

    Returns
    -------
    float or 1D array of floats, depending on the input format.

    """
    stripped = value.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        return _parse_float_array(stripped)
    tokens = stripped.split()
    if len(tokens) > 1:
        return np.array([float(_) for _ in tokens], dtype=np.float64)
    return np.float64(stripped)


def _set_basis_bound(
    key: str,
    value: str,
    current_basis: dict | None,
    data: dict,
) -> None:
    """Route a min/max/size key to the correct basis dict.

    Qualified keys (``min_mag``, ``min_dist``, ...) name their basis, also when
    they appear in another basis section as in older files.
    """
    if "mag" in key:
        target = data["magnetic_basis"]
    elif "dist" in key or "radial" in key:
        target = data["radial_basis"]
    elif current_basis is not None:
        target = current_basis
    else:
        return
    if "min" in key:
        target["min"] = _parse_basis_bound(value)
    elif "max" in key:
        target["max"] = _parse_basis_bound(value)
    else:
        target["size"] = np.int32(value)


def _parse_mtp_file(file: os.PathLike) -> dict:
    """Parse an MLIP .mtp file into a raw data dict.

    Returns:
        dict with radial_basis, magnetic_basis, onsite_basis sub-dicts plus
        all scalar/array fields from the file.

    """
    data: dict = {"radial_basis": {}, "magnetic_basis": {}, "onsite_basis": {}}
    current_basis: dict | None = None

    with Path(file).open("r", encoding="utf-8") as fd:
        for line in fd:
            if line.strip() == "MTP":
                continue
            if "=" in line:
                key, value = (_.strip() for _ in line.strip().split("="))
                if key == "radial_basis_type":
                    current_basis = data["radial_basis"]
                    current_basis["type"] = value.strip()
                elif key == "magnetic_basis_type":
                    current_basis = data["magnetic_basis"]
                    current_basis["type"] = value.strip()
                elif key == "onsite_basis_type":
                    current_basis = data["onsite_basis"]
                    current_basis["type"] = value.strip()
                elif "min" in key or "max" in key or "size" in key:
                    _set_basis_bound(key, value, current_basis, data)
                elif key == "scaling":
                    data[key] = np.float64(value)
                elif key == "alpha_moment_mapping":
                    data[key] = _parse_int_array(value)
                elif key in {"species_coeffs", "moment_coeffs"}:
                    data[key] = _parse_float_array(value)
                elif key in {"alpha_index_basic", "alpha_index_times"}:
                    data[key] = _parse_int_array(value).reshape(-1, 4)
                elif value.isdigit():
                    data[key] = np.int32(value)
                else:
                    data[key] = value.strip()
            elif line.strip() == "radial_coeffs":
                if data["magnetic_basis"]:
                    data["radial_coeffs"] = _parse_radial_mag_coeffs(fd, data)
                else:
                    data["radial_coeffs"] = _parse_radial_coeffs(fd, data)

    return data


def read_mtp(file: os.PathLike) -> MTPData | MagMTPData:
    """Read an MLIP .mtp file, returning MagMTPData if a magnetic basis is present."""
    data = _parse_mtp_file(file)
    if data["magnetic_basis"]:
        # Drop the onsite_basis key when empty so MagMTPData uses its default.
        if not data["onsite_basis"]:
            del data["onsite_basis"]
        return MagMTPData(**data)
    del data["magnetic_basis"]
    del data["onsite_basis"]
    return MTPData(**data)


def read_mmtp(file: os.PathLike) -> MTPData | MagMTPData:
    """Read an MLIP .mtp file with magnetic basis."""
    return MagMTPData.from_base(read_mtp(file))


def _format_value(value: float | int | list | str) -> str:
    if isinstance(value, Integral):
        return f"{value:d}"
    if isinstance(value, Real):
        return f"{value:21.15e}"
    if isinstance(value, list):
        return _format_list(value)
    if isinstance(value, np.ndarray):
        return _format_list(value.tolist())
    return value.strip()


def _format_species_coeffs(value: list | np.ndarray) -> str:
    """Format species_coeffs, squeezing the obs dimension when obs == 1."""
    if isinstance(value, np.ndarray):
        if value.ndim == 2 and value.shape[1] == 1:
            value = value[:, 0]
    elif value and isinstance(value[0], (list, np.ndarray)) and len(value[0]) == 1:
        value = [row[0] for row in value]
    return _format_value(value)


def _format_list(value: list) -> str:
    if len(value) == 0:
        return "{}"
    if isinstance(value[0], list):
        return "{" + ", ".join(_format_list(_) for _ in value) + "}"
    return "{" + ", ".join(f"{_format_value(_)}" for _ in value) + "}"


def _write_basis_sections(fd: TextIO, data_dict: dict) -> None:
    for basis_key, type_key in [
        ("radial_basis", "radial_basis_type"),
        ("magnetic_basis", "magnetic_basis_type"),
        ("onsite_basis", "onsite_basis_type"),
    ]:
        basis = data_dict.get(basis_key, {})
        if not basis or (basis_key == "onsite_basis" and basis.get("size", 1) == 1):
            continue
        fd.write(f"{type_key} = {basis['type']}\n")
        if "min" in basis:
            fd.write(f"\tmin = {_format_value(basis['min'])}\n")
        fd.write(f"\tmax = {_format_value(basis['max'])}\n")
        fd.write(f"\tsize = {_format_value(basis['size'])}\n")


def _write_mtp_file(file: os.PathLike, data_dict: dict) -> None:
    """Write a raw data dict to an MLIP .mtp file."""
    keys0 = [
        "version",
        "potential_name",
        "scaling",
        "species_count",
        "potential_tag",
    ]
    keys2 = [
        "alpha_moments_count",
        "alpha_index_basic_count",
        "alpha_index_basic",
        "alpha_index_times_count",
        "alpha_index_times",
        "alpha_scalar_moments",
        "alpha_moment_mapping",
        "species_coeffs",
        "moment_coeffs",
    ]
    species_count = data_dict["species_count"]
    with Path(file).open("w", encoding="utf-8") as fd:
        fd.write("MTP\n")
        for key in keys0:
            if data_dict.get(key) is not None:
                fd.write(f"{key} = {_format_value(data_dict[key])}\n")
        _write_basis_sections(fd, data_dict)
        if data_dict.get("radial_funcs_count") is not None:
            rfc = _format_value(data_dict["radial_funcs_count"])
            fd.write(f"radial_funcs_count = {rfc}\n")
        if data_dict.get("radial_coeffs") is not None:
            fd.write("\tradial_coeffs\n")
            rc = data_dict["radial_coeffs"]
            if rc.ndim == _RADIAL_COEFFS_NDIM_MAG:
                rc = rc.reshape(*rc.shape[:3], -1)
            for k0, k1 in itertools.product(range(species_count), repeat=2):
                value = rc[k0, k1]
                fd.write(f"\t\t{k0}-{k1}\n")
                for _ in range(data_dict["radial_funcs_count"]):
                    fd.write(f"\t\t\t{_format_list(value[_])}\n")
        for key in keys2:
            if data_dict.get(key) is not None:
                fmt = (
                    _format_species_coeffs if key == "species_coeffs" else _format_value
                )
                fd.write(f"{key} = {fmt(data_dict[key])}\n")


def write_mtp(
    file: os.PathLike,
    data: MTPData | MagMTPData,
    *,
    legacy: bool = True,
) -> None:
    """Write an MLIP .mtp file.

    Parameters
    ----------
    legacy : bool
        If True, write non-magnetic files using the old flat keyword format
        (``min_dist``, ``max_dist``, ``radial_basis_size``) instead of the
        grouped ``min`` / ``max`` / ``size`` section. Ignored for magnetic data.
    """
    if legacy and not isinstance(data, MagMTPData):
        _write_mtp_file_legacy(file, asdict(data))
    else:
        _write_mtp_file(file, asdict(data))


def _write_mtp_file_legacy(file: os.PathLike, data_dict: dict) -> None:
    """Write a non-magnetic MTP file using the old flat keyword format."""
    keys0 = [
        "version",
        "potential_name",
        "scaling",
        "species_count",
        "potential_tag",
    ]
    keys2 = [
        "alpha_moments_count",
        "alpha_index_basic_count",
        "alpha_index_basic",
        "alpha_index_times_count",
        "alpha_index_times",
        "alpha_scalar_moments",
        "alpha_moment_mapping",
        "species_coeffs",
        "moment_coeffs",
    ]
    species_count = data_dict["species_count"]
    radial_basis = data_dict.get("radial_basis", {})
    with Path(file).open("w", encoding="utf-8") as fd:
        fd.write("MTP\n")
        for key in keys0:
            if data_dict.get(key) is not None:
                fd.write(f"{key} = {_format_value(data_dict[key])}\n")
        if radial_basis:
            fd.write(f"radial_basis_type = {radial_basis['type']}\n")
            fd.write(f"\tmin_dist = {_format_value(radial_basis['min'])}\n")
            fd.write(f"\tmax_dist = {_format_value(radial_basis['max'])}\n")
            fd.write(f"\tradial_basis_size = {_format_value(radial_basis['size'])}\n")
            fd.write(
                f"\tradial_funcs_count = {_format_value(data_dict['radial_funcs_count'])}\n"
            )
        if data_dict.get("radial_coeffs") is not None:
            fd.write("\tradial_coeffs\n")
            for k0, k1 in itertools.product(range(species_count), repeat=2):
                value = data_dict["radial_coeffs"][k0, k1]
                fd.write(f"\t\t{k0}-{k1}\n")
                fd.writelines(
                    f"\t\t\t{_format_list(value[_])}\n"
                    for _ in range(data_dict["radial_funcs_count"])
                )
        for key in keys2:
            if data_dict.get(key) is not None:
                fd.write(f"{key} = {_format_value(data_dict[key])}\n")


def write_mmtp(file: os.PathLike, data: MagMTPData) -> None:
    """Write an MLIP .mtp file with magnetic basis.

    .. deprecated::
        Use :func:`write_mtp` instead.
    """
    warnings.warn(
        "write_mmtp is deprecated, use write_mtp instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    write_mtp(file, data)
